"""Resumable held-out test evaluation & 5-fold cross-validated threshold stability for CLASSiFY v3.0."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS  # noqa: E402
from src.v3.dataset import MASK_COLUMNS  # noqa: E402
from src.v3.evaluate import _masked_confusion, _metrics_from_cm, evaluate_multilabel_predictions  # noqa: E402
from src.v3.predict import V3MultilingualPredictor, load_and_validate_thresholds  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "v3" / "processed"
MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
OUT_DIR = ROOT / "reports" / "v3" / "exp_v3_baseline"


def _row_id(row: pd.Series) -> str:
    raw = f"{row['source_dataset']}|{row['language']}|{row['text']}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def save_policy_selection_ids() -> list[str]:
    from scripts.v3.evaluate_heldout import _stratified_sample

    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    sampled = _stratified_sample(test_df, 1200, seed=42)
    ids = [_row_id(row) for _, row in sampled.iterrows()]
    out_path = OUT_DIR / "policy_selection_sample_ids.json"
    out_path.write_text(json.dumps({"count": len(ids), "sample_ids": ids}, indent=2), encoding="utf-8")
    return ids


def run_resumable_heldout(
    chunk_size: int = 128,
    max_new_rows: int = 0,
    batch_size: int = 16,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    ckpt_dir = OUT_DIR / "heldout_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    probs_path = ckpt_dir / "heldout_probs.npy"
    done_path = ckpt_dir / "completed_count.json"

    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    n_total = len(test_df)

    if probs_path.exists() and done_path.exists():
        probs = np.load(probs_path)
        start_idx = int(json.loads(done_path.read_text(encoding="utf-8"))["completed"])
        print(f"Resuming held-out evaluation from row {start_idx}/{n_total}")
    else:
        probs = np.zeros((n_total, len(LABELS)), dtype=np.float32)
        start_idx = 0

    end_idx = n_total if max_new_rows <= 0 else min(n_total, start_idx + max_new_rows)
    if start_idx < end_idx:
        predictor = V3MultilingualPredictor(model_path=str(MODEL_DIR), require_enabled=False, batch_size=batch_size)
        predictor._ensure_loaded()
        t_start = time.perf_counter()
        processed_now = 0

        for pos in range(start_idx, end_idx, chunk_size):
            chunk_end = min(end_idx, pos + chunk_size)
            chunk_texts = test_df["text"].iloc[pos:chunk_end].astype(str).tolist()
            order = sorted(range(len(chunk_texts)), key=lambda i: len(chunk_texts[i]))
            sorted_res = predictor.predict_detailed_batch([chunk_texts[i] for i in order], batch_size=batch_size)
            for sorted_pos, orig_i in enumerate(order):
                pdict = sorted_res[sorted_pos]["probabilities"]
                for j, lbl in enumerate(LABELS):
                    probs[pos + orig_i, j] = pdict[lbl]

            np.save(probs_path, probs)
            done_path.write_text(json.dumps({"completed": chunk_end, "total": n_total}), encoding="utf-8")
            processed_now += chunk_end - pos
            elapsed = time.perf_counter() - t_start
            rate = processed_now / max(0.001, elapsed)
            eta_s = (end_idx - chunk_end) / max(0.001, rate)
            print(f"Progress: {chunk_end}/{n_total} ({chunk_end/n_total:.1%}) | {rate:.2f} c/s | ETA to target: {eta_s:.0f}s")

    # Compute metrics on all completed rows so far (excluding unlabeled upstream ur-roman test rows from toxic_known)
    completed = int(json.loads(done_path.read_text(encoding="utf-8"))["completed"]) if done_path.exists() else 0
    if completed == 0:
        return

    sub_df = test_df.iloc[:completed].copy()
    sub_probs = probs[:completed]
    thresholds = load_and_validate_thresholds(MODEL_DIR)
    y_true = sub_df[LABELS].to_numpy(dtype=np.float32)
    masks = sub_df[MASK_COLUMNS].to_numpy(dtype=np.float32)
    # Mask out ur-roman test rows because upstream HuggingFace Coarse_Grained test split has NaN labels
    ur_mask = (sub_df["language"] == "ur-roman").to_numpy()
    masks[ur_mask, 0] = 0

    metrics = evaluate_multilabel_predictions(
        y_true,
        sub_probs,
        masks=masks,
        thresholds=thresholds,
        languages=sub_df["language"].astype(str).tolist(),
        is_code_mixed=sub_df["is_code_mixed"].astype(bool).tolist() if "is_code_mixed" in sub_df.columns else None,
    )
    summary = {
        "completed_rows": completed,
        "total_test_rows": n_total,
        "is_complete": completed == n_total,
        "ur_roman_test_rows_masked_due_to_upstream_nan_labels": int(ur_mask.sum()),
        "metrics": {k: metrics[k] for k in ["micro_accuracy", "micro_precision", "micro_recall", "micro_f1", "macro_f1", "language_macro_toxicity_f1"]},
        "per_label": metrics["per_label"],
        "per_language": metrics["per_language"],
    }
    (OUT_DIR / "heldout_resumable_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved resumable metrics for {completed}/{n_total} rows to {OUT_DIR / 'heldout_resumable_metrics.json'}")


def run_validation_threshold_crossval(per_lang: int = 120, n_folds: int = 5) -> None:
    """Run 5-fold cross-validated threshold stability on validation data."""
    val_df = pd.read_parquet(PROCESSED_DIR / "validation.parquet")
    target_langs = ["te", "ml", "ta", "kn", "hin", "ur-roman"]
    parts = []
    for lang in target_langs:
        sub = val_df[val_df["language"] == lang]
        pos = sub[sub["toxic"] == 1]
        neg = sub[sub["toxic"] == 0]
        pos_n = min(len(pos), per_lang // 2)
        neg_n = min(len(neg), per_lang - pos_n)
        parts.append(pd.concat([
            pos.sample(n=pos_n, random_state=42) if pos_n > 0 else pos.iloc[0:0],
            neg.sample(n=neg_n, random_state=42) if neg_n > 0 else neg.iloc[0:0],
        ]))
    cv_df = pd.concat(parts, ignore_index=True)

    predictor = V3MultilingualPredictor(model_path=str(MODEL_DIR), require_enabled=False, batch_size=16)
    res = predictor.predict_detailed_batch(cv_df["text"].astype(str).tolist(), batch_size=16)
    probs = np.array([r["probabilities"]["toxic"] for r in res], dtype=np.float32)

    grid = [round(0.10 + 0.05 * k, 2) for k in range(17)]  # 0.10..0.90 (bounded away from 0.05 extreme)
    report: dict[str, dict] = {}
    for lang in target_langs:
        idx = np.where((cv_df["language"] == lang).to_numpy())[0]
        rng = np.random.default_rng(42)
        perm = rng.permutation(idx)
        folds = np.array_split(perm, n_folds)
        fold_best_ts = []
        oof_f1s = []
        global_f1s = []
        y_all = cv_df["toxic"].to_numpy(dtype=int)

        for f_i in range(n_folds):
            test_idx = folds[f_i]
            train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_i])
            best_t, best_f1 = 0.75, -1.0
            for t in grid:
                cm = _masked_confusion(y_all[train_idx], (probs[train_idx] >= t).astype(int))
                f1 = _metrics_from_cm(cm)["f1"]
                if isinstance(f1, float) and f1 > best_f1:
                    best_f1 = f1
                    best_t = t
            fold_best_ts.append(best_t)
            oof_cm = _masked_confusion(y_all[test_idx], (probs[test_idx] >= best_t).astype(int))
            oof_f1 = _metrics_from_cm(oof_cm)["f1"]
            g_cm = _masked_confusion(y_all[test_idx], (probs[test_idx] >= 0.75).astype(int))
            g_f1 = _metrics_from_cm(g_cm)["f1"]
            if isinstance(oof_f1, float):
                oof_f1s.append(oof_f1)
            if isinstance(g_f1, float):
                global_f1s.append(g_f1)

        report[lang] = {
            "samples": int(len(idx)),
            "positive_support": int(y_all[idx].sum()),
            "fold_selected_thresholds": fold_best_ts,
            "mean_selected_threshold": round(float(np.mean(fold_best_ts)), 3),
            "std_selected_threshold": round(float(np.std(fold_best_ts)), 3),
            "mean_oof_cv_f1": round(float(np.mean(oof_f1s)), 4) if oof_f1s else "N/A",
            "mean_global_075_f1": round(float(np.mean(global_f1s)), 4) if global_f1s else "N/A",
        }
    (OUT_DIR / "threshold_crossval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("5-fold threshold cross-validation complete:", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-policy-ids", action="store_true")
    parser.add_argument("--crossval", action="store_true")
    parser.add_argument("--max-new-rows", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.save_policy_ids:
        ids = save_policy_selection_ids()
        print(f"Saved {len(ids)} policy selection sample IDs.")
    if args.crossval:
        run_validation_threshold_crossval()
    if not args.save_policy_ids and not args.crossval:
        run_resumable_heldout(chunk_size=args.chunk_size, max_new_rows=args.max_new_rows)
