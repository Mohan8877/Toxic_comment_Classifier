"""Independent held-out test evaluation & regional language error analysis for CLASSiFY v3.0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS  # noqa: E402
from src.v3.dataset import MASK_COLUMNS  # noqa: E402
from src.v3.evaluate import (  # noqa: E402
    _masked_confusion,
    _metrics_from_cm,
    evaluate_multilabel_predictions,
)
from src.v3.predict import V3MultilingualPredictor, load_and_validate_thresholds  # noqa: E402

PROCESSED_DIR = ROOT / "data" / "v3" / "processed"
MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
OUT_DIR = ROOT / "reports" / "v3" / "exp_v3_baseline"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _stratified_sample(df: pd.DataFrame, max_samples: int, seed: int = 42) -> pd.DataFrame:
    if max_samples <= 0 or max_samples >= len(df):
        return df.reset_index(drop=True)
    # Allocate proportionally by language with a floor so small languages are represented
    langs = df["language"].astype(str).value_counts()
    n_langs = len(langs)
    min_per_lang = min(25, max(5, max_samples // (n_langs * 3)))
    parts = []
    remaining_budget = max_samples
    taken_idx: set[int] = set()
    for lang, cnt in langs.items():
        sub = df[df["language"] == lang]
        take = min(len(sub), min_per_lang)
        # Ensure positive examples are represented
        pos = sub[sub["toxic"] == 1]
        neg = sub[sub["toxic"] == 0]
        pos_take = min(len(pos), max(1, take // 3)) if len(pos) > 0 else 0
        neg_take = min(len(neg), take - pos_take)
        sampled = pd.concat([
            pos.sample(n=pos_take, random_state=seed) if pos_take > 0 else pos.iloc[0:0],
            neg.sample(n=neg_take, random_state=seed) if neg_take > 0 else neg.iloc[0:0],
        ])
        parts.append(sampled)
        taken_idx.update(sampled.index.tolist())
        remaining_budget -= len(sampled)

    if remaining_budget > 0:
        rest = df.drop(index=list(taken_idx))
        if len(rest) > 0:
            extra = rest.sample(n=min(remaining_budget, len(rest)), random_state=seed)
            parts.append(extra)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _predict_df(predictor: V3MultilingualPredictor, df: pd.DataFrame, batch_size: int = 16) -> np.ndarray:
    texts = df["text"].astype(str).tolist()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    sorted_texts = [texts[i] for i in order]
    sorted_res = predictor.predict_detailed_batch(sorted_texts, batch_size=batch_size)
    probs = np.zeros((len(texts), len(LABELS)), dtype=np.float32)
    for sorted_pos, orig_idx in enumerate(order):
        pdict = sorted_res[sorted_pos]["probabilities"]
        for j, lbl in enumerate(LABELS):
            probs[orig_idx, j] = pdict[lbl]
    return probs


def _policy_eval(y_true_tox: np.ndarray, y_prob: np.ndarray, thresholds: dict[str, float], policy: str) -> dict[str, Any]:
    if policy == "toxic_head":
        preds = (y_prob[:, 0] >= thresholds["toxic"]).astype(int)
    else:
        t_vec = np.array([thresholds[lbl] for lbl in LABELS], dtype=np.float32)
        preds = np.any(y_prob >= t_vec[None, :], axis=1).astype(int)
    cm = _masked_confusion(y_true_tox.astype(int), preds)
    return {"policy": policy, **_metrics_from_cm(cm), "confusion_matrix": cm}


def run_evaluation(test_max_samples: int = 1200, val_err_per_lang: int = 200, batch_size: int = 16) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    # 1. Pre-evaluation integrity & leakage checks
    train_meta = pd.read_parquet(PROCESSED_DIR / "train.parquet", columns=["near_dup_group", "language", "toxic", "is_code_mixed"])
    val_df = pd.read_parquet(PROCESSED_DIR / "validation.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    manifest = json.loads((PROCESSED_DIR / "split_manifest.json").read_text(encoding="utf-8"))

    train_groups = set(train_meta["near_dup_group"].dropna().astype(str))
    val_groups = set(val_df["near_dup_group"].dropna().astype(str))
    test_groups = set(test_df["near_dup_group"].dropna().astype(str))

    leakage_check = {
        "train_rows": len(train_meta),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "train_test_near_dup_overlap": len(train_groups & test_groups),
        "val_test_near_dup_overlap": len(val_groups & test_groups),
        "manifest_matches_counts": (
            manifest.get("split_counts", {}).get("test") == len(test_df)
            and manifest.get("split_counts", {}).get("validation") == len(val_df)
        ),
    }

    thresholds = load_and_validate_thresholds(MODEL_DIR)
    model_sha = _sha256(MODEL_DIR / "model.safetensors")

    predictor = V3MultilingualPredictor(model_path=str(MODEL_DIR), require_enabled=False, batch_size=batch_size)
    predictor._ensure_loaded()

    # 2. Held-out test evaluation
    eval_df = _stratified_sample(test_df, test_max_samples, seed=42)
    is_full_test = len(eval_df) == len(test_df)
    t0 = time.perf_counter()
    test_probs = _predict_df(predictor, eval_df, batch_size=batch_size)
    test_elapsed = time.perf_counter() - t0

    y_true = eval_df[LABELS].to_numpy(dtype=np.float32)
    masks = eval_df[MASK_COLUMNS].to_numpy(dtype=np.float32)
    langs = eval_df["language"].astype(str).tolist()
    code_mixed = eval_df["is_code_mixed"].astype(bool).tolist() if "is_code_mixed" in eval_df.columns else None

    metrics = evaluate_multilabel_predictions(
        y_true,
        test_probs,
        masks=masks,
        thresholds=thresholds,
        languages=langs,
        is_code_mixed=code_mixed,
    )

    policy_comparison = {
        "toxic_head": _policy_eval(y_true[:, 0], test_probs, thresholds, "toxic_head"),
        "any_category": _policy_eval(y_true[:, 0], test_probs, thresholds, "any_category"),
    }

    heldout_payload = {
        "evaluation_scope": "full_test_parquet" if is_full_test else f"stratified_sample_{len(eval_df)}_of_{len(test_df)}",
        "full_test_parquet_rows": len(test_df),
        "evaluated_rows": len(eval_df),
        "elapsed_seconds": round(test_elapsed, 2),
        "model_safetensors_sha256": model_sha,
        "calibrated_thresholds": thresholds,
        "leakage_and_manifest_check": leakage_check,
        "decision_policy_comparison": policy_comparison,
        "metrics": metrics,
        "notes": [
            "Dravidian OffensEval (ta, ml, kn) has 0 rows in test.parquet because the upstream HuggingFace dataset provides train and validation splits only.",
            "Metrics marked N/A indicate undefined division (e.g. zero positive support in the evaluated slice) or single-class ROC/PR-AUC.",
        ],
    }
    (OUT_DIR / "heldout_test_metrics.json").write_text(json.dumps(heldout_payload, indent=2), encoding="utf-8")

    # Write per_language_metrics.csv and per_label_metrics.csv
    with (OUT_DIR / "per_language_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["language", "count", "toxic_known", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "tn", "fn"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        lang_arr = np.asarray(langs)
        pred_tox = (test_probs[:, 0] >= thresholds["toxic"]).astype(int)
        for lang, info in sorted(metrics["per_language"].items()):
            l_mask = (lang_arr == lang) & (masks[:, 0] > 0)
            cm_l = _masked_confusion(y_true[:, 0].astype(int), pred_tox, l_mask)
            w.writerow({
                "language": lang,
                "count": info["count"],
                "toxic_known": info["toxic_known"],
                "accuracy": info["accuracy"],
                "precision": info["precision"],
                "recall": info["recall"],
                "f1": info["f1"],
                "roc_auc": info["roc_auc"],
                "pr_auc": info["pr_auc"],
                "tp": cm_l["tp"],
                "fp": cm_l["fp"],
                "tn": cm_l["tn"],
                "fn": cm_l["fn"],
            })

    with (OUT_DIR / "per_label_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["label", "known_support", "positive_support", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fp", "tn", "fn"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for lbl, info in metrics["per_label"].items():
            cm = info["confusion_matrix"]
            w.writerow({
                "label": lbl,
                "known_support": info["known_support"],
                "positive_support": info["positive_support"],
                "accuracy": info["accuracy"],
                "precision": info["precision"],
                "recall": info["recall"],
                "f1": info["f1"],
                "roc_auc": info["roc_auc"],
                "pr_auc": info["pr_auc"],
                "tp": cm["tp"],
                "fp": cm["fp"],
                "tn": cm["tn"],
                "fn": cm["fn"],
            })

    # 3. Task 5: Regional Language Error Analysis & Threshold Sensitivity on VALIDATION data
    target_langs = ["te", "ml", "ta", "kn", "hin", "ur-roman"]
    val_parts = []
    for lang in target_langs:
        sub = val_df[val_df["language"] == lang]
        pos = sub[sub["toxic"] == 1]
        neg = sub[sub["toxic"] == 0]
        pos_n = min(len(pos), max(40, val_err_per_lang // 2))
        neg_n = min(len(neg), val_err_per_lang - pos_n)
        sampled = pd.concat([
            pos.sample(n=pos_n, random_state=42) if pos_n > 0 else pos.iloc[0:0],
            neg.sample(n=neg_n, random_state=42) if neg_n > 0 else neg.iloc[0:0],
        ])
        val_parts.append(sampled)
    val_err_df = pd.concat(val_parts, ignore_index=True)
    val_err_probs = _predict_df(predictor, val_err_df, batch_size=batch_size)

    # Error analysis CSV (FPs and FNs + hard cases)
    err_rows = []
    for i, row in val_err_df.iterrows():
        yt = int(row["toxic"])
        yp = float(val_err_probs[i, 0])
        pred_bin = int(yp >= thresholds["toxic"])
        if yt != pred_bin:
            err_type = "false_positive" if pred_bin == 1 else "false_negative"
            err_rows.append({
                "language": row["language"],
                "source_dataset": row["source_dataset"],
                "is_code_mixed": bool(row.get("is_code_mixed", False)),
                "error_type": err_type,
                "true_toxic": yt,
                "prob_toxic": round(yp, 6),
                "threshold": thresholds["toxic"],
                "text": str(row["text"])[:300],
            })
    pd.DataFrame(err_rows).to_csv(OUT_DIR / "validation_error_analysis.csv", index=False)

    # Threshold sensitivity 0.05..0.95
    thresh_grid = [round(0.05 + 0.05 * k, 2) for k in range(19)]
    sens_rows = []
    for lang in target_langs:
        l_mask = (val_err_df["language"] == lang).to_numpy()
        yt_l = val_err_df.loc[l_mask, "toxic"].to_numpy(dtype=int)
        yp_l = val_err_probs[l_mask, 0]
        for t in thresh_grid:
            cm = _masked_confusion(yt_l, (yp_l >= t).astype(int))
            m = _metrics_from_cm(cm)
            sens_rows.append({
                "language": lang,
                "sample_count": int(l_mask.sum()),
                "positive_support": int(yt_l.sum()),
                "threshold": t,
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "tp": cm["tp"],
                "fp": cm["fp"],
                "tn": cm["tn"],
                "fn": cm["fn"],
            })
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "threshold_sensitivity.csv", index=False)

    print(f"Held-out evaluation ({heldout_payload['evaluation_scope']}) complete in {test_elapsed:.1f}s.")
    print("Micro F1:", metrics["micro_f1"], "Macro F1:", metrics["macro_f1"], "Lang Macro Tox F1:", metrics["language_macro_toxicity_f1"])
    print("Policy comparison:", policy_comparison)
    print(f"Validation error analysis rows: {len(err_rows)}, threshold sensitivity rows: {len(sens_rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=1200, help="Stratified test samples (0 = full test.parquet)")
    parser.add_argument("--val-err-per-lang", type=int, default=150, help="Validation samples per target language")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_evaluation(
        test_max_samples=args.max_samples,
        val_err_per_lang=args.val_err_per_lang,
        batch_size=args.batch_size,
    )
