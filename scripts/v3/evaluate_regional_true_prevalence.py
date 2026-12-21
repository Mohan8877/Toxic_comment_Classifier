"""True-prevalence validation reconciliation & language-specific threshold CV experiment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.language_detection import detect_language  # noqa: E402
from src.v3.evaluate import _masked_confusion, _metrics_from_cm  # noqa: E402
from src.v3.predict import V3MultilingualPredictor  # noqa: E402

VAL_PATH = ROOT / "data" / "v3" / "processed_v2_corrected" / "validation.parquet"
MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
OUT_PATH = ROOT / "reports" / "v3" / "exp_v3_baseline" / "regional_reconciliation_and_thresholds.json"
EXP_CFG_PATH = ROOT / "configs" / "v3" / "experimental_language_thresholds.json"


def _wilson_ci(k: int, n: int, z: float = 1.96) -> list[float] | str:
    if n == 0:
        return "N/A"
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return [round(max(0.0, float(center - half)), 4), round(min(1.0, float(center + half)), 4)]


def main() -> None:
    torch.set_num_threads(4)
    val_df = pd.read_parquet(VAL_PATH)
    exp_cfg = json.loads(EXP_CFG_PATH.read_text(encoding="utf-8"))
    candidates = exp_cfg["candidate_thresholds"]

    # True-prevalence stratified sampling (preserving natural positive rate per language)
    sample_sizes = {"kn": 568, "te": 600, "ml": 600, "ta": 600}
    predictor = V3MultilingualPredictor(model_path=str(MODEL_DIR), require_enabled=False, batch_size=16)
    predictor._ensure_loaded()

    results = {}
    for lang, n_target in sample_sizes.items():
        sub = val_df[val_df["language"] == lang]
        if n_target < len(sub):
            pos = sub[sub["toxic"] == 1]
            neg = sub[sub["toxic"] == 0]
            prev = len(pos) / len(sub)
            n_pos = max(1, int(round(n_target * prev)))
            n_neg = n_target - n_pos
            sampled = pd.concat([
                pos.sample(n=min(n_pos, len(pos)), random_state=42),
                neg.sample(n=min(n_neg, len(neg)), random_state=42),
            ]).sample(frac=1.0, random_state=42).reset_index(drop=True)
        else:
            sampled = sub.reset_index(drop=True)

        texts = sampled["text"].astype(str).tolist()
        y_true = sampled["toxic"].to_numpy(dtype=int)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_res = predictor.predict_detailed_batch([texts[i] for i in order], batch_size=16)
        probs = np.zeros(len(texts), dtype=np.float32)
        for sp_i, orig_i in enumerate(order):
            probs[orig_i] = sorted_res[sp_i]["probabilities"]["toxic"]

        # Compare global 0.75 vs candidate threshold (manual mode) vs auto-detected routing
        cand_t = candidates.get(lang, 0.75)
        evals = {}
        for mode_name, t_arr in [
            ("global_0.75", np.full(len(texts), 0.75)),
            (f"manual_candidate_{cand_t}", np.full(len(texts), cand_t)),
        ]:
            preds = (probs >= t_arr).astype(int)
            cm = _masked_confusion(y_true, preds)
            m = _metrics_from_cm(cm)
            fpr = round(cm["fp"] / max(1, cm["fp"] + cm["tn"]), 4)
            fnr = round(cm["fn"] / max(1, cm["fn"] + cm["tp"]), 4)
            evals[mode_name] = {
                **m,
                "fpr": fpr,
                "fnr": fnr,
                "confusion_matrix": cm,
                "accuracy_wilson_95ci": _wilson_ci(cm["tp"] + cm["tn"], len(y_true)),
            }

        # Auto-detection mistake impact: what if auto-detect misclassifies language and falls back to 0.75?
        auto_ts = []
        auto_correct_lang = 0
        for txt in texts:
            det = detect_language(txt).language_code
            if det == lang:
                auto_correct_lang += 1
            auto_ts.append(candidates.get(det, 0.75))
        auto_preds = (probs >= np.asarray(auto_ts)).astype(int)
        cm_auto = _masked_confusion(y_true, auto_preds)
        m_auto = _metrics_from_cm(cm_auto)
        evals["auto_detected_candidate"] = {
            **m_auto,
            "auto_lang_match_rate": round(auto_correct_lang / max(1, len(texts)), 4),
            "fpr": round(cm_auto["fp"] / max(1, cm_auto["fp"] + cm_auto["tn"]), 4),
            "fnr": round(cm_auto["fn"] / max(1, cm_auto["fn"] + cm_auto["tp"]), 4),
            "confusion_matrix": cm_auto,
        }

        results[lang] = {
            "full_val_count": len(sub),
            "full_val_positives": int(sub["toxic"].sum()),
            "full_val_prevalence": round(float(sub["toxic"].mean()), 4),
            "evaluated_count": len(sampled),
            "evaluated_positives": int(y_true.sum()),
            "evaluations": evals,
        }

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("True-prevalence regional reconciliation complete:")
    for lang, info in results.items():
        print(f"  {lang} (prev={info['full_val_prevalence']:.2%}, n={info['evaluated_count']}, pos={info['evaluated_positives']}):",
              {k: v.get("f1") for k, v in info["evaluations"].items()})


if __name__ == "__main__":
    main()
