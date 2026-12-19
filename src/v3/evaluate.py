"""Masked evaluation, threshold calibration, and error analysis for CLASSiFY v3.0."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.v3.config import LABELS


def _masked_confusion(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> dict[str, int]:
    if mask is not None:
        keep = mask > 0
        yt = y_true[keep]
        yp = y_pred[keep]
    else:
        yt = y_true
        yp = y_pred
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def _metrics_from_cm(cm: dict[str, int]) -> dict[str, float | str]:
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    total = tp + fp + tn + fn
    if total == 0:
        return {"accuracy": "N/A", "precision": "N/A", "recall": "N/A", "f1": "N/A"}
    acc = round((tp + tn) / total, 4)
    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else "N/A"
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else "N/A"
    denom = 2 * tp + fp + fn
    f1 = round((2 * tp) / denom, 4) if denom > 0 else "N/A"
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def _safe_auc_metrics(yt: np.ndarray, yp: np.ndarray) -> tuple[float | str, float | str]:
    if len(yt) == 0 or len(np.unique(yt)) < 2:
        return "N/A", "N/A"
    return round(float(roc_auc_score(yt, yp)), 4), round(float(average_precision_score(yt, yp)), 4)


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    masks: np.ndarray | None = None,
    thresholds: Sequence[float] | None = None,
    languages: Sequence[str] | None = None,
    is_code_mixed: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Compute masked per-label, macro, micro, AUC, confusion, and per-language metrics."""
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_prob={y_prob.shape}")
    m_arr = masks if masks is not None else np.ones_like(y_true, dtype=int)
    if thresholds is None:
        thresh_arr = np.full(len(LABELS), 0.5, dtype=float)
    elif isinstance(thresholds, dict):
        thresh_arr = np.asarray([float(thresholds[lbl]) for lbl in LABELS], dtype=float)
    else:
        thresh_arr = np.asarray(thresholds, dtype=float)
    y_pred = (y_prob >= thresh_arr).astype(int)

    per_label: dict[str, dict[str, Any]] = {}
    valid_f1s: list[float] = []
    for idx, label in enumerate(LABELS):
        col_m = m_arr[:, idx] > 0
        cm = _masked_confusion(y_true[:, idx], y_pred[:, idx], col_m)
        m_dict = _metrics_from_cm(cm)
        roc, pr = _safe_auc_metrics(y_true[col_m, idx], y_prob[col_m, idx])
        if isinstance(m_dict["f1"], float):
            valid_f1s.append(m_dict["f1"])
        per_label[label] = {
            **m_dict,
            "roc_auc": roc,
            "pr_auc": pr,
            "confusion_matrix": cm,
            "known_support": int(np.sum(col_m)),
            "positive_support": int(np.sum(y_true[col_m, idx] == 1)),
        }

    overall_cm = _masked_confusion(y_true.ravel(), y_pred.ravel(), m_arr.ravel() > 0)
    overall_m = _metrics_from_cm(overall_cm)
    macro_f1 = round(float(np.mean(valid_f1s)), 4) if valid_f1s else "N/A"

    per_language: dict[str, dict[str, Any]] = {}
    lang_tox_f1s: list[float] = []
    if languages is not None and len(languages) == len(y_true):
        lang_arr = np.asarray(list(languages))
        for lang in sorted(set(lang_arr.tolist())):
            l_mask = lang_arr == lang
            tox_known = l_mask & (m_arr[:, 0] > 0)
            cm_tox = _masked_confusion(y_true[:, 0], y_pred[:, 0], tox_known)
            m_tox = _metrics_from_cm(cm_tox)
            roc_t, pr_t = _safe_auc_metrics(y_true[tox_known, 0], y_prob[tox_known, 0])
            if isinstance(m_tox["f1"], float):
                lang_tox_f1s.append(m_tox["f1"])
            per_language[lang] = {
                "count": int(np.sum(l_mask)),
                "toxic_known": int(np.sum(tox_known)),
                **m_tox,
                "roc_auc": roc_t,
                "pr_auc": pr_t,
            }

    subsets: dict[str, Any] = {}
    if languages is not None and len(languages) == len(y_true):
        lang_arr = np.asarray(list(languages))
        for sub_name, target_langs in [("telugu", {"te"}), ("romanized", {"hin", "ur-roman"})]:
            s_mask = np.isin(lang_arr, list(target_langs)) & (m_arr[:, 0] > 0)
            if np.any(s_mask):
                cm_s = _masked_confusion(y_true[:, 0], y_pred[:, 0], s_mask)
                subsets[sub_name] = {"count": int(np.sum(s_mask)), **_metrics_from_cm(cm_s)}
    if is_code_mixed is not None and len(is_code_mixed) == len(y_true):
        cm_mask = np.asarray(list(is_code_mixed), dtype=bool) & (m_arr[:, 0] > 0)
        if np.any(cm_mask):
            cm_c = _masked_confusion(y_true[:, 0], y_pred[:, 0], cm_mask)
            subsets["code_mixed"] = {"count": int(np.sum(cm_mask)), **_metrics_from_cm(cm_c)}

    return {
        "macro_f1": macro_f1,
        "micro_f1": overall_m["f1"],
        "micro_precision": overall_m["precision"],
        "micro_recall": overall_m["recall"],
        "micro_accuracy": overall_m["accuracy"],
        "language_macro_toxicity_f1": round(float(np.mean(lang_tox_f1s)), 4) if lang_tox_f1s else "N/A",
        "per_label": per_label,
        "per_label_f1": {lbl: per_label[lbl]["f1"] for lbl in LABELS},
        "per_language": per_language,
        "subsets": subsets,
    }


def calibrate_per_label_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    masks: np.ndarray | None = None,
    grid: Sequence[float] | None = None,
) -> dict[str, float]:
    """Find F1-maximizing validation thresholds per toxicity label using known labels only."""
    m_arr = masks if masks is not None else np.ones_like(y_true, dtype=int)
    candidates = list(grid) if grid is not None else [round(0.25 + 0.05 * i, 2) for i in range(12)]
    calibrated: dict[str, float] = {}
    for idx, label in enumerate(LABELS):
        known = m_arr[:, idx] > 0
        if not np.any(known):
            calibrated[label] = 0.5
            continue
        best_t = 0.5
        best_f1 = -1.0
        col_true = y_true[known, idx]
        col_prob = y_prob[known, idx]
        for t in candidates:
            cm = _masked_confusion(col_true, (col_prob >= t).astype(int))
            f1 = _metrics_from_cm(cm)["f1"]
            if isinstance(f1, float) and f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        calibrated[label] = best_t
    return calibrated


def extract_error_examples(
    texts: Sequence[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    masks: np.ndarray | None = None,
    languages: Sequence[str] | None = None,
    threshold: float = 0.5,
    limit: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Return top false-positive and false-negative toxicity examples for error analysis."""
    m_arr = masks if masks is not None else np.ones_like(y_true, dtype=int)
    fps, fns = [], []
    for i, txt in enumerate(texts):
        if m_arr[i, 0] == 0:
            continue
        yt = int(y_true[i, 0])
        yp = float(y_prob[i, 0])
        lang = languages[i] if languages is not None else "unknown"
        if yt == 0 and yp >= threshold:
            fps.append({"text": txt[:200], "language": lang, "prob": round(yp, 4)})
        elif yt == 1 and yp < threshold:
            fns.append({"text": txt[:200], "language": lang, "prob": round(yp, 4)})
    fps.sort(key=lambda x: -x["prob"])
    fns.sort(key=lambda x: x["prob"])
    return {"false_positives": fps[:limit], "false_negatives": fns[:limit]}
