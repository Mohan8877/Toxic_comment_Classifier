"""Reusable FP32 vs ONNX FP32 vs ONNX INT8 comparison & acceptance criteria utilities."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.v3.config import LABELS


def compare_probability_matrices(
    probs_ref: np.ndarray,
    probs_cand: np.ndarray,
    *,
    thresholds: dict[str, float],
    masks: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure probability drift and threshold-crossing disagreements between two model variants."""
    if probs_ref.shape != probs_cand.shape:
        raise ValueError(f"Shape mismatch: {probs_ref.shape} vs {probs_cand.shape}")

    diff = np.abs(probs_ref - probs_cand)
    t_vec = np.asarray([float(thresholds[lbl]) for lbl in LABELS], dtype=np.float32)
    pred_ref = probs_ref >= t_vec[None, :]
    pred_cand = probs_cand >= t_vec[None, :]
    disagree = pred_ref != pred_cand

    per_label: dict[str, dict[str, Any]] = {}
    total_crossing = 0
    total_known = 0

    for j, lbl in enumerate(LABELS):
        known = (masks[:, j] > 0) if masks is not None else np.ones(len(probs_ref), dtype=bool)
        n_known = int(np.sum(known))
        if n_known == 0:
            per_label[lbl] = {
                "known_support": 0,
                "mean_abs_diff": "N/A",
                "max_abs_diff": "N/A",
                "threshold_crossing_count": 0,
                "threshold_crossing_rate": "N/A",
            }
            continue
        cross = int(np.sum(disagree[known, j]))
        total_crossing += cross
        total_known += n_known
        per_label[lbl] = {
            "known_support": n_known,
            "mean_abs_diff": round(float(np.mean(diff[known, j])), 6),
            "max_abs_diff": round(float(np.max(diff[known, j])), 6),
            "threshold_crossing_count": cross,
            "threshold_crossing_rate": round(cross / n_known, 6),
        }

    tox_cross = int(np.sum(disagree[:, 0]))
    return {
        "samples": int(len(probs_ref)),
        "mean_abs_probability_diff": round(float(np.mean(diff)), 6),
        "max_abs_probability_diff": round(float(np.max(diff)), 6),
        "toxic_head_disagreement_count": tox_cross,
        "toxic_head_disagreement_rate": round(tox_cross / max(1, len(probs_ref)), 6),
        "total_threshold_crossing_disagreements": total_crossing,
        "overall_threshold_crossing_rate": round(total_crossing / max(1, total_known), 6),
        "per_label": per_label,
    }


def evaluate_onnx_acceptance_criteria(
    fp32_metrics: dict[str, Any],
    int8_metrics: dict[str, Any],
    *,
    int8_disk_mb: float,
    is_full_validation: bool = False,
    fp32_peak_rss_mb: float | None = None,
    int8_peak_rss_mb: float | None = None,
    fp32_p95_ms: float | None = None,
    int8_p95_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate Phase 9 ONNX INT8 deployment acceptance targets against FP32 baseline."""

    def _delta(key: str, container_a: dict[str, Any], container_b: dict[str, Any]) -> float | None:
        a = container_a.get(key)
        b = container_b.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return round(float(b) - float(a), 4)
        return None

    micro_delta = _delta("micro_f1", fp32_metrics, int8_metrics)
    macro_delta = _delta("macro_f1", fp32_metrics, int8_metrics)
    lang_macro_delta = _delta("language_macro_toxicity_f1", fp32_metrics, int8_metrics)

    # Safety-critical category checks (threat, severe_toxic)
    safety_deltas = {}
    fp32_pl = fp32_metrics.get("per_label", {})
    int8_pl = int8_metrics.get("per_label", {})
    for lbl in ("threat", "severe_toxic"):
        d = _delta("f1", fp32_pl.get(lbl, {}), int8_pl.get(lbl, {}))
        safety_deltas[lbl] = d
    safety_ok = all((v is None or v >= -0.020) for v in safety_deltas.values())

    # Priority Indian language checks
    regional_deltas = {}
    fp32_lang = fp32_metrics.get("per_language", {})
    int8_lang = int8_metrics.get("per_language", {})
    for lang in ("te", "ta", "ml", "kn", "hi", "bn"):
        d = _delta("f1", fp32_lang.get(lang, {}), int8_lang.get(lang, {}))
        regional_deltas[lang] = d
    regional_ok = all((v is None or v >= -0.020) for v in regional_deltas.values())

    checks = {
        "full_validation_completed": {"is_full_validation": is_full_validation, "passed": is_full_validation},
        "micro_f1_regression_le_0_5pp": {
            "delta": micro_delta,
            "passed": (micro_delta >= -0.005) if micro_delta is not None else False,
        },
        "macro_f1_regression_le_1_0pp": {
            "delta": macro_delta,
            "passed": (macro_delta >= -0.010) if macro_delta is not None else False,
        },
        "lang_macro_f1_regression_le_1_0pp": {
            "delta": lang_macro_delta,
            "passed": (lang_macro_delta >= -0.010) if lang_macro_delta is not None else False,
        },
        "no_substantial_safety_category_regression": {
            "deltas": safety_deltas,
            "passed": safety_ok,
        },
        "no_substantial_regional_regression": {
            "deltas": regional_deltas,
            "passed": regional_ok,
        },
        "artifact_size_under_350mb": {
            "size_mb": int8_disk_mb,
            "passed": int8_disk_mb < 350.0,
        },
        "lower_peak_rss": {
            "fp32_mb": fp32_peak_rss_mb,
            "int8_mb": int8_peak_rss_mb,
            "passed": (int8_peak_rss_mb < fp32_peak_rss_mb)
            if (fp32_peak_rss_mb is not None and int8_peak_rss_mb is not None)
            else None,
        },
        "acceptable_p95_latency": {
            "fp32_p95_ms": fp32_p95_ms,
            "int8_p95_ms": int8_p95_ms,
            "passed": (int8_p95_ms <= fp32_p95_ms * 1.15)
            if (fp32_p95_ms is not None and int8_p95_ms is not None)
            else None,
        },
    }

    accuracy_gates = [
        checks["micro_f1_regression_le_0_5pp"]["passed"],
        checks["macro_f1_regression_le_1_0pp"]["passed"],
        checks["lang_macro_f1_regression_le_1_0pp"]["passed"],
        checks["no_substantial_safety_category_regression"]["passed"],
        checks["no_substantial_regional_regression"]["passed"],
        checks["artifact_size_under_350mb"]["passed"],
    ]

    if not is_full_validation:
        recommendation = "NEEDS_FURTHER_EVALUATION"
    elif all(bool(x) for x in accuracy_gates):
        recommendation = "ACCEPT_ONNX_INT8"
    else:
        recommendation = "RETAIN_PYTORCH_FP32"

    failed_or_uncertain = [
        name for name, info in checks.items() if info.get("passed") is not True
    ]
    return {
        "recommendation": recommendation,
        "failed_or_uncertain_criteria": failed_or_uncertain,
        "checks": checks,
    }
