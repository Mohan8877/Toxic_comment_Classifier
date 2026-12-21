"""Isolated ONNX FP32 and ONNX INT8 evaluation for CLASSiFY v3.0 XLM-RoBERTa."""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
ONNX_TOOLS = ROOT / ".onnx_tools"
if ONNX_TOOLS.exists() and str(ONNX_TOOLS) not in sys.path:
    sys.path.insert(0, str(ONNX_TOOLS))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

from src.v3.config import LABELS  # noqa: E402
from src.v3.dataset import MASK_COLUMNS  # noqa: E402
from src.v3.evaluate import evaluate_multilabel_predictions  # noqa: E402
from src.v3.predict import load_and_validate_thresholds  # noqa: E402

MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
OPT_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "optimized"
VAL_PATH = ROOT / "data" / "v3" / "processed_v2_corrected" / "validation.parquet"
OUT_JSON = ROOT / "reports" / "v3" / "exp_v3_baseline" / "onnx_optimization_comparison.json"


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024**2), 2)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _ort_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def main() -> None:
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    thresholds = load_and_validate_thresholds(MODEL_DIR)

    # Identical 200-sample validation slice (+ include Telugu/Malayalam representation)
    val_df = pd.read_parquet(VAL_PATH)
    comp_df = val_df.sample(n=200, random_state=42).reset_index(drop=True)
    comp_texts = comp_df["text"].astype(str).tolist()
    y_true = comp_df[LABELS].to_numpy(dtype=np.float32)
    masks = comp_df[MASK_COLUMNS].to_numpy(dtype=np.float32)
    langs = comp_df["language"].astype(str).tolist()

    fp32_onnx = OPT_DIR / "xlmr_fp32.onnx"
    int8_onnx = OPT_DIR / "xlmr_int8.onnx"

    # 1. Export FP32 ONNX (external data or single file)
    if not fp32_onnx.exists():
        pt_mod = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR), local_files_only=True).eval()
        dummy = tok("Hello world", return_tensors="pt", truncation=True, max_length=192)
        torch.onnx.export(
            pt_mod,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_onnx),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            opset_version=17,
        )
        del pt_mod
        gc.collect()

    # 2. Quantize to ONNX INT8
    if not int8_onnx.exists():
        quantize_dynamic(str(fp32_onnx), str(int8_onnx), weight_type=QuantType.QInt8)

    def _bench_ort(path: Path) -> dict:
        t0 = time.perf_counter()
        sess = _ort_session(path, threads=4)
        cold_s = round(time.perf_counter() - t0, 3)

        # Warm single-comment probes
        probes = comp_texts[:15]
        _ = sess.run(None, {k: v.numpy() for k, v in tok(probes[0], return_tensors="pt", truncation=True, max_length=192).items()})
        lats = []
        peak = _rss_mb()
        for txt in probes:
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=192)
            t1 = time.perf_counter()
            _ = sess.run(None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})
            lats.append((time.perf_counter() - t1) * 1000.0)
            peak = max(peak, _rss_mb())

        # Batch eval on 200 samples
        t_eval = time.perf_counter()
        probs_list = []
        for start in range(0, len(comp_texts), 16):
            enc = tok(comp_texts[start : start + 16], truncation=True, max_length=192, padding=True, return_tensors="pt")
            logits = sess.run(None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})[0]
            probs_list.append(_sigmoid(logits))
            peak = max(peak, _rss_mb())
        eval_s = round(time.perf_counter() - t_eval, 3)
        y_prob = np.vstack(probs_list)
        metrics = evaluate_multilabel_predictions(y_true, y_prob, masks=masks, thresholds=thresholds, languages=langs)

        disk_mb = round(sum(p.stat().st_size for p in OPT_DIR.glob(f"{path.name}*")) / (1024**2), 2)
        del sess
        gc.collect()
        return {
            "disk_mb": disk_mb,
            "cold_load_s": cold_s,
            "single_p50_ms": round(float(np.percentile(lats, 50)), 2),
            "single_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "single_p99_ms": round(float(np.percentile(lats, 99)), 2),
            "peak_rss_mb": peak,
            "eval_200_s": eval_s,
            "micro_f1": metrics["micro_f1"],
            "macro_f1": metrics["macro_f1"],
            "language_macro_toxicity_f1": metrics["language_macro_toxicity_f1"],
            "te_f1": metrics["per_language"].get("te", {}).get("f1", "N/A"),
            "ml_f1": metrics["per_language"].get("ml", {}).get("f1", "N/A"),
        }

    ort_fp32_res = _bench_ort(fp32_onnx)
    ort_int8_res = _bench_ort(int8_onnx)

    summary = {
        "eval_samples": len(comp_df),
        "onnxruntime_version": ort.__version__,
        "onnx_fp32": ort_fp32_res,
        "onnx_int8_dynamic": ort_int8_res,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("ONNX comparison complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
