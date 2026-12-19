"""CPU performance, memory profiling, and INT8/ONNX optimization feasibility for CLASSiFY v3.0."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS  # noqa: E402
from src.v3.dataset import MASK_COLUMNS  # noqa: E402
from src.v3.evaluate import evaluate_multilabel_predictions  # noqa: E402
from src.v3.predict import load_and_validate_thresholds  # noqa: E402

V3_MODEL_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
V2_MODEL_DIR = ROOT / "models" / "distilbert_experiments" / "exp_v1_tuned"
OPT_DIR = ROOT / "models" / "multilingual_experiments" / "v3" / "optimized"
OUT_DIR = ROOT / "reports" / "v3" / "exp_v3_baseline"
VAL_PATH = ROOT / "data" / "v3" / "processed" / "validation.parquet"


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024**2), 2)


def _dir_size_mb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024**2), 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 2))

    vm_start = psutil.virtual_memory()
    sys_specs = {
        "cpu_arch": platform.machine(),
        "processor": platform.processor(),
        "cpu_cores": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "total_ram_gb": round(vm_start.total / (1024**3), 2),
        "available_ram_gb_at_start": round(vm_start.available / (1024**3), 2),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "onnx_installed": importlib.util.find_spec("onnx") is not None,
        "onnxruntime_installed": importlib.util.find_spec("onnxruntime") is not None,
    }

    idle_rss = _rss_mb()

    # 1. Cold load XLM-R
    t_load0 = time.perf_counter()
    v3_tok = AutoTokenizer.from_pretrained(str(V3_MODEL_DIR), local_files_only=True)
    v3_mod = AutoModelForSequenceClassification.from_pretrained(str(V3_MODEL_DIR), local_files_only=True)
    v3_mod.eval()
    v3_cold_load_s = round(time.perf_counter() - t_load0, 3)
    v3_loaded_rss = _rss_mb()

    # 2. Warm single-comment latencies (tokenization vs forward pass)
    sample_texts = [
        "మీ వీడియో చాలా బాగుంది, చాలా ఉపయోగకరమైన సమాచారం అందించారు!",
        "You are an absolute idiot and nobody wants you here.",
        "Super video anna, chala baga cheppavu!",
        "Thank you for sharing this helpful tutorial with everyone.",
        "तुम जैसे घटिया लोग समाज पर कलंक हैं।",
    ] * 4  # 20 single-comment probes

    # Warmup
    _ = v3_mod(**v3_tok(sample_texts[0], return_tensors="pt", truncation=True, max_length=192))

    single_lat_ms, tok_ms_list, fwd_ms_list = [], [], []
    peak_rss = _rss_mb()
    for txt in sample_texts:
        t0 = time.perf_counter()
        enc = v3_tok(txt, return_tensors="pt", truncation=True, max_length=192)
        t1 = time.perf_counter()
        with torch.inference_mode():
            _ = torch.sigmoid(v3_mod(**enc).logits)
        t2 = time.perf_counter()
        tok_ms_list.append((t1 - t0) * 1000.0)
        fwd_ms_list.append((t2 - t1) * 1000.0)
        single_lat_ms.append((t2 - t0) * 1000.0)
        peak_rss = max(peak_rss, _rss_mb())

    single_stats = {
        "n_probes": len(single_lat_ms),
        "p50_ms": round(float(np.percentile(single_lat_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(single_lat_ms, 95)), 2),
        "p99_ms": round(float(np.percentile(single_lat_ms, 99)), 2),
        "mean_ms": round(float(np.mean(single_lat_ms)), 2),
        "mean_tokenization_ms": round(float(np.mean(tok_ms_list)), 2),
        "mean_forward_ms": round(float(np.mean(fwd_ms_list)), 2),
        "comments_per_sec": round(1000.0 / float(np.mean(single_lat_ms)), 2),
    }

    # 3. Batch sizes 1, 4, 8, 16, 32 on 32 representative comments
    val_df = pd.read_parquet(VAL_PATH)
    bench_texts = val_df["text"].astype(str).head(1000).tolist()
    batch_results = []
    for bs in [1, 4, 8, 16, 32]:
        avail_mb = psutil.virtual_memory().available / (1024**2)
        if bs == 32 and avail_mb < 1200:
            batch_results.append({"batch_size": bs, "skipped": True, "reason": f"Low available RAM ({avail_mb:.0f} MB)"})
            continue
        probe = bench_texts[:32]
        t0 = time.perf_counter()
        for start in range(0, len(probe), bs):
            enc = v3_tok(probe[start : start + bs], truncation=True, max_length=192, padding=True, return_tensors="pt")
            with torch.inference_mode():
                _ = torch.sigmoid(v3_mod(**enc).logits)
            peak_rss = max(peak_rss, _rss_mb())
        dt = time.perf_counter() - t0
        batch_results.append({
            "batch_size": bs,
            "samples": len(probe),
            "elapsed_s": round(dt, 3),
            "comments_per_sec": round(len(probe) / dt, 2),
            "rss_mb": _rss_mb(),
        })

    # 4. Workloads 1, 10, 50, 100, 500, 1000 comments (bs=16, length-sorted for 500/1000)
    workload_results = []
    for n_items in [1, 10, 50, 100, 500, 1000]:
        sub = bench_texts[:n_items]
        sub_sorted = sorted(sub, key=len) if n_items >= 50 else sub
        t0 = time.perf_counter()
        for start in range(0, len(sub_sorted), 16):
            enc = v3_tok(sub_sorted[start : start + 16], truncation=True, max_length=192, padding=True, return_tensors="pt")
            with torch.inference_mode():
                _ = torch.sigmoid(v3_mod(**enc).logits)
            peak_rss = max(peak_rss, _rss_mb())
        dt = time.perf_counter() - t0
        workload_results.append({
            "num_comments": n_items,
            "batch_size": 16,
            "elapsed_s": round(dt, 3),
            "comments_per_sec": round(n_items / dt, 2),
            "rss_mb": _rss_mb(),
        })

    # 5. INT8 Dynamic Quantization (Task 7)
    t_q0 = time.perf_counter()
    q_mod = torch.ao.quantization.quantize_dynamic(v3_mod, {torch.nn.Linear}, dtype=torch.qint8)
    q_mod.eval()
    q_build_s = round(time.perf_counter() - t_q0, 3)
    q_path = OPT_DIR / "xlmr_int8_dynamic.pt"
    torch.save(q_mod.state_dict(), q_path)
    q_size_mb = round(q_path.stat().st_size / (1024**2), 2)

    # Compare original vs INT8 on 200 stratified validation samples
    comp_df = val_df.sample(n=200, random_state=42).reset_index(drop=True)
    comp_texts = comp_df["text"].astype(str).tolist()
    thresholds = load_and_validate_thresholds(V3_MODEL_DIR)

    def _run_model(mod_obj: Any, texts_list: list[str]) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        probs_out = []
        for start in range(0, len(texts_list), 16):
            enc = v3_tok(texts_list[start : start + 16], truncation=True, max_length=192, padding=True, return_tensors="pt")
            with torch.inference_mode():
                probs_out.append(torch.sigmoid(mod_obj(**enc).logits).numpy())
        return np.vstack(probs_out), time.perf_counter() - t0

    orig_probs, orig_s = _run_model(v3_mod, comp_texts)
    q_probs, q_s = _run_model(q_mod, comp_texts)

    y_true = comp_df[LABELS].to_numpy(dtype=np.float32)
    masks = comp_df[MASK_COLUMNS].to_numpy(dtype=np.float32)
    langs = comp_df["language"].astype(str).tolist()

    orig_eval = evaluate_multilabel_predictions(y_true, orig_probs, masks=masks, thresholds=thresholds, languages=langs)
    q_eval = evaluate_multilabel_predictions(y_true, q_probs, masks=masks, thresholds=thresholds, languages=langs)

    opt_comparison = {
        "onnx_status": "blocked_not_installed" if not sys_specs["onnxruntime_installed"] else "available",
        "int8_dynamic_quantization": {
            "artifact_path": str(q_path),
            "quantization_time_s": q_build_s,
            "original_dir_size_mb": _dir_size_mb(V3_MODEL_DIR),
            "original_weights_mb": round((V3_MODEL_DIR / "model.safetensors").stat().st_size / (1024**2), 2),
            "int8_state_dict_mb": q_size_mb,
            "eval_samples": len(comp_df),
            "original_elapsed_s": round(orig_s, 3),
            "int8_elapsed_s": round(q_s, 3),
            "speedup_ratio": round(orig_s / max(0.001, q_s), 2),
            "original_micro_f1": orig_eval["micro_f1"],
            "int8_micro_f1": q_eval["micro_f1"],
            "original_macro_f1": orig_eval["macro_f1"],
            "int8_macro_f1": q_eval["macro_f1"],
            "original_lang_macro_tox_f1": orig_eval["language_macro_toxicity_f1"],
            "int8_lang_macro_tox_f1": q_eval["language_macro_toxicity_f1"],
        },
    }
    del q_mod
    gc.collect()

    # 6. Compare DistilBERT (v2) + Combined Memory
    t_v2_0 = time.perf_counter()
    v2_tok = AutoTokenizer.from_pretrained(str(V2_MODEL_DIR), local_files_only=True)
    v2_mod = AutoModelForSequenceClassification.from_pretrained(str(V2_MODEL_DIR), local_files_only=True)
    v2_mod.eval()
    v2_cold_load_s = round(time.perf_counter() - t_v2_0, 3)
    combined_rss = _rss_mb()

    v2_lat = []
    for txt in sample_texts[:10]:
        t0 = time.perf_counter()
        enc = v2_tok(txt, return_tensors="pt", truncation=True, max_length=200, return_token_type_ids=False)
        with torch.inference_mode():
            _ = torch.sigmoid(v2_mod(**enc).logits)
        v2_lat.append((time.perf_counter() - t0) * 1000.0)

    # Measure DistilBERT standalone RSS by freeing v3
    del v3_mod, v3_tok
    gc.collect()
    rss_after_free_v3 = _rss_mb()

    memory_profile = {
        "idle_process_rss_mb": idle_rss,
        "v3_xlmr_loaded_rss_mb": v3_loaded_rss,
        "v3_xlmr_peak_inference_rss_mb": peak_rss,
        "v3_xlmr_delta_mb": round(v3_loaded_rss - idle_rss, 2),
        "combined_v2_plus_v3_rss_mb": combined_rss,
        "rss_after_dropping_v3_mb": rss_after_free_v3,
        "v2_disk_size_mb": _dir_size_mb(V2_MODEL_DIR),
        "v3_disk_size_mb": _dir_size_mb(V3_MODEL_DIR),
    }

    perf_benchmarks = {
        "system_specs": sys_specs,
        "v3_xlmr": {
            "cold_load_s": v3_cold_load_s,
            "single_comment": single_stats,
            "batch_size_sweep": batch_results,
            "workload_sweep": workload_results,
        },
        "v2_distilbert": {
            "cold_load_s": v2_cold_load_s,
            "single_comment_mean_ms": round(float(np.mean(v2_lat)), 2),
            "single_comment_p95_ms": round(float(np.percentile(v2_lat, 95)), 2),
            "comments_per_sec": round(1000.0 / float(np.mean(v2_lat)), 2),
        },
    }

    (OUT_DIR / "performance_benchmarks.json").write_text(json.dumps(perf_benchmarks, indent=2), encoding="utf-8")
    (OUT_DIR / "memory_profile.json").write_text(json.dumps(memory_profile, indent=2), encoding="utf-8")
    (OUT_DIR / "optimization_comparison.json").write_text(json.dumps(opt_comparison, indent=2), encoding="utf-8")
    print("Benchmark & optimization comparison complete.")
    print("Memory profile:", memory_profile)
    print("INT8 comparison:", opt_comparison["int8_dynamic_quantization"])


if __name__ == "__main__":
    main()
