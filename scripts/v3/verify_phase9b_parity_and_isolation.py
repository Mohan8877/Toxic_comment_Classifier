"""Phase 9B live routing parity, feature isolation, and FP32 vs ONNX INT8 comparison."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.v3.config import LABELS  # noqa: E402
from src.v3.predict import V3MultilingualPredictor  # noqa: E402

OUT_JSON = ROOT / "reports" / "v3" / "phase9" / "phase9b_parity_and_runtime_comparison.json"
TEMP_DB = ROOT / "reports" / "v3" / "phase9" / "phase9b_parity.db"


def _wait_ready(url: str, timeout_s: int = 30) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = requests.get(url, timeout=3)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Service did not become ready at {url}")


def main() -> None:
    if TEMP_DB.exists():
        TEMP_DB.unlink()

    env_fp32 = {
        **os.environ,
        "V3_INFERENCE_RUNTIME": "pytorch",
        "V3_MODEL_PATH": str(ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"),
        "MULTILINGUAL_SERVICE_API_KEY": "p9b-key",
    }
    env_int8 = {
        **os.environ,
        "V3_INFERENCE_RUNTIME": "onnx_int8",
        "V3_MODEL_PATH": str(ROOT / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"),
        "V3_ONNX_MODEL_PATH": str(ROOT / "models" / "multilingual_experiments" / "v3" / "optimized" / "xlmr_int8.onnx"),
        "MULTILINGUAL_SERVICE_API_KEY": "p9b-key",
    }
    env_backend = {
        **os.environ,
        "DATABASE_URL": f"sqlite:///{TEMP_DB}",
        "API_KEY": "",
        "INSTAGRAM_ANALYSIS_ENABLED": "false",
        "V3_MULTILINGUAL_MODEL_ENABLED": "true",
        "V3_MULTILINGUAL_MODE": "service",
        "V3_MULTILINGUAL_SERVICE_URL": "http://127.0.0.1:18011",
        "V3_MULTILINGUAL_SERVICE_API_KEY": "p9b-key",
        "V3_MULTILINGUAL_TIMEOUT": "30",
    }

    p_fp32 = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "services.multilingual.main:app", "--host", "127.0.0.1", "--port", "18011"],
        cwd=str(ROOT), env=env_fp32, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    p_int8 = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "services.multilingual.main:app", "--host", "127.0.0.1", "--port", "18012"],
        cwd=str(ROOT), env=env_int8, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    p_api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "18010"],
        cwd=str(ROOT), env=env_backend, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    try:
        _wait_ready("http://127.0.0.1:18011/ready", 45)
        _wait_ready("http://127.0.0.1:18012/ready", 45)
        _wait_ready("http://127.0.0.1:18010/health", 45)

        direct_pred = V3MultilingualPredictor(require_enabled=False)
        hdrs = {"X-Service-Key": "p9b-key"}

        # 1. Parity check across Direct -> Service -> Backend -> DB
        parity_cases = [
            ("te_benign", "మీ వీడియో చాలా బాగుంది, చాలా ఉపయోగకరమైన సమాచారం అందించారు!", "te"),
            ("hi_toxic", "तू एक नंबर का बेवकूफ और गधा इंसान है।", "hi"),
            ("en_benign", "Thank you for this clear walkthrough!", "en"),
            ("te_roman_toxic", "Nuvvu oka pedda waste fellow vi", None),
        ]
        parity_results = []
        for name, txt, lang in parity_cases:
            d_res = direct_pred.predict_one_detailed(txt, language=lang)
            s_res = requests.post("http://127.0.0.1:18011/predict", json={"comment": txt, "language": lang}, headers=hdrs, timeout=20).json()
            b_res = requests.post("http://127.0.0.1:18010/predict/multilingual", json={"comment": txt, "language": lang}, timeout=20).json()

            max_prob_diff = max(abs(d_res["probabilities"][l] - b_res["categories"][l]) for l in LABELS)
            assert max_prob_diff < 1e-5, f"Parity mismatch on {name}: {max_prob_diff}"
            assert d_res["is_toxic"] == s_res["is_toxic"] == b_res["is_toxic"]
            assert d_res["activated_labels"] == s_res["activated_labels"] == b_res["activated_labels"]
            assert b_res["translation_performed"] is False
            assert b_res["translated_comment"] is None
            assert b_res["translation_provider"] == "none"
            assert b_res["translation_status"] == "not_required"
            assert b_res["persistence_status"] == "saved"
            parity_results.append({"case": name, "max_prob_diff": max_prob_diff, "is_toxic": b_res["is_toxic"], "model_version": b_res["model_version"]})

        # Verify persisted DB records via /analytics
        an = requests.get("http://127.0.0.1:18010/analytics?limit=10", timeout=10).json()
        db_count = an["total_comments"]

        # Verify single-comment DistilBERT isolation
        single_r = requests.post("http://127.0.0.1:18010/predict", json={"comment": "You are a stupid idiot!"}, timeout=15).json()
        assert single_r["model_version"] == "distilbert_tuned_experimental"

        # 2. Diverse real-world testing on BOTH FP32 and ONNX INT8
        diverse_cases = [
            ("te", "positive", "మీ వీడియో చాలా బాగుంది, ధన్యవాదాలు!", False),
            ("te", "insult", "నువ్వు ఒక పెద్ద వెధవవి, నీకు ఏమీ తెలియదు.", True),
            ("te-roman", "constructive", "Explanation konchem fast ga undi bro, slow ga cheppandi.", False),
            ("te-roman", "abusive", "Nuvvu oka pedda waste fellow vi, chetta video.", True),
            ("hi", "positive", "बहुत बढ़िया वीडियो बनाया है भाई!", False),
            ("hi", "threat", "बकवास बंद कर वरना तेरा मुंह तोड़ दूंगा।", True),
            ("hin", "neutral", "Audio thoda low hai baaki sab perfect hai.", False),
            ("hin", "abusive", "Tu ek number ka gadha aur bewakoof hai.", True),
            ("ta", "positive", "மிகவும் அருமையான காணொளி, நன்றி!", False),
            ("ta", "insult", "நீ ஒரு முட்டாள், உனக்கு ஒன்றும் தெரியாது.", True),
            ("ml", "positive", "വളരെ നല്ല വീഡിയോ, നന്ദി!", False),
            ("kn", "positive", "ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ, ಒಳ್ಳೆಯ ಮಾಹಿತಿ ನೀಡಿದ್ದೀರಿ.", False),
            ("bn", "positive", "খুব সুন্দর ভিডিও হয়েছে, অনেক ধন্যবাদ!", False),
            ("en", "sarcasm", "Oh brilliant, another completely useless update 🙄", False),
            ("en", "negation", "I don't think you're stupid, I just think the premise is flawed.", False),
            ("en", "misspelling", "ur a fukn mor0n and a l0ser", True),
            ("en+te", "code_mixed", "Shut up ra vedhava, waste of time", True),
            ("fr", "positive", "Merci beaucoup pour cette vidéo très claire!", False),
            ("es", "insult", "Eres un idiota inútil, cállate ya.", True),
            ("ar", "positive", "فيديو رائع ومفيد جداً، شكراً جزيلاً لك!", False),
            ("und", "emoji_only", "🔥🔥🔥", False),
            ("en", "long", "Great explanation! " * 120, False),
        ]

        diverse_rows = []
        disagreements = 0
        for lang, cat, txt, expected in diverse_cases:
            t0 = time.perf_counter()
            r_fp32 = requests.post("http://127.0.0.1:18011/predict", json={"comment": txt, "language": lang}, headers=hdrs, timeout=20).json()
            ms_fp32 = round((time.perf_counter() - t0) * 1000.0, 2)

            t1 = time.perf_counter()
            r_int8 = requests.post("http://127.0.0.1:18012/predict", json={"comment": txt, "language": lang}, headers=hdrs, timeout=20).json()
            ms_int8 = round((time.perf_counter() - t1) * 1000.0, 2)

            if r_fp32["is_toxic"] != r_int8["is_toxic"]:
                disagreements += 1
            diverse_rows.append({
                "language": lang,
                "category": cat,
                "expected_toxic": expected,
                "fp32_toxic": r_fp32["is_toxic"],
                "fp32_toxic_prob": r_fp32["probabilities"]["toxic"],
                "fp32_ms": ms_fp32,
                "int8_toxic": r_int8["is_toxic"],
                "int8_toxic_prob": r_int8["probabilities"]["toxic"],
                "int8_ms": ms_int8,
                "activated_fp32": r_fp32["activated_labels"],
                "activated_int8": r_int8["activated_labels"],
            })

        report = {
            "parity_results": parity_results,
            "db_persisted_count": db_count,
            "single_comment_model_version": single_r["model_version"],
            "diverse_total": len(diverse_rows),
            "fp32_vs_int8_disagreements": disagreements,
            "diverse_results": diverse_rows,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Parity verified ({len(parity_results)} cases, DB count={db_count}), single={single_r['model_version']}")
        print(f"Diverse comparison ({len(diverse_rows)} cases): FP32 vs INT8 disagreements={disagreements}")
    finally:
        for p in (p_fp32, p_int8, p_api):
            p.terminate()
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
