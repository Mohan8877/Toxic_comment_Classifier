from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import LABELS

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def get_label_order(categories: dict[str, Any]) -> list[str]:
    if not isinstance(categories, dict):
        raise ValueError("Prediction categories must be a dictionary.")
    ordered: list[str] = []
    for label in LABELS:
        if label in categories:
            ordered.append(label)
    if len(ordered) != len(LABELS):
        raise ValueError(f"Expected six category labels, received {len(ordered)}.")
    return ordered


def normalize_categories(categories: dict[str, Any]) -> dict[str, float]:
    ordered_labels = get_label_order(categories)
    normalized: dict[str, float] = {}
    for label in ordered_labels:
        value = categories.get(label)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"Category '{label}' must be numeric.")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Category '{label}' must be finite.")
        if numeric < 0.0 or numeric > 1.0:
            raise ValueError(f"Category '{label}' must be in [0, 1].")
        normalized[label] = numeric
    return normalized


def validate_prediction_payload(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Prediction response must be a JSON object.")
    if "categories" not in payload:
        raise ValueError("Prediction response is missing the 'categories' field.")

    categories = normalize_categories(payload["categories"])
    is_toxic = payload.get("is_toxic")
    if not isinstance(is_toxic, bool):
        raise ValueError("Prediction response is missing a valid boolean 'is_toxic' value.")

    toxicity_score = payload.get("toxicity_score")
    if not isinstance(toxicity_score, (int, float)) or isinstance(toxicity_score, bool):
        raise ValueError("Prediction response is missing a valid numeric 'toxicity_score'.")
    toxicity_score = float(toxicity_score)
    if not math.isfinite(toxicity_score):
        raise ValueError("toxicity_score must be finite.")

    moderation_action = payload.get("moderation_action")
    if not isinstance(moderation_action, str):
        raise ValueError("Prediction response is missing a valid 'moderation_action'.")

    model_version = payload.get("model_version", "unknown")
    if not isinstance(model_version, str):
        model_version = str(model_version)

    return {
        "is_toxic": is_toxic,
        "toxicity_score": toxicity_score,
        "moderation_action": moderation_action,
        "model_version": model_version,
        "categories": categories,
    }


def validate_multilingual_prediction_payload(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Multilingual prediction response must be a JSON object.")
    if "categories" not in payload:
        raise ValueError("Multilingual prediction response is missing the 'categories' field.")

    categories = normalize_categories(payload["categories"])
    required_fields = {
        "original_comment": str,
        "detected_language": str,
        "detected_language_code": str,
        "translated_comment": str,
        "translation_performed": bool,
        "translation_provider": str,
        "toxicity_score": (int, float),
        "is_toxic": bool,
        "moderation_action": str,
        "model_version": str,
    }

    for field_name, expected_type in required_fields.items():
        value = payload.get(field_name)
        if expected_type is str:
            if not isinstance(value, str):
                raise ValueError(f"Multilingual response is missing a valid '{field_name}'.")
        elif expected_type is bool:
            if not isinstance(value, bool):
                raise ValueError(f"Multilingual response is missing a valid boolean '{field_name}'.")
        elif not isinstance(value, expected_type):
            raise ValueError(f"Multilingual response is missing a valid numeric '{field_name}'.")

    if isinstance(payload.get("toxicity_score"), bool):
        raise ValueError("toxicity_score must be numeric.")

    toxicity_score = float(payload["toxicity_score"])
    if not math.isfinite(toxicity_score):
        raise ValueError("toxicity_score must be finite.")

    language_confidence = payload.get("language_confidence")
    if language_confidence is not None and (not isinstance(language_confidence, (int, float)) or isinstance(language_confidence, bool)):
        raise ValueError("language_confidence must be numeric or null.")

    return {
        "original_comment": payload["original_comment"],
        "detected_language": payload["detected_language"],
        "detected_language_code": payload["detected_language_code"],
        "language_confidence": None if language_confidence is None else float(language_confidence),
        "translated_comment": payload["translated_comment"],
        "translation_performed": payload["translation_performed"],
        "translation_provider": payload["translation_provider"],
        "toxicity_score": toxicity_score,
        "is_toxic": payload["is_toxic"],
        "moderation_action": payload["moderation_action"],
        "model_version": payload["model_version"],
        "categories": categories,
    }


def call_prediction_api(comment: str) -> dict[str, Any]:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")
    trimmed = comment.strip()
    if not trimmed:
        raise ValueError("Comment text cannot be empty.")
    if len(trimmed) > 5000:
        raise ValueError("Comment text exceeds the maximum supported length of 5000 characters.")

    endpoint = f"{API_URL}/predict"
    try:
        response = requests.post(endpoint, json={"comment": trimmed}, timeout=20)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Unable to reach the prediction API at {endpoint}: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"API returned invalid JSON for {endpoint}.") from exc

    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail if isinstance(detail, str) and detail else response.text
        raise ValueError(message or f"Prediction request failed with status {response.status_code}.")

    return validate_prediction_payload(payload)


def call_multilingual_prediction_api(comment: str) -> dict[str, Any]:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")
    trimmed = comment.strip()
    if not trimmed:
        raise ValueError("Comment text cannot be empty.")
    if len(trimmed) > 5000:
        raise ValueError("Comment text exceeds the maximum supported length of 5000 characters.")

    endpoint = f"{API_URL}/predict/multilingual"
    try:
        response = requests.post(endpoint, json={"comment": trimmed}, timeout=20)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Unable to reach the multilingual prediction API at {endpoint}: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"Multilingual API returned invalid JSON for {endpoint}.") from exc

    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail if isinstance(detail, str) and detail else response.text
        raise ValueError(message or f"Multilingual prediction request failed with status {response.status_code}.")

    return validate_multilingual_prediction_payload(payload)


def render_category_probabilities(categories: dict[str, float]) -> None:
    st.subheader("Six-label toxicity probabilities")
    for label in LABELS:
        value = float(categories[label])
        label_text = label.replace("_", " ").title()
        status = "positive" if value >= 0.5 else "below threshold"
        st.markdown(f"**{label_text}**")
        st.progress(min(max(value, 0.0), 1.0), text=f"{value * 100:.1f}%  •  {status}")


def render_model_notice() -> None:
    st.caption("Model: tuned experimental DistilBERT checkpoint served by the FastAPI backend at the configured API_URL.")
    st.info("Inference runs in the backend service, while the frontend only displays the returned moderation results.")


def main() -> None:
    st.set_page_config(page_title="Toxic Comment Classification System", page_icon="🚦", layout="wide")
    st.title("Toxic Comment Classification System")
    st.caption("AI-powered toxicity detection for moderation and review workflows.")
    render_model_notice()

    with st.sidebar:
        st.markdown("### Runtime")
        st.caption(f"Backend endpoint: {API_URL}")
        st.caption("The frontend sends HTTP requests to the FastAPI service and never loads the model locally.")

    left_col, right_col = st.columns([2, 1])
    with left_col:
        st.markdown("### Analyze a comment")
        st.caption("Use the standard V1 English flow or the multilingual pipeline for non-English text.")
        mode = st.radio("Analysis mode", ["V1 English", "Multilingual"], horizontal=True)
        user_comment = st.text_area(
            "Comment",
            value=st.session_state.get("comment", ""),
            height=220,
            max_chars=5000,
            placeholder="Enter a comment to analyze for toxic content.",
        )
        st.session_state["comment"] = user_comment

        char_count = len(user_comment)
        st.caption(f"{char_count}/5000 characters")

        analyze_disabled = not user_comment.strip() or len(user_comment.strip()) > 5000
        analyze_clicked = st.button("Analyze Comment", type="primary", disabled=analyze_disabled)
        reset_clicked = st.button("Reset")

        if reset_clicked:
            for key in ["comment", "result", "multilingual_result"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()

        if analyze_clicked:
            if not user_comment.strip():
                st.warning("Please enter a comment before running analysis.")
            elif len(user_comment.strip()) > 5000:
                st.warning("The comment exceeds 5000 characters.")
            else:
                with st.spinner("Sending comment to the API for inference..."):
                    try:
                        if mode == "V1 English":
                            result = call_prediction_api(user_comment)
                            st.session_state["result"] = result
                            st.session_state["multilingual_result"] = None
                        else:
                            result = call_multilingual_prediction_api(user_comment)
                            st.session_state["multilingual_result"] = result
                            st.session_state["result"] = None
                    except (TypeError, ValueError, RuntimeError) as exc:
                        st.error(f"Prediction failed: {exc}")
                        if mode == "V1 English":
                            st.session_state["result"] = {"error": True, "message": str(exc)}
                            st.session_state["multilingual_result"] = None
                        else:
                            st.session_state["multilingual_result"] = {"error": True, "message": str(exc)}
                            st.session_state["result"] = None
                    except Exception as exc:
                        st.error(f"Unexpected prediction error: {exc}")
                        if mode == "V1 English":
                            st.session_state["result"] = {"error": True, "message": str(exc)}
                            st.session_state["multilingual_result"] = None
                        else:
                            st.session_state["multilingual_result"] = {"error": True, "message": str(exc)}
                            st.session_state["result"] = None

    with right_col:
        st.markdown("### Overview")
        st.write("This interface sends comments to the FastAPI backend, which runs the DistilBERT model and returns six toxicity probabilities.")
        with st.expander("Six toxicity categories"):
            categories = {
                "toxic": "General toxicity or aggressive, harmful language.",
                "severe_toxic": "Severe or highly abusive content.",
                "obscene": "Profanity or explicit offensive language.",
                "threat": "Threatening or violent language.",
                "insult": "Insulting or demeaning content.",
                "identity_hate": "Hate speech targeting a protected identity.",
            }
            for key, description in categories.items():
                st.markdown(f"- **{key.replace('_', ' ').title()}**: {description}")

    result = st.session_state.get("result")
    multilingual_result = st.session_state.get("multilingual_result")

    if result and result.get("error"):
        st.warning(result.get("message", "The prediction request failed."))
    elif result:
        st.markdown("---")
        st.subheader("Prediction summary")
        overall_status = "Toxic" if result.get("is_toxic") else "Non-toxic"
        score = float(result.get("toxicity_score", 0.0))
        status_color = "#d94f70" if result.get("is_toxic") else "#2ecc71"
        st.markdown(
            f"<div style='padding: 1rem; border-left: 6px solid {status_color}; background: rgba(255,255,255,0.02); border-radius: 8px;'>"
            f"<strong>Status:</strong> {overall_status}<br>"
            f"<strong>Overall score:</strong> {score:.4f}<br>"
            f"<strong>Moderation action:</strong> {result.get('moderation_action', 'unknown')}"
            f"</div>",
            unsafe_allow_html=True,
        )
        render_category_probabilities(result["categories"])

        with st.expander("Detailed prediction payload"):
            st.json({k: v for k, v in result.items() if k != "categories"})
            st.json(result["categories"])

    if multilingual_result and multilingual_result.get("error"):
        st.warning(multilingual_result.get("message", "The multilingual prediction request failed."))
    elif multilingual_result:
        st.markdown("---")
        st.subheader("Multilingual prediction summary")
        overall_status = "Toxic" if multilingual_result.get("is_toxic") else "Non-toxic"
        score = float(multilingual_result.get("toxicity_score", 0.0))
        status_color = "#d94f70" if multilingual_result.get("is_toxic") else "#2ecc71"
        st.markdown(
            f"<div style='padding: 1rem; border-left: 6px solid {status_color}; background: rgba(255,255,255,0.02); border-radius: 8px;'>"
            f"<strong>Status:</strong> {overall_status}<br>"
            f"<strong>Detected language:</strong> {multilingual_result.get('detected_language', 'unknown')} ({multilingual_result.get('detected_language_code', 'und')})<br>"
            f"<strong>Overall score:</strong> {score:.4f}<br>"
            f"<strong>Moderation action:</strong> {multilingual_result.get('moderation_action', 'unknown')}"
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Original comment")
        st.write(multilingual_result.get("original_comment", ""))

        st.markdown("### Detected language details")
        st.write({
            "language": multilingual_result.get("detected_language"),
            "code": multilingual_result.get("detected_language_code"),
            "confidence": multilingual_result.get("language_confidence"),
            "translation_performed": multilingual_result.get("translation_performed"),
            "provider": multilingual_result.get("translation_provider"),
        })

        st.markdown("### English translation")
        st.write(multilingual_result.get("translated_comment", ""))

        render_category_probabilities(multilingual_result["categories"])

        with st.expander("Detailed multilingual prediction payload"):
            st.json({k: v for k, v in multilingual_result.items() if k != "categories"})
            st.json(multilingual_result["categories"])


if __name__ == "__main__":
    main()

