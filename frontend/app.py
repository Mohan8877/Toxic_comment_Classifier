from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import LABELS
from src.metrics import calculate_toxicity_score, determine_moderation_action
from src.predict import load_model, load_tokenizer, predict_comment


SAMPLE_COMMENTS = [
    "I love this project and it is very useful.",
    "You are stupid and useless.",
    "I will destroy you and your family.",
    "This is a racist comment targeting immigrants.",
    "Thanks for the help, really appreciate it.",
]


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


@st.cache_resource(show_spinner=False)
def get_model_runtime() -> tuple[Any, Any]:
    model = load_model()
    tokenizer = load_tokenizer()
    model.to("cpu")
    model.eval()
    return model, tokenizer


@st.cache_data(show_spinner=False)
def run_local_inference(comment: str) -> dict[str, Any]:
    categories = predict_comment(comment)
    score = calculate_toxicity_score(categories)
    action = determine_moderation_action(score)
    return {
        "is_toxic": score >= 0.5,
        "toxicity_score": score,
        "moderation_action": action,
        "model_version": "distilbert_tuned_experimental",
        "categories": categories,
    }


def render_category_probabilities(categories: dict[str, float]) -> None:
    st.subheader("Toxicity breakdown")
    for label in LABELS:
        value = float(categories[label])
        label_text = label.replace("_", " ").title()
        status = "Positive" if value >= 0.5 else "Below threshold"
        st.markdown(f"**{label_text}**")
        st.progress(min(max(value, 0.0), 1.0), text=f"{value * 100:.1f}%  •  {status}")


def render_model_notice() -> None:
    st.caption("Model: experimental DistilBERT checkpoint from `models/distilbert_experiments/exp_v1_tuned/`")
    st.caption("This is a local research model and should be reviewed before production use.")


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Moderation tool")
        st.caption("Local inference with the tuned DistilBERT checkpoint.")
        render_model_notice()

        st.markdown("### Quick samples")
        for sample in SAMPLE_COMMENTS:
            if st.button(sample[:36] + ("..." if len(sample) > 36 else ""), key=f"sample_{hash(sample)}", use_container_width=True):
                st.session_state["comment"] = sample
                st.rerun()

        st.markdown("### Info")
        st.caption("Decision rule: overall toxicity score >= 0.5 is treated as toxic.")
        st.caption("Moderation action is derived from the maximum category probability.")


def render_header() -> None:
    st.title(":shield: Toxic Comment Classifier")
    st.caption("Analyze comments for toxic, abusive, threatening, or hateful language.")


def render_input_panel() -> str:
    with st.container(border=True):
        st.markdown("### Enter a comment")
        user_comment = st.text_area(
            "Comment text",
            value=st.session_state.get("comment", ""),
            height=220,
            max_chars=5000,
            placeholder="Type or paste a message to review...",
            label_visibility="collapsed",
        )
        st.session_state["comment"] = user_comment

        char_count = len(user_comment)
        st.caption(f"{char_count}/5000 characters")

        form_cols = st.columns([1, 1, 1])
        with form_cols[0]:
            analyze_clicked = st.button("Analyze comment", type="primary", use_container_width=True, disabled=not user_comment.strip() or len(user_comment.strip()) > 5000)
        with form_cols[1]:
            clear_clicked = st.button("Clear", use_container_width=True)
        with form_cols[2]:
            st.button("Use sample", use_container_width=True, disabled=True)

        if clear_clicked:
            st.session_state.pop("comment", None)
            st.session_state.pop("result", None)
            st.rerun()

        if analyze_clicked:
            if not user_comment.strip():
                st.warning("Please enter a comment before running analysis.")
            elif len(user_comment.strip()) > 5000:
                st.warning("The comment exceeds 5000 characters.")
            else:
                with st.spinner("Loading model and running inference..."):
                    try:
                        result = run_local_inference(user_comment)
                        st.session_state["result"] = result
                    except (TypeError, ValueError, FileNotFoundError) as exc:
                        st.error(f"Prediction failed: {exc}")
                        st.session_state["result"] = {"error": True, "message": str(exc)}
                    except Exception as exc:
                        st.error(f"Unexpected prediction error: {exc}")
                        st.session_state["result"] = {"error": True, "message": str(exc)}

    return user_comment


def render_summary(result: dict[str, Any]) -> None:
    st.markdown("### Result")
    overall_status = "Toxic" if result.get("is_toxic") else "Non-toxic"
    score = float(result.get("toxicity_score", 0.0))
    action = result.get("moderation_action", "unknown")
    status_color = "#e76f51" if result.get("is_toxic") else "#2ec27e"

    with st.container(border=True):
        st.markdown(
            f"<div style='padding: 0.5rem 0;'><strong>Status:</strong> <span style='color:{status_color}; font-weight:700;'>{overall_status}</span><br>"
            f"<strong>Overall score:</strong> {score:.4f}<br>"
            f"<strong>Moderation action:</strong> {action}</div>",
            unsafe_allow_html=True,
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Toxicity score", f"{score:.4f}")
    with col2:
        st.metric("Decision", overall_status)
    with col3:
        st.metric("Action", action)

    render_category_probabilities(result["categories"])

    with st.expander("Detailed prediction payload"):
        st.json({k: v for k, v in result.items() if k != "categories"})
        st.json(result["categories"])


def main() -> None:
    st.set_page_config(page_title="Toxic Comment Classifier", page_icon=":shield:", layout="wide")
    render_header()
    render_sidebar()

    left_col, right_col = st.columns([1.7, 1.1])
    with left_col:
        render_input_panel()
    with right_col:
        st.markdown("### Overview")
        st.write("This moderation dashboard checks comments for six types of toxicity and combines them into one overall risk score.")
        with st.container(border=True):
            categories = {
                "toxic": "General toxicity or harmful language.",
                "severe_toxic": "Very abusive or hostile content.",
                "obscene": "Offensive or profanity-heavy language.",
                "threat": "Threatening or violent intent.",
                "insult": "Insulting or demeaning statements.",
                "identity_hate": "Hate speech targeting a protected identity.",
            }
            for key, description in categories.items():
                st.markdown(f"- **{key.replace('_', ' ').title()}**: {description}")

        st.markdown("### Model note")
        st.caption("The model is tuned for local moderation and works best on direct, explicit toxic language.")

    result = st.session_state.get("result")
    if result and result.get("error"):
        st.warning(result.get("message", "The prediction request failed."))
    elif result:
        render_summary(result)


if __name__ == "__main__":
    main()

