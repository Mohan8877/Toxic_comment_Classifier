"""
TOXIGUARD — Premium Toxic Comment Intelligence Platform
=======================================================
A production-quality Streamlit frontend for the Toxic Comment Classification
System, featuring a premium dark black / dark red design system.

Features:
  1. Single Comment Toxicity Analysis (existing DistilBERT pipeline)
  2. Multilingual Analysis (TTL pipeline — Translate→Tokenize→Label)
  3. Social Media Video Comment Analysis (YouTube · Instagram)
  4. Analytics Dashboard
  5. Classification History
"""

from __future__ import annotations

import csv
import html
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import LABELS

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "")

# ---------------------------------------------------------------------------
# Design System — CSS
# ---------------------------------------------------------------------------

PREMIUM_CSS = """
<style>
/* ═══════════════════════════════════════════════════════════
   TOXIGUARD — Dark Red / Black Premium Design System
   ═══════════════════════════════════════════════════════════ */

/* ── Global reset & base ─────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

*, *::before, *::after {
    box-sizing: border-box;
}

html, body, [data-testid="stAppViewContainer"] {
    background: #080808 !important;
    color: #e8e0e0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.stApp {
    background: #080808 !important;
}

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0f0f0f; }
::-webkit-scrollbar-thumb { background: #3a0a0a; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #7f1d1d; }

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0d0505 !important;
    border-right: 1px solid #2a0808 !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #c0a0a0 !important;
    font-size: 0.78rem;
    letter-spacing: 0.03em;
}

[data-testid="stSidebarNav"] {
    padding-top: 0 !important;
}

/* ── Sidebar brand header ────────────────────────────────── */
.brand-header {
    padding: 1.5rem 1rem 0.5rem;
    border-bottom: 1px solid #2a0808;
    margin-bottom: 0.5rem;
}

.brand-logo {
    font-size: 1.3rem;
    font-weight: 700;
    color: #dc2626;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.brand-logo::before {
    content: "◈";
    color: #991b1b;
    font-size: 1.1rem;
}

.brand-tagline {
    font-size: 0.65rem;
    color: #6b2c2c;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.1rem;
}

/* ── Radio navigation (sidebar) ─────────────────────────── */
[data-testid="stSidebar"] .stRadio > div {
    gap: 0 !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 0.6rem 1rem !important;
    border-radius: 6px !important;
    color: #c0a0a0 !important;
    font-size: 0.85rem !important;
    font-weight: 400 !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
    margin: 1px 0 !important;
    display: flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: #1a0505 !important;
    color: #ef4444 !important;
}

[data-testid="stSidebar"] .stRadio [data-checked="true"] + div label,
[data-testid="stSidebar"] .stRadio label[data-active="true"] {
    background: #1f0808 !important;
    color: #ef4444 !important;
    border-left: 2px solid #dc2626 !important;
}

/* ── Status badge (sidebar) ──────────────────────────────── */
.status-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.5rem;
    border-radius: 6px;
    background: #100404;
    border: 1px solid #1f0808;
    margin: 0.25rem 0;
    font-size: 0.74rem;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}

.status-dot.ok { background: #dc2626; box-shadow: 0 0 8px rgba(220, 38, 38, 0.55); }
.status-dot.warn { background: #991b1b; box-shadow: 0 0 6px rgba(153, 27, 27, 0.45); }
.status-dot.error { background: #450a0a; border: 1px solid #7f1d1d; }

/* ── Main content area ───────────────────────────────────── */
.main .block-container {
    max-width: 1200px !important;
    padding: 1.5rem 2rem !important;
}

/* ── Page title ──────────────────────────────────────────── */
.page-title {
    font-size: 1.75rem;
    font-weight: 700;
    color: #f5f0f0;
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.page-title .title-icon {
    color: #dc2626;
    font-size: 1.5rem;
}

.page-subtitle {
    color: #7c5252;
    font-size: 0.875rem;
    margin-bottom: 1.5rem;
    font-weight: 400;
}

/* ── Divider ─────────────────────────────────────────────── */
.premium-divider {
    border: none;
    border-top: 1px solid #1f0808;
    margin: 1.5rem 0;
}

/* ── Cards ───────────────────────────────────────────────── */
.card {
    background: #0d0404;
    border: 1px solid #1f0808;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s ease;
}

.card:hover {
    border-color: #3f0d0d;
}

.card-header {
    font-size: 0.75rem;
    font-weight: 600;
    color: #7f1d1d;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── Metric cards ────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #0d0404 !important;
    border: 1px solid #1f0808 !important;
    border-radius: 10px !important;
    padding: 1rem 1.25rem !important;
    transition: border-color 0.2s ease !important;
}

[data-testid="stMetric"]:hover {
    border-color: #7f1d1d !important;
}

[data-testid="stMetricLabel"] {
    color: #7c5252 !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.08em !important;
}

[data-testid="stMetricValue"] {
    color: #f5f0f0 !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
}

/* ── Result verdict banner ───────────────────────────────── */
.verdict-toxic {
    background: linear-gradient(135deg, #1a0505 0%, #2d0808 100%);
    border: 1px solid #7f1d1d;
    border-left: 4px solid #dc2626;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
}

.verdict-clean {
    background: linear-gradient(135deg, #0b0909 0%, #161111 100%);
    border: 1px solid #302020;
    border-left: 4px solid #7f6a6a;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
}

.verdict-label {
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-bottom: 0.25rem;
}

.verdict-label.toxic { color: #ef4444; text-shadow: 0 0 12px rgba(239, 68, 68, 0.35); }
.verdict-label.clean { color: #e5d8d8; }

.verdict-desc {
    font-size: 0.82rem;
    color: #9ca3af;
}

/* ── Toxicity score bar ──────────────────────────────────── */
.score-bar-wrap {
    margin: 0.75rem 0;
}

.score-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.78rem;
    color: #7c5252;
    margin-bottom: 0.3rem;
}

.score-bar-track {
    height: 8px;
    background: #1a0505;
    border-radius: 4px;
    overflow: hidden;
}

.score-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.6s ease;
}

.score-bar-fill.low  { background: linear-gradient(90deg, #2b1818, #5c3a3a); }
.score-bar-fill.mid  { background: linear-gradient(90deg, #5c1414, #991b1b); }
.score-bar-fill.high { background: linear-gradient(90deg, #991b1b, #ef4444);
                        box-shadow: 0 0 10px rgba(220, 38, 38, 0.45); }

/* ── Category probability rows ───────────────────────────── */
.cat-row {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.5rem 0;
    border-bottom: 1px solid #12040404;
}

.cat-row:last-child { border-bottom: none; }

.cat-name {
    width: 130px;
    font-size: 0.8rem;
    font-weight: 500;
    color: #c0a0a0;
    flex-shrink: 0;
}

.cat-bar-wrap {
    flex: 1;
    height: 6px;
    background: #1a0505;
    border-radius: 3px;
    overflow: hidden;
}

.cat-bar-inner {
    height: 100%;
    border-radius: 3px;
    transition: width 0.5s ease;
}

.cat-pct {
    width: 45px;
    text-align: right;
    font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace;
    color: #9ca3af;
    flex-shrink: 0;
}

.cat-badge {
    width: 55px;
    text-align: center;
    font-size: 0.65rem;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 4px;
    flex-shrink: 0;
    letter-spacing: 0.05em;
}

.cat-badge.flagged {
    background: #3f0d0d;
    color: #ef4444;
    border: 1px solid #7f1d1d;
}

.cat-badge.clear {
    background: #140c0c;
    color: #9e8484;
    border: 1px solid #2b1a1a;
}

/* ── Buttons ─────────────────────────────────────────────── */
div.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.03em !important;
    transition: all 0.2s ease !important;
    border: 1px solid transparent !important;
}

div.stButton > button[kind="primary"] {
    background: #991b1b !important;
    color: #fff !important;
    border-color: #dc2626 !important;
}

div.stButton > button[kind="primary"]:hover {
    background: #7f1d1d !important;
    box-shadow: 0 0 16px #dc262640 !important;
    transform: translateY(-1px) !important;
}

div.stButton > button[kind="secondary"],
div.stButton > button:not([kind]) {
    background: #0d0404 !important;
    color: #c0a0a0 !important;
    border-color: #2a0808 !important;
}

div.stButton > button[kind="secondary"]:hover,
div.stButton > button:not([kind]):hover {
    background: #1a0505 !important;
    color: #ef4444 !important;
    border-color: #7f1d1d !important;
}

/* ── Text inputs / textareas ─────────────────────────────── */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background: #0d0404 !important;
    border: 1px solid #2a0808 !important;
    border-radius: 8px !important;
    color: #e8e0e0 !important;
    font-size: 0.9rem !important;
    transition: border-color 0.2s ease !important;
}

[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
    border-color: #7f1d1d !important;
    box-shadow: 0 0 0 3px #dc262618 !important;
    outline: none !important;
}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
    color: #3f1d1d !important;
}

/* ── Selectbox / dropdowns ───────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    background: #0d0404 !important;
    border: 1px solid #2a0808 !important;
    border-radius: 8px !important;
    color: #e8e0e0 !important;
}

/* ── Progress bars (Streamlit default) ───────────────────── */
[data-testid="stProgressBar"] > div > div {
    background: #991b1b !important;
}

/* ── Info / success / warning / error boxes ──────────────── */
[data-testid="stAlert"] {
    border-radius: 8px !important;
    font-size: 0.85rem !important;
}

div[data-testid="stAlert"][data-type="info"] {
    background: #110808 !important;
    border: 1px solid #3b1212 !important;
    color: #d6bcbc !important;
}

div[data-testid="stAlert"][data-type="success"] {
    background: #120909 !important;
    border: 1px solid #451a1a !important;
    color: #e8d8d8 !important;
}

div[data-testid="stAlert"][data-type="warning"] {
    background: #1a0808 !important;
    border: 1px solid #6b1515 !important;
    color: #fca5a5 !important;
}

div[data-testid="stAlert"][data-type="error"] {
    background: #1f0505 !important;
    border: 1px solid #991b1b !important;
    color: #ef4444 !important;
}

/* ── Expander ────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: #0d0404 !important;
    border: 1px solid #1f0808 !important;
    border-radius: 8px !important;
    margin-bottom: 0.5rem !important;
}

[data-testid="stExpander"] summary {
    color: #c0a0a0 !important;
    font-size: 0.85rem !important;
    padding: 0.75rem 1rem !important;
}

[data-testid="stExpander"] summary:hover {
    color: #ef4444 !important;
}

/* ── Dataframe / table ───────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #1f0808 !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}

/* ── Tabs ────────────────────────────────────────────────── */
[data-testid="stTabs"] [data-testid="stTab"] {
    background: transparent !important;
    color: #7c5252 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.2s ease !important;
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    color: #ef4444 !important;
    border-bottom-color: #dc2626 !important;
}

/* ── Spinner ─────────────────────────────────────────────── */
[data-testid="stSpinner"] {
    color: #dc2626 !important;
}

/* ── Caption ─────────────────────────────────────────────── */
[data-testid="stCaptionContainer"] p {
    color: #5c3a3a !important;
    font-size: 0.75rem !important;
}

/* ── Markdown headings ───────────────────────────────────── */
[data-testid="stMarkdownContainer"] h1 { color: #f5f0f0 !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }
[data-testid="stMarkdownContainer"] h2 { color: #e8d8d8 !important; font-weight: 600 !important; }
[data-testid="stMarkdownContainer"] h3 { color: #c0a0a0 !important; font-weight: 600 !important; font-size: 1rem !important; }
[data-testid="stMarkdownContainer"] p  { color: #c0a0a0 !important; line-height: 1.6 !important; }
[data-testid="stMarkdownContainer"] strong { color: #f0e0e0 !important; }
[data-testid="stMarkdownContainer"] code {
    background: #1a0505 !important;
    color: #ef4444 !important;
    padding: 1px 5px !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85em !important;
}

/* ── Top navigation header bar ───────────────────────────── */
header[data-testid="stHeader"] {
    background: #080808 !important;
    border-bottom: 1px solid #1f0808 !important;
}

/* ── Chart colors (best effort) ──────────────────────────── */
[data-testid="stVegaLiteChart"] {
    border: 1px solid #1f0808 !important;
    border-radius: 8px !important;
    overflow: hidden !important;
    padding: 0.5rem !important;
}

/* ── Comment text in history ─────────────────────────────── */
.comment-preview {
    font-size: 0.85rem;
    color: #d0b0b0;
    line-height: 1.5;
    padding: 0.75rem 1rem;
    background: #100404;
    border-radius: 6px;
    border-left: 3px solid #3f0d0d;
    margin: 0.5rem 0;
    font-style: italic;
}

/* ── Tag / badge chips ───────────────────────────────────── */
.chip {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.chip-toxic {
    background: #2d0808;
    color: #ef4444;
    border: 1px solid #7f1d1d;
}

.chip-clean {
    background: #140c0c;
    color: #c0a0a0;
    border: 1px solid #2b1a1a;
}

.chip-flag {
    background: #240909;
    color: #f87171;
    border: 1px solid #7f1d1d;
}

.chip-hide {
    background: #3b0707;
    color: #ef4444;
    border: 1px solid #dc2626;
}

/* ── Section separator ───────────────────────────────────── */
.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #5c2a2a;
    margin: 1.5rem 0 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.section-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: #1f0808;
}

/* ── Video analysis report ───────────────────────────────── */
.report-header {
    background: linear-gradient(135deg, #0d0404, #150808);
    border: 1px solid #3f0d0d;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.25rem;
}

.platform-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.75rem;
}

.platform-yt  { background: #2d0808; color: #ef4444; border: 1px solid #7f1d1d; }
.platform-ig  { background: #1c070a; color: #fda4af; border: 1px solid #881337; }

.report-title {
    font-size: 1.1rem;
    font-weight: 700;
    color: #f0e8e8;
    margin-bottom: 0.25rem;
}

.report-channel {
    font-size: 0.82rem;
    color: #7c5252;
}

/* ── Toxicity rate ring (text-based) ─────────────────────── */
.tox-rate-display {
    text-align: center;
    padding: 1rem;
}

.tox-rate-number {
    font-size: 2.5rem;
    font-weight: 800;
    color: #ef4444;
    font-variant-numeric: tabular-nums;
    line-height: 1;
}

.tox-rate-label {
    font-size: 0.72rem;
    color: #7c5252;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.25rem;
}

/* ── Comment card in video report ────────────────────────── */
.comment-card {
    background: #0d0404;
    border: 1px solid #1f0808;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.2s;
}

.comment-card:hover { border-color: #3f0d0d; }

.comment-card.toxic-card {
    border-left: 3px solid #dc2626;
}

.comment-card-text {
    font-size: 0.85rem;
    color: #d0b0b0;
    line-height: 1.5;
    margin-bottom: 0.4rem;
}

.comment-card-meta {
    font-size: 0.72rem;
    color: #5c3a3a;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

/* ── Loading animation ───────────────────────────────────── */
@keyframes pulse-red {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

.loading-pulse {
    animation: pulse-red 1.5s ease-in-out infinite;
    color: #dc2626;
}

/* ── Responsive ──────────────────────────────────────────── */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem !important;
    }
    .page-title { font-size: 1.3rem; }
}

/* ── Reduced motion ──────────────────────────────────────── */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: .01ms !important;
        transition-duration: .01ms !important;
    }
}

/* ── Hide Streamlit default elements ─────────────────────── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stDecoration"] { display: none !important; }
</style>
"""

# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------


def api_headers() -> dict[str, str]:
    return {"X-API-Key": API_KEY} if API_KEY else {}


@st.cache_data(ttl=5, show_spinner=False)
def backend_status() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        if resp.status_code >= 400:
            return {"ok": False, "model_loaded": False, "label": "API error"}
        data = resp.json()
        if isinstance(data, dict):
            loaded = bool(data.get("model_loaded"))
            return {"ok": loaded, "model_loaded": loaded,
                    "label": "Model ready" if loaded else "Model unavailable",
                    "uptime": data.get("uptime_seconds")}
    except Exception:
        pass
    return {"ok": False, "model_loaded": False, "label": "API unavailable"}


@st.cache_data(ttl=10, show_spinner=False)
def translation_status() -> dict[str, Any]:
    try:
        resp = requests.get(f"{API_URL}/health/translations", timeout=3)
        if resp.status_code >= 400:
            return {"status": "unavailable", "provider": "unknown", "supported_languages": []}
        data = resp.json()
        return data if isinstance(data, dict) else {"status": "unavailable", "supported_languages": []}
    except Exception:
        return {"status": "unavailable", "provider": "unknown", "supported_languages": []}


def get_label_order(categories: dict[str, Any]) -> list[str]:
    if not isinstance(categories, dict):
        raise ValueError("Prediction categories must be a dictionary.")
    ordered = [label for label in LABELS if label in categories]
    if len(ordered) != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} category labels, received {len(ordered)}.")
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
        if not 0.0 <= numeric <= 1.0:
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
    if not math.isfinite(toxicity_score) or not 0.0 <= toxicity_score <= 1.0:
        raise ValueError("toxicity_score must be a finite value in [0, 1].")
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
        "classified_at": payload.get("classified_at"),
        "persistence_status": payload.get("persistence_status", "unknown"),
        "categories": categories,
    }


def validate_multilingual_prediction_payload(payload: object) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Multilingual prediction response must be a JSON object.")
    if "categories" not in payload:
        raise ValueError("Multilingual prediction response is missing the 'categories' field.")
    categories = normalize_categories(payload["categories"])
    required_fields = {
        "original_comment": str, "detected_language": str, "detected_language_code": str,
        "translated_comment": str, "translation_performed": bool, "translation_provider": str,
        "translation_status": str, "processing_language": str, "persistence_status": str,
        "toxicity_score": (int, float), "is_toxic": bool, "moderation_action": str, "model_version": str,
    }
    for field_name, expected_type in required_fields.items():
        value = payload.get(field_name)
        if expected_type is str and not isinstance(value, str):
            raise ValueError(f"Multilingual response is missing a valid '{field_name}'.")
        elif expected_type is bool and not isinstance(value, bool):
            raise ValueError(f"Multilingual response is missing a valid boolean '{field_name}'.")
        elif isinstance(expected_type, tuple) and not isinstance(value, expected_type):
            raise ValueError(f"Multilingual response is missing a valid numeric '{field_name}'.")
    if isinstance(payload.get("toxicity_score"), bool):
        raise ValueError("toxicity_score must be numeric.")
    toxicity_score = float(payload["toxicity_score"])
    if not math.isfinite(toxicity_score) or not 0.0 <= toxicity_score <= 1.0:
        raise ValueError("toxicity_score must be finite and in [0, 1].")
    language_confidence = payload.get("language_confidence")
    if language_confidence is not None:
        if isinstance(language_confidence, bool) or not isinstance(language_confidence, (int, float)):
            raise ValueError("language_confidence must be numeric or null.")
        if not 0.0 <= float(language_confidence) <= 1.0:
            raise ValueError("language_confidence must be in [0, 1].")
    if payload.get("translation_status") not in {"translated", "not_required"}:
        raise ValueError("translation_status is invalid.")
    return {
        "original_comment": payload["original_comment"],
        "detected_language": payload["detected_language"],
        "detected_language_code": payload["detected_language_code"],
        "language_confidence": None if language_confidence is None else float(language_confidence),
        "translated_comment": payload["translated_comment"],
        "translation_performed": payload["translation_performed"],
        "translation_provider": payload["translation_provider"],
        "translation_status": payload["translation_status"],
        "processing_language": payload["processing_language"],
        "persistence_status": payload.get("persistence_status", "unknown"),
        "toxicity_score": toxicity_score,
        "is_toxic": payload["is_toxic"],
        "moderation_action": payload["moderation_action"],
        "model_version": payload["model_version"],
        "classified_at": payload.get("classified_at"),
        "categories": categories,
    }


def call_prediction_api(comment: str) -> dict[str, Any]:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")
    trimmed = comment.strip()
    if not trimmed:
        raise ValueError("Comment text cannot be empty.")
    if len(trimmed) > 5000:
        raise ValueError("Comment text exceeds the maximum supported length of 5,000 characters.")
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"comment": trimmed},
            headers=api_headers(),
            timeout=25,
        )
    except requests.exceptions.Timeout:
        raise RuntimeError("The request timed out. The model may still be loading.")
    except requests.exceptions.RequestException as exc:
        raise RuntimeError("Unable to reach the prediction API. Check that the backend is running.") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Prediction API returned invalid JSON.") from exc
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail if isinstance(detail, str) and detail else f"Request failed with status {response.status_code}."
        raise ValueError(message)
    return validate_prediction_payload(payload)


def call_multilingual_prediction_api(comment: str, language: str | None = None) -> dict[str, Any]:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")
    trimmed = comment.strip()
    if not trimmed:
        raise ValueError("Comment text cannot be empty.")
    if len(trimmed) > 5000:
        raise ValueError("Comment text exceeds the maximum supported length of 5,000 characters.")
    try:
        response = requests.post(
            f"{API_URL}/predict/multilingual",
            json={"comment": trimmed, "language": language},
            headers=api_headers(),
            timeout=30,
        )
    except requests.exceptions.Timeout:
        raise RuntimeError("The multilingual request timed out.")
    except requests.exceptions.RequestException as exc:
        raise RuntimeError("Unable to reach the multilingual API. Check that the backend is running.") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Multilingual API returned invalid JSON.") from exc
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail if isinstance(detail, str) and detail else f"Request failed with status {response.status_code}."
        raise ValueError(message)
    return validate_multilingual_prediction_payload(payload)


def call_analytics_api(
    limit: int = 20,
    offset: int = 0,
    *,
    sort_by: str = "newest",
    search: str = "",
    moderation_status: str = "all",
) -> dict[str, Any]:
    try:
        response = requests.get(
            f"{API_URL}/analytics",
            params={"limit": limit, "offset": offset, "sort_by": sort_by,
                    "search": search, "moderation_status": moderation_status},
            headers=api_headers(),
            timeout=12,
        )
    except requests.exceptions.RequestException as exc:
        raise RuntimeError("Unable to reach the analytics API. Check that the backend is running.") from exc
    if response.status_code >= 400:
        raise RuntimeError("Analytics are unavailable. Check backend access and database status.")
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Analytics API returned invalid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Analytics API returned an invalid response.")
    return payload


def call_video_analysis_api(url: str, max_comments: int = 200) -> dict[str, Any]:
    try:
        response = requests.post(
            f"{API_URL}/analyze/video",
            json={"url": url.strip(), "max_comments": max_comments},
            headers=api_headers(),
            timeout=120,  # Video analysis can take a while
        )
    except requests.exceptions.Timeout:
        raise RuntimeError("Video analysis request timed out. Try reducing the number of comments or retry later.")
    except requests.exceptions.RequestException as exc:
        raise RuntimeError("Unable to reach the video analysis API. Check that the backend is running.") from exc
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Video analysis API returned invalid JSON.") from exc
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else None
        message = detail if isinstance(detail, str) and detail else f"Request failed with status {response.status_code}."
        raise ValueError(message)
    return payload


# ---------------------------------------------------------------------------
# Shared UI rendering helpers
# ---------------------------------------------------------------------------


def _score_class(score: float) -> str:
    if score < 0.3:
        return "low"
    if score < 0.6:
        return "mid"
    return "high"


def render_score_bar(label: str, score: float) -> None:
    pct = f"{score * 100:.1f}%"
    cls = _score_class(score)
    st.markdown(
        f"""
        <div class="score-bar-wrap">
            <div class="score-bar-label">
                <span>{label}</span>
                <span style="font-family:'JetBrains Mono',monospace;color:#ef4444;">{pct}</span>
            </div>
            <div class="score-bar-track">
                <div class="score-bar-fill {cls}" style="width:{pct}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_category_probabilities(categories: dict[str, float]) -> None:
    st.markdown(
        '<div class="section-label">Toxicity Category Breakdown</div>',
        unsafe_allow_html=True,
    )
    _CAT_COLORS = {
        "toxic": "#dc2626",
        "severe_toxic": "#ef4444",
        "obscene": "#b91c1c",
        "threat": "#991b1b",
        "insult": "#be123c",
        "identity_hate": "#7f1d1d",
    }
    for label in LABELS:
        value = float(categories.get(label, 0.0))
        pct = f"{value * 100:.1f}%"
        label_name = label.replace("_", " ").title()
        is_flagged = value >= 0.5
        color = _CAT_COLORS.get(label, "#dc2626")
        badge_html = (
            f'<span class="cat-badge flagged">FLAGGED</span>'
            if is_flagged else
            f'<span class="cat-badge clear">CLEAR</span>'
        )
        fill_color = color if is_flagged else "#2d1010"
        st.markdown(
            f"""
            <div class="cat-row">
                <span class="cat-name">{label_name}</span>
                <div class="cat-bar-wrap">
                    <div class="cat-bar-inner" style="width:{pct};background:{fill_color};border-radius:3px;"></div>
                </div>
                <span class="cat-pct">{pct}</span>
                {badge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_verdict(result: dict[str, Any], *, multilingual: bool = False) -> None:
    is_toxic = result["is_toxic"]
    score = result["toxicity_score"]
    action = result.get("moderation_action", "unknown").replace("_", " ").title()
    version = result.get("model_version", "distilbert")

    if is_toxic:
        st.markdown(
            f"""
            <div class="verdict-toxic">
                <div class="verdict-label toxic">⚠ TOXIC CONTENT DETECTED</div>
                <div class="verdict-desc">This comment was classified as toxic. Review category breakdown below.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="verdict-clean">
                <div class="verdict-label clean">✓ NO TOXICITY DETECTED</div>
                <div class="verdict-desc">This comment appears to be non-toxic. Classification is probabilistic.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Toxicity Score", f"{score:.4f}")
    with col2:
        st.metric("Moderation Action", action)
    with col3:
        st.metric("Model", version.replace("_", " ").title())

    render_score_bar("Overall Toxicity Score", score)

    if multilingual:
        st.markdown('<div class="section-label">Translation Details</div>', unsafe_allow_html=True)
        lang = result.get("detected_language", "Unknown")
        lang_code = result.get("detected_language_code", "?")
        conf = result.get("language_confidence")
        t_status = result.get("translation_status", "unknown").replace("_", " ").title()
        t_provider = result.get("translation_provider", "none")
        p_lang = result.get("processing_language", "en")

        conf_str = f" · Confidence: {conf*100:.0f}%" if conf is not None else ""
        col_a, col_b = st.columns(2)
        with col_a:
            st.info(f"**Detected:** {lang} (`{lang_code}`){conf_str}")
        with col_b:
            st.info(f"**Translation:** {t_status} · Provider: `{t_provider}` · Inference language: `{p_lang}`")

        if result.get("translation_performed"):
            with st.expander("View original & translated text"):
                sub_a, sub_b = st.columns(2)
                with sub_a:
                    st.markdown("**Original Comment**")
                    st.markdown(
                        f'<div class="comment-preview">{html.escape(str(result.get("original_comment","")))}</div>',
                        unsafe_allow_html=True,
                    )
                with sub_b:
                    st.markdown("**Translated (Used for Inference)**")
                    st.markdown(
                        f'<div class="comment-preview">{html.escape(str(result.get("translated_comment","")))}</div>',
                        unsafe_allow_html=True,
                    )

    render_category_probabilities(result["categories"])

    # Persistence / meta
    ps = result.get("persistence_status", "unknown")
    ts = result.get("classified_at")
    meta_parts = []
    if ts:
        meta_parts.append(f"Classified at {str(ts)[:19].replace('T', ' ')} UTC")
    if ps == "saved":
        meta_parts.append("Saved to history ✓")
    elif ps == "not_saved":
        meta_parts.append("⚠ Not saved to history")
    if meta_parts:
        st.caption(" · ".join(meta_parts))


def _moderation_chip(action: str) -> str:
    chip_map = {
        "allow": '<span class="chip chip-clean">Allow</span>',
        "flag": '<span class="chip chip-flag">Flag</span>',
        "hide_and_flag": '<span class="chip chip-hide">Hide & Flag</span>',
    }
    return chip_map.get(action.lower(), f'<span class="chip chip-toxic">{action}</span>')


# ---------------------------------------------------------------------------
# Page: Dashboard
# ---------------------------------------------------------------------------


def render_dashboard() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">◈</span> Intelligence Dashboard
        </div>
        <div class="page-subtitle">
            Real-time toxicity analytics · DistilBERT classification engine
        </div>
        """,
        unsafe_allow_html=True,
    )

    bst = backend_status()
    tst = translation_status()

    # Status bar
    dot_cls = "ok" if bst.get("ok") else "error"
    t_cls = "ok" if tst.get("status") == "ready" else ("warn" if tst.get("status") == "test_only" else "error")
    st.markdown(
        f"""
        <div style="display:flex;gap:0.75rem;flex-wrap:wrap;margin-bottom:1.25rem;">
            <div class="status-row">
                <div class="status-dot {dot_cls}"></div>
                <span>Model: {bst.get('label','Unknown')}</span>
            </div>
            <div class="status-row">
                <div class="status-dot {t_cls}"></div>
                <span>Translation: {tst.get('status','unavailable')} · {tst.get('provider','none')}</span>
            </div>
            <div class="status-row">
                <div class="status-dot ok"></div>
                <span>Backend: {API_URL}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🔍  Analyze a Comment", type="primary"):
        st.session_state["active_page"] = "Single Comment Analysis"
        st.rerun()

    st.markdown('<hr class="premium-divider">', unsafe_allow_html=True)

    try:
        data = call_analytics_api()
    except (RuntimeError, ValueError) as exc:
        st.warning(f"Dashboard metrics unavailable: {exc}")
        st.caption("Start the backend server and analyze some comments to populate this dashboard.")
        return

    total = int(data.get("total_comments", 0))
    toxic = int(data.get("toxic_comments", 0))
    non_toxic = int(data.get("non_toxic_comments", 0))
    tox_rate = f"{(100 * toxic / total):.1f}%" if total else "—"

    # KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Analyzed", f"{total:,}")
    k2.metric("Toxic Comments", f"{toxic:,}")
    k3.metric("Non-Toxic Comments", f"{non_toxic:,}")
    k4.metric("Toxicity Rate", tox_rate)

    st.markdown('<div class="section-label">Distribution Charts</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Toxic vs Non-Toxic**")
        if total:
            st.bar_chart({"Toxic": toxic, "Non-toxic": non_toxic}, color=["#dc2626", "#4a2525"])
        else:
            st.caption("No data yet.")

    with right:
        st.markdown("**Category Distribution**")
        cat_data = data.get("category_distribution", {})
        if any(cat_data.values()):
            display_cats = {k.replace("_", " ").title(): v for k, v in cat_data.items()}
            st.bar_chart(display_cats)
        else:
            st.caption("No data yet.")

    left2, right2 = st.columns(2)
    with left2:
        st.markdown("**Classification Activity (by Day)**")
        activity = data.get("activity_by_day", {})
        if activity:
            st.line_chart(activity)
        else:
            st.caption("Activity will appear after the first classification.")

    with right2:
        st.markdown("**Toxicity Score Distribution**")
        score_data = data.get("toxicity_score_distribution", {})
        if any(score_data.values()):
            st.bar_chart(score_data)
        else:
            st.caption("Score distribution will appear after the first classification.")

    st.markdown('<div class="section-label">Recent Activity</div>', unsafe_allow_html=True)
    recent = data.get("recent_activity", [])
    if recent:
        table_data = []
        for item in recent:
            score = float(item.get("toxicity_score", 0))
            action = item.get("moderation_status", "unknown")
            table_data.append({
                "Date": str(item.get("created_at", ""))[:19].replace("T", " "),
                "Comment": str(item.get("comment_text", ""))[:80] + ("…" if len(str(item.get("comment_text", ""))) > 80 else ""),
                "Score": f"{score:.4f}",
                "Status": action.replace("_", " ").title(),
                "Language": item.get("language_code") or "en",
            })
        st.dataframe(table_data, use_container_width=True, hide_index=True)
    else:
        st.caption("No saved classifications yet. Submit a comment to begin.")


# ---------------------------------------------------------------------------
# Page: Single Comment Analysis
# ---------------------------------------------------------------------------


def render_single_analysis() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">🔬</span> Single Comment Analysis
        </div>
        <div class="page-subtitle">
            Submit any English-language comment for six-label toxicity classification
            using the fine-tuned DistilBERT model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    bst = backend_status()
    if not bst.get("ok"):
        st.error(f"⚠ Backend unavailable: {bst.get('label')}. Start the API server before analyzing comments.")

    # Input area
    comment = st.text_area(
        "Comment Text",
        key="single_comment_input",
        height=160,
        max_chars=5000,
        placeholder="Paste or type a comment to analyze for toxic content…",
        help="Maximum 5,000 characters. English text is processed directly.",
    )
    char_count = len(comment) if comment else 0
    char_color = "#ef4444" if char_count > 4800 else "#5c3a3a"
    st.markdown(
        f'<p style="font-size:0.75rem;color:{char_color};text-align:right;margin-top:-0.5rem;">'
        f'{char_count:,} / 5,000 characters</p>',
        unsafe_allow_html=True,
    )

    btn_col, clear_col, _ = st.columns([1, 1, 6])
    is_analyzing = st.session_state.get("single_analyzing", False)
    analyze_clicked = btn_col.button(
        "Analyze",
        type="primary",
        disabled=not comment.strip() or is_analyzing,
        key="single_analyze_btn",
    )
    if clear_col.button("Clear", key="single_clear_btn"):
        st.session_state.pop("single_result", None)
        st.session_state.pop("single_analyzing", None)
        if "single_comment_input" in st.session_state:
            st.session_state["single_comment_input"] = ""
        st.rerun()

    if analyze_clicked and comment.strip():
        st.session_state["single_analyzing"] = True
        with st.spinner("Running DistilBERT inference…"):
            try:
                result = call_prediction_api(comment)
                st.session_state["single_result"] = result
                st.session_state.pop("single_error", None)
            except (TypeError, ValueError, RuntimeError) as exc:
                st.session_state.pop("single_result", None)
                st.session_state["single_error"] = str(exc)
        st.session_state["single_analyzing"] = False
        st.rerun()

    if "single_error" in st.session_state:
        st.error(f"Classification failed: {st.session_state['single_error']}")

    result = st.session_state.get("single_result")
    if result:
        st.markdown('<hr class="premium-divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Classification Result</div>', unsafe_allow_html=True)
        render_verdict(result)
        st.markdown('<div class="section-label">Model Information</div>', unsafe_allow_html=True)
        st.caption(
            "Model: Tuned DistilBERT checkpoint (exp_v1_tuned) · "
            "Six-label sigmoid output · Threshold: 0.5 per category · "
            "Score = max(category probabilities)"
        )


# ---------------------------------------------------------------------------
# Page: Multilingual Analysis (TTL Pipeline)
# ---------------------------------------------------------------------------


def render_multilingual_analysis() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">🌐</span> Multilingual Analysis
        </div>
        <div class="page-subtitle">
            Translate → Tokenize → Label (TTL Pipeline) · Supported: English, Hindi, Telugu,
            Tamil, Kannada, Malayalam, Bengali, Spanish, French
        </div>
        """,
        unsafe_allow_html=True,
    )

    tst = translation_status()
    t_status_val = tst.get("status", "unavailable")

    if t_status_val == "ready":
        provider = tst.get("provider", "unknown")
        langs = ", ".join(tst.get("supported_languages", [])) or "English only"
        st.success(f"✓ Translation provider ready · `{provider}` · Supported: {langs}")
    elif t_status_val == "test_only":
        st.warning("Translation provider is in **test-only** (mock) mode. Live translation requires LibreTranslate or Google Translate configuration.")
    elif t_status_val == "not_configured":
        st.info(
            "No translation provider is configured. English comments can still be analyzed directly. "
            "Set `TRANSLATION_PROVIDER=libretranslate` and `TRANSLATION_API_URL` in your `.env` to enable multilingual support."
        )
    else:
        st.warning("Translation provider is unavailable. English classification remains functional; non-English requests will return an error.")

    # Language selector
    language_options = {
        "Automatic detection": None,
        "English (en)": "en",
        "Hindi (hi)": "hi",
        "Telugu (te)": "te",
        "Tamil (ta)": "ta",
        "Kannada (kn)": "kn",
        "Malayalam (ml)": "ml",
        "Bengali (bn)": "bn",
        "Spanish (es)": "es",
        "French (fr)": "fr",
    }
    selected_lang_label = st.selectbox(
        "Source Language",
        list(language_options.keys()),
        help="Select the comment's language or use automatic detection. Auto-detection may be uncertain for very short or mixed-script text.",
    )
    language_hint = language_options[selected_lang_label]

    comment = st.text_area(
        "Comment Text",
        key="multi_comment_input",
        height=160,
        max_chars=5000,
        placeholder="Paste a comment in any supported language…",
    )
    char_count = len(comment) if comment else 0
    char_color = "#ef4444" if char_count > 4800 else "#5c3a3a"
    st.markdown(
        f'<p style="font-size:0.75rem;color:{char_color};text-align:right;margin-top:-0.5rem;">'
        f'{char_count:,} / 5,000 characters</p>',
        unsafe_allow_html=True,
    )

    btn_col, clear_col, _ = st.columns([1, 1, 6])
    is_analyzing = st.session_state.get("multi_analyzing", False)
    analyze_clicked = btn_col.button(
        "Analyze",
        type="primary",
        disabled=not comment.strip() or is_analyzing,
        key="multi_analyze_btn",
    )
    if clear_col.button("Clear", key="multi_clear_btn"):
        st.session_state.pop("multi_result", None)
        st.session_state.pop("multi_analyzing", None)
        if "multi_comment_input" in st.session_state:
            st.session_state["multi_comment_input"] = ""
        st.rerun()

    if analyze_clicked and comment.strip():
        st.session_state["multi_analyzing"] = True
        with st.spinner("Detecting language · translating · running inference…"):
            try:
                result = call_multilingual_prediction_api(comment, language_hint)
                st.session_state["multi_result"] = result
                st.session_state.pop("multi_error", None)
            except (TypeError, ValueError, RuntimeError) as exc:
                st.session_state.pop("multi_result", None)
                st.session_state["multi_error"] = str(exc)
        st.session_state["multi_analyzing"] = False
        st.rerun()

    if "multi_error" in st.session_state:
        err = st.session_state["multi_error"]
        if "unavailable" in err.lower() or "translation" in err.lower():
            st.error(
                f"**Pipeline Error:** {err}\n\n"
                "To enable multilingual support, configure a translation provider. "
                "See `.env.example` for instructions."
            )
        else:
            st.error(f"Analysis failed: {err}")

    result = st.session_state.get("multi_result")
    if result:
        st.markdown('<hr class="premium-divider">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Multilingual Classification Result</div>', unsafe_allow_html=True)
        render_verdict(result, multilingual=True)
        st.markdown('<div class="section-label">Pipeline Information</div>', unsafe_allow_html=True)
        st.caption(
            "TTL Pipeline: Translate → Tokenize → Label · "
            "Translation converts non-English input to English before inference. "
            "The DistilBERT model always processes English text."
        )


# ---------------------------------------------------------------------------
# Page: Video Comment Analysis
# ---------------------------------------------------------------------------


def render_video_analysis() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">📡</span> Video Comment Analysis
        </div>
        <div class="page-subtitle">
            Retrieve and classify comments from YouTube videos for toxicity patterns,
            category breakdowns, and moderation insights.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Platform info box
    with st.expander("ℹ Platform Support & API Requirements"):
        col_yt, col_ig = st.columns(2)
        with col_yt:
            st.markdown(
                """
                **YouTube** ✓ Supported
                - Uses YouTube Data API v3 (official)
                - Requires `YOUTUBE_API_KEY` in `.env`
                - Retrieves top-level comments (up to 500)
                - Respects disabled-comments and private video states
                """
            )
        with col_ig:
            st.markdown(
                """
                **Instagram** ⚠ Restricted
                - Requires approved Meta Business App
                - `instagram_manage_comments` permission needed
                - Not available without Meta App Review approval
                - Configure Meta credentials in `.env` to enable
                """
            )

    # URL input
    url = st.text_input(
        "Video URL",
        key="video_url_input",
        placeholder="https://www.youtube.com/watch?v=VIDEO_ID  or  https://www.instagram.com/p/POST_ID/",
        help="Paste a full YouTube or Instagram video URL.",
        max_chars=2048,
    )

    max_comments = st.slider(
        "Maximum comments to analyze",
        min_value=10,
        max_value=500,
        value=200,
        step=10,
        help="Higher values take longer. Each comment is classified individually.",
    )

    btn_col, clear_col, _ = st.columns([2, 1, 5])
    is_analyzing = st.session_state.get("video_analyzing", False)
    analyze_clicked = btn_col.button(
        "🔍  Analyze Video Comments",
        type="primary",
        disabled=not (url or "").strip() or is_analyzing,
        key="video_analyze_btn",
    )
    if clear_col.button("Clear", key="video_clear_btn"):
        st.session_state.pop("video_result", None)
        st.session_state.pop("video_analyzing", None)
        st.session_state.pop("video_error", None)
        if "video_url_input" in st.session_state:
            st.session_state["video_url_input"] = ""
        st.rerun()

    if analyze_clicked and url.strip():
        st.session_state["video_analyzing"] = True
        st.session_state.pop("video_result", None)
        st.session_state.pop("video_error", None)
        progress_placeholder = st.empty()
        with progress_placeholder:
            with st.spinner(f"Retrieving and analyzing up to {max_comments} comments… This may take a moment."):
                try:
                    result = call_video_analysis_api(url, max_comments)
                    st.session_state["video_result"] = result
                except (ValueError, RuntimeError) as exc:
                    st.session_state["video_error"] = str(exc)
        progress_placeholder.empty()
        st.session_state["video_analyzing"] = False
        st.rerun()

    if "video_error" in st.session_state:
        err = st.session_state["video_error"]
        st.error(f"**Analysis Failed:** {err}")
        if "YOUTUBE_API_KEY" in err:
            st.info(
                "**Setup required:** Add `YOUTUBE_API_KEY=<your key>` to your `.env` file.\n\n"
                "Get a free API key at: https://console.cloud.google.com/apis/library/youtube.googleapis.com"
            )

    report = st.session_state.get("video_result")
    if report:
        _render_video_report(report)


def _platform_badge(platform: str) -> str:
    if platform.lower() == "youtube":
        return '<span class="platform-badge platform-yt">▶ YouTube</span>'
    elif platform.lower() == "instagram":
        return '<span class="platform-badge platform-ig">◉ Instagram</span>'
    return f'<span class="platform-badge platform-yt">{platform.upper()}</span>'


def _render_video_report(report: dict[str, Any]) -> None:
    st.markdown('<hr class="premium-divider">', unsafe_allow_html=True)

    meta = report.get("metadata", {})
    r_status = report.get("retrieval_status", "unknown")
    r_error = report.get("retrieval_error")
    platform = meta.get("platform", "unknown")

    # Report header
    title = html.escape(str(meta.get("title") or "Unknown Title"))
    channel = html.escape(str(meta.get("channel") or "Unknown Channel"))
    pub = html.escape(str(meta.get("published_at", ""))[:10]) if meta.get("published_at") else ""
    safe_url = html.escape(str(meta.get("url", "")))

    st.markdown(
        f"""
        <div class="report-header">
            {_platform_badge(platform)}
            <div class="report-title">{title}</div>
            <div class="report-channel">
                {"Channel: " + channel if channel != "Unknown Channel" else ""}
                {("  ·  " + pub) if pub else ""}
            </div>
            <div style="font-size:0.75rem;color:#5c3a3a;margin-top:0.5rem;">
                {safe_url}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Retrieval issues
    if r_error:
        if r_status == "api_not_available":
            st.warning(f"**Platform limitation:** {r_error}")
        elif r_status in {"private", "not_found", "comments_disabled"}:
            st.warning(f"**Video issue:** {r_error}")
        elif r_status == "empty":
            st.info("No comments were retrieved. The video may have no public comments.")
        else:
            st.warning(f"**Retrieval note:** {r_error}")

    total_retrieved = int(report.get("total_retrieved", 0))
    total_analyzed = int(report.get("total_analyzed", 0))
    total_failed = int(report.get("total_failed", 0))
    toxic_count = int(report.get("toxic_count", 0))
    non_toxic_count = int(report.get("non_toxic_count", 0))
    toxicity_rate = float(report.get("toxicity_rate", 0.0))

    if total_retrieved == 0:
        st.info("No comments were retrieved or analyzed. Check video accessibility and API key configuration.")
        return

    # KPI metrics
    st.markdown('<div class="section-label">Analysis Summary</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Retrieved", f"{total_retrieved:,}")
    k2.metric("Analyzed", f"{total_analyzed:,}")
    k3.metric("Toxic", f"{toxic_count:,}")
    k4.metric("Non-Toxic", f"{non_toxic_count:,}")
    k5.metric("Toxicity Rate", f"{toxicity_rate*100:.1f}%")

    if total_failed > 0:
        st.caption(f"⚠ {total_failed} comment(s) could not be classified (skipped).")

    # Toxicity rate visual
    tox_col, cat_col = st.columns([1, 2])
    with tox_col:
        st.markdown(
            f"""
            <div class="card">
                <div class="card-header">◈ Toxicity Rate</div>
                <div class="tox-rate-display">
                    <div class="tox-rate-number" style="color:{'#ef4444' if toxicity_rate>=0.3 else '#d6c7c7'}">
                        {toxicity_rate*100:.1f}%
                    </div>
                    <div class="tox-rate-label">of analyzed comments</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_score_bar("Toxicity Proportion", toxicity_rate)

    with cat_col:
        st.markdown('<div class="card-header">◈ Category Breakdown</div>', unsafe_allow_html=True)
        cat_breakdown = report.get("category_breakdown", {})
        if any(cat_breakdown.values()) and total_analyzed > 0:
            for cat, count in cat_breakdown.items():
                label = cat.replace("_", " ").title()
                rate = count / total_analyzed if total_analyzed else 0.0
                pct_str = f"{rate*100:.1f}%"
                fill = "#dc2626" if rate >= 0.1 else "#2d1010"
                st.markdown(
                    f"""
                    <div class="cat-row">
                        <span class="cat-name">{label}</span>
                        <div class="cat-bar-wrap"><div class="cat-bar-inner" style="width:{pct_str};background:{fill}"></div></div>
                        <span class="cat-pct">{count}</span>
                        <span class="cat-pct" style="width:40px;">{pct_str}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No category flags detected.")

    # Top toxic comments
    top_toxic = report.get("top_toxic_comments", [])
    if top_toxic:
        st.markdown('<div class="section-label">Most Toxic Comments</div>', unsafe_allow_html=True)
        for i, r in enumerate(top_toxic, 1):
            score = float(r.get("toxicity_score", 0))
            action = r.get("moderation_action", "unknown")
            text = html.escape(str(r.get("text", "")))
            author = html.escape(str(r.get("author") or "Anonymous"))
            st.markdown(
                f"""
                <div class="comment-card toxic-card">
                    <div class="comment-card-text">{text[:300]}{"…" if len(text)>300 else ""}</div>
                    <div class="comment-card-meta">
                        <span>#{i}</span>
                        <span style="font-family:'JetBrains Mono',monospace;color:#ef4444;">Score: {score:.4f}</span>
                        <span>{_moderation_chip(action)}</span>
                        <span style="color:#5c3a3a;">— {author}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Toxic Comment Insights
    st.markdown('<div class="section-label">Toxic Comment Insights</div>', unsafe_allow_html=True)
    for insight in _generate_insights(report):
        st.markdown(f"**·** {insight}")

    # Moderation recommendations
    st.markdown('<div class="section-label">Moderation Recommendations</div>', unsafe_allow_html=True)
    recs = _generate_recommendations(report)
    for rec in recs:
        st.markdown(f"**·** {rec}")

    # Export Report Actions
    st.markdown('<div class="section-label">Export Analysis Report</div>', unsafe_allow_html=True)
    exp_col1, exp_col2, _ = st.columns([1, 1, 4])
    video_id_slug = meta.get("video_id") or "video"
    with exp_col1:
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name=f"toxiguard_{platform}_{video_id_slug}_report.json",
            mime="application/json",
            key="vid_export_json",
        )
    with exp_col2:
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow([
            "comment_id", "author", "text", "is_toxic", "toxicity_score",
            "moderation_action", "toxic", "severe_toxic", "obscene",
            "threat", "insult", "identity_hate", "error",
        ])
        for c in report.get("all_comments", []):
            cats = c.get("categories", {})
            writer.writerow([
                c.get("comment_id", ""),
                c.get("author") or "",
                c.get("text", ""),
                c.get("is_toxic", False),
                f"{float(c.get('toxicity_score', 0)):.4f}",
                c.get("moderation_action", ""),
                f"{float(cats.get('toxic', 0)):.4f}",
                f"{float(cats.get('severe_toxic', 0)):.4f}",
                f"{float(cats.get('obscene', 0)):.4f}",
                f"{float(cats.get('threat', 0)):.4f}",
                f"{float(cats.get('insult', 0)):.4f}",
                f"{float(cats.get('identity_hate', 0)):.4f}",
                c.get("error") or "",
            ])
        st.download_button(
            label="Download CSV Comments",
            data=csv_buf.getvalue(),
            file_name=f"toxiguard_{platform}_{video_id_slug}_comments.csv",
            mime="text/csv",
            key="vid_export_csv",
        )

    # Full comment table (paginated)
    all_comments = report.get("all_comments", [])
    if all_comments:
        st.markdown('<div class="section-label">All Analyzed Comments</div>', unsafe_allow_html=True)

        # Filter & Sort controls
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            filter_toxicity = st.selectbox(
                "Filter",
                ["All", "Toxic only", "Non-toxic only"],
                key="video_filter_tox",
            )
        with f_col2:
            filter_cat = st.selectbox(
                "Category",
                ["All categories"] + [c.replace("_", " ").title() for c in
                                       ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]],
                key="video_filter_cat",
            )
        with f_col3:
            sort_order = st.selectbox(
                "Sort by",
                ["Highest score", "Lowest score"],
                key="video_sort_order",
            )
        with f_col4:
            search_term = st.text_input("Search comments", key="video_search", placeholder="Search…")

        # Apply filters
        filtered = all_comments
        if filter_toxicity == "Toxic only":
            filtered = [c for c in filtered if c.get("is_toxic")]
        elif filter_toxicity == "Non-toxic only":
            filtered = [c for c in filtered if not c.get("is_toxic")]
        if filter_cat != "All categories":
            cat_key = filter_cat.lower().replace(" ", "_")
            filtered = [c for c in filtered if float(c.get("categories", {}).get(cat_key, 0)) >= 0.5]
        if search_term.strip():
            term = search_term.strip().lower()
            filtered = [c for c in filtered if term in str(c.get("text", "")).lower()]

        # Sort by toxicity score
        filtered = sorted(
            filtered,
            key=lambda x: float(x.get("toxicity_score", 0)),
            reverse=(sort_order == "Highest score"),
        )

        st.caption(f"Showing {len(filtered):,} of {len(all_comments):,} comments.")

        # Paginate
        page_size = 25
        total_pages = max(1, math.ceil(len(filtered) / page_size))
        page = st.session_state.get("video_comment_page", 0)
        page = min(page, total_pages - 1)

        page_comments = filtered[page * page_size: (page + 1) * page_size]
        for c in page_comments:
            is_toxic = c.get("is_toxic", False)
            score = float(c.get("toxicity_score", 0))
            raw_text = str(c.get("text", ""))
            text = html.escape(raw_text[:250]) + ("…" if len(raw_text) > 250 else "")
            author = html.escape(str(c.get("author") or "Anonymous"))
            action = c.get("moderation_action", "unknown")
            card_cls = "toxic-card" if is_toxic else ""
            st.markdown(
                f"""
                <div class="comment-card {card_cls}">
                    <div class="comment-card-text">{text}</div>
                    <div class="comment-card-meta">
                        <span style="font-family:'JetBrains Mono',monospace;color:{'#ef4444' if is_toxic else '#b59d9d'};">
                            Score: {score:.4f}
                        </span>
                        {_moderation_chip(action)}
                        <span>— {author}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Pagination buttons
        p_col_prev, p_col_info, p_col_next = st.columns([1, 2, 1])
        with p_col_prev:
            if st.button("◀ Previous", disabled=page == 0, key="vid_prev"):
                st.session_state["video_comment_page"] = max(0, page - 1)
                st.rerun()
        with p_col_info:
            st.caption(f"Page {page + 1} of {total_pages}")
        with p_col_next:
            if st.button("Next ▶", disabled=page >= total_pages - 1, key="vid_next"):
                st.session_state["video_comment_page"] = min(total_pages - 1, page + 1)
                st.rerun()

    gen_at = report.get("generated_at", "")[:19].replace("T", " ")
    st.caption(f"Report generated at {gen_at} UTC · Model: DistilBERT (exp_v1_tuned) · {total_analyzed:,} comments classified")


def _generate_insights(report: dict[str, Any]) -> list[str]:
    total_analyzed = int(report.get("total_analyzed", 0))
    toxic_count = int(report.get("toxic_count", 0))
    toxicity_rate = float(report.get("toxicity_rate", 0.0))
    cat_breakdown = report.get("category_breakdown", {})
    all_comments = report.get("all_comments", [])

    if total_analyzed == 0:
        return ["Insufficient analyzed comments to derive toxicity insights."]

    insights: list[str] = []
    if toxic_count == 0:
        insights.append("All analyzed comments scored below the 0.50 toxicity threshold.")
    else:
        non_zero = [(k.replace("_", " ").title(), int(v)) for k, v in cat_breakdown.items() if int(v) > 0]
        non_zero.sort(key=lambda pair: pair[1], reverse=True)
        if non_zero:
            top_themes = ", ".join(f"{name} ({cnt})" for name, cnt in non_zero[:3])
            insights.append(f"**Dominant toxicity themes:** {top_themes}.")

        high_sev = sum(
            1 for c in all_comments
            if c.get("error") is None and float(c.get("toxicity_score", 0.0)) >= 0.75
        )
        mod_sev = sum(
            1 for c in all_comments
            if c.get("error") is None and 0.5 <= float(c.get("toxicity_score", 0.0)) < 0.75
        )
        insights.append(
            f"**Severity profile:** {high_sev} high-severity (≥0.75, hide & flag) and "
            f"{mod_sev} moderate-severity (0.50–0.74, flag) comment(s)."
        )

        # Aggregated repeated-word patterns across toxic comments (min length 4, no PII)
        import re
        from collections import Counter
        stopwords = {
            "that", "this", "with", "from", "your", "have", "what", "when", "where",
            "they", "them", "their", "there", "about", "would", "could", "should",
            "just", "like", "very", "more", "some", "into", "only", "then", "than",
            "were", "been", "being", "will", "here", "make", "know", "even", "such",
        }
        tokens: Counter[str] = Counter()
        for c in all_comments:
            if c.get("is_toxic") and c.get("error") is None:
                words = set(re.findall(r"\b[a-zA-Z]{4,}\b", str(c.get("text", "")).lower()))
                for w in words:
                    if w not in stopwords:
                        tokens[w] += 1
        repeated = [(w, cnt) for w, cnt in tokens.most_common(5) if cnt >= 2]
        if repeated:
            terms_str = ", ".join(f"`{w}` ({cnt}×)" for w, cnt in repeated)
            insights.append(f"**Repeated terms in flagged comments:** {terms_str}.")

    profile = (
        "Elevated toxicity" if toxicity_rate >= 0.30
        else ("Moderate toxicity" if toxicity_rate >= 0.10 else "Low toxicity")
    )
    insights.append(
        f"**Overall comment section profile:** {profile} — "
        f"{toxic_count:,} toxic and {int(report.get('non_toxic_count', 0)):,} non-toxic out of {total_analyzed:,} analyzed."
    )
    return insights


def _generate_recommendations(report: dict[str, Any]) -> list[str]:
    toxic_count = int(report.get("toxic_count", 0))
    total_analyzed = int(report.get("total_analyzed", 0))
    toxicity_rate = float(report.get("toxicity_rate", 0.0))
    cat = report.get("category_breakdown", {})
    recs = []

    if total_analyzed == 0:
        recs.append("No comments were analyzed. Verify the video URL and API key configuration.")
        return recs

    if toxicity_rate >= 0.5:
        recs.append(
            "**High toxicity detected** — over half of comments contain toxic content. "
            "Consider enabling comment moderation or restricting comments on this video."
        )
    elif toxicity_rate >= 0.2:
        recs.append(
            "**Moderate toxicity level** — a significant portion of comments are flagged. "
            "Review flagged comments and apply platform moderation tools."
        )
    elif toxicity_rate > 0:
        recs.append(
            "**Low toxicity level** — a small number of comments are flagged. "
            "Review the flagged items individually."
        )
    else:
        recs.append("**Clean comment section** — no toxic content was detected among analyzed comments.")

    if int(cat.get("threat", 0)) > 0:
        recs.append(
            f"**Threats detected** ({cat['threat']} comment(s)) — threat-related content should be prioritized "
            "for review. Report serious threats through the platform's native reporting tools."
        )
    if int(cat.get("severe_toxic", 0)) > 0:
        recs.append(
            f"**Severe toxicity** ({cat['severe_toxic']} comment(s)) — severely toxic comments "
            "should be reviewed and removed using the platform's moderation dashboard."
        )
    if int(cat.get("identity_hate", 0)) > 0:
        recs.append(
            f"**Identity-based hate** ({cat['identity_hate']} comment(s)) — identity-hate content "
            "may violate platform community guidelines. Report through official channels."
        )

    if toxicity_rate >= 0.1:
        recs.append(
            "Enable automated comment filters for future uploads. "
            "Review and update your channel's comment moderation policy."
        )

    recs.append(
        "These recommendations are based on ML classification results. "
        "Always verify flagged content manually before taking moderation actions. "
        "Do not use automated tools to delete or report comments without human review."
    )
    return recs


# ---------------------------------------------------------------------------
# Page: Classification History
# ---------------------------------------------------------------------------


def render_history() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">📋</span> Classification History
        </div>
        <div class="page-subtitle">
            Searchable, paginated log of all saved predictions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    page_size = 20
    offset = int(st.session_state.get("history_offset", 0))

    # Filter bar
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        query = st.text_input("Search comments", key="history_search", placeholder="Search…")
    with fc2:
        status_map = {"All statuses": "all", "Allow": "allow", "Flag": "flag", "Hide and flag": "hide_and_flag"}
        selected_status = st.selectbox("Moderation status", list(status_map), key="history_status_sel")
    with fc3:
        sort_by = st.selectbox(
            "Sort by",
            ["newest", "oldest", "score_high", "score_low"],
            format_func=lambda v: {"newest": "Newest first", "oldest": "Oldest first",
                                   "score_high": "Highest score", "score_low": "Lowest score"}[v],
            key="history_sort_sel",
        )

    offset = int(st.session_state.get("history_offset", 0))
    try:
        data = call_analytics_api(
            limit=page_size,
            offset=offset,
            search=query,
            moderation_status=status_map[selected_status],
            sort_by=sort_by,
        )
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
        return

    rows = data.get("recent_activity", [])
    filtered = int(data.get("filtered_comments", 0))
    start = offset + 1 if rows else 0
    end = offset + len(rows)
    st.caption(f"Showing {start}–{end} of {filtered:,} matching saved classifications")

    if not rows:
        st.info("No saved classifications match the current filters.")
        return

    for row in rows:
        score = float(row.get("toxicity_score", 0))
        action = row.get("moderation_status", "unknown")
        lang = row.get("language_code") or "en"
        created = str(row.get("created_at", ""))[:19].replace("T", " ")
        comment_text = str(row.get("comment_text", ""))

        is_toxic = score >= 0.5
        chip_html = _moderation_chip(action)

        with st.expander(
            f"Record #{row.get('id')} · {created} · {action.replace('_', ' ').title()} · Score {score:.4f}"
        ):
            st.markdown(
                f'<div class="comment-preview">{html.escape(comment_text[:500])}{"…" if len(comment_text)>500 else ""}</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Toxicity Score", f"{score:.4f}")
            m2.metric("Language", lang.upper())
            m3.metric("Status", action.replace("_", " ").title())

            cats = row.get("categories", {})
            if cats:
                try:
                    normalized = normalize_categories(cats)
                    render_category_probabilities(normalized)
                except ValueError:
                    st.caption("Category data unavailable.")

    # Pagination
    prev_col, next_col = st.columns(2)
    with prev_col:
        if st.button("◀ Previous", disabled=offset == 0, key="hist_prev"):
            st.session_state["history_offset"] = max(0, offset - page_size)
            st.rerun()
    with next_col:
        if st.button("Next ▶", disabled=(offset + page_size) >= filtered, key="hist_next"):
            st.session_state["history_offset"] = offset + page_size
            st.rerun()


# ---------------------------------------------------------------------------
# Page: Model Information
# ---------------------------------------------------------------------------


def render_model_information() -> None:
    st.markdown(
        """
        <div class="page-title">
            <span class="title-icon">⚙</span> Model & System Information
        </div>
        <div class="page-subtitle">
            Architecture, capabilities, and configuration reference.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Classification Model")
    st.markdown(
        """
        | Property | Value |
        |---|---|
        | **Architecture** | DistilBERT (Sequence Classifier) |
        | **Checkpoint** | `exp_v1_tuned` (fine-tuned on Jigsaw Toxic Comment dataset) |
        | **Output** | Six independent sigmoid activations |
        | **Decision threshold** | 0.5 per category |
        | **Toxicity score** | `max(category probabilities)` |
        | **Input max length** | 512 tokens |
        """
    )

    st.markdown("### Toxicity Labels")
    for label in LABELS:
        desc = {
            "toxic": "General toxic or harmful content",
            "severe_toxic": "Very severe or extreme toxic content",
            "obscene": "Profane, obscene, or vulgar language",
            "threat": "Explicit or implicit threats of violence",
            "insult": "Insults or personal attacks",
            "identity_hate": "Hate speech targeting identity groups",
        }.get(label, "")
        st.markdown(f"- **{label.replace('_',' ').title()}** — {desc}")

    st.markdown("### Multilingual Pipeline (TTL)")
    st.markdown(
        """
        **Translate → Tokenize → Label**

        1. **Detect** source language (langdetect + script heuristics)
        2. **Translate** to English via configured provider
        3. **Tokenize** with DistilBERT tokenizer
        4. **Classify** with the fine-tuned model
        5. **Return** result with full translation metadata

        Supported providers: `libretranslate`, `google` (compatible), `mock` (testing), `none`
        """
    )

    st.markdown("### Video Analysis")
    st.markdown(
        """
        - **YouTube**: YouTube Data API v3 — requires `YOUTUBE_API_KEY`
        - **Instagram**: Requires approved Meta Business App with `instagram_manage_comments` permission
        - Comments are classified individually using the same DistilBERT model
        - Aggregate statistics are computed from actual classification results
        """
    )

    st.warning(
        "**Experimental model:** This checkpoint is experimental and was trained for research purposes. "
        "Classification results should be verified by a human moderator before taking any moderation actions. "
        "No evaluation metrics are displayed because this repository does not include a verified evaluation report artifact."
    )

    st.markdown("### Configuration Reference")
    st.code(
        """# .env — Backend configuration
DATABASE_URL=sqlite:///./toxicity.db
API_HOST=0.0.0.0
API_PORT=8000
API_KEY=                        # Leave empty to disable authentication
MODEL_PATH=models/distilbert_experiments/exp_v1_tuned
TOKENIZER_PATH=models/distilbert_experiments/exp_v1_tuned

# Translation (for Multilingual Analysis)
TRANSLATION_PROVIDER=libretranslate   # none | mock | libretranslate | google
TRANSLATION_API_URL=http://localhost:5000
TRANSLATION_API_KEY=                  # Optional
SUPPORTED_LANGUAGES=en,hi,te,ta,kn,ml,bn,es,fr

# Video Analysis (for YouTube)
YOUTUBE_API_KEY=                      # Required for YouTube comment analysis
""",
        language="ini",
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-header">
                <div class="brand-logo">ToxiGuard</div>
                <div class="brand-tagline">Toxic Comment Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pages = [
            "Dashboard",
            "Single Comment Analysis",
            "Multilingual Analysis",
            "Video Comment Analysis",
            "Classification History",
            "Model Information",
        ]

        PAGE_ICONS = {
            "Dashboard": "◈",
            "Single Comment Analysis": "🔬",
            "Multilingual Analysis": "🌐",
            "Video Comment Analysis": "📡",
            "Classification History": "📋",
            "Model Information": "⚙",
        }

        current = st.session_state.get("active_page", "Dashboard")
        if current not in pages:
            current = "Dashboard"

        page = st.radio(
            "nav",
            pages,
            index=pages.index(current),
            label_visibility="collapsed",
            format_func=lambda p: f"{PAGE_ICONS.get(p,'')}  {p}",
        )
        st.session_state["active_page"] = page
        st.markdown('<hr class="premium-divider">', unsafe_allow_html=True)

        # Status indicators
        bst = backend_status()
        tst = translation_status()

        dot_cls = "ok" if bst.get("ok") else "error"
        t_cls = "ok" if tst.get("status") == "ready" else ("warn" if tst.get("status") == "test_only" else "error")

        st.markdown(
            f"""
            <div class="status-row">
                <div class="status-dot {dot_cls}"></div>
                <span>API: {bst.get('label','Unavailable')}</span>
            </div>
            <div class="status-row">
                <div class="status-dot {t_cls}"></div>
                <span>Translation: {tst.get('status','unavailable')}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f"Backend · {API_URL}")

    return page


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="ToxiGuard — Toxic Comment Intelligence",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(PREMIUM_CSS, unsafe_allow_html=True)

    page = render_sidebar()

    if page == "Dashboard":
        render_dashboard()
    elif page == "Single Comment Analysis":
        render_single_analysis()
    elif page == "Multilingual Analysis":
        render_multilingual_analysis()
    elif page == "Video Comment Analysis":
        render_video_analysis()
    elif page == "Classification History":
        render_history()
    elif page == "Model Information":
        render_model_information()

    st.markdown(
        """
        <div style="margin-top:3rem;padding-top:1rem;border-top:1px solid #1f0808;
                    display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;
                    font-size:0.75rem;color:#5c3a3a;">
            <span>◈ <strong style="color:#991b1b;">TOXIGUARD</strong> · AI Moderation &amp; Toxicity Intelligence</span>
            <span>DistilBERT 6-Label Classifier · TTL Multilingual · Video Comment Analysis</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
