"""
CLASSiFY — Video Comment Toxicity PDF Report Generator
======================================================
Generates a clean, multi-section, print-ready PDF report from a completed,
backend-validated video comment analysis payload.
"""

from __future__ import annotations

import io
import os
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from threading import RLock
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import LABELS

# ---------------------------------------------------------------------------
# Font Registration (Unicode-safe DejaVuSans when present on Linux)
# ---------------------------------------------------------------------------

_FONT_REGULAR = "Helvetica"
_FONT_BOLD = "Helvetica-Bold"
_FONT_MONO = "Courier"

_DEJAVU_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_DEJAVU_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

if os.path.isfile(_DEJAVU_REGULAR) and os.path.isfile(_DEJAVU_BOLD):
    try:
        if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("DejaVuSans", _DEJAVU_REGULAR))
        if "DejaVuSans-Bold" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", _DEJAVU_BOLD))
        _FONT_REGULAR = "DejaVuSans"
        _FONT_BOLD = "DejaVuSans-Bold"
        if os.path.isfile(_DEJAVU_MONO):
            if "DejaVuSansMono" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DejaVuSansMono", _DEJAVU_MONO))
            _FONT_MONO = "DejaVuSansMono"
    except Exception:
        _FONT_REGULAR = "Helvetica"
        _FONT_BOLD = "Helvetica-Bold"
        _FONT_MONO = "Courier"

_SCRIPT_FONT_PATHS = {
    "devanagari": "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "telugu": "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
    "tamil": "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
    "kannada": "/usr/share/fonts/truetype/noto/NotoSansKannada-Regular.ttf",
    "malayalam": "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
    "bengali": "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
}
_REGISTERED_SCRIPT_FONTS: dict[str, str] = {}
for _script, _path in _SCRIPT_FONT_PATHS.items():
    if os.path.isfile(_path):
        _fname = f"NotoSans_{_script}"
        try:
            if _fname not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(_fname, _path))
            _REGISTERED_SCRIPT_FONTS[_script] = _fname
        except Exception:
            pass


def _char_script(cp: int) -> str | None:
    if 0x0900 <= cp <= 0x097F and "devanagari" in _REGISTERED_SCRIPT_FONTS:
        return "devanagari"
    if 0x0C00 <= cp <= 0x0C7F and "telugu" in _REGISTERED_SCRIPT_FONTS:
        return "telugu"
    if 0x0B80 <= cp <= 0x0BFF and "tamil" in _REGISTERED_SCRIPT_FONTS:
        return "tamil"
    if 0x0C80 <= cp <= 0x0CFF and "kannada" in _REGISTERED_SCRIPT_FONTS:
        return "kannada"
    if 0x0D00 <= cp <= 0x0D7F and "malayalam" in _REGISTERED_SCRIPT_FONTS:
        return "malayalam"
    if 0x0980 <= cp <= 0x09FF and "bengali" in _REGISTERED_SCRIPT_FONTS:
        return "bengali"
    return None


def _safe_multilingual_markup(value: Any, max_len: int | None = None) -> str:
    """Escape text for ReportLab Paragraph and wrap Indic runs in NotoSans <font> tags."""
    text = "" if value is None else str(value)
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 1] + "…"
    if not text:
        return ""
    parts: list[str] = []
    cur_script: str | None = _char_script(ord(text[0]))
    buf: list[str] = []
    for ch in text:
        sc = _char_script(ord(ch))
        if sc != cur_script:
            chunk = escape("".join(buf)).replace("\n", "<br/>")
            if cur_script:
                parts.append(f'<font name="{_REGISTERED_SCRIPT_FONTS[cur_script]}">{chunk}</font>')
            else:
                parts.append(chunk)
            buf = [ch]
            cur_script = sc
        else:
            buf.append(ch)
    if buf:
        chunk = escape("".join(buf)).replace("\n", "<br/>")
        if cur_script:
            parts.append(f'<font name="{_REGISTERED_SCRIPT_FONTS[cur_script]}">{chunk}</font>')
        else:
            parts.append(chunk)
    return "".join(parts)


# ---------------------------------------------------------------------------
# Color Palette (White document, Black typography, Semantic accents)
# ---------------------------------------------------------------------------

COLOR_BLACK = colors.HexColor("#111111")
COLOR_MUTED = colors.HexColor("#555555")
COLOR_LIGHT_GRAY = colors.HexColor("#F4F4F5")
COLOR_BORDER = colors.HexColor("#D4D4D8")
COLOR_RED = colors.HexColor("#DC2626")
COLOR_DARK_RED = colors.HexColor("#991B1B")
COLOR_GREEN = colors.HexColor("#16A34A")
COLOR_ORANGE = colors.HexColor("#EA580C")


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _safe(value: Any, max_len: int | None = None) -> str:
    text = "" if value is None else str(value)
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return escape(text).replace("\n", "<br/>")


def _format_label(label: str) -> str:
    return label.replace("_", " ").title()


def _moderation_guidance(comment: dict[str, Any]) -> tuple[str, str]:
    """
    Derive (risk_level, recommendation) strictly from existing backend
    classification fields without inventing new ML predictions.
    """
    score = float(comment.get("toxicity_score", 0.0) or 0.0)
    action = str(comment.get("moderation_action", "allow"))
    cats = comment.get("categories") or {}
    has_threat = float(cats.get("threat", 0.0) or 0.0) >= 0.5
    has_severe = float(cats.get("severe_toxic", 0.0) or 0.0) >= 0.5

    if has_threat:
        return "Critical", "Escalate"
    if has_severe or action == "hide_and_flag" or score >= 0.75:
        return "High", "Consider removal"
    if action == "flag" or comment.get("is_toxic"):
        return "Moderate", "Priority review" if score >= 0.5 else "Review"
    return "Low", "No immediate action"


def _is_classified_comment(c: dict[str, Any]) -> bool:
    return (
        not c.get("error")
        and c.get("status", "classified") == "classified"
        and c.get("toxicity_score") is not None
    )


def _flagged_comments(all_comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flagged = [
        c
        for c in all_comments
        if _is_classified_comment(c)
        and (
            bool(c.get("is_toxic"))
            or str(c.get("moderation_action", "")) in {"flag", "hide_and_flag"}
        )
    ]
    return sorted(flagged, key=lambda c: float(c.get("toxicity_score") or 0.0), reverse=True)


def _build_bar_chart(
    title: str,
    labels: list[str],
    values: list[int],
    bar_colors: list[Any],
    width: float = 460,
    height: float = 155,
) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(
        String(
            0,
            height - 14,
            title,
            fontName=_FONT_BOLD,
            fontSize=10,
            fillColor=COLOR_BLACK,
        )
    )
    chart = VerticalBarChart()
    chart.x = 32
    chart.y = 26
    chart.width = width - 48
    chart.height = height - 52
    chart.data = [values]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = _FONT_REGULAR
    chart.categoryAxis.labels.fontSize = 7.5
    chart.categoryAxis.labels.fillColor = COLOR_MUTED
    chart.valueAxis.valueMin = 0
    max_val = max(values) if values else 1
    chart.valueAxis.valueMax = max(1, int(max_val * 1.2) + 1)
    chart.valueAxis.labels.fontName = _FONT_REGULAR
    chart.valueAxis.labels.fontSize = 7.5
    chart.valueAxis.labels.fillColor = COLOR_MUTED
    chart.bars[0].strokeColor = None
    for idx, col in enumerate(bar_colors):
        chart.bars[(0, idx)].fillColor = col
    drawing.add(chart)
    return drawing


# ---------------------------------------------------------------------------
# Page Header / Footer Canvas Callback
# ---------------------------------------------------------------------------


def _draw_page_chrome(canvas, doc, generated_at: str) -> None:
    page_num = canvas.getPageNumber()
    if page_num == 1:
        return
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(COLOR_BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(18 * mm, h - 15 * mm, w - 18 * mm, h - 15 * mm)
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)

    canvas.setFont(_FONT_BOLD, 8)
    canvas.setFillColor(COLOR_BLACK)
    canvas.drawString(18 * mm, h - 12 * mm, "CLASSiFY — Video Comment Toxicity Analysis Report")

    canvas.setFont(_FONT_REGULAR, 7.5)
    canvas.setFillColor(COLOR_MUTED)
    canvas.drawRightString(w - 18 * mm, h - 12 * mm, f"Generated: {generated_at[:19].replace('T', ' ')} UTC")
    canvas.drawString(18 * mm, 9.5 * mm, "AI-assisted moderation report · Human review required before enforcement.")
    canvas.drawRightString(w - 18 * mm, 9.5 * mm, f"Page {page_num}")
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Main PDF Builder
# ---------------------------------------------------------------------------


def build_video_analysis_pdf(report: dict[str, Any]) -> bytes:
    """
    Build a multi-section PDF report from a completed VideoAnalyzeResponse dict.
    Returns raw PDF bytes.
    """
    if not isinstance(report, dict) or "metadata" not in report:
        raise ValueError("Invalid video analysis report payload.")

    meta = report.get("metadata") or {}
    platform = str(meta.get("platform") or "unknown").title()
    video_title = meta.get("title") or "Unavailable"
    video_url = meta.get("url") or "Unavailable"
    channel = meta.get("channel") or "Unavailable"
    analysis_ts = str(report.get("generated_at") or datetime.now(timezone.utc).isoformat())
    pdf_generated_at = datetime.now(timezone.utc).isoformat()

    total_retrieved = int(report.get("total_retrieved", 0) or 0)
    total_analyzed = int(report.get("total_analyzed", 0) or 0)
    total_failed = int(report.get("total_failed", 0) or 0)
    toxic_count = int(report.get("toxic_count", 0) or 0)
    non_toxic_count = int(report.get("non_toxic_count", 0) or 0)
    toxicity_rate = float(report.get("toxicity_rate", 0.0) or 0.0)
    category_breakdown = report.get("category_breakdown") or {}
    all_comments: list[dict[str, Any]] = list(report.get("all_comments") or [])
    flagged = _flagged_comments(all_comments)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="CLASSiFY Video Comment Toxicity Analysis Report",
        author="CLASSiFY",
    )

    styles = getSampleStyleSheet()
    s_brand = ParagraphStyle(
        "Brand",
        parent=styles["Normal"],
        fontName=_FONT_BOLD,
        fontSize=24,
        leading=28,
        textColor=COLOR_BLACK,
    )
    s_cover_title = ParagraphStyle(
        "CoverTitle",
        parent=styles["Title"],
        fontName=_FONT_BOLD,
        fontSize=20,
        leading=25,
        alignment=TA_LEFT,
        textColor=COLOR_BLACK,
        spaceAfter=10,
    )
    s_h1 = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName=_FONT_BOLD,
        fontSize=13,
        leading=17,
        textColor=COLOR_BLACK,
        spaceBefore=10,
        spaceAfter=6,
    )
    s_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName=_FONT_REGULAR,
        fontSize=9,
        leading=13,
        textColor=COLOR_BLACK,
    )
    s_muted = ParagraphStyle(
        "Muted",
        parent=styles["Normal"],
        fontName=_FONT_REGULAR,
        fontSize=8.5,
        leading=12,
        textColor=COLOR_MUTED,
    )
    s_cell = ParagraphStyle(
        "Cell",
        parent=styles["Normal"],
        fontName=_FONT_REGULAR,
        fontSize=7.8,
        leading=10.5,
        textColor=COLOR_BLACK,
    )
    s_cell_bold = ParagraphStyle(
        "CellBold",
        parent=s_cell,
        fontName=_FONT_BOLD,
    )
    s_th = ParagraphStyle(
        "TableHeader",
        parent=s_cell_bold,
        textColor=colors.white,
    )

    story: list[Any] = []

    # ── Section 1: Cover Page ──────────────────────────────────────────────
    story.append(Spacer(1, 14 * mm))
    story.append(
        Paragraph(
            '<font color="#16A34A">CLASSi</font><font color="#DC2626">FY</font>',
            s_brand,
        )
    )
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Video Comment Toxicity Analysis Report", s_cover_title))
    story.append(
        Paragraph(
            "Automated multi-label toxicity assessment, flagged comment documentation, and AI-assisted moderation guidance.",
            s_muted,
        )
    )
    story.append(Spacer(1, 10 * mm))

    cover_rows = [
        [Paragraph("<b>Platform</b>", s_cell_bold), Paragraph(_safe(platform), s_cell)],
        [Paragraph("<b>Video Title</b>", s_cell_bold), Paragraph(_safe(video_title, 180), s_cell)],
        [Paragraph("<b>Creator / Channel</b>", s_cell_bold), Paragraph(_safe(channel, 120), s_cell)],
        [Paragraph("<b>Video URL</b>", s_cell_bold), Paragraph(_safe(video_url, 220), s_cell)],
        [Paragraph("<b>Retrieval Status</b>", s_cell_bold), Paragraph(_safe(report.get("retrieval_status", "unknown")), s_cell)],
        [Paragraph("<b>Analysis Timestamp</b>", s_cell_bold), Paragraph(_safe(analysis_ts[:19].replace("T", " ") + " UTC"), s_cell)],
        [Paragraph("<b>Report Generated</b>", s_cell_bold), Paragraph(_safe(pdf_generated_at[:19].replace("T", " ") + " UTC"), s_cell)],
    ]
    cover_table = Table(cover_rows, colWidths=[45 * mm, 128 * mm])
    cover_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), COLOR_LIGHT_GRAY),
                ("BOX", (0, 0), (-1, -1), 0.75, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, COLOR_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(cover_table)
    story.append(Spacer(1, 10 * mm))
    story.append(
        Paragraph(
            f"<b>Summary:</b> Out of <b>{total_retrieved}</b> retrieved comment(s), <b>{total_analyzed}</b> were "
            f"successfully analyzed by the DistilBERT 6-label model. <b>{toxic_count}</b> comment(s) "
            f"(<b>{toxicity_rate * 100:.1f}%</b>) were classified as toxic and <b>{len(flagged)}</b> comment(s) "
            f"were flagged for moderation review.",
            s_body,
        )
    )
    story.append(PageBreak())

    # ── Section 2: Executive Summary ───────────────────────────────────────
    story.append(Paragraph("2. Executive Summary", s_h1))
    skipped_count = int(report.get("skipped_count") or 0)
    rate_display = f"{toxicity_rate * 100:.1f}%" if total_analyzed > 0 else "N/A (0 analyzed)"
    summary_rows = [
        [Paragraph("<b>Metric</b>", s_th), Paragraph("<b>Value</b>", s_th), Paragraph("<b>Notes</b>", s_th)],
        [Paragraph("Total Comments Retrieved", s_cell), Paragraph(str(total_retrieved), s_cell_bold), Paragraph("Fetched via authorized platform API", s_cell)],
        [Paragraph("Successfully Analyzed", s_cell), Paragraph(str(total_analyzed), s_cell_bold), Paragraph("Processed by DistilBERT classifier", s_cell)],
        [Paragraph("Toxic Comments", s_cell), Paragraph(f'<font color="#DC2626"><b>{toxic_count}</b></font>', s_cell), Paragraph("Peak probability ≥ 0.50", s_cell)],
        [Paragraph("Non-Toxic Comments", s_cell), Paragraph(f'<font color="#16A34A"><b>{non_toxic_count}</b></font>', s_cell), Paragraph("All categories < 0.50", s_cell)],
        [Paragraph("Overall Toxicity Rate", s_cell), Paragraph(f"<b>{rate_display}</b>", s_cell), Paragraph("Toxic / Successfully Analyzed", s_cell)],
        [Paragraph("Flagged for Moderation Review", s_cell), Paragraph(f'<font color="#EA580C"><b>{len(flagged)}</b></font>', s_cell), Paragraph("Action = flag or hide_and_flag, or toxic", s_cell)],
        [Paragraph("Skipped (Non-Linguistic / Empty)", s_cell), Paragraph(str(skipped_count), s_cell_bold), Paragraph("Empty, emoji-only, or URL/symbol-only", s_cell)],
        [Paragraph("Failed / Unsupported Comments", s_cell), Paragraph(str(total_failed), s_cell_bold), Paragraph("Translation failure, unsupported language, or error", s_cell)],
    ]
    summary_table = Table(summary_rows, colWidths=[58 * mm, 30 * mm, 85 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_BLACK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_LIGHT_GRAY]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 6 * mm))

    # ── Section 3: Toxicity Analysis ───────────────────────────────────────
    story.append(Paragraph("3. Toxicity Analysis &amp; Category Distribution", s_h1))
    story.append(
        Paragraph(
            "Because the DistilBERT classifier outputs six independent sigmoid probabilities, a single comment may "
            "trigger multiple toxicity categories simultaneously (threshold ≥ 0.50).",
            s_muted,
        )
    )
    story.append(Spacer(1, 3 * mm))

    cat_rows = [[Paragraph("<b>Category</b>", s_th), Paragraph("<b>Count</b>", s_th), Paragraph("<b>% of Analyzed</b>", s_th)]]
    cat_vals: list[int] = []
    for label in LABELS:
        cnt = int(category_breakdown.get(label, 0) or 0)
        cat_vals.append(cnt)
        pct = (cnt / total_analyzed * 100.0) if total_analyzed else 0.0
        cat_rows.append(
            [
                Paragraph(_format_label(label), s_cell),
                Paragraph(str(cnt), s_cell_bold),
                Paragraph(f"{pct:.1f}%", s_cell),
            ]
        )
    cat_table = Table(cat_rows, colWidths=[75 * mm, 45 * mm, 53 * mm])
    cat_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_BLACK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_LIGHT_GRAY]),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(cat_table)
    story.append(Spacer(1, 5 * mm))

    # Charts (Vector Drawings)
    if total_analyzed > 0:
        story.append(
            _build_bar_chart(
                "Toxic vs. Non-Toxic Comments",
                ["Toxic", "Non-Toxic"],
                [toxic_count, non_toxic_count],
                [COLOR_RED, COLOR_GREEN],
                width=460,
                height=135,
            )
        )
        story.append(Spacer(1, 4 * mm))
        story.append(
            _build_bar_chart(
                "Category Breakdown (Comments Flagged per Label)",
                [_format_label(l) for l in LABELS],
                cat_vals,
                [COLOR_RED, COLOR_DARK_RED, COLOR_ORANGE, COLOR_ORANGE, COLOR_RED, COLOR_DARK_RED],
                width=460,
                height=140,
            )
        )
        classified_comments = [c for c in all_comments if _is_classified_comment(c)]
        allow_cnt = sum(1 for c in classified_comments if float(c.get("toxicity_score", 0)) < 0.3)
        flag_cnt = sum(1 for c in classified_comments if 0.3 <= float(c.get("toxicity_score", 0)) < 0.75)
        hide_cnt = sum(1 for c in classified_comments if float(c.get("toxicity_score", 0)) >= 0.75)
        story.append(Spacer(1, 4 * mm))
        story.append(
            _build_bar_chart(
                "Score Severity Distribution",
                ["Allow (<0.30)", "Caution (0.30-0.74)", "High (>=0.75)"],
                [allow_cnt, flag_cnt, hide_cnt],
                [COLOR_GREEN, COLOR_ORANGE, COLOR_RED],
                width=460,
                height=135,
            )
        )

    # ── Section 4: Flagged Toxic Comments (Top Highlights) ─────────────────
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("4. Flagged Toxic Comments (Priority Highlights)", s_h1))
    if not flagged:
        story.append(Paragraph("No comments were flagged for moderation review in this analysis.", s_body))
    else:
        highlights = flagged[:5]
        for idx, c in enumerate(highlights, 1):
            risk, rec = _moderation_guidance(c)
            cats = c.get("categories") or {}
            detected_cats = ", ".join(_format_label(l) for l in LABELS if float(cats.get(l, 0)) >= 0.5) or "Borderline score"
            verdict_str = "Toxic" if c.get("is_toxic") else "Borderline / Caution"
            block_rows = [
                [
                    Paragraph(
                        f"<b>#{idx} · Risk: {_safe(risk)} · Recommendation: {_safe(rec)}</b>",
                        s_cell_bold,
                    ),
                    Paragraph(
                        f"<b>Score: {float(c.get('toxicity_score', 0)):.4f}</b> ({_safe(verdict_str)})",
                        ParagraphStyle("RightCell", parent=s_cell_bold, alignment=TA_RIGHT),
                    ),
                ],
                [
                    Paragraph(
                        f"<b>Comment ID:</b> {_safe(c.get('comment_id') or 'N/A')}  |  "
                        f"<b>User:</b> {_safe(c.get('author') or 'Unavailable')}  |  "
                        f"<b>Categories:</b> {_safe(detected_cats)}",
                        s_cell,
                    ),
                    "",
                ],
                [
                    Paragraph(
                        _safe_multilingual_markup(c.get("text", "")),
                        s_cell,
                    ),
                    "",
                ],
            ]
            t = Table(block_rows, colWidths=[118 * mm, 55 * mm])
            t.setStyle(
                TableStyle(
                    [
                        ("SPAN", (0, 1), (1, 1)),
                        ("SPAN", (0, 2), (1, 2)),
                        ("BACKGROUND", (0, 0), (-1, 0), COLOR_LIGHT_GRAY),
                        ("BOX", (0, 0), (-1, -1), 0.6, COLOR_RED if c.get("is_toxic") else COLOR_ORANGE),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.4, COLOR_BORDER),
                        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(t)
            story.append(Spacer(1, 3 * mm))

    # ── Section 5: Moderation Recommendations ──────────────────────────────
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("5. Moderation Recommendations &amp; Guidance", s_h1))
    story.append(
        Paragraph(
            "<b>Important Distinction:</b> <i>Flagged for review</i> (model detected potential harm), "
            "<i>Recommended for removal</i> (suggested for moderator consideration), and <i>Actually removed</i> "
            "(confirmed by the platform) are distinct states. CLASSiFY does <b>not</b> automatically hide, "
            "delete, or report comments. All recommendations are AI-assisted and require human review.",
            s_body,
        )
    )
    story.append(Spacer(1, 3 * mm))

    guidance_rows = [
        [Paragraph("<b>Recommendation</b>", s_th), Paragraph("<b>Meaning</b>", s_th)],
        [Paragraph("No immediate action", s_cell), Paragraph("No toxicity detected by the existing classifier (score < 0.30).", s_cell)],
        [Paragraph("Review", s_cell), Paragraph("Borderline or potentially harmful content requiring human verification.", s_cell)],
        [Paragraph("Priority review", s_cell), Paragraph("Toxic or multi-category content requiring prompt moderator attention.", s_cell)],
        [Paragraph("Consider removal", s_cell), Paragraph("High-severity toxicity (≥ 0.75 or severe_toxic) that may violate platform policy.", s_cell)],
        [Paragraph("Escalate", s_cell), Paragraph("Threat-related content detected; escalate for urgent human safety review.", s_cell)],
    ]
    g_table = Table(guidance_rows, colWidths=[45 * mm, 128 * mm])
    g_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), COLOR_BLACK),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.6, COLOR_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, COLOR_BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_LIGHT_GRAY]),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(g_table)

    # ── Section 6: Detailed Flagged Comment List ───────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("6. Detailed Flagged Comment List", s_h1))
    if not flagged:
        story.append(Paragraph("No comments were flagged for moderation review in this analysis.", s_body))
    else:
        detail_rows = [
            [
                Paragraph("<b>ID / User</b>", s_th),
                Paragraph("<b>Comment</b>", s_th),
                Paragraph("<b>Score</b>", s_th),
                Paragraph("<b>Categories</b>", s_th),
                Paragraph("<b>Risk / Action</b>", s_th),
            ]
        ]
        for c in flagged:
            risk, rec = _moderation_guidance(c)
            cats = c.get("categories") or {}
            detected_cats = ", ".join(_format_label(l) for l in LABELS if float(cats.get(l, 0)) >= 0.5) or "Borderline"
            id_user = f"{c.get('comment_id') or 'N/A'}\n{c.get('author') or 'Unavailable'}"
            detail_rows.append(
                [
                    Paragraph(_safe(id_user, 45), s_cell),
                    Paragraph(
                        _safe_multilingual_markup(c.get("text", ""), 800),
                        s_cell,
                    ),
                    Paragraph(f"{float(c.get('toxicity_score', 0)):.3f}", s_cell_bold),
                    Paragraph(_safe(detected_cats), s_cell),
                    Paragraph(_safe(f"{risk}\n({rec})"), s_cell),
                ]
            )
        detail_table = Table(
            detail_rows,
            colWidths=[28 * mm, 76 * mm, 15 * mm, 28 * mm, 26 * mm],
            repeatRows=1,
        )
        detail_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), COLOR_BLACK),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.6, COLOR_BORDER),
                    ("INNERGRID", (0, 0), (-1, -1), 0.35, COLOR_BORDER),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, COLOR_LIGHT_GRAY]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(detail_table)

    # ── Section 7: Methodology & Limitations ───────────────────────────────
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("7. Analysis Methodology &amp; Limitations", s_h1))
    retrieval_note = report.get("retrieval_error") or "None reported."
    methodology_points = [
        "<b>Classification Model:</b> Fine-tuned DistilBERT sequence classifier producing six independent sigmoid probabilities (Toxic, Severe Toxic, Obscene, Threat, Insult, Identity Hate) with a 0.50 category threshold.",
        "<b>Score Interpretation:</b> Overall toxicity score equals the maximum probability across the six categories. Probabilities indicate model confidence, not legal or policy certainty.",
        "<b>False Positives / Negatives:</b> Sarcasm, context-dependent slang, or coded language may produce false positives or false negatives. Human moderation review is mandatory before taking enforcement actions.",
        f"<b>Retrieval &amp; Pipeline Notes:</b> Status = {_safe(report.get('retrieval_status', 'unknown'))}; Skipped/Failed = {total_failed}; API Note = {_safe(retrieval_note)}.",
    ]
    for pt in methodology_points:
        story.append(Paragraph(f"• {pt}", s_body))
        story.append(Spacer(1, 2 * mm))

    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_page_chrome(c, d, pdf_generated_at),
        onLaterPages=lambda c, d: _draw_page_chrome(c, d, pdf_generated_at),
    )
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Server-Side Validated Report Store (Bounded Thread-Safe LRU Cache)
# ---------------------------------------------------------------------------

_REPORT_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_REPORT_CACHE_LOCK = RLock()
_MAX_CACHED_REPORTS = 50


def store_video_report(report_data: dict[str, Any], *, session_id: str | None = None) -> str:
    """Persist a backend-validated video analysis payload and return its report_id."""
    report_id = str(uuid.uuid4())
    entry = {"payload": report_data, "session_id": session_id}
    with _REPORT_CACHE_LOCK:
        _REPORT_CACHE[report_id] = entry
        while len(_REPORT_CACHE) > _MAX_CACHED_REPORTS:
            _REPORT_CACHE.popitem(last=False)
    return report_id


def get_video_report(report_id: str, *, session_id: str | None = None) -> dict[str, Any] | None:
    """Retrieve a previously validated video analysis payload by report_id and session."""
    if not isinstance(report_id, str) or not report_id.strip():
        return None
    with _REPORT_CACHE_LOCK:
        entry = _REPORT_CACHE.get(report_id.strip())
        if entry is None:
            return None
        owner_session = entry.get("session_id")
        if owner_session is not None and owner_session != session_id:
            return None
        if owner_session is None and session_id is not None:
            return None
        _REPORT_CACHE.move_to_end(report_id.strip())
        return entry.get("payload")

