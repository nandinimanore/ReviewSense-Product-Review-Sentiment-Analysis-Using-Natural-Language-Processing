"""One-click executive PDF report generation for a ReviewSense workspace.

Rendered with `reportlab` (pure Python, no system libraries) so the exact same
output is produced on Windows, Linux CI, and Streamlit Community Cloud with zero
external services or API keys. The narrative is deterministic and derived only
from the analyzed reviews, so it works fully offline.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.aspect_service import summarize_aspects
from src.integrity_service import score_integrity, summarize_integrity

# An aspect needs at least this many mentions before it can be crowned the
# "top complaint" (matches the Executive Snapshot rule on the dashboard).
MIN_COMPLAINT_MENTIONS = 5

_INK = colors.HexColor("#0F172A")
_SLATE = colors.HexColor("#475569")
_PRIMARY = colors.HexColor("#2563EB")
_BORDER = colors.HexColor("#E2E8F0")
_LIGHT = colors.HexColor("#F8FAFC")


def compute_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Headline KPIs used at the top of the executive report."""
    if df is None or df.empty:
        return {
            "total_reviews": 0,
            "pos_pct": 0.0,
            "neu_pct": 0.0,
            "neg_pct": 0.0,
            "avg_rating": None,
            "mismatch_alerts": 0,
            "mismatch_pct": 0.0,
            "suspicious_reviews": 0,
            "suspicious_pct": 0.0,
        }

    total = int(len(df))
    counts = df["sentiment_label"].value_counts() if "sentiment_label" in df.columns else pd.Series(dtype=int)
    rated = (
        pd.to_numeric(df["star_rating"], errors="coerce").dropna()
        if "star_rating" in df.columns
        else pd.Series(dtype=float)
    )
    mismatch = int(df["is_mismatch"].sum()) if "is_mismatch" in df.columns else 0
    suspicious = int(summarize_integrity(score_integrity(df)).get("suspicious", 0))

    return {
        "total_reviews": total,
        "pos_pct": round(int(counts.get("positive", 0)) / total * 100.0, 1),
        "neu_pct": round(int(counts.get("neutral", 0)) / total * 100.0, 1),
        "neg_pct": round(int(counts.get("negative", 0)) / total * 100.0, 1),
        "avg_rating": round(float(rated.mean()), 2) if not rated.empty else None,
        "mismatch_alerts": mismatch,
        "mismatch_pct": round(mismatch / total * 100.0, 1),
        "suspicious_reviews": suspicious,
        "suspicious_pct": round(suspicious / total * 100.0, 1),
    }


def pick_top_aspects(aspect_df: pd.DataFrame) -> tuple[str, str]:
    """Return ``(top_praised, top_complaint)`` using the dashboard's ranking rules."""
    if aspect_df is None or aspect_df.empty:
        return "N/A", "N/A"

    praised = aspect_df.sort_values(["positive", "positive_pct"], ascending=False).iloc[0]["aspect"]

    eligible = aspect_df[aspect_df["total"] >= MIN_COMPLAINT_MENTIONS]
    ranked = eligible if not eligible.empty else aspect_df
    complaint = ranked.sort_values(["negative_pct", "negative"], ascending=False).iloc[0]["aspect"]
    return str(praised), str(complaint)


def build_takeaways(kpis: dict[str, Any], top_praised: str, top_complaint: str) -> list[str]:
    """Deterministic key takeaways / recommended actions (no API key required)."""
    if kpis["total_reviews"] == 0:
        return ["No analyzed reviews are available for this workspace yet — upload a CSV to build a report."]

    bullets = [
        f"Sentiment mix is {kpis['pos_pct']:.1f}% positive / {kpis['neu_pct']:.1f}% neutral / "
        f"{kpis['neg_pct']:.1f}% negative across {kpis['total_reviews']:,} reviews."
    ]

    if kpis["neg_pct"] >= 25.0:
        bullets.append(
            f"Negative sentiment is elevated at {kpis['neg_pct']:.1f}% — prioritise root-cause work on "
            f"'{top_complaint}', the highest-negative-rate aspect."
        )
    else:
        bullets.append(
            f"Negative sentiment is contained at {kpis['neg_pct']:.1f}%; keep monitoring '{top_complaint}' "
            "as the leading complaint theme."
        )

    bullets.append(
        f"Amplify '{top_praised}', the most praised aspect, in listings, merchandising, and paid creative."
    )
    bullets.append(
        f"{kpis['mismatch_alerts']:,} rating-vs-sentiment mismatch alerts ({kpis['mismatch_pct']:.1f}%) "
        "warrant a manual spot-check for contradictory star ratings."
    )

    if kpis["suspicious_reviews"] > 0:
        bullets.append(
            f"{kpis['suspicious_reviews']:,} reviews ({kpis['suspicious_pct']:.1f}%) were flagged by integrity "
            "screening as duplicate or bot-like and should be excluded from headline metrics."
        )
    else:
        bullets.append("Integrity screening found no duplicate or bot-like reviews in this workspace.")

    if kpis["avg_rating"] is not None:
        bullets.append(f"Average star rating sits at {kpis['avg_rating']:.2f} / 5.")
    return bullets


def _kpi_rows(kpis: dict[str, Any]) -> list[list[str]]:
    avg = f"{kpis['avg_rating']:.2f} / 5" if kpis["avg_rating"] is not None else "N/A"
    return [
        ["Metric", "Value"],
        ["Total Reviews", f"{kpis['total_reviews']:,}"],
        ["Positive Share", f"{kpis['pos_pct']:.1f}%"],
        ["Neutral Share", f"{kpis['neu_pct']:.1f}%"],
        ["Negative Share", f"{kpis['neg_pct']:.1f}%"],
        ["Average Star Rating", avg],
        ["Mismatch Alerts", f"{kpis['mismatch_alerts']:,} ({kpis['mismatch_pct']:.1f}%)"],
        ["Suspicious Reviews", f"{kpis['suspicious_reviews']:,} ({kpis['suspicious_pct']:.1f}%)"],
    ]


def _table_style() -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), _LIGHT),
            ("TEXTCOLOR", (0, 0), (-1, 0), _SLATE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 9.5),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 10),
            ("TEXTCOLOR", (0, 1), (-1, -1), _INK),
            ("ALIGN", (1, 1), (1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _LIGHT]),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, _BORDER),
            ("BOX", (0, 0), (-1, -1), 0.8, _BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, _BORDER),
        ]
    )


def generate_executive_pdf(
    workspace_name: str,
    df: pd.DataFrame,
    *,
    model_version: str | None = None,
    macro_f1: float | None = None,
    generated_at: datetime | None = None,
) -> bytes:
    """Build a clean 1-2 page executive PDF for ``workspace_name`` and return its bytes."""
    when = generated_at or datetime.now(timezone.utc)
    if when.tzinfo is not None:
        when = when.astimezone(timezone.utc).replace(tzinfo=None)
    timestamp = when.strftime("%Y-%m-%d %H:%M UTC")

    kpis = compute_kpis(df)
    aspect_df = summarize_aspects(
        zip(df["aspects"].tolist(), df["sentiment_label"].tolist(), strict=True)
    ) if (df is not None and not df.empty and "aspects" in df.columns) else pd.DataFrame()
    top_praised, top_complaint = pick_top_aspects(aspect_df)
    takeaways = build_takeaways(kpis, top_praised, top_complaint)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RS_Title", parent=styles["Title"], textColor=_INK, fontSize=22, leading=26, spaceAfter=2, alignment=0
    )
    sub_style = ParagraphStyle("RS_Sub", parent=styles["Normal"], textColor=_SLATE, fontSize=10.5, leading=15)
    section_style = ParagraphStyle(
        "RS_Section", parent=styles["Heading2"], textColor=_PRIMARY, fontSize=13, leading=16,
        spaceBefore=14, spaceAfter=6,
    )
    body_style = ParagraphStyle("RS_Body", parent=styles["Normal"], textColor=_INK, fontSize=10, leading=14)
    bullet_style = ParagraphStyle(
        "RS_Bullet", parent=body_style, leftIndent=12, bulletIndent=2, spaceAfter=5
    )
    footnote_style = ParagraphStyle(
        "RS_Footnote", parent=styles["Normal"], textColor=_SLATE, fontSize=8, leading=11
    )

    model_line = f"Active Model: {model_version or 'n/a'}"
    if macro_f1 is not None:
        model_line += f" &nbsp;·&nbsp; Test Macro F1: {macro_f1:.4f}"

    story: list[Any] = [
        Paragraph("Executive Sentiment Report", title_style),
        Paragraph(f"Workspace: <b>{workspace_name}</b>", sub_style),
        Paragraph(f"Generated: {timestamp}", sub_style),
        Paragraph(model_line, sub_style),
        Spacer(1, 6),
        HRFlowable(width="100%", thickness=1, color=_BORDER, spaceAfter=4),
        Paragraph("Key Performance Indicators", section_style),
    ]

    width = A4[0] - 36 * mm
    kpi_table = Table(_kpi_rows(kpis), colWidths=[width * 0.62, width * 0.38], hAlign="LEFT")
    kpi_table.setStyle(_table_style())
    story.append(kpi_table)

    story.append(Paragraph("Aspect Highlights", section_style))
    aspect_rows = [
        ["Highlight", "Aspect"],
        ["Top Praised Aspect", top_praised],
        ["Top Complaint Aspect", top_complaint],
    ]
    aspect_table = Table(aspect_rows, colWidths=[width * 0.62, width * 0.38], hAlign="LEFT")
    aspect_table.setStyle(_table_style())
    story.append(aspect_table)

    story.append(Paragraph("Key Takeaways &amp; Recommended Actions", section_style))
    for takeaway in takeaways:
        story.append(Paragraph(takeaway, bullet_style, bulletText="•"))

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Generated by ReviewSense — deterministic offline summary. Figures are derived from the "
            "analyzed reviews in this workspace only.",
            footnote_style,
        )
    )

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"ReviewSense Executive Report — {workspace_name}",
        author="ReviewSense",
        subject="Executive sentiment report",
    )
    doc.build(story)
    return buffer.getvalue()
