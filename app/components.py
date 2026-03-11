from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def inject_theme() -> None:
    st.markdown(
        """
        <style>
          @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
          :root {
            --bg: #f6f1e8;
            --card: rgba(255,255,255,0.75);
            --ink: #14213d;
            --muted: #4a5568;
            --accent: #cb5f28;
            --accent-2: #2a6f97;
            --line: rgba(20,33,61,0.12);
            --success: #5b8e55;
          }
          .stApp {
            background:
              radial-gradient(circle at top left, rgba(203,95,40,0.18), transparent 28%),
              radial-gradient(circle at top right, rgba(42,111,151,0.18), transparent 24%),
              linear-gradient(180deg, #f8f4ec 0%, #f3ede1 100%);
            color: var(--ink);
            font-family: "IBM Plex Sans", "Avenir Next", sans-serif;
          }
          h1, h2, h3, .hero-title {
            font-family: "Space Grotesk", "Avenir Next", sans-serif !important;
            color: var(--ink);
            letter-spacing: -0.03em;
          }
          .hero-card, .info-card, .metric-card, .diagram-card {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 22px;
            box-shadow: 0 12px 30px rgba(20,33,61,0.08);
            backdrop-filter: blur(10px);
          }
          .hero-card {
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
          }
          .hero-kicker {
            color: var(--accent);
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.78rem;
          }
          .hero-title {
            font-size: 2.5rem;
            line-height: 1;
            margin: 0.4rem 0 0.8rem 0;
          }
          .hero-copy {
            color: var(--muted);
            max-width: 62rem;
            font-size: 1rem;
          }
          .metric-card {
            padding: 0.9rem 1rem;
            min-height: 120px;
          }
          .metric-label {
            color: var(--muted);
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
          }
          .metric-value {
            font-family: "Space Grotesk", "Avenir Next", sans-serif;
            font-size: 2rem;
            font-weight: 700;
            margin-top: 0.4rem;
          }
          .metric-subtitle {
            color: var(--muted);
            font-size: 0.9rem;
          }
          .info-card {
            padding: 1rem 1.1rem;
            min-height: 190px;
          }
          .info-card h4 {
            margin: 0 0 0.5rem 0;
            font-family: "Space Grotesk", "Avenir Next", sans-serif;
          }
          .info-card p {
            color: var(--muted);
            margin-bottom: 0;
          }
          .diagram-card {
            padding: 1rem 1.1rem;
            margin-top: 0.8rem;
          }
          .diagram-row {
            display: flex;
            gap: 0.8rem;
            flex-wrap: wrap;
            margin-top: 0.8rem;
          }
          .diagram-node {
            flex: 1 1 160px;
            border-radius: 18px;
            padding: 0.95rem 1rem;
            background: rgba(20,33,61,0.04);
            border: 1px solid rgba(20,33,61,0.08);
          }
          .thumbnail-shell {
            padding: 0.45rem;
            border-radius: 18px;
            background: rgba(255,255,255,0.6);
            border: 1px solid rgba(20,33,61,0.08);
          }
          .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
          }
          .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.55);
            border: 1px solid rgba(20,33,61,0.08);
            border-radius: 999px;
            padding: 0.35rem 0.85rem;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, kicker: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-kicker">{kicker}</div>
          <div class="hero-title">{title}</div>
          <div class="hero-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(metrics: list[dict[str, Any]]) -> None:
    columns = st.columns(len(metrics))
    for column, metric in zip(columns, metrics, strict=False):
        column.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">{metric["label"]}</div>
              <div class="metric-value">{metric["value"]}</div>
              <div class="metric-subtitle">{metric.get("subtitle", "")}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_info_cards(cards: list[dict[str, str]], columns_per_row: int = 3) -> None:
    for start in range(0, len(cards), columns_per_row):
        row = st.columns(columns_per_row)
        for column, card in zip(row, cards[start : start + columns_per_row], strict=False):
            column.markdown(
                f"""
                <div class="info-card">
                  <h4>{card["title"]}</h4>
                  <p>{card["body"]}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def dataframe_from_records(records: list[dict[str, Any]], include_score: bool = True) -> pd.DataFrame:
    table_rows = []
    for record in records:
        x1, y1, x2, y2 = [round(float(value), 1) for value in record["box"]]
        row = {
            "label": record["label"],
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": round(x2 - x1, 1),
            "height": round(y2 - y1, 1),
        }
        if include_score:
            row["confidence"] = round(float(record.get("score", 0.0)), 3) if record.get("score") is not None else None
        table_rows.append(row)
    return pd.DataFrame(table_rows)


def render_detection_table(title: str, records: list[dict[str, Any]], include_score: bool = True) -> None:
    st.markdown(f"#### {title}")
    frame = dataframe_from_records(records, include_score=include_score)
    if frame.empty:
        st.info("No objects to display.")
    else:
        st.dataframe(frame, use_container_width=True, hide_index=True)


def render_detr_diagram() -> None:
    st.markdown(
        """
        <div class="diagram-card">
          <h4 style="margin-top:0;">DETR at a glance</h4>
          <div style="color:#4a5568;">The model predicts a fixed-size set of boxes in parallel, then learns which query should explain which object.</div>
          <div class="diagram-row">
            <div class="diagram-node"><strong>1. CNN Backbone</strong><br/>A ResNet turns the image into a spatial feature map.</div>
            <div class="diagram-node"><strong>2. Transformer Encoder</strong><br/>Self-attention lets each patch-level feature exchange context with the rest of the scene.</div>
            <div class="diagram-node"><strong>3. Learned Object Queries</strong><br/>A small bank of learned vectors asks, “is there an object for me to explain?”</div>
            <div class="diagram-node"><strong>4. Decoder Cross-Attention</strong><br/>Each query attends back to the encoded image features to localize an object.</div>
            <div class="diagram-node"><strong>5. Hungarian Matching</strong><br/>Training aligns predictions with ground truth as a set assignment problem, avoiding duplicate-box heuristics.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
