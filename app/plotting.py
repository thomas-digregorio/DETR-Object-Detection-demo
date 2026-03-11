from __future__ import annotations

from io import BytesIO
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from PIL import Image

from src.visualization import build_color_map, draw_records, make_side_by_side


def history_frame(history_payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for epoch_record in history_payload.get("epochs", []):
        train_payload = epoch_record.get("train", {})
        train_loss = train_payload.get("loss")
        if train_loss is None:
            train_loss = epoch_record.get("train_loss")
        row = {"epoch": epoch_record["epoch"], "train_loss": train_loss}
        validation = epoch_record.get("validation", {})
        row["validation_loss"] = validation.get("loss")
        row["validation_map"] = validation.get("map")
        row["validation_precision"] = validation.get("precision")
        row["validation_recall"] = validation.get("recall")
        row["validation_f1"] = validation.get("f1")
        rows.append(row)
    return pd.DataFrame(rows)


def training_curves_figure(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    if frame.empty:
        return figure
    figure.add_trace(go.Scatter(x=frame["epoch"], y=frame["train_loss"], mode="lines+markers", name="Train loss", line={"color": "#cb5f28", "width": 3}))
    if frame["validation_loss"].notna().any():
        figure.add_trace(go.Scatter(x=frame["epoch"], y=frame["validation_loss"], mode="lines+markers", name="Validation loss", line={"color": "#2a6f97", "width": 3}))
    figure.update_layout(
        height=360,
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.0)",
    )
    return figure


def validation_metrics_figure(frame: pd.DataFrame) -> go.Figure:
    figure = go.Figure()
    if frame.empty:
        return figure
    metrics = {
        "validation_map": "#14213d",
        "validation_precision": "#5b8e55",
        "validation_recall": "#c1121f",
        "validation_f1": "#6a4c93",
    }
    for column, color in metrics.items():
        if column in frame and frame[column].notna().any():
            figure.add_trace(go.Scatter(x=frame["epoch"], y=frame[column], mode="lines+markers", name=column.replace("validation_", "").upper(), line={"color": color, "width": 3}))
    figure.update_layout(
        height=360,
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.0)",
        yaxis={"range": [0, 1]},
    )
    return figure


def class_distribution_figure(class_counts: dict[str, int], title: str) -> go.Figure:
    frame = pd.DataFrame({"label": list(class_counts.keys()), "count": list(class_counts.values())})
    figure = go.Figure()
    if frame.empty:
        return figure
    figure.add_trace(
        go.Bar(
            x=frame["label"],
            y=frame["count"],
            marker={"color": ["#2a6f97", "#cb5f28", "#5b8e55", "#c1121f", "#6a4c93"][: len(frame)]},
        )
    )
    figure.update_layout(
        title=title,
        height=320,
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.0)",
    )
    return figure


def render_detection_views(
    image: Image.Image,
    gt_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    label_map: dict[int, str],
    show_gt: bool,
    show_predictions: bool,
    color_mode: str,
) -> dict[str, Image.Image]:
    color_map = build_color_map(label_map)
    if color_mode == "Uniform":
        color_map = {label: (28, 37, 65) for label in color_map}

    original = image.convert("RGB")
    gt_image = draw_records(original, gt_records if show_gt else [], color_map, title="Ground Truth", show_scores=False)
    pred_image = draw_records(original, pred_records if show_predictions else [], color_map, title="Prediction", show_scores=True)
    side_by_side = make_side_by_side(gt_image, pred_image, "Ground Truth", "Prediction")
    return {
        "original": original,
        "ground_truth": gt_image,
        "prediction": pred_image,
        "side_by_side": side_by_side,
    }


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
