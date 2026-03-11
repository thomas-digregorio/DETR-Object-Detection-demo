from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .utils import ensure_dir

DEFAULT_COLORS = [
    "#0B6E4F",
    "#C84C09",
    "#4A5899",
    "#A23B72",
    "#2E4057",
    "#C44536",
    "#5C7AEA",
    "#7D5A50",
]


def build_class_colors(class_names: list[str] | tuple[str, ...]) -> dict[str, str]:
    return {label: DEFAULT_COLORS[idx % len(DEFAULT_COLORS)] for idx, label in enumerate(class_names)}


def build_color_map(labels: dict[int, str]) -> dict[str, tuple[int, int, int]]:
    return {label: ImageColor.getrgb(color) for label, color in build_class_colors(list(labels.values())).items()}


def clip_box(box: list[float], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x0, y0, x1, y1 = box
    return [
        max(0.0, min(x0, width - 1)),
        max(0.0, min(y0, height - 1)),
        max(0.0, min(x1, width - 1)),
        max(0.0, min(y1, height - 1)),
    ]


def _font(size: int = 16) -> ImageFont.ImageFont:
    for font_name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _label_text(detection: dict[str, Any], show_scores: bool = True) -> str:
    label = detection.get("label", str(detection.get("label_id", "object")))
    if not show_scores or detection.get("score") is None:
        return label
    return f"{label} {float(detection['score']):.2f}"


def _resolve_box(detection: dict[str, Any]) -> list[float]:
    if "bbox_xyxy" in detection:
        return [float(value) for value in detection["bbox_xyxy"]]
    if "box" in detection and len(detection["box"]) == 4:
        return [float(value) for value in detection["box"]]
    if "bbox" in detection and len(detection["bbox"]) == 4:
        return [float(value) for value in detection["bbox"]]
    if "bbox_xywh" in detection:
        x, y, width, height = detection["bbox_xywh"]
        return [float(x), float(y), float(x + width), float(y + height)]
    raise KeyError("Detection must contain bbox_xyxy, bbox, box, or bbox_xywh.")


def draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    class_colors: dict[str, str] | None = None,
    title: str | None = None,
    show_scores: bool = True,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = _font()
    width, height = canvas.size

    if title:
        title_font = _font(20)
        title_bbox = draw.textbbox((0, 0), title, font=title_font)
        draw.rounded_rectangle((8, 8, title_bbox[2] + 24, title_bbox[3] + 20), radius=8, fill="white")
        draw.text((16, 12), title, fill="black", font=title_font)

    for detection in detections:
        box = clip_box(_resolve_box(detection), canvas.size)
        label = detection.get("label", "object")
        color = (class_colors or {}).get(label, "#C44536")
        draw.rectangle(box, outline=color, width=3)

        label_text = _label_text(detection, show_scores=show_scores)
        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        text_x = max(2, min(int(box[0]), width - text_width - 8))
        text_y = max(2, int(box[1]) - text_height - 8)
        draw.rounded_rectangle(
            (text_x, text_y, text_x + text_width + 6, text_y + text_height + 6),
            radius=6,
            fill=color,
        )
        draw.text((text_x + 3, text_y + 3), label_text, fill="white", font=font)

    return canvas


def draw_records(
    image: Image.Image,
    records: list[dict[str, Any]],
    colors: dict[str, tuple[int, int, int]],
    title: str | None = None,
    show_scores: bool = True,
) -> Image.Image:
    class_colors = {label: "#%02x%02x%02x" % rgb for label, rgb in colors.items()}
    return draw_detections(image, records, class_colors, title=title, show_scores=show_scores)


def make_side_by_side(
    left: Image.Image,
    right: Image.Image,
    left_title: str | None = None,
    right_title: str | None = None,
    gap: int = 18,
) -> Image.Image:
    left = left.convert("RGB")
    right = right.convert("RGB")
    title_band = 40 if left_title or right_title else 0
    height = max(left.height, right.height) + title_band
    width = left.width + right.width + gap
    combined = Image.new("RGB", (width, height), color="white")
    combined.paste(left, (0, title_band))
    combined.paste(right, (left.width + gap, title_band))
    if left_title or right_title:
        draw = ImageDraw.Draw(combined)
        font = _font(20)
        if left_title:
            draw.text((8, 8), left_title, fill="black", font=font)
        if right_title:
            draw.text((left.width + gap + 8, 8), right_title, fill="black", font=font)
    return combined


def make_overview_grid(
    original: Image.Image,
    ground_truth_image: Image.Image,
    prediction_image: Image.Image,
    comparison_image: Image.Image,
) -> Image.Image:
    cell_width = max(original.width, ground_truth_image.width, prediction_image.width, comparison_image.width)
    cell_height = max(
        original.height,
        ground_truth_image.height,
        prediction_image.height,
        comparison_image.height,
    )
    grid = Image.new("RGB", (cell_width * 2 + 20, cell_height * 2 + 20), "white")
    grid.paste(original.convert("RGB"), (0, 0))
    grid.paste(ground_truth_image.convert("RGB"), (cell_width + 20, 0))
    grid.paste(prediction_image.convert("RGB"), (0, cell_height + 20))
    grid.paste(comparison_image.convert("RGB"), (cell_width + 20, cell_height + 20))
    return grid


def detections_to_records(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "label_id": int(item.get("label_id", -1)),
            "label": item.get("label"),
            "score": item.get("score"),
            "box": _resolve_box(item),
        }
        for item in detections
    ]


def detections_to_dataframe(detections: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in detections:
        x0, y0, x1, y1 = _resolve_box(item)
        rows.append(
            {
                "label": item.get("label"),
                "score": item.get("score"),
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            }
        )
    return pd.DataFrame(rows)


def save_visualization_bundle(
    image: Image.Image,
    ground_truth: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    output_dir: str | Path,
    stem: str,
    class_colors: dict[str, str],
) -> dict[str, str]:
    output_dir = ensure_dir(output_dir)
    original_path = output_dir / f"{stem}_original.png"
    gt_path = output_dir / f"{stem}_ground_truth.png"
    pred_path = output_dir / f"{stem}_prediction.png"
    compare_path = output_dir / f"{stem}_comparison.png"
    grid_path = output_dir / f"{stem}_grid.png"

    original = image.convert("RGB")
    gt_image = draw_detections(original, ground_truth, class_colors, title="Ground Truth", show_scores=False)
    pred_image = draw_detections(original, predictions, class_colors, title="Predictions", show_scores=True)
    comparison = make_side_by_side(gt_image, pred_image, "Ground Truth", "Predictions")
    grid = make_overview_grid(original, gt_image, pred_image, comparison)

    original.save(original_path)
    gt_image.save(gt_path)
    pred_image.save(pred_path)
    comparison.save(compare_path)
    grid.save(grid_path)

    return {
        "original": str(original_path),
        "ground_truth": str(gt_path),
        "prediction": str(pred_path),
        "comparison": str(compare_path),
        "side_by_side": str(compare_path),
        "grid": str(grid_path),
    }


def save_example_visuals(
    image: Image.Image,
    gt_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    colors: dict[str, tuple[int, int, int]],
    output_dir: str | Path,
    image_stem: str,
) -> dict[str, str]:
    class_colors = {label: "#%02x%02x%02x" % rgb for label, rgb in colors.items()}
    paths = save_visualization_bundle(
        image=image,
        ground_truth=gt_records,
        predictions=pred_records,
        output_dir=output_dir,
        stem=image_stem,
        class_colors=class_colors,
    )
    return {
        **paths,
        "gt_image": paths["ground_truth"],
        "pred_image": paths["prediction"],
    }
