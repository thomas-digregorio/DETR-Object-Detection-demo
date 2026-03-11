from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from .inference import detections_from_processed_output
from .utils import ensure_dir, labels_to_device, write_json, write_jsonl
from .visualization import build_class_colors, save_visualization_bundle

try:  # pragma: no cover - optional at test time
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
except Exception:  # pragma: no cover - optional runtime fallback
    MeanAveragePrecision = None


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_area = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def match_predictions(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    iou_threshold: float,
) -> dict[str, Any]:
    matched_gt: set[int] = set()
    true_positives = 0
    false_positives = 0
    matches = []

    for pred_index, prediction in enumerate(sorted(predictions, key=lambda item: item["score"], reverse=True)):
        best_gt_index = None
        best_iou = 0.0
        for gt_index, gt in enumerate(ground_truth):
            if gt_index in matched_gt or gt["label_id"] != prediction["label_id"]:
                continue
            iou = compute_iou(prediction["bbox_xyxy"], gt["bbox_xyxy"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if best_gt_index is None:
            false_positives += 1
            continue

        matched_gt.add(best_gt_index)
        true_positives += 1
        matches.append({"prediction_index": pred_index, "ground_truth_index": best_gt_index, "iou": best_iou})

    false_negatives = len(ground_truth) - len(matched_gt)
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
        "matches": matches,
    }


def _make_metric() -> Any:
    if MeanAveragePrecision is None:
        return None
    return MeanAveragePrecision(box_format="xyxy", class_metrics=True)


def _safe_metric_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return float(value.detach().cpu().item())
        return value.detach().cpu().tolist()
    return value


def summarize_failures(per_image_rows: list[dict[str, Any]]) -> dict[str, Any]:
    low_confidence = sorted(
        [row for row in per_image_rows if row["pred_count"] > 0],
        key=lambda row: row["mean_confidence"],
    )[:5]
    missed_objects = sorted(
        [row for row in per_image_rows if row["fn"] > 0],
        key=lambda row: row["fn"],
        reverse=True,
    )[:5]
    false_positives = sorted(
        [row for row in per_image_rows if row["fp"] > 0],
        key=lambda row: row["fp"],
        reverse=True,
    )[:5]
    return {
        "low_confidence_examples": low_confidence,
        "missed_object_examples": missed_objects,
        "false_positive_examples": false_positives,
        "narrative": [
            "Small PPE items remain the hardest cases because DETR uses a fixed set of object queries and needs several epochs before those slots specialize well.",
            "Localization can drift under occlusion because the decoder must resolve overlapping objects through cross-attention rather than anchor heuristics.",
            "Confidence threshold tuning matters: lower thresholds recover misses, but they also surface more false positives.",
        ],
    }


def select_gallery_examples(
    per_image_rows: list[dict[str, Any]],
    num_examples: int,
) -> list[dict[str, Any]]:
    if len(per_image_rows) <= num_examples:
        return per_image_rows

    chosen: list[dict[str, Any]] = []
    seen_labels: set[str] = set()

    def row_score(row: dict[str, Any]) -> tuple[int, float, float]:
        label_count = len(row["labels_present"])
        balance = 1.0 - abs(row["precision"] - row["recall"])
        return (label_count, balance, row["mean_confidence"])

    for row in sorted(per_image_rows, key=row_score, reverse=True):
        if len(chosen) >= num_examples:
            break
        if set(row["labels_present"]) - seen_labels or len(chosen) < min(4, num_examples):
            chosen.append(row)
            seen_labels.update(row["labels_present"])

    if len(chosen) < num_examples:
        used_ids = {row["image_id"] for row in chosen}
        for row in sorted(per_image_rows, key=row_score, reverse=True):
            if row["image_id"] in used_ids:
                continue
            chosen.append(row)
            if len(chosen) >= num_examples:
                break

    return chosen[:num_examples]


def evaluate_model(
    model: Any,
    image_processor: Any,
    dataloader: Any,
    device: torch.device,
    id2label: dict[int, str],
    threshold: float,
    iou_threshold: float,
    output_dir: str | Path | None,
    split_name: str,
    visualize_limit: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    model.eval()
    class_colors = build_class_colors([id2label[idx] for idx in sorted(id2label)])
    metric = _make_metric()
    total_loss = 0.0
    total_batches = 0
    overall_tp = 0
    overall_fp = 0
    overall_fn = 0
    gt_counts = defaultdict(int)
    pred_counts = defaultdict(int)
    per_image_rows: list[dict[str, Any]] = []
    visualization_dir = ensure_dir(Path(output_dir) / "visualizations" / split_name) if output_dir else None

    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch["pixel_mask"].to(device)
            labels = labels_to_device(batch["labels"], device)
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
            total_loss += float(outputs.loss.item())
            total_batches += 1

            target_sizes = torch.stack([label["orig_size"] for label in batch["labels"]])
            processed = image_processor.post_process_object_detection(
                outputs,
                threshold=threshold,
                target_sizes=target_sizes,
            )

            for index, metadata in enumerate(batch["metadata"]):
                predictions = detections_from_processed_output(processed[index], id2label)
                ground_truth = metadata["ground_truth"]

                for item in ground_truth:
                    gt_counts[item["label"]] += 1
                for item in predictions:
                    pred_counts[item["label"]] += 1

                if metric is not None:
                    gt_boxes = torch.tensor(
                        [item["bbox_xyxy"] for item in ground_truth],
                        dtype=torch.float32,
                    ).reshape(-1, 4)
                    gt_labels = torch.tensor(
                        [item["label_id"] for item in ground_truth],
                        dtype=torch.int64,
                    )
                    pred_boxes = processed[index]["boxes"].detach().cpu().reshape(-1, 4)
                    pred_scores = processed[index]["scores"].detach().cpu()
                    pred_labels = processed[index]["labels"].detach().cpu()
                    metric.update(
                        [{"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels}],
                        [{"boxes": gt_boxes, "labels": gt_labels}],
                    )

                match_summary = match_predictions(predictions, ground_truth, iou_threshold)
                overall_tp += match_summary["tp"]
                overall_fp += match_summary["fp"]
                overall_fn += match_summary["fn"]

                scores = [item["score"] for item in predictions]
                row = {
                    "image_id": metadata["image_id"],
                    "gt_count": len(ground_truth),
                    "pred_count": len(predictions),
                    "tp": match_summary["tp"],
                    "fp": match_summary["fp"],
                    "fn": match_summary["fn"],
                    "precision": match_summary["precision"],
                    "recall": match_summary["recall"],
                    "f1": (
                        2 * match_summary["precision"] * match_summary["recall"]
                        / (match_summary["precision"] + match_summary["recall"])
                        if match_summary["precision"] + match_summary["recall"]
                        else 0.0
                    ),
                    "mean_confidence": sum(scores) / len(scores) if scores else 0.0,
                    "max_confidence": max(scores) if scores else 0.0,
                    "labels_present": sorted({item["label"] for item in ground_truth + predictions}),
                    "ground_truth": ground_truth,
                    "predictions": predictions,
                }
                per_image_rows.append(row)

                if visualization_dir is not None and len(per_image_rows) <= visualize_limit:
                    image_stem = f"{split_name}_{metadata['image_id']}"
                    files = save_visualization_bundle(
                        image=metadata["image"],
                        ground_truth=ground_truth,
                        predictions=predictions,
                        output_dir=visualization_dir,
                        stem=image_stem,
                        class_colors=class_colors,
                    )
                    row["visualizations"] = files
                    row["side_by_side"] = files["side_by_side"]

    precision = overall_tp / (overall_tp + overall_fp) if overall_tp + overall_fp else 0.0
    recall = overall_tp / (overall_tp + overall_fn) if overall_tp + overall_fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    metrics = {
        "loss": total_loss / max(total_batches, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "ground_truth_counts": dict(gt_counts),
        "prediction_counts": dict(pred_counts),
    }

    if metric is not None:
        computed = metric.compute()
        metrics["map"] = _safe_metric_value(computed.get("map"))
        metrics["map_50"] = _safe_metric_value(computed.get("map_50"))
        metrics["mar_100"] = _safe_metric_value(computed.get("mar_100"))
        classes = computed.get("classes")
        class_maps = computed.get("map_per_class")
        if classes is not None and class_maps is not None:
            metrics["map_per_class"] = {
                id2label[int(class_id)]: float(class_map)
                for class_id, class_map in zip(
                    classes.detach().cpu().tolist(),
                    class_maps.detach().cpu().tolist(),
                    strict=True,
                )
            }

    failure_summary = summarize_failures(per_image_rows)

    if output_dir is not None:
        output_dir = ensure_dir(output_dir)
        write_json(metrics, Path(output_dir) / f"{split_name}_metrics.json")
        write_json(metrics, Path(output_dir) / "metrics.json")
        write_jsonl(per_image_rows, Path(output_dir) / f"{split_name}_per_image.jsonl")
        write_json(per_image_rows, Path(output_dir) / "per_image_results.json")
        pd.DataFrame(
            [
                {
                    key: value
                    for key, value in row.items()
                    if key not in {"ground_truth", "predictions", "visualizations"}
                }
                for row in per_image_rows
            ]
        ).to_csv(Path(output_dir) / f"{split_name}_per_image.csv", index=False)
        write_json(failure_summary, Path(output_dir) / f"{split_name}_failure_analysis.json")

    return metrics, per_image_rows, failure_summary
