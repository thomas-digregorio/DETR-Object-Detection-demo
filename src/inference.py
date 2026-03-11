from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .model import load_checkpoint
from .utils import select_device
from .visualization import build_class_colors, draw_detections


@dataclass(slots=True)
class InferenceBundle:
    model: Any
    image_processor: Any
    id2label: dict[int, str]
    device: torch.device
    config: Any | None = None
    config: Any | None = None


Predictor = InferenceBundle


def detections_from_processed_output(
    processed: dict[str, Any],
    id2label: dict[int, str],
) -> list[dict[str, Any]]:
    boxes_raw = processed["boxes"]
    scores_raw = processed["scores"]
    labels_raw = processed["labels"]
    boxes = boxes_raw.detach().cpu().tolist() if hasattr(boxes_raw, "detach") else list(boxes_raw)
    scores = scores_raw.detach().cpu().tolist() if hasattr(scores_raw, "detach") else list(scores_raw)
    labels = labels_raw.detach().cpu().tolist() if hasattr(labels_raw, "detach") else list(labels_raw)

    detections = []
    for box, score, label_id in zip(boxes, scores, labels, strict=True):
        detections.append(
            {
                "label_id": int(label_id),
                "label": id2label[int(label_id)],
                "score": float(score),
                "box": [float(value) for value in box],
                "bbox_xyxy": [float(value) for value in box],
            }
        )
    return detections


def run_inference_on_image(
    image: Image.Image,
    model: Any,
    image_processor: Any,
    id2label: dict[int, str],
    threshold: float,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    resolved_device = torch.device(device) if device else select_device()
    if hasattr(model, "to"):
        model = model.to(resolved_device)
    if hasattr(model, "eval"):
        model.eval()

    encoded = image_processor(images=[image.convert("RGB")], return_tensors="pt")
    encoded = {
        key: value.to(resolved_device) if hasattr(value, "to") else value
        for key, value in encoded.items()
    }
    target_sizes = torch.tensor([[image.height, image.width]], device=resolved_device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(**encoded)
    latency_ms = (time.perf_counter() - start) * 1000.0

    processed = image_processor.post_process_object_detection(
        outputs,
        threshold=threshold,
        target_sizes=target_sizes,
    )[0]
    predictions = detections_from_processed_output(processed, id2label)
    return {
        "predictions": predictions,
        "latency_ms": latency_ms,
        "num_detections": len(predictions),
    }


def annotate_predictions(
    image: Image.Image,
    predictions: list[dict[str, Any]],
    class_names: list[str] | tuple[str, ...],
) -> Image.Image:
    class_colors = build_class_colors(list(class_names))
    return draw_detections(image, predictions, class_colors, title="Predictions")


def load_inference_bundle(
    checkpoint_dir: str | Path,
    device: torch.device | None = None,
) -> InferenceBundle:
    model, processor = load_checkpoint(checkpoint_dir)
    id2label = {int(key): value for key, value in model.config.id2label.items()}
    return InferenceBundle(
        model=model,
        image_processor=processor,
        id2label=id2label,
        device=device or select_device(),
    )


def load_predictor(
    run_dir: str | Path,
    checkpoint_name: str = "best",
    device: torch.device | None = None,
) -> InferenceBundle:
    run_dir = Path(run_dir)
    checkpoint_dir = run_dir / "checkpoints" / checkpoint_name if (run_dir / "checkpoints").exists() else run_dir
    return load_inference_bundle(checkpoint_dir, device=device)


def predict_image(
    predictor: InferenceBundle,
    image: Image.Image,
    threshold: float,
) -> dict[str, Any]:
    result = run_inference_on_image(
        image=image,
        model=predictor.model,
        image_processor=predictor.image_processor,
        id2label=predictor.id2label,
        threshold=threshold,
        device=predictor.device,
    )
    return {
        "detections": result["predictions"],
        "latency_ms": round(result["latency_ms"], 2),
        "num_detections": result["num_detections"],
    }
