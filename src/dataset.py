from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import torch

try:  # pragma: no cover - optional during lightweight local checks
    from datasets import Dataset, DatasetDict, Features, load_dataset
except ImportError:  # pragma: no cover - dependency installed for real runs
    Dataset = Any  # type: ignore[assignment]
    DatasetDict = Any  # type: ignore[assignment]
    Features = Any  # type: ignore[assignment]
    load_dataset = None

from .config import ProjectConfig
from .utils import ensure_dir, write_json


def _require_datasets() -> None:
    if load_dataset is None:
        raise ImportError("datasets is required. Install the project requirements first.")


@dataclass(slots=True)
class DatasetMetadata:
    id2label: dict[int, str]
    label2id: dict[str, int]
    split_sizes: dict[str, int]
    class_distribution: dict[str, dict[str, int]]
    schema: dict[str, Any]


@dataclass(slots=True)
class DatasetBundle:
    raw_splits: DatasetDict
    train_dataset: "DetrDetectionDataset"
    validation_dataset: "DetrDetectionDataset"
    test_dataset: "DetrDetectionDataset | None"
    metadata: DatasetMetadata

    @property
    def id2label(self) -> dict[int, str]:
        return self.metadata.id2label

    @property
    def label2id(self) -> dict[str, int]:
        return self.metadata.label2id

    @property
    def schema(self) -> dict[str, Any]:
        return self.metadata.schema


def features_to_dict(features: Features | dict[str, Any] | Any) -> Any:
    if hasattr(features, "to_dict"):
        return features.to_dict()
    if isinstance(features, dict):
        return {key: features_to_dict(value) for key, value in features.items()}
    if hasattr(features, "__dict__"):
        return {
            key: features_to_dict(value)
            for key, value in vars(features).items()
            if not key.startswith("_")
        }
    return str(features)


def build_coco_annotations(sample: dict[str, Any]) -> dict[str, Any]:
    annotations = []
    for category_id, area, bbox in zip(
        sample["objects"]["category"],
        sample["objects"]["area"],
        sample["objects"]["bbox"],
        strict=True,
    ):
        annotations.append(
            {
                "image_id": int(sample["image_id"]),
                "category_id": int(category_id),
                "iscrowd": 0,
                "area": float(area),
                "bbox": [float(value) for value in bbox],
            }
        )
    return {"image_id": int(sample["image_id"]), "annotations": annotations}


def format_image_annotations_as_coco(
    image_id: int,
    categories: list[int],
    areas: list[float],
    boxes: list[list[float]],
) -> dict[str, Any]:
    return {
        "image_id": int(image_id),
        "annotations": [
            {
                "image_id": int(image_id),
                "category_id": int(category_id),
                "iscrowd": 0,
                "area": float(area),
                "bbox": [float(value) for value in bbox],
            }
            for category_id, area, bbox in zip(categories, areas, boxes, strict=True)
        ],
    }


def sanitize_coco_box(box: list[float], width: int, height: int) -> list[float] | None:
    x, y, box_width, box_height = [float(value) for value in box]
    x = max(0.0, min(x, width - 1))
    y = max(0.0, min(y, height - 1))
    box_width = max(0.0, min(box_width, width - x))
    box_height = max(0.0, min(box_height, height - y))
    if box_width <= 0 or box_height <= 0:
        return None
    return [x, y, box_width, box_height]


def xywh_to_xyxy(box: list[float] | tuple[float, float, float, float]) -> list[float]:
    x, y, width, height = box
    return [x, y, x + width, y + height]


def coco_to_xyxy(boxes: list[list[float]]) -> list[list[float]]:
    return [xywh_to_xyxy(box) for box in boxes]


def extract_ground_truth(sample: dict[str, Any], id2label: dict[int, str]) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for category_id, area, bbox in zip(
        sample["objects"]["category"],
        sample["objects"]["area"],
        sample["objects"]["bbox"],
        strict=True,
    ):
        bbox_xywh = [float(value) for value in bbox]
        detections.append(
            {
                "label_id": int(category_id),
                "label": id2label[int(category_id)],
                "score": 1.0,
                "box": xywh_to_xyxy(bbox_xywh),
                "bbox_xyxy": xywh_to_xyxy(bbox_xywh),
                "bbox_xywh": bbox_xywh,
                "area": float(area),
            }
        )
    return detections


def _take_first_or_value(value: Any) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return value[0]
    if hasattr(value, "__getitem__"):
        return value[0]
    return value


def prepare_training_sample(sample: dict[str, Any], image_processor: Any) -> dict[str, Any]:
    image = sample["image"].convert("RGB")
    annotations = build_coco_annotations(sample)

    # The image processor handles resize, normalization, padding, and conversion
    # from COCO `xywh` annotations into the normalized DETR targets used by the loss.
    encoded = image_processor(images=[image], annotations=[annotations], return_tensors="pt")
    return {
        "pixel_values": _take_first_or_value(encoded["pixel_values"]),
        "pixel_mask": _take_first_or_value(encoded["pixel_mask"]) if "pixel_mask" in encoded else None,
        "labels": _take_first_or_value(encoded["labels"]),
        "image": image,
    }


def count_classes(split: Dataset, class_names: list[str]) -> dict[str, int]:
    counts = {name: 0 for name in class_names}
    for sample in split:
        for category_id in sample["objects"]["category"]:
            counts[class_names[int(category_id)]] += 1
    return counts


def maybe_limit_split(split: Dataset, limit: int | None) -> Dataset:
    if limit is None:
        return split
    return split.select(range(min(limit, len(split))))


def load_cppe5_splits(config: ProjectConfig) -> tuple[DatasetDict, DatasetMetadata]:
    _require_datasets()
    raw = load_dataset(config.data.dataset_name, cache_dir=config.data.cache_dir)
    train_name = config.data.train_split_name
    validation_name = config.data.validation_split_name
    test_name = config.data.test_split_name

    if validation_name not in raw:
        split_train = raw[train_name].train_test_split(
            test_size=config.data.validation_split,
            shuffle=True,
            seed=config.seed,
        )
        prepared = DatasetDict(
            {
                train_name: maybe_limit_split(split_train["train"], config.data.max_train_samples),
                validation_name: maybe_limit_split(split_train["test"], config.data.max_val_samples),
                test_name: maybe_limit_split(raw[test_name], config.data.max_test_samples),
            }
        )
    else:
        prepared = DatasetDict(
            {
                train_name: maybe_limit_split(raw[train_name], config.data.max_train_samples),
                validation_name: maybe_limit_split(raw[validation_name], config.data.max_val_samples),
                test_name: maybe_limit_split(raw[test_name], config.data.max_test_samples),
            }
        )

    category_feature = raw[train_name].features["objects"]["category"].feature
    class_names = list(category_feature.names)
    id2label = {idx: label for idx, label in enumerate(class_names)}
    label2id = {label: idx for idx, label in id2label.items()}
    metadata = DatasetMetadata(
        id2label=id2label,
        label2id=label2id,
        split_sizes={split_name: len(split) for split_name, split in prepared.items()},
        class_distribution={
            split_name: count_classes(split, class_names) for split_name, split in prepared.items()
        },
        schema=features_to_dict(raw[train_name].features),
    )
    return prepared, metadata


class DetrDetectionDataset:
    def __init__(
        self,
        split: Dataset | None = None,
        image_processor: Any | None = None,
        id2label: dict[int, str] | None = None,
        *,
        hf_split: Dataset | None = None,
        label_names: list[str] | None = None,
        transform: Any | None = None,
    ) -> None:
        self.split = split if split is not None else hf_split
        if self.split is None:
            raise ValueError("A dataset split must be provided.")
        self.image_processor = image_processor
        if id2label is None and label_names is not None:
            id2label = {idx: label for idx, label in enumerate(label_names)}
        self.id2label = id2label or {}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.split[index]
        prepared = prepare_training_sample(sample, self.image_processor)
        image = prepared["image"]
        ground_truth = extract_ground_truth(sample, self.id2label)
        height = int(sample.get("height", image.height))
        width = int(sample.get("width", image.width))
        image_id = int(sample.get("image_id", index))
        return {
            "pixel_values": prepared["pixel_values"],
            "pixel_mask": prepared["pixel_mask"],
            "labels": prepared["labels"],
            "image_id": image_id,
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
            "gt_boxes": (
                torch.tensor([item["bbox_xyxy"] for item in ground_truth], dtype=torch.float32)
                if ground_truth
                else torch.zeros((0, 4), dtype=torch.float32)
            ),
            "gt_labels": (
                torch.tensor([item["label_id"] for item in ground_truth], dtype=torch.int64)
                if ground_truth
                else torch.zeros((0,), dtype=torch.int64)
            ),
            "gt_records": [
                {
                    "label_id": item["label_id"],
                    "label": item["label"],
                    "score": None,
                    "box": item["bbox_xyxy"],
                }
                for item in ground_truth
            ],
            "image": image,
            "metadata": {
                "image_id": image_id,
                "image": image,
                "width": width,
                "height": height,
                "orig_size": (height, width),
                "ground_truth": ground_truth,
            },
        }


def load_raw_dataset(config: ProjectConfig) -> DatasetDict:
    raw_splits, _ = load_cppe5_splits(config)
    return raw_splits


def build_dataset_bundle(config: ProjectConfig, image_processor: Any) -> DatasetBundle:
    raw_splits, metadata = load_cppe5_splits(config)
    train_dataset = DetrDetectionDataset(
        raw_splits[config.data.train_split_name], image_processor, metadata.id2label
    )
    validation_dataset = DetrDetectionDataset(
        raw_splits[config.data.validation_split_name], image_processor, metadata.id2label
    )
    test_dataset = None
    if config.data.test_split_name in raw_splits:
        test_dataset = DetrDetectionDataset(
            raw_splits[config.data.test_split_name], image_processor, metadata.id2label
        )
    return DatasetBundle(
        raw_splits=raw_splits,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        metadata=metadata,
    )


def save_dataset_artifacts(metadata: DatasetMetadata, output_dir: str | Path) -> None:
    output_dir = ensure_dir(output_dir)
    write_json(metadata.schema, output_dir / "dataset_schema.json")
    write_json(
        {
            "split_sizes": metadata.split_sizes,
            "class_distribution": metadata.class_distribution,
            "id2label": metadata.id2label,
            "label2id": metadata.label2id,
        },
        output_dir / "dataset_summary.json",
    )
