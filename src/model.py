from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

try:  # pragma: no cover - optional during lightweight local checks
    from transformers import AutoImageProcessor, AutoModelForObjectDetection, get_scheduler
except ImportError:  # pragma: no cover - dependency installed for real runs
    AutoImageProcessor = None  # type: ignore[assignment]
    AutoModelForObjectDetection = None  # type: ignore[assignment]
    get_scheduler = None  # type: ignore[assignment]

from .config import ProjectConfig


def _require_transformers() -> None:
    if AutoImageProcessor is None or AutoModelForObjectDetection is None or get_scheduler is None:
        raise ImportError("transformers is required. Install the project requirements first.")


def load_image_processor(
    model_name: str,
    shortest_edge: int,
    longest_edge: int,
    use_fast: bool = True,
) -> Any:
    _require_transformers()
    return AutoImageProcessor.from_pretrained(
        model_name,
        use_fast=use_fast,
        size={"shortest_edge": shortest_edge, "longest_edge": longest_edge},
    )


def build_image_processor(config: ProjectConfig, checkpoint: str | None = None) -> Any:
    return load_image_processor(
        model_name=checkpoint or config.model.name,
        shortest_edge=config.model.shortest_edge,
        longest_edge=config.model.longest_edge,
    )


def load_model(
    model_name: str,
    id2label: dict[int, str],
    label2id: dict[str, int],
) -> Any:
    _require_transformers()
    # DETR learns a fixed set of object queries. The model predicts a set, and Hungarian
    # matching aligns those slots with ground-truth objects during training.
    return AutoModelForObjectDetection.from_pretrained(
        model_name,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )


def build_model(
    config: ProjectConfig,
    id2label: dict[int, str],
    label2id: dict[str, int],
    checkpoint_path: str | None = None,
) -> Any:
    return load_model(checkpoint_path or config.model.name, id2label=id2label, label2id=label2id)


def build_optimizer(model: torch.nn.Module, config: ProjectConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
    )


def build_scheduler(optimizer: torch.optim.Optimizer, total_training_steps: int, config: ProjectConfig) -> Any:
    _require_transformers()
    warmup_steps = int(total_training_steps * config.train.warmup_ratio)
    return get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )


def save_checkpoint(model: Any, processor: Any, checkpoint_dir: str | Path) -> None:
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    processor.save_pretrained(checkpoint_dir)


def load_checkpoint(checkpoint_dir: str | Path) -> tuple[Any, Any]:
    _require_transformers()
    checkpoint_dir = Path(checkpoint_dir)
    model = AutoModelForObjectDetection.from_pretrained(checkpoint_dir)
    processor = AutoImageProcessor.from_pretrained(checkpoint_dir)
    return model, processor
