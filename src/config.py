from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ModelConfig:
    name: str = "facebook/detr-resnet-50"
    shortest_edge: int = 800
    longest_edge: int = 1333


@dataclass(slots=True)
class DataConfig:
    dataset_name: str = "rishitdagli/cppe-5"
    cache_dir: str = "data/hf_cache"
    validation_split: float = 0.15
    train_split_name: str = "train"
    validation_split_name: str = "validation"
    test_split_name: str = "test"
    max_train_samples: int | None = None
    max_val_samples: int | None = None
    max_test_samples: int | None = None


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 8
    batch_size: int = 4
    learning_rate: float = 2.0e-5
    weight_decay: float = 1.0e-4
    gradient_clip_norm: float = 0.1
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    num_workers: int = 4
    mixed_precision: bool = True
    resume_from_checkpoint: str | None = None
    log_every_n_steps: int = 10


@dataclass(slots=True)
class EvalConfig:
    batch_size: int = 4
    threshold: float = 0.3
    iou_threshold: float = 0.5
    visualize_limit: int = 12
    split: str = "validation"


@dataclass(slots=True)
class ExampleConfig:
    num_examples: int = 10
    threshold: float = 0.3
    cache_predictions: bool = True


@dataclass(slots=True)
class PathsConfig:
    outputs_dir: str = "outputs"


@dataclass(slots=True)
class WandbConfig:
    enabled: bool = True
    project: str = "detr-demo"
    entity: str | None = None
    mode: str = "online"
    tags: list[str] = field(default_factory=lambda: ["detr", "cppe5", "demo"])


@dataclass(slots=True)
class AppConfig:
    title: str = "DETR CPPE-5 Demo"
    default_threshold: float = 0.3
    default_run_dir: str | None = None


@dataclass(slots=True)
class ProjectConfig:
    project_name: str = "DETR CPPE-5 Demo"
    seed: int = 42
    run_name: str | None = None
    image_size_note: str = (
        "DETR resizes images through the image processor using shortest-edge/longest-edge rules."
    )
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    examples: ExampleConfig = field(default_factory=ExampleConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    app: AppConfig = field(default_factory=AppConfig)

    @property
    def model_name(self) -> str:
        return self.model.name

    @property
    def train(self) -> TrainConfig:
        return self.training

    @property
    def eval(self) -> EvalConfig:
        return self.evaluation

    @property
    def output_root(self) -> str:
        return self.paths.outputs_dir

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        normalized = normalize_legacy_keys(raw)
        return cls(
            project_name=normalized["project_name"],
            seed=normalized["seed"],
            run_name=normalized.get("run_name"),
            image_size_note=normalized["image_size_note"],
            model=ModelConfig(**normalized["model"]),
            data=DataConfig(**normalized["data"]),
            training=TrainConfig(**normalized["training"]),
            evaluation=EvalConfig(**normalized["evaluation"]),
            examples=ExampleConfig(**normalized["examples"]),
            paths=PathsConfig(**normalized["paths"]),
            wandb=WandbConfig(**normalized["wandb"]),
            app=AppConfig(**normalized["app"]),
        )


def default_config_dict() -> dict[str, Any]:
    return asdict(ProjectConfig())


def deep_merge(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in incoming.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def set_nested_value(payload: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    current = payload
    for key in keys[:-1]:
        current = current.setdefault(key, {})
    current[keys[-1]] = value


def parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ValueError(f"Override must look like section.key=value, got: {text}")
    key, raw_value = text.split("=", 1)
    return key, yaml.safe_load(raw_value)


def apply_overrides(config_data: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    merged = dict(config_data)
    for override in overrides or []:
        key, value = parse_override(override)
        set_nested_value(merged, key, value)
    return merged


def normalize_legacy_keys(raw: dict[str, Any]) -> dict[str, Any]:
    data = deep_merge(default_config_dict(), raw)
    if "model_name" in raw:
        data["model"]["name"] = raw["model_name"]
    if raw.get("model", {}).get("checkpoint"):
        data["model"]["name"] = raw["model"]["checkpoint"]
        data["model"].pop("checkpoint", None)
    if "train" in raw:
        data["training"] = deep_merge(data["training"], raw["train"])
    if "eval" in raw:
        data["evaluation"] = deep_merge(data["evaluation"], raw["eval"])
    if "output_root" in raw:
        data["paths"]["outputs_dir"] = raw["output_root"]
    if raw.get("data", {}).get("train_split"):
        data["data"]["train_split_name"] = raw["data"]["train_split"]
    if raw.get("data", {}).get("validation_split_name"):
        data["data"]["validation_split_name"] = raw["data"]["validation_split_name"]
    if raw.get("data", {}).get("test_split"):
        data["data"]["test_split_name"] = raw["data"]["test_split"]
    return data


def load_config(config_path: str | Path, overrides: list[str] | None = None) -> ProjectConfig:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    raw = apply_overrides(raw, overrides)
    return ProjectConfig.from_dict(raw)


def save_config(config: ProjectConfig, destination: str | Path) -> None:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
