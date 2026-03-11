from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .config import ProjectConfig

LOGGER_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOGGER_FORMAT, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(payload: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)


def save_json(path: str | Path, payload: Any, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, default=json_default)


def write_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=json_default) + "\n")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_json(path: str | Path) -> Any:
    return read_json(path)


def save_yaml(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device() -> torch.device:
    return select_device()


def device_summary() -> dict[str, Any]:
    summary = {
        "python_version": os.sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device": str(select_device()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    return summary


def log_device_summary(logger: logging.Logger) -> dict[str, Any]:
    summary = device_summary()
    logger.info("Torch version: %s", summary["torch_version"])
    logger.info("CUDA available: %s", summary["cuda_available"])
    logger.info("CUDA version: %s", summary["cuda_version"])
    logger.info("GPU name: %s", summary["gpu_name"] or "CPU only")
    if not summary["cuda_available"]:
        logger.warning("CUDA is unavailable. Training will fall back to CPU, which is much slower.")
    return summary


def log_system_info() -> dict[str, Any]:
    logger = get_logger("system")
    return log_device_summary(logger)


def resolve_run_dir(config: ProjectConfig) -> Path:
    root = ensure_dir(config.output_root)
    run_name = config.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
    return ensure_dir(root / run_name)


def create_run_dir(output_root: str | Path, experiment_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ensure_dir(Path(output_root) / f"{experiment_name}-{timestamp}")


def write_latest_run(run_dir: str | Path, outputs_root: str | Path = "outputs") -> None:
    target = ensure_dir(outputs_root) / "latest_run.txt"
    target.write_text(str(Path(run_dir).resolve()), encoding="utf-8")


def find_latest_run(output_root: str | Path) -> Path | None:
    target = Path(output_root) / "latest_run.txt"
    if target.exists():
        candidate = Path(target.read_text(encoding="utf-8").strip())
        if candidate.exists():
            return candidate
    root = Path(output_root)
    if not root.exists():
        return None
    candidates = [path for path in root.iterdir() if path.is_dir()]
    return max(candidates, key=lambda item: item.stat().st_mtime) if candidates else None


def config_snapshot(config: ProjectConfig) -> dict[str, Any]:
    payload = config.to_dict()
    payload["environment"] = device_summary()
    return payload


def save_config(config: ProjectConfig, path: str | Path) -> None:
    write_json(config_snapshot(config), path)


def flatten_dict(values: dict[str, Any], prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in values.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_dict(value, full_key))
        elif isinstance(value, (int, float)):
            flattened[full_key] = float(value)
    return flattened


def flatten_for_logging(payload: dict[str, Any], prefix: str = "") -> dict[str, float]:
    return flatten_dict(payload, prefix)


def labels_to_device(
    labels: list[dict[str, torch.Tensor]], device: torch.device
) -> list[dict[str, torch.Tensor]]:
    return [{key: value.to(device) for key, value in label.items()} for label in labels]


def move_labels_to_device(
    labels: list[dict[str, torch.Tensor]], device: torch.device
) -> list[dict[str, torch.Tensor]]:
    return labels_to_device(labels, device)


def format_seconds(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


class Timer:
    def __init__(self) -> None:
        self._start = datetime.now()

    def elapsed(self) -> float:
        return (datetime.now() - self._start).total_seconds()


class WandbLogger:
    def __init__(self, config: ProjectConfig, run_dir: Path, logger: logging.Logger) -> None:
        self.logger = logger
        self.run = None
        if not config.wandb.enabled:
            return
        try:
            import wandb

            self.run = wandb.init(
                project=config.wandb.project,
                entity=config.wandb.entity,
                config=config.to_dict(),
                dir=str(run_dir),
                mode=config.wandb.mode,
                tags=config.wandb.tags,
                name=run_dir.name,
            )
        except Exception as exc:  # pragma: no cover - depends on local credentials
            self.logger.warning("wandb init failed; continuing without remote logging: %s", exc)

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
