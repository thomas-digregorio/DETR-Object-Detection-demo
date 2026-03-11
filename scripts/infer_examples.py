#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collate import build_collate_fn
from src.config import load_config
from src.dataset import build_dataset_bundle
from src.evaluator import evaluate_model
from src.gallery import build_example_manifest
from src.model import load_checkpoint
from src.utils import get_logger, log_device_summary, select_device, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-run validation inference and refresh cached example assets.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory to evaluate, usually checkpoints/best.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--output-dir", default=None, help="Defaults to <run>/evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, overrides=args.override)

    setup_logging()
    logger = get_logger("infer_examples")
    set_seed(config.seed)
    device = select_device()
    log_device_summary(logger)

    checkpoint_dir = Path(args.checkpoint).resolve()
    model, image_processor = load_checkpoint(checkpoint_dir)
    model = model.to(device)

    dataset_bundle = build_dataset_bundle(config, image_processor)
    validation_split = config.data.validation_split_name
    validation_loader = DataLoader(
        dataset_bundle.validation_dataset,
        batch_size=config.eval.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.train.num_workers > 0,
        collate_fn=build_collate_fn(image_processor),
    )

    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_dir.parent.parent / "evaluation"
    metrics, per_image_rows, _ = evaluate_model(
        model=model,
        image_processor=image_processor,
        dataloader=validation_loader,
        device=device,
        id2label=dataset_bundle.metadata.id2label,
        threshold=config.eval.threshold,
        iou_threshold=config.eval.iou_threshold,
        output_dir=output_dir,
        split_name=validation_split,
        visualize_limit=max(config.eval.visualize_limit, config.examples.num_examples),
    )
    build_example_manifest(
        per_image_rows=per_image_rows,
        raw_split=dataset_bundle.raw_splits[validation_split],
        output_dir=checkpoint_dir.parent.parent / "examples",
        id2label=dataset_bundle.metadata.id2label,
        num_examples=config.examples.num_examples,
    )
    logger.info("Refreshed example cache with metrics: %s", metrics)


if __name__ == "__main__":
    main()
