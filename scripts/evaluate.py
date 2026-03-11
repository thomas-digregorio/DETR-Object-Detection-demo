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
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned DETR checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved checkpoint directory.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--split", default=None, choices=["validation", "test"])
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, overrides=args.override)
    if args.split:
        config.evaluation.split = args.split

    setup_logging()
    logger = get_logger("evaluate")
    set_seed(config.seed)
    device = select_device()
    log_device_summary(logger)

    model, image_processor = load_checkpoint(args.checkpoint)
    model = model.to(device)
    dataset_bundle = build_dataset_bundle(config, image_processor)
    split_name = config.eval.split
    dataset = (
        dataset_bundle.validation_dataset
        if split_name == config.data.validation_split_name
        else dataset_bundle.test_dataset
    )
    raw_split = dataset_bundle.raw_splits[split_name]
    dataloader = DataLoader(
        dataset,
        batch_size=config.eval.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.train.num_workers > 0,
        collate_fn=build_collate_fn(image_processor),
    )

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(args.checkpoint).resolve().parent.parent / "evaluation"
    )
    metrics, per_image_rows, failure_summary = evaluate_model(
        model=model,
        image_processor=image_processor,
        dataloader=dataloader,
        device=device,
        id2label=dataset_bundle.metadata.id2label,
        threshold=config.eval.threshold,
        iou_threshold=config.eval.iou_threshold,
        output_dir=output_dir,
        split_name=split_name,
        visualize_limit=max(config.eval.visualize_limit, config.examples.num_examples),
    )
    build_example_manifest(
        per_image_rows=per_image_rows,
        raw_split=raw_split,
        output_dir=output_dir / "examples",
        id2label=dataset_bundle.metadata.id2label,
        num_examples=config.examples.num_examples,
    )
    logger.info("Evaluation complete. Metrics: %s", metrics)
    logger.info("Failure analysis written to %s", output_dir / f"{split_name}_failure_analysis.json")
    logger.info("Example gallery cached under %s", output_dir / "examples")
    logger.info("Saved %s example rows", len(per_image_rows))
    logger.info("Failure summary keys: %s", list(failure_summary.keys()))


if __name__ == "__main__":
    main()
