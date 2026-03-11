from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collate import build_collate_fn
from src.config import load_config, save_config as save_yaml_config
from src.dataset import build_dataset_bundle, save_dataset_artifacts
from src.evaluator import evaluate_model
from src.gallery import build_example_manifest
from src.model import load_checkpoint, load_image_processor, load_model
from src.trainer import train_model
from src.utils import (
    ensure_dir,
    get_logger,
    log_device_summary,
    resolve_run_dir,
    select_device,
    set_seed,
    setup_logging,
    write_latest_run,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DETR on CPPE-5.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotlist override, e.g. training.epochs=4",
    )
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, overrides=args.override)
    if args.run_name:
        config.run_name = args.run_name

    setup_logging()
    logger = get_logger("train")
    set_seed(config.seed)
    device = select_device()
    log_device_summary(logger)

    run_dir = resolve_run_dir(config)
    ensure_dir(run_dir / "artifacts")
    save_yaml_config(config, run_dir / "config_resolved.yaml")
    write_json(config.to_dict(), run_dir / "artifacts" / "config_snapshot.json")
    write_json(log_device_summary(logger), run_dir / "system_info.json")
    write_latest_run(run_dir, config.output_root)

    image_processor = load_image_processor(
        config.model_name,
        shortest_edge=config.model.shortest_edge,
        longest_edge=config.model.longest_edge,
    )
    dataset_bundle = build_dataset_bundle(config, image_processor)
    save_dataset_artifacts(dataset_bundle.metadata, run_dir / "artifacts")
    write_json(dataset_bundle.metadata.schema, run_dir / "dataset_schema.json")
    write_json(
        {
            "feature_schema": dataset_bundle.metadata.schema,
            "split_class_counts": dataset_bundle.metadata.class_distribution,
            "split_sizes": dataset_bundle.metadata.split_sizes,
        },
        run_dir / "dataset_summary.json",
    )
    write_json(
        {
            "id2label": dataset_bundle.metadata.id2label,
            "label2id": dataset_bundle.metadata.label2id,
        },
        run_dir / "label_mapping.json",
    )

    collate_fn = build_collate_fn(image_processor)
    train_loader = DataLoader(
        dataset_bundle.train_dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.train.num_workers > 0,
        collate_fn=collate_fn,
    )
    validation_loader = DataLoader(
        dataset_bundle.validation_dataset,
        batch_size=config.eval.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.train.num_workers > 0,
        collate_fn=collate_fn,
    )

    model = load_model(
        config.model_name,
        id2label=dataset_bundle.metadata.id2label,
        label2id=dataset_bundle.metadata.label2id,
    ).to(device)

    train_summary = train_model(
        model=model,
        image_processor=image_processor,
        train_dataloader=train_loader,
        validation_dataloader=validation_loader,
        config=config,
        run_dir=run_dir,
        device=device,
        id2label=dataset_bundle.metadata.id2label,
        logger=logger,
    )

    best_model, best_processor = load_checkpoint(run_dir / "checkpoints" / "best")
    best_model = best_model.to(device)
    final_eval_dir = run_dir / "evaluation"
    metrics, per_image_rows, failure_summary = evaluate_model(
        model=best_model,
        image_processor=best_processor,
        dataloader=validation_loader,
        device=device,
        id2label=dataset_bundle.metadata.id2label,
        threshold=config.eval.threshold,
        iou_threshold=config.eval.iou_threshold,
        output_dir=final_eval_dir,
        split_name=config.data.validation_split_name,
        visualize_limit=max(config.eval.visualize_limit, config.examples.num_examples),
    )
    write_json(train_summary, run_dir / "artifacts" / "train_summary.json")
    write_json(failure_summary, run_dir / "artifacts" / "failure_analysis.json")

    build_example_manifest(
        per_image_rows=per_image_rows,
        raw_split=dataset_bundle.raw_splits[config.data.validation_split_name],
        output_dir=run_dir / "examples",
        id2label=dataset_bundle.metadata.id2label,
        num_examples=config.examples.num_examples,
    )
    write_json(metrics, run_dir / "artifacts" / "best_validation_metrics.json")
    logger.info("Training complete. Artifacts saved to %s", run_dir)


if __name__ == "__main__":
    main()
