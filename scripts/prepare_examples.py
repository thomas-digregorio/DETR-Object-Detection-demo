from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.dataset import build_dataset_bundle
from src.gallery import build_example_manifest, load_per_image_results
from src.model import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cached validation examples for the Streamlit app.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--per-image-results", required=True, help="Path to validation_per_image.jsonl")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, overrides=args.override)
    _, image_processor = load_checkpoint(args.checkpoint)
    dataset_bundle = build_dataset_bundle(config, image_processor)
    per_image_rows = load_per_image_results(args.per_image_results)
    output_dir = Path(args.output_dir) if args.output_dir else Path(args.per_image_results).parent / "examples"

    build_example_manifest(
        per_image_rows=per_image_rows,
        raw_split=dataset_bundle.raw_splits[config.data.validation_split_name],
        output_dir=output_dir,
        id2label=dataset_bundle.metadata.id2label,
        num_examples=config.examples.num_examples,
    )


if __name__ == "__main__":
    main()
