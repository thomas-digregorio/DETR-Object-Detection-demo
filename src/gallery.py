from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .evaluator import select_gallery_examples
from .utils import ensure_dir, write_json, write_jsonl
from .visualization import build_class_colors, save_visualization_bundle


def load_per_image_results(results_path: str | Path) -> list[dict[str, Any]]:
    with Path(results_path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_example_manifest(
    per_image_rows: list[dict[str, Any]],
    raw_split: Any,
    output_dir: str | Path,
    id2label: dict[int, str],
    num_examples: int,
) -> dict[str, Any]:
    output_dir = ensure_dir(output_dir)
    selected = select_gallery_examples(per_image_rows, num_examples=num_examples)
    image_lookup = {int(sample["image_id"]): sample for sample in raw_split}
    class_colors = build_class_colors([id2label[idx] for idx in sorted(id2label)])
    manifest_rows = []

    for row in selected:
        sample = image_lookup[int(row["image_id"])]
        image = sample["image"].convert("RGB")
        files = save_visualization_bundle(
            image=image,
            ground_truth=row["ground_truth"],
            predictions=row["predictions"],
            output_dir=output_dir / "images",
            stem=f"example_{row['image_id']}",
            class_colors=class_colors,
        )
        thumbnail_path = output_dir / "thumbs" / f"example_{row['image_id']}.png"
        thumbnail_path.parent.mkdir(parents=True, exist_ok=True)
        thumbnail = image.copy()
        thumbnail.thumbnail((256, 256))
        thumbnail.save(thumbnail_path)
        manifest_rows.append(
            {
                **row,
                "original_image": files["original"],
                "ground_truth_image": files["ground_truth"],
                "prediction_image": files["prediction"],
                "side_by_side": files["side_by_side"],
                "ground_truth_objects": row["ground_truth"],
                "predicted_objects": row["predictions"],
                "thumbnail": str(thumbnail_path),
                "visualizations": files,
            }
        )

    manifest = {
        "num_examples": len(manifest_rows),
        "id2label": id2label,
        "examples": manifest_rows,
    }
    write_json(manifest, output_dir / "manifest.json")
    write_jsonl(manifest_rows, output_dir / "manifest.jsonl")
    return manifest


def copy_latest_metrics(source_dir: str | Path, target_dir: str | Path) -> None:
    source_dir = Path(source_dir)
    target_dir = ensure_dir(target_dir)
    for name in ("validation_metrics.json", "validation_per_image.csv", "validation_per_image.jsonl"):
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, target_dir / name)
