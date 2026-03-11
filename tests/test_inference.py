from pathlib import Path

import torch
from PIL import Image

from src.config import ProjectConfig
from src.inference import Predictor, predict_image
from src.visualization import build_color_map, save_example_visuals


class DummyInferenceProcessor:
    def __call__(self, images, return_tensors="pt"):
        assert len(images) == 1
        return {"pixel_values": torch.zeros((1, 3, 16, 16), dtype=torch.float32)}

    def post_process_object_detection(self, outputs, threshold, target_sizes):
        assert threshold == 0.35
        assert target_sizes.shape == (1, 2)
        return [
            {
                "boxes": torch.tensor([[1.0, 2.0, 11.0, 12.0]]),
                "scores": torch.tensor([0.91]),
                "labels": torch.tensor([0]),
            }
        ]


class DummyModel(torch.nn.Module):
    def forward(self, **kwargs):
        return {"logits": kwargs["pixel_values"].mean()}


def test_predict_image_returns_detection() -> None:
    predictor = Predictor(
        model=DummyModel(),
        image_processor=DummyInferenceProcessor(),
        id2label={0: "mask"},
        device=torch.device("cpu"),
        config=ProjectConfig(),
    )

    result = predict_image(predictor, Image.new("RGB", (32, 32), color=(255, 255, 255)), threshold=0.35)

    assert len(result["detections"]) == 1
    assert result["detections"][0]["label"] == "mask"


def test_visualization_files_are_created(tmp_path: Path) -> None:
    colors = build_color_map({0: "mask"})
    paths = save_example_visuals(
        image=Image.new("RGB", (64, 64), color=(250, 250, 250)),
        gt_records=[{"label_id": 0, "label": "mask", "score": None, "box": [4, 4, 24, 24]}],
        pred_records=[{"label_id": 0, "label": "mask", "score": 0.88, "box": [6, 6, 22, 22]}],
        colors=colors,
        output_dir=tmp_path,
        image_stem="sample",
    )

    assert Path(paths["gt_image"]).exists()
    assert Path(paths["pred_image"]).exists()
    assert Path(paths["side_by_side"]).exists()
