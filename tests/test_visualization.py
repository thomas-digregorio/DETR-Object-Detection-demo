from __future__ import annotations

from PIL import Image

from src.visualization import draw_detections


def test_draw_detections_returns_pil_image() -> None:
    image = Image.new("RGB", (128, 128), color="white")

    rendered = draw_detections(
        image=image,
        detections=[
            {
                "label": "Mask",
                "score": 0.97,
                "box": [8, 8, 64, 64],
            }
        ],
        class_colors={"Mask": "#ff0000"},
        title="Prediction",
    )

    assert isinstance(rendered, Image.Image)
    assert rendered.size == image.size
