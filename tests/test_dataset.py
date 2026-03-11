import torch
from PIL import Image

from src.dataset import DetrDetectionDataset, format_image_annotations_as_coco


class DummyProcessor:
    def __call__(self, images, annotations, return_tensors="pt"):
        assert len(images) == 1
        assert len(annotations) == 1
        return {
            "pixel_values": torch.zeros((1, 3, 16, 16), dtype=torch.float32),
            "pixel_mask": torch.ones((1, 16, 16), dtype=torch.int64),
            "labels": [{"class_labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]])}],
        }


def test_format_image_annotations_as_coco() -> None:
    annotations = format_image_annotations_as_coco(
        image_id=7,
        categories=[0, 2],
        areas=[16.0, 25.0],
        boxes=[[1.0, 2.0, 4.0, 4.0], [5.0, 6.0, 5.0, 5.0]],
    )
    assert annotations["image_id"] == 7
    assert len(annotations["annotations"]) == 2
    assert annotations["annotations"][1]["category_id"] == 2


def test_dataset_item_structure() -> None:
    fake_split = [
        {
            "image_id": 42,
            "image": Image.new("RGB", (32, 32), color=(255, 255, 255)),
            "objects": {
                "bbox": [[4.0, 6.0, 10.0, 12.0]],
                "category": [0],
                "area": [120.0],
            },
        }
    ]
    dataset = DetrDetectionDataset(
        hf_split=fake_split,
        image_processor=DummyProcessor(),
        label_names=["mask"],
        transform=None,
    )

    item = dataset[0]

    assert item["image_id"] == 42
    assert item["pixel_values"].shape == (3, 16, 16)
    assert item["pixel_mask"].shape == (16, 16)
    assert item["gt_boxes"].shape == (1, 4)
    assert item["gt_labels"].tolist() == [0]
    assert len(item["gt_records"]) == 1
