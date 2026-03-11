import torch

from src.collate import build_collate_fn


def test_build_collate_fn_pads_variable_size_images() -> None:
    collate_fn = build_collate_fn(processor=object())
    batch = [
        {
            "pixel_values": torch.ones((3, 8, 10), dtype=torch.float32),
            "labels": {"orig_size": torch.tensor([8, 10])},
            "metadata": {"image_id": 1},
        },
        {
            "pixel_values": torch.ones((3, 6, 7), dtype=torch.float32) * 2,
            "labels": {"orig_size": torch.tensor([6, 7])},
            "metadata": {"image_id": 2},
        },
    ]

    output = collate_fn(batch)

    assert output["pixel_values"].shape == (2, 3, 8, 10)
    assert output["pixel_mask"].shape == (2, 8, 10)
    assert output["pixel_mask"].dtype == torch.bool
    assert torch.all(output["pixel_mask"][0, :8, :10])
    assert torch.all(output["pixel_mask"][1, :6, :7])
    assert not torch.any(output["pixel_mask"][1, 6:, :])
    assert not torch.any(output["pixel_mask"][1, :, 7:])
    assert output["labels"][0]["orig_size"].tolist() == [8, 10]
    assert output["metadata"][1]["image_id"] == 2
