from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


def _pad_pixel_values(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    pixel_values = [item["pixel_values"] for item in batch]
    max_height = max(int(tensor.shape[-2]) for tensor in pixel_values)
    max_width = max(int(tensor.shape[-1]) for tensor in pixel_values)

    padded = pixel_values[0].new_zeros((len(pixel_values), pixel_values[0].shape[0], max_height, max_width))
    pixel_mask = torch.zeros((len(pixel_values), max_height, max_width), dtype=torch.bool)

    for index, tensor in enumerate(pixel_values):
        height = int(tensor.shape[-2])
        width = int(tensor.shape[-1])
        padded[index, :, :height, :width] = tensor
        pixel_mask[index, :height, :width] = True

    return padded, pixel_mask


def build_collate_fn(processor: Any) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        pixel_values, pixel_mask = _pad_pixel_values(batch)
        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "labels": [item["labels"] for item in batch],
            "metadata": [item["metadata"] for item in batch],
        }

    return collate_fn


class DetrCollator:
    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        return build_collate_fn(self.processor)(batch)
