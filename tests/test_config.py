from pathlib import Path

from src.config import load_config


def test_config_overrides_are_applied(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
model:
  checkpoint: facebook/detr-resnet-50
train:
  epochs: 8
  batch_size: 4
""",
        encoding="utf-8",
    )

    config = load_config(config_path, overrides=["train.epochs=3", "train.batch_size=2", "wandb.enabled=false"])

    assert config.train.epochs == 3
    assert config.train.batch_size == 2
    assert config.wandb.enabled is False
