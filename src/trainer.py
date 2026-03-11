from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from .config import ProjectConfig
from .evaluator import evaluate_model
from .model import build_optimizer, build_scheduler, save_checkpoint
from .utils import WandbLogger, labels_to_device, write_json


def _trainer_state_path(run_dir: Path) -> Path:
    return run_dir / "checkpoints" / "trainer_state.pt"


def save_trainer_state(
    run_dir: Path,
    epoch: int,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    history: list[dict[str, Any]],
    best_loss: float,
) -> None:
    _trainer_state_path(run_dir).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "history": history,
            "best_loss": best_loss,
        },
        _trainer_state_path(run_dir),
    )


def maybe_resume_training(
    model: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    resume_dir: str | Path | None,
) -> tuple[int, list[dict[str, Any]], float]:
    if resume_dir is None:
        return 0, [], float("inf")

    state_path = Path(resume_dir) / "trainer_state.pt"
    state = torch.load(state_path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scheduler.load_state_dict(state["scheduler_state_dict"])
    raw_history = state["history"]
    if isinstance(raw_history, dict):
        raw_history = raw_history.get("epochs", [])
    return int(state["epoch"]) + 1, list(raw_history), float(state["best_loss"])


def train_model(
    model: Any,
    image_processor: Any,
    train_dataloader: Any,
    validation_dataloader: Any,
    config: ProjectConfig,
    run_dir: Path,
    device: torch.device,
    id2label: dict[int, str],
    logger: Any,
) -> dict[str, Any]:
    optimizer = build_optimizer(model, config)
    total_optimizer_steps = math.ceil(
        len(train_dataloader) / max(config.train.gradient_accumulation_steps, 1)
    ) * config.train.epochs
    scheduler = build_scheduler(optimizer, total_optimizer_steps, config)
    start_epoch, history, best_loss = maybe_resume_training(
        model,
        optimizer,
        scheduler,
        config.train.resume_from_checkpoint,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and config.train.mixed_precision,
    )
    wandb_logger = WandbLogger(config, run_dir, logger)

    label_mappings_path = run_dir / "artifacts" / "label_mappings.json"
    label_mappings_path.parent.mkdir(parents=True, exist_ok=True)
    write_json({"id2label": id2label, "label2id": {v: k for k, v in id2label.items()}}, label_mappings_path)

    global_step = 0
    for epoch in range(start_epoch, config.train.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0

        for step, batch in enumerate(train_dataloader, start=1):
            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch["pixel_mask"].to(device)
            labels = labels_to_device(batch["labels"], device)

            # DETR performs set prediction: a fixed bank of object queries competes to explain
            # the scene, and Hungarian matching chooses which query is responsible for each object.
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda" and config.train.mixed_precision,
            ):
                outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
                loss = outputs.loss / config.train.gradient_accumulation_steps

            scaler.scale(loss).backward()
            epoch_loss += float(outputs.loss.item())

            should_step = (
                step % config.train.gradient_accumulation_steps == 0
                or step == len(train_dataloader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), config.train.gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if step % config.train.log_every_n_steps == 0:
                logger.info(
                    "Epoch %s/%s | step %s/%s | loss %.4f",
                    epoch + 1,
                    config.train.epochs,
                    step,
                    len(train_dataloader),
                    float(outputs.loss.item()),
                )

        train_loss = epoch_loss / max(len(train_dataloader), 1)
        evaluation_dir = run_dir / "evaluation" / f"epoch_{epoch + 1:02d}"
        validation_metrics, _, _ = evaluate_model(
            model=model,
            image_processor=image_processor,
            dataloader=validation_dataloader,
            device=device,
            id2label=id2label,
            threshold=config.eval.threshold,
            iou_threshold=config.eval.iou_threshold,
            output_dir=evaluation_dir,
            split_name="validation",
            visualize_limit=config.eval.visualize_limit,
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train": {"loss": train_loss},
            "train_loss": train_loss,
            "validation": validation_metrics,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(epoch_record)
        write_json({"epochs": history}, run_dir / "training_history.json")
        wandb_logger.log(
            {
                "epoch": epoch + 1,
                "train/loss": train_loss,
                "validation/loss": validation_metrics["loss"],
                "validation/precision": validation_metrics["precision"],
                "validation/recall": validation_metrics["recall"],
                "validation/f1": validation_metrics["f1"],
                "validation/map": validation_metrics.get("map"),
                "validation/map_50": validation_metrics.get("map_50"),
                "lr": scheduler.get_last_lr()[0],
            },
            step=global_step,
        )

        logger.info(
            "Epoch %s complete | train_loss=%.4f | val_loss=%.4f | val_map=%.4f",
            epoch + 1,
            train_loss,
            validation_metrics["loss"],
            float(validation_metrics.get("map") or 0.0),
        )

        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            save_checkpoint(model, image_processor, run_dir / "checkpoints" / "best")
            write_json(epoch_record, run_dir / "checkpoints" / "best" / "metrics.json")

        save_trainer_state(run_dir, epoch, model, optimizer, scheduler, history, best_loss)

    save_checkpoint(model, image_processor, run_dir / "checkpoints" / "final")
    write_json(history[-1] if history else {}, run_dir / "checkpoints" / "final" / "metrics.json")
    wandb_logger.finish()
    return {"history": history, "best_loss": best_loss, "run_dir": str(run_dir)}
