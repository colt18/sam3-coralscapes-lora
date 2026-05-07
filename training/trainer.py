"""SAM3 + LoRA trainer with wandb logging, checkpointing, and resume support."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.losses import MaskLoss

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        run_dir: str | Path,
    ) -> None:
        self.model = model
        self.processor = processor
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = config
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loss_fn = MaskLoss()
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.get("mixed_precision", True))

        self._setup_optimizer()
        self._setup_wandb()

        self.start_epoch = 0
        self.best_val_loss = float("inf")

    def _setup_optimizer(self) -> None:
        lr = self.cfg.get("learning_rate", 5e-5)
        wd = self.cfg.get("weight_decay", 0.01)
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)

        total_steps = (
            len(self.train_loader)
            * self.cfg.get("num_epochs", 100)
            // self.cfg.get("gradient_accumulation_steps", 8)
        )
        warmup = self.cfg.get("warmup_steps", 500)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(3.14159 * progress)).item()))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def _setup_wandb(self) -> None:
        self.use_wandb = WANDB_AVAILABLE and self.cfg.get("use_wandb", True)
        if self.use_wandb:
            try:
                wandb.init(
                    project=self.cfg.get("wandb_project", "sam3-coralscapes-lora"),
                    entity=self.cfg.get("wandb_entity", None),
                    name=self.cfg.get("run_name", None),
                    config=self.cfg,
                    resume="allow",
                )
            except Exception as e:
                print(f"[wandb] Login failed ({e}). Training continues without wandb.")
                self.use_wandb = False

    def _prepare_batch(self, batch: dict) -> tuple[dict, torch.Tensor]:
        """Run processor on batch images+texts, build GT masks at 288x288."""
        images_pil = batch["image_pil"]  # list of PIL images
        texts = batch["text"]            # list of strings

        inputs = self.processor(
            images=images_pil,
            text=list(texts),
            return_tensors="pt",
        )
        inputs_gpu: dict[str, torch.Tensor] = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs_gpu[k] = (
                    v.to(self.device).half()
                    if v.dtype == torch.float32
                    else v.to(self.device)
                )

        # Resize GT masks from crop size to model output size (288x288)
        gt_masks = batch["gt_mask"].unsqueeze(1).float().to(self.device)  # (B,1,H,W)
        gt_masks_resized = F.interpolate(gt_masks, size=(288, 288), mode="nearest")

        return inputs_gpu, gt_masks_resized

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.detector_model.train()
        accum_steps = self.cfg.get("gradient_accumulation_steps", 8)
        total_loss = total_bce = total_dice = 0.0
        n_batches = 0
        self.optimizer.zero_grad()

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False)
        for step, batch in enumerate(pbar):
            inputs_gpu, gt_masks = self._prepare_batch(batch)

            with torch.amp.autocast("cuda", enabled=self.cfg.get("mixed_precision", True)):
                out = self.model.detector_model(**inputs_gpu)
                losses = self.loss_fn(out["semantic_seg"].float(), gt_masks.float())

            self.scaler.scale(losses["loss"] / accum_steps).backward()

            if (step + 1) % accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad], 1.0
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()

            total_loss += losses["loss"].item()
            total_bce += losses["bce"].item()
            total_dice += losses["dice"].item()
            n_batches += 1
            pbar.set_postfix(loss=f"{losses['loss'].item():.4f}")

        return {
            "train/loss": total_loss / n_batches,
            "train/bce": total_bce / n_batches,
            "train/dice": total_dice / n_batches,
            "train/lr": self.scheduler.get_last_lr()[0],
        }

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> dict[str, float]:
        self.model.detector_model.eval()
        total_loss = total_bce = total_dice = 0.0
        n_batches = 0

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [val]", leave=False)
        for batch in pbar:
            inputs_gpu, gt_masks = self._prepare_batch(batch)

            with torch.amp.autocast("cuda", enabled=self.cfg.get("mixed_precision", True)):
                out = self.model.detector_model(**inputs_gpu)
                losses = self.loss_fn(out["semantic_seg"].float(), gt_masks.float())

            total_loss += losses["loss"].item()
            total_bce += losses["bce"].item()
            total_dice += losses["dice"].item()
            n_batches += 1

        return {
            "val/loss": total_loss / n_batches,
            "val/bce": total_bce / n_batches,
            "val/dice": total_dice / n_batches,
        }

    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False) -> None:
        # Save only LoRA weights (small)
        lora_state = {
            k: v for k, v in self.model.detector_model.state_dict().items()
            if "lora_" in k
        }
        ckpt = {
            "epoch": epoch,
            "lora_state_dict": lora_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "config": self.cfg,
        }
        path = self.run_dir / f"checkpoint_epoch{epoch:03d}.pt"
        torch.save(ckpt, path)
        if is_best:
            torch.save(ckpt, self.run_dir / "best_model.pt")

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        # Load LoRA weights into detector_model
        self.model.detector_model.load_state_dict(ckpt["lora_state_dict"], strict=False)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_val_loss = ckpt["metrics"].get("val/loss", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}, val_loss={self.best_val_loss:.4f}")

    def train(self) -> None:
        num_epochs = self.cfg.get("num_epochs", 100)
        ckpt_every = self.cfg.get("checkpoint_every_n_epochs", 5)
        patience = self.cfg.get("early_stopping_patience", 15)
        no_improve = 0

        print(f"Training for {num_epochs} epochs, run_dir={self.run_dir}")

        for epoch in range(self.start_epoch, num_epochs):
            t0 = time.time()
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.val_epoch(epoch)
            elapsed = time.time() - t0

            metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            is_best = val_metrics["val/loss"] < self.best_val_loss

            if is_best:
                self.best_val_loss = val_metrics["val/loss"]
                no_improve = 0
            else:
                no_improve += 1

            print(
                f"Epoch {epoch:3d} | "
                f"train_loss={train_metrics['train/loss']:.4f} "
                f"val_loss={val_metrics['val/loss']:.4f} "
                f"{'[BEST]' if is_best else ''} "
                f"({elapsed:.1f}s)"
            )

            if self.use_wandb:
                wandb.log(metrics)

            if (epoch + 1) % ckpt_every == 0 or is_best:
                self.save_checkpoint(epoch, metrics, is_best=is_best)

            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

        if self.use_wandb:
            wandb.finish()
