"""Yol C eğitim scripti: Hybrid — binary mask kolu + semantic head kolu."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset_yolC import CoralscapesDatasetYolC
from data.prompt_generator import PromptGeneratorConfig
from model.lora_setup import LoRASetupConfig, apply_lora
from model.semantic_head import SemanticHead
from model.hybrid_model import SAM3Hybrid
from training.loss_yolC import HybridLossYolC


def collate_fn(batch):
    out = {}
    for k in batch[0].keys():
        if k in ("image_pil", "text", "class_id"):
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def compute_class_weights(dataset, num_classes: int = 40) -> torch.Tensor:
    print("Class ağırlıkları hesaplanıyor...")
    counts = torch.zeros(num_classes)
    for i in tqdm(range(len(dataset)), desc="class freq", leave=False):
        lbl = dataset[i]["label"]
        for c in range(num_classes):
            counts[c] += (lbl == c).sum().item()
    total = counts.sum()
    weights = total / (counts.clamp(min=1) * num_classes)
    weights[0] = 0.0
    return weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-config", default="configs/training_config_yolC.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--subset-indices", default="configs/subset_10pct.json")
    parser.add_argument("--run-dir", default="runs/phase6-yolC")
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()

    with open(args.training_config) as f: full_cfg = yaml.safe_load(f)
    with open(args.lora_config) as f: lora_raw = yaml.safe_load(f)["lora"]
    with open(args.data_config) as f: data_cfg = yaml.safe_load(f)

    train_cfg = full_cfg["training"]
    head_cfg = full_cfg["semantic_head"]
    loss_cfg = full_cfg["loss"]

    with open(args.subset_indices) as f:
        train_indices = json.load(f)["indices"]

    lora_cfg = LoRASetupConfig(
        rank=lora_raw["rank"], alpha=lora_raw["alpha"],
        dropout=lora_raw["dropout"], target_modules=lora_raw["target_modules"],
    )
    prompt_cfg = PromptGeneratorConfig(**{k: data_cfg["prompt"][k] for k in
        ["use_text", "use_box", "use_point", "max_prompts_per_image", "min_mask_area_px"]})

    print("Datasets yükleniyor...")
    train_ds = CoralscapesDatasetYolC(
        split="train", crop_size=tuple(train_cfg["crop_size"]),
        augment=True, prompt_config=prompt_cfg,
        indices=train_indices, label_size=288,
    )
    val_ds = CoralscapesDatasetYolC(
        split="validation", crop_size=tuple(train_cfg["crop_size"]),
        augment=False, prompt_config=prompt_cfg,
        max_samples=args.max_val_samples, label_size=288,
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    dl_cfg = data_cfg["dataloader"]
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"],
        shuffle=True, num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"], collate_fn=collate_fn,
        persistent_workers=dl_cfg["persistent_workers"] and dl_cfg["num_workers"] > 0)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"],
        shuffle=False, num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"], collate_fn=collate_fn,
        persistent_workers=dl_cfg["persistent_workers"] and dl_cfg["num_workers"] > 0)

    print("Model + LoRA yükleniyor...")
    device = torch.device("cuda")
    from transformers import Sam3Processor, AutoModel
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    base = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16).to(device)

    for p in base.tracker_model.parameters(): p.requires_grad = False
    for p in base.tracker_neck.parameters(): p.requires_grad = False
    base.detector_model = apply_lora(base.detector_model, lora_cfg)

    head = SemanticHead(
        in_channels=head_cfg["in_channels"],
        num_classes=head_cfg["num_classes"],
        hidden_channels=head_cfg["hidden_channels"],
    ).to(device).float()

    model = SAM3Hybrid(base.detector_model, head)
    model.register_encoder_hook()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Class weights
    class_weights = None
    if not args.no_class_weights and loss_cfg.get("use_class_weights", True):
        class_weights = compute_class_weights(train_ds, num_classes=head_cfg["num_classes"])
        class_weights = class_weights.to(device).float()

    loss_fn = HybridLossYolC(
        binary_weight=loss_cfg["binary_weight"],
        semantic_weight=loss_cfg["semantic_weight"],
        num_classes=loss_cfg["num_classes"],
        class_weights=class_weights,
        ignore_index=loss_cfg["ignore_index"],
    )

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("mixed_precision", True))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params,
        lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])

    total_steps = len(train_loader) * train_cfg["num_epochs"] // train_cfg["gradient_accumulation_steps"]
    warmup = train_cfg.get("warmup_steps", 500)
    def lr_lambda(step):
        if step < warmup: return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        import math; return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    no_improve = 0
    num_epochs = train_cfg["num_epochs"]
    accum_steps = train_cfg["gradient_accumulation_steps"]
    patience = train_cfg.get("early_stopping_patience", 15)
    history = []

    print(f"Eğitim başlıyor: {num_epochs} epoch, {run_dir}")

    for epoch in range(num_epochs):
        # --- TRAIN ---
        model.detector_model.train()
        model.semantic_head.train()
        train_loss = train_bin = train_sem = 0.0
        n = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"E{epoch}[train]", leave=False)
        for step, batch in enumerate(pbar):
            imgs = batch["image_pil"]
            texts = batch["text"]
            gt_bin = batch["gt_mask"].unsqueeze(1).float().to(device)
            gt_lbl = batch["label"].to(device)

            inputs = processor(images=imgs, text=list(texts), return_tensors="pt")
            inputs_gpu = {k: (v.to(device).half() if v.dtype == torch.float32 else v.to(device))
                          for k, v in inputs.items()}
            gt_bin_r = F.interpolate(gt_bin, size=(288, 288), mode="nearest")

            with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision", True)):
                out = model(inputs_gpu)
                losses = loss_fn(
                    out["binary_seg"].float(), gt_bin_r.float(),
                    out["semantic_logits"].float(), gt_lbl,
                )

            scaler.scale(losses["loss"] / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                optimizer.zero_grad()

            train_loss += losses["loss"].item()
            train_bin += losses["binary_loss"].item()
            train_sem += losses["semantic_loss"].item()
            n += 1
            pbar.set_postfix(loss=f"{losses['loss'].item():.4f}")

        # --- VAL ---
        model.detector_model.eval()
        model.semantic_head.eval()
        val_loss = val_bin = val_sem = 0.0
        vn = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"E{epoch}[val]", leave=False):
                imgs = batch["image_pil"]
                texts = batch["text"]
                gt_bin = batch["gt_mask"].unsqueeze(1).float().to(device)
                gt_lbl = batch["label"].to(device)
                inputs = processor(images=imgs, text=list(texts), return_tensors="pt")
                inputs_gpu = {k: (v.to(device).half() if v.dtype == torch.float32 else v.to(device))
                              for k, v in inputs.items()}
                gt_bin_r = F.interpolate(gt_bin, size=(288, 288), mode="nearest")
                with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision", True)):
                    out = model(inputs_gpu)
                    losses = loss_fn(
                        out["binary_seg"].float(), gt_bin_r.float(),
                        out["semantic_logits"].float(), gt_lbl,
                    )
                val_loss += losses["loss"].item()
                val_bin += losses["binary_loss"].item()
                val_sem += losses["semantic_loss"].item()
                vn += 1

        tl = train_loss / n
        vl = val_loss / vn
        is_best = vl < best_val_loss
        if is_best:
            best_val_loss = vl
            no_improve = 0
            ckpt = {
                "epoch": epoch,
                "lora_state_dict": {k: v for k, v in model.detector_model.state_dict().items() if "lora_" in k},
                "semantic_head_state_dict": model.semantic_head.state_dict(),
                "metrics": {"val/loss": vl, "val/binary_loss": val_bin/vn, "val/semantic_loss": val_sem/vn},
            }
            torch.save(ckpt, run_dir / "best_model.pt")
        else:
            no_improve += 1

        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                        "train_bin": train_bin/n, "train_sem": train_sem/n,
                        "val_bin": val_bin/vn, "val_sem": val_sem/vn})
        print(f"Epoch {epoch:3d} | train={tl:.4f} (bin={train_bin/n:.3f} sem={train_sem/n:.3f}) "
              f"val={vl:.4f} {'[BEST]' if is_best else ''}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.remove_hook()
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Eğitim tamamlandı. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
