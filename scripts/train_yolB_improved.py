"""Yol B-improved eğitim scripti: class weights + underwater aug + cosine LR."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset_yolB_improved import CoralscapesDatasetYolBImproved
from model.lora_setup import LoRASetupConfig, apply_lora
from model.semantic_head import SemanticHead, SAM3WithSemanticHead
from training.loss_yolB import SemanticLossYolB


def collate_fn(batch):
    return {
        "image_pil": [b["image_pil"] for b in batch],
        "label": torch.stack([b["label"] for b in batch]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-config", default="configs/training_config_yolB_improved.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--subset-indices", default=None,
                        help="Path to subset JSON. None = full training set.")
    parser.add_argument("--run-dir", default="runs/phase6-yolB-improved")
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true",
                        help="5 img, 2 epoch smoke test")
    args = parser.parse_args()

    with open(args.training_config) as f: full_cfg = yaml.safe_load(f)
    with open(args.lora_config) as f: lora_raw = yaml.safe_load(f)["lora"]
    with open(args.data_config) as f: data_cfg = yaml.safe_load(f)

    train_cfg = full_cfg["training"]
    head_cfg = full_cfg["semantic_head"]
    loss_cfg = full_cfg["loss"]

    if args.smoke_test:
        train_cfg["num_epochs"] = 2
        train_cfg["early_stopping_patience"] = 999

    train_indices = None
    if args.subset_indices is not None:
        with open(args.subset_indices) as f:
            train_indices = json.load(f)["indices"]

    if args.smoke_test:
        train_indices = (train_indices or list(range(1517)))[:5]

    lora_cfg = LoRASetupConfig(
        rank=lora_raw["rank"], alpha=lora_raw["alpha"],
        dropout=lora_raw["dropout"], target_modules=lora_raw["target_modules"],
    )

    print("Datasets yükleniyor...")
    train_ds = CoralscapesDatasetYolBImproved(
        split="train", crop_size=train_cfg["crop_size"],
        augment=True, indices=train_indices,
    )
    val_ds = CoralscapesDatasetYolBImproved(
        split="validation", crop_size=train_cfg["crop_size"],
        augment=False,
        max_samples=5 if args.smoke_test else args.max_val_samples,
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    dl_cfg = data_cfg["dataloader"]
    nw = dl_cfg["num_workers"] if not args.smoke_test else 2
    train_loader = DataLoader(train_ds, batch_size=train_cfg["batch_size"],
        shuffle=True, num_workers=nw, pin_memory=dl_cfg["pin_memory"],
        collate_fn=collate_fn,
        persistent_workers=dl_cfg["persistent_workers"] and nw > 0)
    val_loader = DataLoader(val_ds, batch_size=train_cfg["batch_size"],
        shuffle=False, num_workers=nw, pin_memory=dl_cfg["pin_memory"],
        collate_fn=collate_fn,
        persistent_workers=dl_cfg["persistent_workers"] and nw > 0)

    print("Model + LoRA yükleniyor...")
    device = torch.device("cuda")
    from transformers import Sam3Processor, AutoModel
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    base = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16).to(device)

    for p in base.tracker_model.parameters(): p.requires_grad = False
    for p in base.tracker_neck.parameters(): p.requires_grad = False
    for p in base.detector_model.mask_decoder.parameters(): p.requires_grad = False
    for p in base.detector_model.geometry_encoder.parameters(): p.requires_grad = False
    for p in base.detector_model.detr_encoder.parameters(): p.requires_grad = False
    for p in base.detector_model.detr_decoder.parameters(): p.requires_grad = False
    base.detector_model = apply_lora(base.detector_model, lora_cfg)

    head = SemanticHead(
        in_channels=head_cfg["in_channels"],
        num_classes=head_cfg["num_classes"],
        hidden_channels=head_cfg["hidden_channels"],
    ).to(device).float()

    model = SAM3WithSemanticHead(base.detector_model, head)
    model.register_encoder_hook()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Class weights
    with open(loss_cfg["class_weights_path"]) as f:
        cw_data = json.load(f)
    class_weights = torch.tensor(cw_data["weights"], dtype=torch.float32).to(device)
    print(f"Class weights yüklendi: {loss_cfg['class_weights_path']}")

    loss_fn = SemanticLossYolB(
        num_classes=head_cfg["num_classes"],
        ce_weight=loss_cfg["ce_weight"],
        dice_weight=loss_cfg["dice_weight"],
        class_weights=class_weights,
        ignore_index=loss_cfg["ignore_index"],
    )

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("mixed_precision", True))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params,
        lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"])

    # SequentialLR: LinearLR warmup → CosineAnnealingLR
    steps_per_epoch = len(train_loader)
    total_epochs = train_cfg["num_epochs"]
    warmup_epochs = train_cfg.get("warmup_epochs", 5)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch
    cosine_steps = max(1, total_steps - warmup_steps)

    warmup_sched = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=cosine_steps,
                                      eta_min=train_cfg.get("min_lr", 1e-7))
    scheduler = SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched],
                              milestones=[warmup_steps])

    best_val_loss = float("inf")
    no_improve = 0
    accum_steps = train_cfg["gradient_accumulation_steps"]
    patience = train_cfg.get("early_stopping_patience", 25)
    history = []

    print(f"Eğitim başlıyor: {total_epochs} epoch, warmup={warmup_epochs} epoch, {run_dir}")
    if args.smoke_test:
        print("[SMOKE TEST MODU]")

    for epoch in range(total_epochs):
        # --- TRAIN ---
        model.detector_model.train()
        model.semantic_head.train()
        train_loss = train_ce = train_dice = 0.0
        n = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"E{epoch}[train]", leave=False)
        for step, batch in enumerate(pbar):
            imgs = batch["image_pil"]
            gt_lbl = batch["label"].to(device)

            inputs = processor(images=imgs, text=["coral"] * len(imgs), return_tensors="pt")
            pv = inputs["pixel_values"].half().to(device)

            with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision", True)):
                logits = model(pv).float()
                losses = loss_fn(logits, gt_lbl)

            scaler.scale(losses["loss"] / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer); scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            train_loss += losses["loss"].item()
            train_ce += losses["ce"].item()
            train_dice += losses["dice"].item()
            n += 1
            pbar.set_postfix(loss=f"{losses['loss'].item():.4f}",
                             lr=f"{scheduler.get_last_lr()[0]:.2e}")

        # --- VAL ---
        model.detector_model.eval()
        model.semantic_head.eval()
        val_loss = val_ce = val_dice = 0.0
        vn = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"E{epoch}[val]", leave=False):
                imgs = batch["image_pil"]
                gt_lbl = batch["label"].to(device)
                inputs = processor(images=imgs, text=["coral"] * len(imgs), return_tensors="pt")
                pv = inputs["pixel_values"].half().to(device)
                with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision", True)):
                    logits = model(pv).float()
                    losses = loss_fn(logits, gt_lbl)
                val_loss += losses["loss"].item()
                val_ce += losses["ce"].item()
                val_dice += losses["dice"].item()
                vn += 1

        tl = train_loss / n
        vl = val_loss / vn
        current_lr = scheduler.get_last_lr()[0]
        is_best = vl < best_val_loss

        if is_best:
            best_val_loss = vl
            no_improve = 0
            ckpt = {
                "epoch": epoch,
                "lora_state_dict": {k: v for k, v in model.detector_model.state_dict().items() if "lora_" in k},
                "semantic_head_state_dict": model.semantic_head.state_dict(),
                "metrics": {"val/loss": vl},
            }
            torch.save(ckpt, run_dir / "best_model.pt")
        else:
            no_improve += 1

        if epoch % train_cfg.get("checkpoint_every_n_epochs", 10) == 0:
            torch.save(ckpt if is_best else {
                "epoch": epoch,
                "lora_state_dict": {k: v for k, v in model.detector_model.state_dict().items() if "lora_" in k},
                "semantic_head_state_dict": model.semantic_head.state_dict(),
            }, run_dir / f"checkpoint_epoch{epoch:03d}.pt")

        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl,
                        "lr": current_lr, "ce": train_ce/n, "dice": train_dice/n})
        print(f"Epoch {epoch:3d} | train={tl:.4f} val={vl:.4f} lr={current_lr:.2e} {'[BEST]' if is_best else ''}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    model.remove_hook()
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Eğitim tamamlandı. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
