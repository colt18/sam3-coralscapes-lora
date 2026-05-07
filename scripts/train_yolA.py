"""Yol A eğitim scripti: Hard Negative Sampling."""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset_yolA import CoralscapesDatasetYolA
from data.prompt_generator import PromptGeneratorConfig
from model.lora_setup import LoRASetupConfig, apply_lora
from model.sam3_loader import load_sam3
from training.loss_yolA import MaskLossYolA


def collate_fn(batch):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if k in ("image_pil", "text", "class_id", "is_negative"):
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-config", default="configs/training_config_yolA.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--subset-indices", default="configs/subset_10pct.json")
    parser.add_argument("--run-dir", default="runs/phase6-yolA")
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()

    with open(args.training_config) as f: full_cfg = yaml.safe_load(f)
    with open(args.lora_config) as f: lora_raw = yaml.safe_load(f)["lora"]
    with open(args.data_config) as f: data_cfg = yaml.safe_load(f)

    train_cfg = full_cfg["training"]
    neg_cfg = full_cfg.get("negative_sampling", {})
    train_cfg["run_name"] = Path(args.run_dir).name

    with open(args.subset_indices) as f:
        train_indices = json.load(f)["indices"]

    lora_cfg = LoRASetupConfig(
        rank=lora_raw["rank"], alpha=lora_raw["alpha"],
        dropout=lora_raw["dropout"], target_modules=lora_raw["target_modules"],
    )
    prompt_cfg = PromptGeneratorConfig(**{k: data_cfg["prompt"][k] for k in
        ["use_text","use_box","use_point","max_prompts_per_image","min_mask_area_px"]})

    print("Datasets yükleniyor...")
    train_ds = CoralscapesDatasetYolA(
        split="train", crop_size=tuple(train_cfg["crop_size"]),
        augment=True, prompt_config=prompt_cfg,
        num_negatives_per_image=neg_cfg.get("num_negatives_per_image", 5),
        negative_prob=0.5, indices=train_indices,
    )
    val_ds = CoralscapesDatasetYolA(
        split="validation", crop_size=tuple(train_cfg["crop_size"]),
        augment=False, prompt_config=prompt_cfg,
        negative_prob=0.0,  # val'da sadece pozitif
        max_samples=args.max_val_samples,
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
    from transformers import Sam3Processor
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    from transformers import AutoModel
    model = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16).to(device)
    for p in model.tracker_model.parameters(): p.requires_grad = False
    for p in model.tracker_neck.parameters(): p.requires_grad = False
    model.detector_model = apply_lora(model.detector_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    loss_fn = MaskLossYolA(
        negative_loss_weight=neg_cfg.get("negative_loss_weight", 0.5))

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
        train_loss = train_bce = train_dice = 0.0
        n = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"E{epoch}[train]", leave=False)
        for step, batch in enumerate(pbar):
            imgs = batch["image_pil"]
            texts = batch["text"]
            is_neg = batch["is_negative"]

            inputs = processor(images=imgs, text=list(texts), return_tensors="pt")
            inputs_gpu = {k: (v.to(device).half() if v.dtype==torch.float32 else v.to(device))
                          for k, v in inputs.items()}
            gt = batch["gt_mask"].unsqueeze(1).float().to(device)
            gt_r = F.interpolate(gt, size=(288,288), mode="nearest")

            with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision",True)):
                out = model.detector_model(**inputs_gpu)
                losses = loss_fn(out["semantic_seg"].float(), gt_r.float(), is_neg)

            scaler.scale(losses["loss"] / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                optimizer.zero_grad()

            train_loss += losses["loss"].item(); train_bce += losses["bce"].item()
            train_dice += losses["dice"].item(); n += 1
            pbar.set_postfix(loss=f"{losses['loss'].item():.4f}")

        # --- VAL ---
        model.detector_model.eval()
        val_loss = val_bce = val_dice = 0.0
        vn = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"E{epoch}[val]", leave=False):
                imgs = batch["image_pil"]; texts = batch["text"]
                inputs = processor(images=imgs, text=list(texts), return_tensors="pt")
                inputs_gpu = {k: (v.to(device).half() if v.dtype==torch.float32 else v.to(device))
                              for k, v in inputs.items()}
                gt = batch["gt_mask"].unsqueeze(1).float().to(device)
                gt_r = F.interpolate(gt, size=(288,288), mode="nearest")
                with torch.amp.autocast("cuda", enabled=train_cfg.get("mixed_precision",True)):
                    out = model.detector_model(**inputs_gpu)
                    losses = loss_fn(out["semantic_seg"].float(), gt_r.float())
                val_loss += losses["loss"].item(); val_bce += losses["bce"].item()
                val_dice += losses["dice"].item(); vn += 1

        tl = train_loss/n; vl = val_loss/vn
        is_best = vl < best_val_loss
        if is_best:
            best_val_loss = vl; no_improve = 0
            ckpt = {"epoch": epoch, "lora_state_dict": {k:v for k,v in
                model.detector_model.state_dict().items() if "lora_" in k},
                "metrics": {"val/loss": vl}}
            torch.save(ckpt, run_dir / "best_model.pt")
        else:
            no_improve += 1

        history.append({"epoch": epoch, "train_loss": tl, "val_loss": vl})
        print(f"Epoch {epoch:3d} | train={tl:.4f} val={vl:.4f} {'[BEST]' if is_best else ''}")

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Eğitim tamamlandı. Best val_loss={best_val_loss:.4f}")


if __name__ == "__main__":
    main()
