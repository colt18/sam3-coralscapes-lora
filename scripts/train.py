"""Main training script for SAM3 + LoRA on Coralscapes."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset import CoralscapesDataset
from data.prompt_generator import PromptGeneratorConfig
from model.lora_setup import LoRASetupConfig, apply_lora
from model.sam3_loader import load_sam3
from training.trainer import Trainer


def collate_fn(batch: list[dict]) -> dict:
    """Custom collate: stack tensors, keep PIL images as list."""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        if k == "image_pil":
            out[k] = [b[k] for b in batch]
        elif k == "text":
            out[k] = [b[k] for b in batch]
        elif k == "class_id":
            out[k] = [b[k] for b in batch]
        else:
            out[k] = torch.stack([b[k] for b in batch])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-config", default="configs/training_config.yaml")
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--run-dir", default="runs/default")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--subset-indices", default=None, help="JSON file with subset indices")
    args = parser.parse_args()

    with open(args.training_config) as f:
        train_cfg = yaml.safe_load(f)["training"]
    with open(args.lora_config) as f:
        lora_raw = yaml.safe_load(f)["lora"]
    with open(args.data_config) as f:
        data_cfg = yaml.safe_load(f)

    # Merge wandb config into train_cfg
    with open(args.training_config) as f:
        full_cfg = yaml.safe_load(f)
    train_cfg.update(full_cfg.get("wandb", {}))
    train_cfg["run_name"] = Path(args.run_dir).name
    if args.num_epochs is not None:
        train_cfg["num_epochs"] = args.num_epochs
    if args.no_wandb:
        train_cfg["use_wandb"] = False

    # LoRA config
    lora_cfg = LoRASetupConfig(
        rank=lora_raw["rank"],
        alpha=lora_raw["alpha"],
        dropout=lora_raw["dropout"],
        target_modules=lora_raw["target_modules"],
    )

    # Prompt config
    p_cfg = data_cfg["prompt"]
    prompt_cfg = PromptGeneratorConfig(
        use_text=p_cfg["use_text"],
        use_box=p_cfg["use_box"],
        use_point=p_cfg["use_point"],
        max_prompts_per_image=p_cfg["max_prompts_per_image"],
        min_mask_area_px=p_cfg["min_mask_area_px"],
    )

    crop_size = tuple(train_cfg["crop_size"])

    # Load subset indices if provided
    train_indices = None
    if args.subset_indices:
        import json
        with open(args.subset_indices) as f:
            train_indices = json.load(f)["indices"]
        print(f"Using stratified subset: {len(train_indices)} indices from {args.subset_indices}")

    # Datasets
    print("Loading datasets...")
    train_ds = CoralscapesDataset(
        split="train",
        crop_size=crop_size,
        augment=True,
        prompt_config=prompt_cfg,
        max_samples=args.max_train_samples,
        indices=train_indices,
    )
    val_ds = CoralscapesDataset(
        split="validation",
        crop_size=crop_size,
        augment=False,
        prompt_config=prompt_cfg,
        max_samples=args.max_val_samples,
    )
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    dl_cfg = data_cfg["dataloader"]
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        persistent_workers=dl_cfg["persistent_workers"] and dl_cfg["num_workers"] > 0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        persistent_workers=dl_cfg["persistent_workers"] and dl_cfg["num_workers"] > 0,
        collate_fn=collate_fn,
    )

    # Model + LoRA
    print("Loading SAM3 + applying LoRA...")
    model, processor = load_sam3(dtype=torch.float16, device="cuda")
    model.detector_model = apply_lora(model.detector_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Trainer
    trainer = Trainer(
        model=model,
        processor=processor,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_cfg,
        run_dir=args.run_dir,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
