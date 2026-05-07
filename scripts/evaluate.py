"""Evaluate SAM3 + LoRA on Coralscapes test set (Mod A: automatic segmentation)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.class_mapping import ID2LABEL, NUM_CLASSES
from evaluation.auto_segment import segment_image_auto
from evaluation.metrics import accumulate_confusion_matrix, miou_from_confusion, compute_pixel_accuracy
from model.lora_setup import LoRASetupConfig, apply_lora
from model.sam3_loader import load_sam3


def load_model_with_lora(checkpoint_path: str | None, lora_rank: int = 16) -> tuple:
    model, processor = load_sam3(dtype=torch.float16, device="cuda")
    lora_cfg = LoRASetupConfig(rank=lora_rank, alpha=lora_rank * 2, dropout=0.0)
    model.detector_model = apply_lora(model.detector_model, lora_cfg)

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location="cuda")
        model.detector_model.load_state_dict(ckpt["lora_state_dict"], strict=False)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("No checkpoint — evaluating base SAM3 + random LoRA (sanity check only)")

    return model, processor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--split", default="test", choices=["test", "validation"])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    print("Loading model...")
    model, processor = load_model_with_lora(args.checkpoint, args.lora_rank)

    print(f"Loading {args.split} dataset...")
    ds = load_dataset("EPFL-ECEO/coralscapes")[args.split]
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    print(f"Evaluating on {len(ds)} images")

    conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    pixel_accs: list[float] = []

    for i, sample in enumerate(tqdm(ds, desc="Evaluating")):
        image = sample["image"].convert("RGB")
        gt = np.array(sample["label"], dtype=np.int64)

        pred = segment_image_auto(
            image=image,
            model=model,
            processor=processor,
            device=device,
            output_size=(gt.shape[0], gt.shape[1]),
        )

        conf_matrix += accumulate_confusion_matrix(pred, gt, num_classes=NUM_CLASSES)
        pixel_accs.append(compute_pixel_accuracy(pred, gt))

    miou, iou_per_class = miou_from_confusion(conf_matrix)
    pixel_acc = float(np.mean(pixel_accs))

    print(f"\nmIoU: {miou:.4f}  |  Pixel Accuracy: {pixel_acc:.4f}")
    print("\nPer-class IoU:")
    for class_id in sorted(iou_per_class.keys()):
        print(f"  {class_id:2d} {ID2LABEL[class_id]:<35s} {iou_per_class[class_id]:.4f}")

    # Save results
    results = {
        "miou": miou,
        "pixel_accuracy": pixel_acc,
        "num_images": len(ds),
        "split": args.split,
        "checkpoint": args.checkpoint,
        "per_class_iou": {ID2LABEL[k]: v for k, v in iou_per_class.items()},
    }
    out_json = output_dir / "eval_results.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    out_csv = output_dir / "eval_results.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "iou"])
        for class_id in sorted(iou_per_class.keys()):
            writer.writerow([class_id, ID2LABEL[class_id], f"{iou_per_class[class_id]:.4f}"])
        writer.writerow(["", "mIoU", f"{miou:.4f}"])
        writer.writerow(["", "pixel_accuracy", f"{pixel_acc:.4f}"])

    print(f"\nResults saved to {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
