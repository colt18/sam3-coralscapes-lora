"""Yol B evaluation: SAM3WithSemanticHead → argmax → mIoU."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset_yolB import CoralscapesDatasetYolB
from model.lora_setup import LoRASetupConfig, apply_lora
from model.semantic_head import SemanticHead, SAM3WithSemanticHead
from evaluation.metrics import miou_from_confusion
from data.class_mapping import ID2LABEL


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--head-in-channels", type=int, default=256)
    parser.add_argument("--head-hidden-channels", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    import yaml
    with open(args.lora_config) as f:
        lr = yaml.safe_load(f)["lora"]

    device = torch.device("cuda")
    from transformers import Sam3Processor, AutoModel

    print("Model yükleniyor...")
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    base = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16).to(device)
    for p in base.tracker_model.parameters(): p.requires_grad = False
    for p in base.tracker_neck.parameters(): p.requires_grad = False

    lora_cfg = LoRASetupConfig(rank=lr["rank"], alpha=lr["alpha"],
                               dropout=lr["dropout"], target_modules=lr["target_modules"])
    base.detector_model = apply_lora(base.detector_model, lora_cfg)

    head = SemanticHead(in_channels=args.head_in_channels, num_classes=40,
                        hidden_channels=args.head_hidden_channels).to(device).float()
    model = SAM3WithSemanticHead(base.detector_model, head)
    model.register_encoder_hook()

    print(f"Checkpoint yükleniyor: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    lora_state = ckpt["lora_state_dict"]
    current_state = model.detector_model.state_dict()
    current_state.update({k: v for k, v in lora_state.items() if k in current_state})
    model.detector_model.load_state_dict(current_state)
    model.semantic_head.load_state_dict(ckpt["semantic_head_state_dict"])
    print(f"Epoch {ckpt['epoch']} checkpoint yüklendi.")

    model.detector_model.eval()
    model.semantic_head.eval()

    print(f"Dataset yükleniyor: {args.split}...")
    ds = CoralscapesDatasetYolB(split=args.split, augment=False,
                                 max_samples=args.max_samples)
    print(f"{len(ds)} görüntü değerlendirilecek")

    num_classes = 40
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    with torch.no_grad():
        for i in tqdm(range(len(ds)), desc="eval"):
            sample = ds[i]
            img_pil = sample["image_pil"]
            gt_lbl = sample["label"].numpy()  # (288, 288)

            inputs = processor(images=[img_pil], text=["coral"], return_tensors="pt")
            pv = inputs["pixel_values"].half().to(device)

            with torch.amp.autocast("cuda"):
                logits = model(pv).float()  # (1, 40, 288, 288)

            pred = logits[0].argmax(dim=0).cpu().numpy()  # (288, 288)

            # Confusion matrix: exclude class 0 (unlabeled)
            valid_mask = gt_lbl != 0
            gt_valid = gt_lbl[valid_mask]
            pred_valid = pred[valid_mask]
            np.add.at(confusion, (gt_valid, pred_valid), 1)

    # mIoU (class 1-39 only)
    iou_per_class = {}
    for c in range(1, num_classes):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = tp + fp + fn
        iou = float(tp / denom) if denom > 0 else float("nan")
        iou_per_class[ID2LABEL[c]] = iou

    valid_ious = [v for v in iou_per_class.values() if not np.isnan(v)]
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0

    print(f"\n=== Yol B Sonuçları ({args.split}) ===")
    print(f"mIoU: {miou*100:.2f}%  ({len(valid_ious)}/39 sınıf)")
    print("\nPer-class IoU (>0%):")
    sorted_iou = sorted(iou_per_class.items(), key=lambda x: (np.isnan(x[1]), -x[1]))
    for name, iou in sorted_iou:
        if not np.isnan(iou) and iou > 0:
            print(f"  {name:<35} {iou*100:.2f}%")

    model.remove_hook()

    results = {
        "miou": miou,
        "per_class_iou": iou_per_class,
        "checkpoint": args.checkpoint,
        "split": args.split,
        "num_samples": len(ds),
    }

    out_path = args.output_json or str(Path(args.checkpoint).parent / "eval_yolB.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSonuçlar kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
