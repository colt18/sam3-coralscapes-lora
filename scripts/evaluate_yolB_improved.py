"""Yol B-improved evaluation: sliding window + TTA → mIoU + pixel accuracy."""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.coralscapes_dataset_yolB_improved import CoralscapesDatasetYolBImproved
from model.lora_setup import LoRASetupConfig, apply_lora
from model.semantic_head import SemanticHead, SAM3WithSemanticHead
from evaluation.tta import tta_inference
from evaluation.sliding_window_semantic import sliding_window_semantic
from data.class_mapping import ID2LABEL, NUM_CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lora-config", default="configs/lora_config.yaml")
    parser.add_argument("--head-in-channels", type=int, default=256)
    parser.add_argument("--head-hidden-channels", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--overlap", type=float, default=0.5)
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

    head = SemanticHead(in_channels=args.head_in_channels, num_classes=NUM_CLASSES,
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
    print(f"Epoch {ckpt['epoch']} yüklendi.")

    model.detector_model.eval()
    model.semantic_head.eval()

    ds = CoralscapesDatasetYolBImproved(split=args.split, augment=False,
                                         max_samples=args.max_samples)
    print(f"{len(ds)} görüntü | TTA={'kapalı' if args.no_tta else 'açık'} | overlap={args.overlap}")

    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_correct = 0
    total_pixels = 0

    for i in tqdm(range(len(ds)), desc="eval"):
        sample = ds[i]
        img_pil = sample["image_pil"]
        gt_lbl = sample["label"].numpy()  # (288, 288)

        if args.no_tta:
            logits = sliding_window_semantic(
                img_pil, model, processor, device,
                window_size=1024, overlap=args.overlap,
            )
            pred = logits.argmax(dim=0).numpy()
        else:
            pred = tta_inference(
                img_pil, model, processor, device,
                window_size=1024, overlap=args.overlap,
            ).numpy()

        # Resize pred to gt size if needed
        if pred.shape != gt_lbl.shape:
            import torch.nn.functional as F
            import torch as _t
            pred = F.interpolate(
                _t.from_numpy(pred).unsqueeze(0).unsqueeze(0).float(),
                size=gt_lbl.shape, mode="nearest",
            ).squeeze().long().numpy()

        valid = gt_lbl != 0
        gt_v = gt_lbl[valid]
        pr_v = pred[valid]
        np.add.at(confusion, (gt_v, pr_v), 1)
        total_correct += int((pred == gt_lbl)[valid].sum())
        total_pixels += int(valid.sum())

    # mIoU
    iou_per_class = {}
    for c in range(1, NUM_CLASSES):
        tp = confusion[c, c]
        fp = confusion[:, c].sum() - tp
        fn = confusion[c, :].sum() - tp
        denom = tp + fp + fn
        iou_per_class[ID2LABEL[c]] = float(tp / denom) if denom > 0 else float("nan")

    valid_ious = [v for v in iou_per_class.values() if not np.isnan(v)]
    miou = float(np.mean(valid_ious)) if valid_ious else 0.0
    pixel_acc = total_correct / max(1, total_pixels)

    print(f"\n=== Yol B-improved ({args.split}) ===")
    print(f"mIoU:           {miou*100:.2f}%  ({len(valid_ious)}/39 sınıf)")
    print(f"Pixel Accuracy: {pixel_acc*100:.2f}%")
    print("\nPer-class IoU:")
    for name, iou in sorted(iou_per_class.items(), key=lambda x: (np.isnan(x[1]), -x[1])):
        if not np.isnan(iou):
            print(f"  {name:<35} {iou*100:.2f}%")

    model.remove_hook()

    out_path = args.output_json or str(Path(args.checkpoint).parent / "eval_improved.json")
    with open(out_path, "w") as f:
        json.dump({"miou": miou, "pixel_accuracy": pixel_acc,
                   "per_class_iou": iou_per_class,
                   "checkpoint": args.checkpoint, "split": args.split,
                   "tta": not args.no_tta, "overlap": args.overlap}, f, indent=2)
    print(f"\nSonuçlar: {out_path}")


if __name__ == "__main__":
    main()
