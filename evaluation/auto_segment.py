"""Mod A: Automatic semantic segmentation via 39 text prompts + argmax."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import Sam3Processor

from data.class_mapping import VALID_CLASS_IDS, ID2LABEL


@torch.no_grad()
def segment_image_auto(
    image: Image.Image,
    model: torch.nn.Module,
    processor: Sam3Processor,
    device: torch.device,
    output_size: tuple[int, int] | None = None,
    batch_size: int = 1,
) -> np.ndarray:
    """Predict a full semantic segmentation map via 39 sequential text prompts.

    For each valid class, runs detector_model with that class as text prompt and
    collects the sigmoid score from semantic_seg. Final label = argmax over all
    class scores per pixel.

    Args:
        image: input PIL image
        model: Sam3VideoModel with LoRA applied to detector_model
        processor: Sam3Processor
        device: target device
        output_size: (H, W) to resize final prediction; defaults to image size
        batch_size: number of classes to process in parallel (1 = safest for VRAM)

    Returns:
        (H, W) int64 numpy array with predicted class IDs (0-39)
    """
    orig_w, orig_h = image.size
    if output_size is None:
        output_size = (orig_h, orig_w)

    model.detector_model.eval()

    # scores[c] will hold the 288x288 sigmoid score for class c
    all_scores: list[tuple[int, torch.Tensor]] = []  # (class_id, score_tensor)

    class_ids = VALID_CLASS_IDS  # 1..39

    for i in range(0, len(class_ids), batch_size):
        batch_ids = class_ids[i: i + batch_size]
        batch_texts = [ID2LABEL[c] for c in batch_ids]

        inputs = processor(
            images=[image] * len(batch_ids),
            text=batch_texts,
            return_tensors="pt",
        )
        inputs_gpu = {
            k: (v.to(device).half() if v.dtype == torch.float32 else v.to(device))
            for k, v in inputs.items()
        }

        out = model.detector_model(**inputs_gpu)
        # semantic_seg: (B, 1, 288, 288)
        scores = torch.sigmoid(out["semantic_seg"].float()).squeeze(1)  # (B, 288, 288)

        for j, class_id in enumerate(batch_ids):
            all_scores.append((class_id, scores[j].cpu()))

    # Build score volume: (40, 288, 288), channel 0 = background (low score)
    H_out, W_out = all_scores[0][1].shape
    score_vol = torch.zeros(40, H_out, W_out, dtype=torch.float32)
    for class_id, score in all_scores:
        score_vol[class_id] = score

    # Background gets uniform low score so valid classes win when present
    score_vol[0] = 0.1

    pred_288 = score_vol.argmax(dim=0).numpy().astype(np.int64)  # (288, 288)

    # Resize to target output size
    pred_pil = Image.fromarray(pred_288.astype(np.uint8))
    pred_pil = pred_pil.resize((output_size[1], output_size[0]), Image.NEAREST)
    return np.array(pred_pil, dtype=np.int64)
