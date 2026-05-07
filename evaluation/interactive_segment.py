"""Mod B: Interactive segmentation with user-supplied prompt."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Processor


@torch.no_grad()
def segment_interactive(
    image: Image.Image,
    model: torch.nn.Module,
    processor: Sam3Processor,
    device: torch.device,
    text: str | None = None,
    threshold: float = 0.5,
) -> tuple[np.ndarray, float]:
    """Segment a single object given a text prompt.

    Args:
        image: input PIL image
        model: Sam3VideoModel with LoRA
        processor: Sam3Processor
        device: target device
        text: text prompt describing the class (e.g. "branching alive")
        threshold: sigmoid threshold for binary mask

    Returns:
        (mask, confidence) where mask is (H, W) binary uint8 and
        confidence is mean sigmoid score in the predicted region
    """
    if text is None:
        raise ValueError("text prompt required for interactive segmentation")

    orig_w, orig_h = image.size

    inputs = processor(images=image, text=[text], return_tensors="pt")
    inputs_gpu = {
        k: (v.to(device).half() if v.dtype == torch.float32 else v.to(device))
        for k, v in inputs.items()
    }

    model.detector_model.eval()
    out = model.detector_model(**inputs_gpu)

    # semantic_seg: (1, 1, 288, 288)
    score = torch.sigmoid(out["semantic_seg"].float()).squeeze().cpu().numpy()  # (288, 288)

    # Binary mask at model resolution
    binary_288 = (score > threshold).astype(np.uint8)

    # Resize to original image size
    mask_pil = Image.fromarray(binary_288 * 255)
    mask_pil = mask_pil.resize((orig_w, orig_h), Image.NEAREST)
    mask = (np.array(mask_pil) > 127).astype(np.uint8)

    confidence = float(score[binary_288 > 0].mean()) if binary_288.sum() > 0 else 0.0

    return mask, confidence
