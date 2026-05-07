"""Sliding window inference for SAM3WithSemanticHead (40-class logits)."""

from __future__ import annotations
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def _gaussian_kernel(size: int, sigma: float | None = None) -> torch.Tensor:
    """2D Gaussian weight map, peak=1 at center."""
    if sigma is None:
        sigma = size / 6.0
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g2d = g.unsqueeze(0) * g.unsqueeze(1)
    return (g2d / g2d.max()).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)


def sliding_window_semantic(
    image_pil: Image.Image,
    model: torch.nn.Module,
    processor,
    device: torch.device,
    window_size: int = 1024,
    overlap: float = 0.5,
    num_classes: int = 40,
    logit_scale: int = 288,
) -> torch.Tensor:
    """Full-resolution sliding window inference → (num_classes, H_orig, W_orig) logits.

    Args:
        image_pil: full-size PIL image (e.g. 1024×2048)
        model: SAM3WithSemanticHead, eval mode
        processor: Sam3Processor
        device: cuda/cpu
        window_size: crop size (must match training)
        overlap: fraction overlap between windows
        logit_scale: SemanticHead output size (288)

    Returns:
        (num_classes, H_orig, W_orig) float32 averaged logits (CPU)
    """
    W_orig, H_orig = image_pil.size  # PIL: width first
    img_np = np.array(image_pil)

    stride = max(1, int(window_size * (1 - overlap)))
    scale = logit_scale / window_size  # 288/1024

    # Logit accumulation at logit resolution
    H_log = math.ceil(H_orig * scale)
    W_log = math.ceil(W_orig * scale)
    output = torch.zeros(num_classes, H_log, W_log, device="cpu")
    count = torch.zeros(1, H_log, W_log, device="cpu")

    gauss = _gaussian_kernel(logit_scale).squeeze(0)  # (1, 288, 288)

    ys = list(range(0, H_orig - window_size + 1, stride))
    xs = list(range(0, W_orig - window_size + 1, stride))
    if not ys or H_orig < window_size:
        ys = [0]
    if not xs or W_orig < window_size:
        xs = [0]
    # Ensure last window covers the edge
    if ys[-1] + window_size < H_orig:
        ys.append(H_orig - window_size)
    if xs[-1] + window_size < W_orig:
        xs.append(W_orig - window_size)

    for y in ys:
        y = min(y, max(0, H_orig - window_size))
        for x in xs:
            x = min(x, max(0, W_orig - window_size))
            crop_np = img_np[y: y + window_size, x: x + window_size]
            crop_pil = Image.fromarray(crop_np)

            inputs = processor(images=[crop_pil], text=["coral"], return_tensors="pt")
            pv = inputs["pixel_values"].half().to(device)

            with torch.no_grad(), torch.amp.autocast("cuda"):
                logits = model(pv).float().squeeze(0).cpu()  # (40, 288, 288)

            # Map crop coords to logit coords
            y_l = round(y * scale)
            x_l = round(x * scale)
            y_end = min(y_l + logit_scale, H_log)
            x_end = min(x_l + logit_scale, W_log)
            h_slice = y_end - y_l
            w_slice = x_end - x_l

            output[:, y_l:y_end, x_l:x_end] += logits[:, :h_slice, :w_slice] * gauss[:, :h_slice, :w_slice]
            count[:, y_l:y_end, x_l:x_end] += gauss[:, :h_slice, :w_slice]

    output = output / count.clamp(min=1e-8)
    return output  # (num_classes, H_log, W_log)
