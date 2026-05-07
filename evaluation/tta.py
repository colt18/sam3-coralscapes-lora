"""Test-Time Augmentation: 4-flip ensemble for SemanticHead."""

from __future__ import annotations

import torch
from PIL import Image

from evaluation.sliding_window_semantic import sliding_window_semantic


def tta_inference(
    image_pil: Image.Image,
    model: torch.nn.Module,
    processor,
    device: torch.device,
    window_size: int = 1024,
    overlap: float = 0.5,
    num_classes: int = 40,
) -> torch.Tensor:
    """4-flip TTA: original + h-flip + v-flip + both → averaged logits → argmax.

    Returns:
        (H_logit, W_logit) int64 prediction tensor
    """
    W, H = image_pil.size
    import numpy as np
    img_np = np.array(image_pil)

    flips = [
        img_np,
        img_np[:, ::-1].copy(),          # h-flip
        img_np[::-1, :].copy(),           # v-flip
        img_np[::-1, ::-1].copy(),        # both
    ]

    logit_list = []
    for i, flipped in enumerate(flips):
        pil = Image.fromarray(flipped)
        logits = sliding_window_semantic(
            pil, model, processor, device,
            window_size=window_size, overlap=overlap, num_classes=num_classes,
        )  # (C, H_l, W_l)

        # Undo flip in logit space
        if i == 1:
            logits = torch.flip(logits, dims=[2])
        elif i == 2:
            logits = torch.flip(logits, dims=[1])
        elif i == 3:
            logits = torch.flip(logits, dims=[1, 2])

        logit_list.append(logits)

    avg = torch.stack(logit_list).mean(dim=0)  # (C, H_l, W_l)
    return avg.argmax(dim=0).long()             # (H_l, W_l)
