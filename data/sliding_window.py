"""Sliding window inference utility for full-resolution Coralscapes images."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def sliding_window_inference(
    image: Image.Image,
    predict_fn,
    crop_size: tuple[int, int] = (1024, 1024),
    num_classes: int = 40,
    overlap_ratio: float = 0.5,
) -> np.ndarray:
    """Run sliding window inference on a full-resolution image.

    Splits the image into overlapping crops, runs predict_fn on each crop,
    then averages logits/scores over overlapping regions.

    Args:
        image: Input PIL image (any size, typically 2048×1024)
        predict_fn: callable(crop_tensor: torch.Tensor) -> torch.Tensor
                    Input: (1, 3, H, W) float32 in [0,1]
                    Output: (1, num_classes, H, W) logits or scores
        crop_size: (crop_H, crop_W)
        num_classes: number of output classes
        overlap_ratio: fraction of overlap between adjacent crops (0.0–0.75)

    Returns:
        (H_orig, W_orig) int64 numpy array with predicted class IDs
    """
    h_crop, w_crop = crop_size
    orig_w, orig_h = image.size  # PIL: (width, height)

    # Resize so shorter side = min(crop_size), preserving aspect ratio
    scale = min(h_crop, w_crop) / min(orig_h, orig_w)
    new_h = int(round(orig_h * scale))
    new_w = int(round(orig_w * scale))
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    img_np = np.array(resized, dtype=np.float32) / 255.0  # (new_h, new_w, 3)
    img_t = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)

    H, W = new_h, new_w
    stride_h = max(1, int(h_crop * (1 - overlap_ratio)))
    stride_w = max(1, int(w_crop * (1 - overlap_ratio)))

    h_grids = max(1, int(np.ceil((H - h_crop) / stride_h)) + 1) if H > h_crop else 1
    w_grids = max(1, int(np.ceil((W - w_crop) / stride_w)) + 1) if W > w_crop else 1

    preds = torch.zeros(1, num_classes, H, W, dtype=torch.float32)
    count = torch.zeros(1, 1, H, W, dtype=torch.float32)

    for hi in range(h_grids):
        for wi in range(w_grids):
            y1 = min(hi * stride_h, H - h_crop) if H > h_crop else 0
            x1 = min(wi * stride_w, W - w_crop) if W > w_crop else 0
            y2 = min(y1 + h_crop, H)
            x2 = min(x1 + w_crop, W)
            # Adjust to always be exactly crop_size
            y1 = max(0, y2 - h_crop)
            x1 = max(0, x2 - w_crop)

            crop = img_t[:, :, y1:y2, x1:x2]

            with torch.no_grad():
                out = predict_fn(crop)  # (1, C, h_crop, w_crop)

            # Resize output to match crop in case predict_fn returns different size
            if out.shape[-2:] != (y2 - y1, x2 - x1):
                out = F.interpolate(out, size=(y2 - y1, x2 - x1), mode="bilinear", align_corners=False)

            preds[:, :, y1:y2, x1:x2] += out.cpu()
            count[:, :, y1:y2, x1:x2] += 1.0

    assert (count == 0).sum() == 0, "Some pixels were never covered by any crop"
    preds /= count  # average over overlapping regions

    pred_labels = preds.argmax(dim=1).squeeze(0).numpy().astype(np.int64)  # (H, W)

    # Resize back to original resolution
    pred_pil = Image.fromarray(pred_labels.astype(np.uint8))
    pred_pil = pred_pil.resize((orig_w, orig_h), Image.NEAREST)
    return np.array(pred_pil, dtype=np.int64)


def label_to_color_image(label: np.ndarray) -> np.ndarray:
    """Convert a class-ID label map to an RGB color image for visualization."""
    from data.class_mapping import ID2COLOR
    H, W = label.shape
    color = np.zeros((H, W, 3), dtype=np.uint8)
    for class_id, rgb in ID2COLOR.items():
        mask = label == class_id
        color[mask] = rgb
    return color
