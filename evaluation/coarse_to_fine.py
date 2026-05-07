"""Coarse-to-fine segmentation pipeline.

Stage 1 (coarse): SemanticHead → sliding window → full-res class map
Stage 2 (regions): skimage connected components per class → bounding boxes
Stage 3 (refine): SAM3 box prompt per region → fine-grained binary mask
Stage 4 (compose): confidence-based overlap resolution + coarse fallback
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import measure
from tqdm import tqdm

from evaluation.sliding_window_semantic import sliding_window_semantic


class CoarseToFinePipeline:
    """Refine SemanticHead coarse predictions with SAM3 box-prompted masks.

    Args:
        sem_model: SAM3WithSemanticHead (used for coarse prediction)
        detector_model: SAM3 detector_model (used for box-prompt inference)
        processor: Sam3Processor
        device: torch.device
        min_region_area: minimum pixel area to process (full-resolution)
        max_regions: cap on regions processed per image
        crop_padding_factor: bbox is expanded by this multiplier to form the crop
    """

    def __init__(
        self,
        sem_model,
        detector_model,
        processor,
        device: torch.device,
        min_region_area: int = 500,
        max_regions: int = 200,
        crop_padding_factor: float = 1.5,
    ) -> None:
        self.sem_model = sem_model
        self.detector_model = detector_model
        self.processor = processor
        self.device = device
        self.min_region_area = min_region_area
        self.max_regions = max_regions
        self.crop_padding_factor = crop_padding_factor

    # ── Public ────────────────────────────────────────────────────────────────

    def predict(self, image_pil: Image.Image) -> np.ndarray:
        """Run the full coarse-to-fine pipeline.

        Returns:
            (H, W) int64 semantic class map at original resolution
        """
        coarse_map = self._coarse_predict(image_pil)
        regions = self._extract_regions(coarse_map)
        if not regions:
            return coarse_map
        return self._refine_all(image_pil, regions, coarse_map)

    # ── Private ───────────────────────────────────────────────────────────────

    def _coarse_predict(self, image_pil: Image.Image) -> np.ndarray:
        """Sliding-window SemanticHead → (H, W) int64 class map."""
        W_orig, H_orig = image_pil.size
        logits = sliding_window_semantic(
            image_pil, self.sem_model, self.processor, self.device,
            window_size=1024, overlap=0.5,
        )  # (40, H_log, W_log)
        pred = F.interpolate(
            logits.unsqueeze(0), size=(H_orig, W_orig),
            mode='bilinear', align_corners=False,
        ).squeeze(0).argmax(dim=0).numpy().astype(np.int64)
        return pred

    def _extract_regions(self, class_map: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        """Connected components per class → sorted list of (class_id, y1, x1, y2, x2).

        Sorted by area descending so large background regions are processed first
        and smaller foreground structures can override with higher confidence.
        """
        regions: list[tuple[int, int, int, int, int, int]] = []
        present_classes = np.unique(class_map)
        present_classes = present_classes[present_classes > 0]  # skip unlabeled

        for class_id in present_classes:
            binary = (class_map == class_id).astype(np.uint8)
            labeled = measure.label(binary, connectivity=2)
            props = measure.regionprops(labeled)
            for region in props:
                if region.area < self.min_region_area:
                    continue
                r0, c0, r1, c1 = region.bbox  # (min_row, min_col, max_row, max_col)
                regions.append((int(class_id), r0, c0, r1, c1, region.area))

        regions.sort(key=lambda r: r[5], reverse=True)
        regions = regions[: self.max_regions]
        return [(cid, y1, x1, y2, x2) for cid, y1, x1, y2, x2, _ in regions]

    def _refine_all(
        self,
        image_pil: Image.Image,
        regions: list[tuple[int, int, int, int, int]],
        coarse_fallback: np.ndarray,
    ) -> np.ndarray:
        """Run SAM3 box prompt per region and compose the final label map."""
        H, W = coarse_fallback.shape
        label_map = coarse_fallback.copy()
        scores_map = np.full((H, W), -np.inf, dtype=np.float32)

        for class_id, y1, x1, y2, x2 in tqdm(regions, desc="  refine", leave=False):
            mask, score = self._sam3_box_predict(image_pil, x1, y1, x2, y2)
            # Only override pixels where this prediction's score is higher
            update = mask & (score > scores_map)
            label_map[update] = class_id
            scores_map[update] = score

        return label_map

    def _sam3_box_predict(
        self,
        image_pil: Image.Image,
        x1: int, y1: int, x2: int, y2: int,
    ) -> tuple[np.ndarray, float]:
        """SAM3 box-prompted segmentation on a square crop around the region.

        Using a square crop avoids the aspect-ratio padding that would distort
        the mask when naively upsampling 288×288 back to 1024×2048.

        Returns:
            (H_orig, W_orig) bool mask, float SAM3 confidence score
        """
        W_orig, H_orig = image_pil.size  # PIL: (width, height)

        bbox_w = max(1, x2 - x1)
        bbox_h = max(1, y2 - y1)

        # Square crop: expand the larger bbox dimension by crop_padding_factor
        side = int(max(bbox_w, bbox_h) * self.crop_padding_factor)
        side = max(side, 64)
        side = min(side, min(W_orig, H_orig))  # cannot exceed smallest image dim

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Clamp center so the crop stays inside the image
        cx0 = max(side // 2, min(W_orig - (side - side // 2), cx))
        cy0 = max(side // 2, min(H_orig - (side - side // 2), cy))

        crop_x1 = cx0 - side // 2
        crop_y1 = cy0 - side // 2
        crop_x2 = crop_x1 + side
        crop_y2 = crop_y1 + side

        # Final clamp (paranoia)
        crop_x1 = max(0, crop_x1)
        crop_y1 = max(0, crop_y1)
        crop_x2 = min(W_orig, crop_x2)
        crop_y2 = min(H_orig, crop_y2)

        crop_pil = image_pil.crop((crop_x1, crop_y1, crop_x2, crop_y2))
        crop_w = crop_x2 - crop_x1
        crop_h = crop_y2 - crop_y1

        # Box coords relative to crop
        box_in_crop = [
            float(max(0, x1 - crop_x1)),
            float(max(0, y1 - crop_y1)),
            float(min(crop_w, x2 - crop_x1)),
            float(min(crop_h, y2 - crop_y1)),
        ]

        inputs = self.processor(
            images=[crop_pil], text=['coral'],
            input_boxes=[[box_in_crop]],
            input_boxes_labels=[[1]],
            return_tensors='pt',
        )
        if inputs.get('input_boxes') is not None:
            inputs['input_boxes'] = inputs['input_boxes'].half()

        with torch.no_grad(), torch.amp.autocast('cuda'):
            out = self.detector_model(
                pixel_values=inputs['pixel_values'].half().to(self.device),
                input_ids=inputs['input_ids'].to(self.device),
                attention_mask=inputs['attention_mask'].to(self.device),
                input_boxes=inputs['input_boxes'].to(self.device),
                input_boxes_labels=inputs['input_boxes_labels'].to(self.device),
            )

        scores = out.pred_logits[0].float().cpu()   # (200,)
        masks = out.pred_masks[0].float().cpu()     # (200, 288, 288)

        best_idx = int(scores.argmax().item())
        best_score = float(scores[best_idx].sigmoid().item())  # 0–1
        best_mask_raw = masks[best_idx]             # (288, 288) logits

        # Upsample mask to the (possibly non-square) crop size
        mask_crop = F.interpolate(
            best_mask_raw.unsqueeze(0).unsqueeze(0),
            size=(crop_h, crop_w),
            mode='bilinear', align_corners=False,
        ).squeeze().sigmoid().numpy() > 0.5  # (crop_h, crop_w) bool

        # Place back into full-resolution canvas
        full_mask = np.zeros((H_orig, W_orig), dtype=bool)
        full_mask[crop_y1:crop_y2, crop_x1:crop_x2] = mask_crop

        return full_mask, best_score
