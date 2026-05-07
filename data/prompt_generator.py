"""Generates SAM3-compatible prompts (text, box, point) from a segmentation mask."""

from dataclasses import dataclass, field

import numpy as np
from skimage import measure

from data.class_mapping import ID2LABEL, VALID_CLASS_IDS


@dataclass
class Prompt:
    class_id: int
    text: str
    box: list[float]        # [x1, y1, x2, y2] normalized 0-1
    point: list[float]      # [cx, cy] normalized 0-1
    mask: np.ndarray        # binary (H, W) ground truth for this instance


@dataclass
class PromptGeneratorConfig:
    use_text: bool = True
    use_box: bool = True
    use_point: bool = True
    max_prompts_per_image: int = 8
    min_mask_area_px: int = 256     # skip tiny regions
    # which prompt types to include per sample (all enabled → all three provided)


class PromptGenerator:
    """Generates training prompts from a Coralscapes semantic segmentation label map.

    For each class present in the label, finds connected components and creates
    one Prompt per component (up to max_prompts_per_image total).
    """

    def __init__(self, config: PromptGeneratorConfig | None = None) -> None:
        self.cfg = config or PromptGeneratorConfig()

    def generate(self, label: np.ndarray) -> list[Prompt]:
        """Generate prompts from a label map.

        Args:
            label: (H, W) uint8 array with class IDs 0-39.

        Returns:
            List of Prompt objects, one per valid connected component.
        """
        H, W = label.shape
        prompts: list[Prompt] = []

        # Iterate over valid classes present in this label
        present_classes = [c for c in VALID_CLASS_IDS if np.any(label == c)]

        for class_id in present_classes:
            binary = (label == class_id).astype(np.uint8)
            components = measure.label(binary, connectivity=2)
            regions = measure.regionprops(components)

            for region in regions:
                if region.area < self.cfg.min_mask_area_px:
                    continue

                # Bounding box: regionprops gives (min_row, min_col, max_row, max_col)
                r0, c0, r1, c1 = region.bbox
                box = [c0 / W, r0 / H, c1 / W, r1 / H]  # normalized [x1,y1,x2,y2]

                # Centroid
                cy, cx = region.centroid
                point = [cx / W, cy / H]

                # Binary mask for this component only
                component_mask = (components == region.label).astype(np.uint8)

                prompts.append(Prompt(
                    class_id=class_id,
                    text=ID2LABEL[class_id],
                    box=box,
                    point=point,
                    mask=component_mask,
                ))

                if len(prompts) >= self.cfg.max_prompts_per_image:
                    return prompts

        return prompts

    def generate_class_level(self, label: np.ndarray) -> list[Prompt]:
        """One prompt per class (merged mask, not per component).

        Used for Mod A inference: one text prompt per class, full class mask as GT.
        """
        H, W = label.shape
        prompts: list[Prompt] = []

        for class_id in VALID_CLASS_IDS:
            binary = (label == class_id).astype(np.uint8)
            if binary.sum() == 0:
                continue

            rows = np.any(binary, axis=1)
            cols = np.any(binary, axis=0)
            r0, r1 = np.where(rows)[0][[0, -1]]
            c0, c1 = np.where(cols)[0][[0, -1]]

            box = [c0 / W, r0 / H, (c1 + 1) / W, (r1 + 1) / H]
            cy = (r0 + r1) / 2
            cx = (c0 + c1) / 2
            point = [cx / W, cy / H]

            prompts.append(Prompt(
                class_id=class_id,
                text=ID2LABEL[class_id],
                box=box,
                point=point,
                mask=binary,
            ))

        return prompts
