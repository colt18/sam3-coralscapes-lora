"""PyTorch Dataset for Coralscapes with SAM3-compatible prompt generation."""

import random
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

from data.class_mapping import NUM_CLASSES
from data.prompt_generator import Prompt, PromptGenerator, PromptGeneratorConfig


class CoralscapesDataset(Dataset):
    """Wraps HuggingFace EPFL-ECEO/coralscapes for SAM3 prompt-based training.

    Each __getitem__ returns a randomly selected Prompt from the image along
    with the cropped image tensor and binary ground-truth mask.
    """

    def __init__(
        self,
        split: str = "train",
        crop_size: tuple[int, int] = (1024, 1024),
        augment: bool = True,
        prompt_config: PromptGeneratorConfig | None = None,
        max_samples: int | None = None,
        indices: list[int] | None = None,
        hf_dataset: Any | None = None,
    ) -> None:
        """
        Args:
            split: "train", "validation", or "test"
            crop_size: (H, W) random crop size applied during training
            augment: enable horizontal flip + color jitter
            prompt_config: PromptGeneratorConfig; uses defaults if None
            max_samples: cap dataset size (for smoke tests / subsets)
            indices: explicit list of HF dataset indices (for stratified subsets)
            hf_dataset: pre-loaded HF dataset split (avoids re-downloading)
        """
        self.split = split
        self.crop_h, self.crop_w = crop_size
        self.augment = augment and (split == "train")
        self.prompt_gen = PromptGenerator(prompt_config)

        if hf_dataset is not None:
            self.hf = hf_dataset
        else:
            ds = load_dataset("EPFL-ECEO/coralscapes")
            self.hf = ds[split]

        if indices is not None:
            self.hf = self.hf.select(indices)
        elif max_samples is not None:
            self.hf = self.hf.select(range(min(max_samples, len(self.hf))))

    def __len__(self) -> int:
        return len(self.hf)

    def __getitem__(self, idx: int) -> dict:
        sample = self.hf[idx]
        image: Image.Image = sample["image"].convert("RGB")
        label: Image.Image = sample["label"]  # 8-bit grayscale

        img_np = np.array(image, dtype=np.uint8)       # (H, W, 3)
        lbl_np = np.array(label, dtype=np.int64)        # (H, W)

        # --- Random crop ---
        img_np, lbl_np = self._random_crop(img_np, lbl_np)

        # --- Augmentation ---
        if self.augment:
            img_np, lbl_np = self._augment(img_np, lbl_np)

        # --- Generate prompts after crop (bbox / point recalculated on crop) ---
        prompts = self.prompt_gen.generate(lbl_np)

        if len(prompts) == 0:
            # Fallback: return a dummy background prompt
            prompts = [self._dummy_prompt(lbl_np.shape)]

        prompt: Prompt = random.choice(prompts)

        # --- PIL image for Sam3Processor (must come after augmentation) ---
        img_pil = Image.fromarray(img_np)

        # --- Convert image to float tensor (C, H, W) in [0, 1] ---
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0

        # --- Full label tensor ---
        lbl_tensor = torch.from_numpy(lbl_np).long()

        # --- Binary GT mask for the selected prompt ---
        gt_mask = torch.from_numpy(prompt.mask).float()  # (H, W)

        return {
            "image": img_tensor,                        # (3, H, W)
            "image_pil": img_pil,                       # PIL for Sam3Processor
            "label": lbl_tensor,                        # (H, W)
            "gt_mask": gt_mask,                         # (H, W) binary
            "class_id": prompt.class_id,
            "text": prompt.text,
            "box": torch.tensor(prompt.box, dtype=torch.float32),    # (4,)
            "point": torch.tensor(prompt.point, dtype=torch.float32), # (2,)
        }

    def _random_crop(
        self, img: np.ndarray, lbl: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        H, W = img.shape[:2]
        ch, cw = self.crop_h, self.crop_w

        if H <= ch and W <= cw:
            # Pad if image is smaller than crop
            pad_h = max(0, ch - H)
            pad_w = max(0, cw - W)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)), mode="reflect")
            return img, lbl

        top = random.randint(0, H - ch) if H > ch else 0
        left = random.randint(0, W - cw) if W > cw else 0
        return img[top:top+ch, left:left+cw], lbl[top:top+ch, left:left+cw]

    def _augment(
        self, img: np.ndarray, lbl: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Horizontal flip
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            lbl = np.fliplr(lbl).copy()

        # Mild color jitter — underwater images are blue/green dominant, keep subtle
        if random.random() < 0.5:
            factors = np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img.astype(np.float32) * factors, 0, 255).astype(np.uint8)

        return img, lbl

    @staticmethod
    def _dummy_prompt(shape: tuple[int, int]) -> Prompt:
        from data.class_mapping import ID2LABEL
        from data.prompt_generator import Prompt
        H, W = shape
        return Prompt(
            class_id=0,
            text=ID2LABEL[0],
            box=[0.0, 0.0, 1.0, 1.0],
            point=[0.5, 0.5],
            mask=np.zeros((H, W), dtype=np.uint8),
        )
