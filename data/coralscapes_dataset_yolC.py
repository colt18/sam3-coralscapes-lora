"""Yol C dataset: prompt-based binary mask + tam semantic label map.

Her sample hem detector_model (binary mask) hem semantic head (40-class) için veri döndürür.
"""

import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

from data.class_mapping import VALID_CLASS_IDS, ID2LABEL
from data.prompt_generator import Prompt, PromptGenerator, PromptGeneratorConfig


class CoralscapesDatasetYolC(Dataset):
    """Hybrid dataset: text prompt + binary GT mask + full semantic label map.

    detector_model kolu için: text prompt → binary mask
    semantic head kolu için: full label map → 40-class CE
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
        label_size: int = 288,
    ) -> None:
        self.split = split
        self.crop_h, self.crop_w = crop_size
        self.augment = augment and (split == "train")
        self.prompt_gen = PromptGenerator(prompt_config)
        self.label_size = label_size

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
        label: Image.Image = sample["label"]

        img_np = np.array(image, dtype=np.uint8)
        lbl_np = np.array(label, dtype=np.int64)

        img_np, lbl_np = self._random_crop(img_np, lbl_np)
        if self.augment:
            img_np, lbl_np = self._augment(img_np, lbl_np)

        img_pil = Image.fromarray(img_np)

        # Full label map → 288×288
        lbl_tensor = torch.from_numpy(lbl_np).long()
        lbl_288 = F.interpolate(
            lbl_tensor.unsqueeze(0).unsqueeze(0).float(),
            size=(self.label_size, self.label_size),
            mode="nearest",
        ).squeeze(0).squeeze(0).long()

        # Prompt-based binary mask (pozitif örnek)
        prompts = self.prompt_gen.generate(lbl_np)
        if prompts:
            prompt = random.choice(prompts)
            class_id = prompt.class_id
            gt_mask = torch.from_numpy(prompt.mask).float()
        else:
            # Fallback: rastgele var olan sınıf
            present_ids = list(set(lbl_np.flatten().tolist()) - {0})
            if present_ids:
                class_id = random.choice(present_ids)
                gt_mask = torch.from_numpy((lbl_np == class_id).astype(np.float32))
            else:
                class_id = 1
                gt_mask = torch.zeros(self.crop_h, self.crop_w, dtype=torch.float32)

        return {
            "image_pil": img_pil,
            "text": ID2LABEL[class_id],
            "class_id": class_id,
            "gt_mask": gt_mask,         # (H, W) binary, detector kolu için
            "label": lbl_288,           # (288, 288) long, semantic head için
        }

    def _random_crop(self, img, lbl):
        H, W = img.shape[:2]
        ch, cw = self.crop_h, self.crop_w
        if H <= ch and W <= cw:
            pad_h, pad_w = max(0, ch - H), max(0, cw - W)
            img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
            lbl = np.pad(lbl, ((0, pad_h), (0, pad_w)), mode="reflect")
            return img, lbl
        top = random.randint(0, H - ch) if H > ch else 0
        left = random.randint(0, W - cw) if W > cw else 0
        return img[top:top+ch, left:left+cw], lbl[top:top+ch, left:left+cw]

    def _augment(self, img, lbl):
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            lbl = np.fliplr(lbl).copy()
        if random.random() < 0.5:
            factors = np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img.astype(np.float32) * factors, 0, 255).astype(np.uint8)
        return img, lbl
