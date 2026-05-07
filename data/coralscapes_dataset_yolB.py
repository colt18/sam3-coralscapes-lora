"""Yol B dataset: tam semantic label map döndürür — text prompt yok.

Her sample: (pixel_values, label_288) → 40-class CrossEntropy loss.
Label 288×288'e nearest-neighbor downsample edilir (FPN[0] çıkışıyla uyumlu).
"""

import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

from data.class_mapping import NUM_CLASSES


class CoralscapesDatasetYolB(Dataset):
    """Tam semantic segmentation dataset.

    Her __getitem__: (image_pil, label_tensor_288x288)
    Label: 0=unlabeled, 1-39=gerçek sınıflar (40 sınıf toplam)
    """

    def __init__(
        self,
        split: str = "train",
        crop_size: tuple[int, int] = (1024, 1024),
        augment: bool = True,
        max_samples: int | None = None,
        indices: list[int] | None = None,
        hf_dataset: Any | None = None,
        label_size: int = 288,
    ) -> None:
        self.split = split
        self.crop_h, self.crop_w = crop_size
        self.augment = augment and (split == "train")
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

        # Label → 288×288 (nearest neighbor, sınıf ID'leri korunur)
        lbl_tensor = torch.from_numpy(lbl_np).long()
        lbl_288 = F.interpolate(
            lbl_tensor.unsqueeze(0).unsqueeze(0).float(),
            size=(self.label_size, self.label_size),
            mode="nearest",
        ).squeeze(0).squeeze(0).long()

        return {
            "image_pil": img_pil,
            "label": lbl_288,  # (288, 288), int64, 0-39
        }

    def _random_crop(self, img: np.ndarray, lbl: np.ndarray):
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

    def _augment(self, img: np.ndarray, lbl: np.ndarray):
        if random.random() < 0.5:
            img = np.fliplr(img).copy()
            lbl = np.fliplr(lbl).copy()
        if random.random() < 0.5:
            factors = np.random.uniform(0.85, 1.15, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img.astype(np.float32) * factors, 0, 255).astype(np.uint8)
        return img, lbl
