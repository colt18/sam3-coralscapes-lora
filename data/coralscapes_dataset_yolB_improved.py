"""Yol B-improved dataset: Albumentations aug + tam semantic label map."""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

from data.augmentations import get_train_transforms, get_val_transforms


class CoralscapesDatasetYolBImproved(Dataset):
    """YolB dataset with Albumentations underwater augmentation.

    Returns: image_pil (for Sam3Processor), label (288×288 long)
    """

    def __init__(
        self,
        split: str = "train",
        crop_size: int = 1024,
        augment: bool = True,
        max_samples: int | None = None,
        indices: list[int] | None = None,
        hf_dataset: Any | None = None,
        label_size: int = 288,
    ) -> None:
        self.split = split
        self.crop_size = crop_size
        self.label_size = label_size
        self.augment = augment and (split == "train")

        self.transforms = (
            get_train_transforms(crop_size) if self.augment
            else get_val_transforms(crop_size)
        )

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
        img_np = np.array(sample["image"].convert("RGB"), dtype=np.uint8)
        lbl_np = np.array(sample["label"], dtype=np.int32)

        augmented = self.transforms(image=img_np, mask=lbl_np)
        img_np = augmented["image"]
        lbl_np = augmented["mask"].astype(np.int64)

        img_pil = Image.fromarray(img_np)

        lbl_tensor = torch.from_numpy(lbl_np).long()
        lbl_288 = F.interpolate(
            lbl_tensor.unsqueeze(0).unsqueeze(0).float(),
            size=(self.label_size, self.label_size),
            mode="nearest",
        ).squeeze(0).squeeze(0).long()

        return {"image_pil": img_pil, "label": lbl_288}
