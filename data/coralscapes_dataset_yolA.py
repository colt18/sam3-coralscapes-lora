"""Yol A dataset: her görüntüden pozitif + hard negative örnekler üretir.

Negatif örnek: görüntüde OLMAYAN bir sınıf için text prompt, GT mask = tüm sıfır.
Model "bu sınıf burada yok" sinyalini öğrenir → hayalet yüksek skorlar azalır.
"""

import random
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

from data.class_mapping import NUM_CLASSES, VALID_CLASS_IDS, ID2LABEL
from data.prompt_generator import Prompt, PromptGenerator, PromptGeneratorConfig


class CoralscapesDatasetYolA(Dataset):
    """Pozitif + hard negative örnekli dataset.

    Her __getitem__ çağrısında:
    - %50 ihtimalle pozitif örnek (görüntüde olan sınıf)
    - %50 ihtimalle negatif örnek (görüntüde OLMAYAN sınıf, sıfır mask)
    """

    def __init__(
        self,
        split: str = "train",
        crop_size: tuple[int, int] = (1024, 1024),
        augment: bool = True,
        prompt_config: PromptGeneratorConfig | None = None,
        num_negatives_per_image: int = 5,
        negative_prob: float = 0.5,
        max_samples: int | None = None,
        indices: list[int] | None = None,
        hf_dataset: Any | None = None,
    ) -> None:
        self.split = split
        self.crop_h, self.crop_w = crop_size
        self.augment = augment and (split == "train")
        self.prompt_gen = PromptGenerator(prompt_config)
        self.num_negatives_per_image = num_negatives_per_image
        self.negative_prob = negative_prob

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
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
        lbl_tensor = torch.from_numpy(lbl_np).long()

        present_ids = set(lbl_np.flatten().tolist()) - {0}
        absent_ids = [c for c in VALID_CLASS_IDS if c not in present_ids]

        # Negatif örnek mi, pozitif mi?
        use_negative = (random.random() < self.negative_prob) and len(absent_ids) > 0

        if use_negative:
            class_id = random.choice(absent_ids)
            gt_mask = torch.zeros(self.crop_h, self.crop_w, dtype=torch.float32)
            is_negative = True
        else:
            prompts = self.prompt_gen.generate(lbl_np)
            if not prompts:
                # Fallback: negatif
                class_id = random.choice(absent_ids) if absent_ids else 1
                gt_mask = torch.zeros(self.crop_h, self.crop_w, dtype=torch.float32)
                is_negative = True
            else:
                prompt = random.choice(prompts)
                class_id = prompt.class_id
                gt_mask = torch.from_numpy(prompt.mask).float()
                is_negative = False

        return {
            "image": img_tensor,
            "image_pil": img_pil,
            "label": lbl_tensor,
            "gt_mask": gt_mask,
            "class_id": class_id,
            "text": ID2LABEL[class_id],
            "is_negative": is_negative,
            "box": torch.zeros(4, dtype=torch.float32),
            "point": torch.tensor([0.5, 0.5], dtype=torch.float32),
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
