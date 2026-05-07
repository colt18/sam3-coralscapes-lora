"""Underwater-specific Albumentations pipelines."""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(crop_size: int = 1024) -> A.Compose:
    """Geometric transforms her ikisine, color/noise sadece image'a."""
    return A.Compose(
        [
            # Geometric — mask'a da uygulanır
            A.RandomScale(scale_limit=(-0.3, 0.5), p=0.5),
            A.PadIfNeeded(min_height=crop_size, min_width=crop_size,
                          border_mode=4),  # REFLECT pad
            A.RandomCrop(crop_size, crop_size),
            A.HorizontalFlip(p=0.5),
            # Color — sadece image
            A.ColorJitter(brightness=0.2, contrast=0.2,
                          saturation=0.15, hue=0.05, p=0.7),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
        ],
        additional_targets={"mask": "mask"},
    )


def get_val_transforms(crop_size: int = 1024) -> A.Compose:
    """Deterministik: sadece pad/crop, normalize yok (processor halleder)."""
    return A.Compose(
        [
            A.PadIfNeeded(min_height=crop_size, min_width=crop_size,
                          border_mode=4),
            A.CenterCrop(crop_size, crop_size),
        ],
        additional_targets={"mask": "mask"},
    )
