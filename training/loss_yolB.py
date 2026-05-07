"""Yol B loss: multi-class CrossEntropy + class-frequency weighted Dice."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassDiceLoss(nn.Module):
    """Macro-averaged Dice Loss for multi-class segmentation.

    Class 0 (unlabeled) hariç tutulur.
    """

    def __init__(self, num_classes: int = 40, ignore_index: int = 0, smooth: float = 1.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, H, W)
        targets: (B, H, W) long
        """
        probs = F.softmax(logits, dim=1)
        dice_scores = []
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            pred_c = probs[:, c]
            gt_c = (targets == c).float()
            intersection = (pred_c * gt_c).sum()
            union = pred_c.sum() + gt_c.sum()
            dice_scores.append(1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth))
        return torch.stack(dice_scores).mean()


class SemanticLossYolB(nn.Module):
    """CrossEntropy + Dice kombinasyonu, class 0 (unlabeled) ignore edilir."""

    def __init__(
        self,
        num_classes: int = 40,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = 0,
    ) -> None:
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.dice = MultiClassDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        # class_weights: (C,) tensor, None = uniform
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        logits: (B, 40, H, W) float
        targets: (B, H, W) long, 0=ignore
        """
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
        dice = self.dice(logits, targets)
        total = self.ce_weight * ce + self.dice_weight * dice
        return {"loss": total, "ce": ce, "dice": dice}
