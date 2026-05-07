"""Yol C loss: binary (BCE+Dice) + semantic (CE+Dice) joint loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.losses import DiceLoss
from training.loss_yolB import MultiClassDiceLoss


class HybridLossYolC(nn.Module):
    """İki kolun kayıplarını ağırlıklı toplar.

    L = binary_weight * L_binary + semantic_weight * L_semantic
    """

    def __init__(
        self,
        binary_weight: float = 0.5,
        semantic_weight: float = 1.0,
        num_classes: int = 40,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = 0,
    ) -> None:
        super().__init__()
        self.binary_weight = binary_weight
        self.semantic_weight = semantic_weight
        self.ignore_index = ignore_index

        self.dice_binary = DiceLoss()
        self.mc_dice = MultiClassDiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        binary_seg: torch.Tensor,
        gt_mask: torch.Tensor,
        semantic_logits: torch.Tensor,
        label_map: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        binary_seg: (B, 1, 288, 288)
        gt_mask: (B, 1, 288, 288)
        semantic_logits: (B, 40, 288, 288)
        label_map: (B, 288, 288) long
        """
        # Binary kol
        bce = F.binary_cross_entropy_with_logits(binary_seg, gt_mask)
        dice_bin = self.dice_binary(binary_seg, gt_mask)
        l_binary = bce + dice_bin

        # Semantic kol
        ce = F.cross_entropy(
            semantic_logits, label_map,
            weight=self.class_weights,
            ignore_index=self.ignore_index,
        )
        dice_sem = self.mc_dice(semantic_logits, label_map)
        l_semantic = ce + dice_sem

        total = self.binary_weight * l_binary + self.semantic_weight * l_semantic
        return {
            "loss": total,
            "binary_loss": l_binary,
            "semantic_loss": l_semantic,
            "bce": bce,
            "dice_bin": dice_bin,
            "ce": ce,
            "dice_sem": dice_sem,
        }
