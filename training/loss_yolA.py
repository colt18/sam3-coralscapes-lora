"""Yol A loss: pozitif örnekler için Dice+BCE, negatif örnekler için ağırlıklı BCE."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from training.losses import DiceLoss


class MaskLossYolA(nn.Module):
    """Pozitif/negatif ayrımlı loss.

    Negatif örneklerde (GT=sıfır) loss ağırlığını düşür — çok fazla
    negatif örnek training'i domine etmesin.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        negative_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.dice = DiceLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.negative_loss_weight = negative_loss_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        is_negative: list[bool] | None = None,
    ) -> dict[str, torch.Tensor]:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # Mean over spatial dims
        bce = bce.mean(dim=list(range(1, bce.dim())))  # (B,)

        dice_vals = []
        for i in range(logits.shape[0]):
            dice_vals.append(self.dice(logits[i:i+1], targets[i:i+1]))
        dice = torch.stack(dice_vals)  # (B,)

        # Apply negative weighting per sample
        if is_negative is not None:
            weights = torch.tensor(
                [self.negative_loss_weight if neg else 1.0 for neg in is_negative],
                device=logits.device, dtype=logits.dtype
            )
            bce = (bce * weights).mean()
            dice = (dice * weights).mean()
        else:
            bce = bce.mean()
            dice = dice.mean()

        total = self.bce_weight * bce + self.dice_weight * dice
        return {"loss": total, "bce": bce, "dice": dice}
