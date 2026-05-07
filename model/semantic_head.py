"""Yol B: SAM3 FPN features üzerine 40-sınıflı semantic segmentation head.

Vision encoder FPN çıkışı: fpn_hidden_states[0] = (B, 256, 288, 288)
Bu zaten 288×288 olduğu için upsampling gerekmez.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticHead(nn.Module):
    """2-katmanlı conv head, FPN[0] feature'ından 40-class logit map üretir.

    Input: (B, 256, 288, 288) — FPN en yüksek çözünürlük
    Output: (B, 40, 288, 288)
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 40,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class SAM3WithSemanticHead(nn.Module):
    """SAM3 vision encoder + LoRA + SemanticHead wrapper.

    Forward: pixel_values → vision encoder → FPN[0] features → SemanticHead → 40-class logits
    FPN[0] = (B, 256, 288, 288) — zaten doğru çözünürlükte.
    """

    def __init__(
        self,
        detector_model: nn.Module,
        semantic_head: SemanticHead,
    ) -> None:
        super().__init__()
        self.detector_model = detector_model
        self.semantic_head = semantic_head
        self._fpn_features: torch.Tensor | None = None
        self._hook_handle = None

    def register_encoder_hook(self) -> None:
        """Hook vision encoder output to capture FPN[0] spatial features."""
        def _hook(module, input, output):
            # fpn_hidden_states[0] = (B, 256, 288, 288)
            if hasattr(output, 'fpn_hidden_states') and output.fpn_hidden_states is not None:
                self._fpn_features = output.fpn_hidden_states[0]
            elif hasattr(output, 'last_hidden_state'):
                # Fallback: reshape (B, N, C) tokens → spatial
                out = output.last_hidden_state
                B, N, C = out.shape
                H = W = int(N ** 0.5)
                self._fpn_features = out.permute(0, 2, 1).reshape(B, C, H, W)

        self._hook_handle = self.detector_model.vision_encoder.register_forward_hook(_hook)

    def remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (B, 3, H, W) preprocessed by Sam3ImageProcessor

        Returns:
            logits: (B, 40, 288, 288)
        """
        self.detector_model.vision_encoder(pixel_values)
        features = self._fpn_features
        return self.semantic_head(features)
