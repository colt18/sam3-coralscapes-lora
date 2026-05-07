"""Yol C: SAM3 detector kolu + SemanticHead, tek forward pass."""

import torch
import torch.nn as nn

from model.semantic_head import SemanticHead


class SAM3Hybrid(nn.Module):
    """İki paralel kol:
    1. detector_model(**inputs) → semantic_seg  (binary mask, prompt-based)
    2. FPN[0] hook → SemanticHead → 40-class logits

    Tek forward pass'te her iki çıkışı üretir.
    """

    def __init__(self, detector_model: nn.Module, semantic_head: SemanticHead) -> None:
        super().__init__()
        self.detector_model = detector_model
        self.semantic_head = semantic_head
        self._fpn_features: torch.Tensor | None = None
        self._hook_handle = None

    def register_encoder_hook(self) -> None:
        def _hook(module, input, output):
            if hasattr(output, "fpn_hidden_states") and output.fpn_hidden_states is not None:
                self._fpn_features = output.fpn_hidden_states[0]
            elif hasattr(output, "last_hidden_state"):
                out = output.last_hidden_state
                B, N, C = out.shape
                H = W = int(N ** 0.5)
                self._fpn_features = out.permute(0, 2, 1).reshape(B, C, H, W)

        self._hook_handle = self.detector_model.vision_encoder.register_forward_hook(_hook)

    def remove_hook(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def forward(self, inputs_gpu: dict) -> dict:
        """
        inputs_gpu: Sam3Processor çıkışı (pixel_values, input_ids, ...)

        Returns:
            binary_seg: (B, 1, 288, 288) — detector kolundan
            semantic_logits: (B, 40, 288, 288) — semantic head kolundan
        """
        det_out = self.detector_model(**inputs_gpu)
        binary_seg = det_out["semantic_seg"]
        semantic_logits = self.semantic_head(self._fpn_features.float())
        return {"binary_seg": binary_seg, "semantic_logits": semantic_logits}
