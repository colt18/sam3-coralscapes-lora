"""LoRA injection into SAM3 using PEFT."""

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

# Confirmed target module names from facebook/sam3 HF model inspection:
# - Vision encoder attention: q_proj, k_proj, v_proj, o_proj
# - Vision encoder MLP:       fc1, fc2
# - Text encoder attention:   q_proj, k_proj, v_proj  (no o_proj)
# - Text encoder MLP:         fc1, fc2
# - Mask decoder attention:   q_proj, k_proj, v_proj, o_proj
DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "fc1", "fc2"]


@dataclass
class LoRASetupConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    bias: str = "none"


def apply_lora(model: nn.Module, config: LoRASetupConfig) -> nn.Module:
    """Wrap model with PEFT LoRA.

    Freezes the base model, then injects trainable LoRA adapters into all
    Linear layers whose name matches config.target_modules.

    Args:
        model: SAM3 model (base weights should be loaded already)
        config: LoRA hyperparameters

    Returns:
        PEFT-wrapped model with only LoRA parameters trainable
    """
    lora_cfg = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=config.target_modules,
        bias=config.bias,
        task_type=None,  # SAM3 is not a standard NLP/CV task type
    )
    model = get_peft_model(model, lora_cfg)
    return model


def get_trainable_ratio(model: nn.Module) -> float:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable / total if total > 0 else 0.0


def print_lora_summary(model: nn.Module) -> None:
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    else:
        ratio = get_trainable_ratio(model)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"trainable params: {trainable:,} || all params: {total:,} || trainable%: {100*ratio:.2f}")
