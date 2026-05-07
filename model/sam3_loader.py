"""SAM3 model and processor loader from HuggingFace.

Key findings from model inspection:
- AutoModel returns Sam3VideoModel with .detector_model (Sam3Model) and .tracker_model
- We use detector_model for image segmentation; tracker_model is for video (frozen)
- Use Sam3Processor (not AutoProcessor / Sam3VideoProcessor) for image+text inputs
- detector_model.forward outputs: pred_masks (1,200,288,288), semantic_seg (1,1,288,288)
- semantic_seg is our training target: binary mask per text prompt at 288x288
- Attention output layer name is o_proj (NOT out_proj)
"""

import torch
from transformers import AutoModel, Sam3Processor


def load_sam3(
    model_id: str = "facebook/sam3",
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cuda",
) -> tuple:
    """Load SAM3 model and Sam3Processor from HuggingFace.

    Returns the full Sam3VideoModel. Use model.detector_model for image
    segmentation training; freeze model.tracker_model and model.tracker_neck.

    Args:
        model_id: HF model identifier
        dtype: model weight dtype (float16 for training)
        device: target device

    Returns:
        (model, processor) — Sam3VideoModel and Sam3Processor
    """
    processor = Sam3Processor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=dtype)
    model = model.to(device)

    # Freeze video components — only detector_model is used for image segmentation
    for p in model.tracker_model.parameters():
        p.requires_grad = False
    for p in model.tracker_neck.parameters():
        p.requires_grad = False

    return model, processor


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def freeze_base_model(model: torch.nn.Module) -> None:
    """Freeze all model parameters (call before injecting LoRA)."""
    for param in model.parameters():
        param.requires_grad = False


def print_parameter_summary(model: torch.nn.Module) -> None:
    counts = count_parameters(model)
    pct = 100 * counts["trainable"] / counts["total"] if counts["total"] > 0 else 0
    print(f"Trainable: {counts['trainable']:,} / Total: {counts['total']:,} ({pct:.2f}%)")
