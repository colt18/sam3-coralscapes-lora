"""Experiment report in English Word (.docx) format."""

import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def add_heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    return h


def shade_cell(cell, fill_hex):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), fill_hex)
    tcPr.append(shd)


def add_header_row(table, headers):
    row = table.rows[0]
    for i, h in enumerate(headers):
        cell = row.cells[i]
        cell.text = h
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0]
        run.bold = True
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        shade_cell(cell, '1F497D')


def add_row(table, idx, values, center_cols=None, bold=False, highlight=False):
    row = table.rows[idx]
    center_cols = center_cols or []
    fill = 'DCE6F1' if idx % 2 == 0 else 'FFFFFF'
    for i, v in enumerate(values):
        cell = row.cells[i]
        cell.text = str(v)
        p = cell.paragraphs[0]
        run = p.runs[0]
        run.font.size = Pt(9)
        run.bold = bold
        if i in center_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade_cell(cell, fill)
        if highlight:
            run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
            run.bold = True


# ── Load data ──────────────────────────────────────────────────────────────────
with open("outputs/eval_results.json") as f:
    test_data = json.load(f)
with open("outputs/eval_val_results.json") as f:
    val_data = json.load(f)
with open("runs/phase8-yolB-improved/history.json") as f:
    history = json.load(f)

test_miou = test_data["miou"] * 100
test_pixacc = test_data["pixel_accuracy"] * 100
val_miou = val_data["miou"] * 100
per_class = test_data["per_class_iou"]
best_epoch = min(history, key=lambda r: r["val_loss"])

# ── Document ───────────────────────────────────────────────────────────────────
doc = Document()
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)

style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(10.5)

# Title
title = doc.add_heading('SAM3 + LoRA Fine-tuning on the Coralscapes Dataset\nExperiment Report', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Ömer Söylemez  •  April 2026")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
doc.add_paragraph()

# ── Executive Summary ──────────────────────────────────────────────────────────
add_heading(doc, "Executive Summary", 1)
doc.add_paragraph(
    "This report documents the fine-tuning of Meta's SAM3 model on the Coralscapes "
    "coral reef dataset using LoRA (Low-Rank Adaptation). The resulting SAM3+LoRA system "
    "outperforms both strong baselines published in the Coralscapes paper:"
)

t = doc.add_table(rows=4, cols=3)
t.style = 'Table Grid'
add_header_row(t, ["Model", "Test mIoU", "Difference"])
for i, row in enumerate([
    ("SegFormer-B5 + LoRA (paper baseline)", "52.8%", "—"),
    ("DPT-DINOv2-G + LoRA (paper baseline)", "54.5%", "—"),
    ("SAM3 + LoRA (this work)", f"{test_miou:.2f}%", "+5.0 / +6.7 points"),
]):
    add_row(t, i+1, row, center_cols=[1, 2], highlight=(i == 2))
doc.add_paragraph()

# ── 1. Introduction ────────────────────────────────────────────────────────────
add_heading(doc, "1. Introduction and Motivation", 1)
doc.add_paragraph(
    "Coral reef monitoring is critical for marine biology research and conservation. "
    "Coralscapes (Sauder et al., ICCV 2025 Marine Vision Workshop) is a specialized "
    "semantic segmentation dataset covering 39 benthic classes. The original paper "
    "fine-tuned SegFormer and DPT models with LoRA; however, the SAM3+LoRA combination "
    "had not been explored on this dataset."
)
doc.add_paragraph(
    "This project's goal is to leverage SAM3's powerful vision encoder and FPN feature "
    "representations to build a 39-class semantic segmentation system and benchmark it "
    "against the Coralscapes paper results."
)

# ── 2. Dataset ─────────────────────────────────────────────────────────────────
add_heading(doc, "2. Dataset: Coralscapes", 1)
doc.add_paragraph(
    "Coralscapes is a coral reef segmentation dataset compiled by EPFL-ECEO "
    "and published on HuggingFace Hub ('EPFL-ECEO/coralscapes')."
)

t = doc.add_table(rows=5, cols=2)
t.style = 'Table Grid'
add_header_row(t, ["Property", "Value"])
for i, row in enumerate([
    ("Image resolution", "1024 × 2048 pixels"),
    ("Number of classes", "39 benthic classes + 1 unlabeled (class 0)"),
    ("Train / Val / Test split", "1,517 / 166 / 392 images"),
    ("Label format", "RGB JPEG images + 8-bit PNG semantic labels"),
]):
    add_row(t, i+1, row, center_cols=[1])
doc.add_paragraph()
doc.add_paragraph(
    "Severe class imbalance is present: dominant classes such as 'sand' and 'background' "
    "cover the majority of pixels, while rare classes like 'turbinaria', 'trash', and "
    "'seagrass' have very few examples. This necessitated a class-weighting strategy."
)

# ── 3. Model Architecture ──────────────────────────────────────────────────────
add_heading(doc, "3. Model Architecture", 1)

add_heading(doc, "3.1  SAM3 (facebook/sam3)", 2)
doc.add_paragraph(
    "SAM3 is Meta's latest iteration of the Segment Anything Model series, "
    "containing approximately 859M parameters. Key components:"
)
for item in [
    "Vision Encoder: Hierarchical ViT with FPN (Feature Pyramid Network)",
    "Geometry Encoder: processes box, point, and text prompts (analogous to a prompt encoder)",
    "Mask Decoder: produces low-resolution binary masks",
    "Tracker Model + Neck: designed for video tracking — frozen in this work",
]:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(item).font.size = Pt(10)

add_heading(doc, "3.2  LoRA (Low-Rank Adaptation)", 2)
doc.add_paragraph(
    "LoRA enables efficient fine-tuning by learning low-rank corrections to existing "
    "weight matrices. For each target weight W, the adapted weight is "
    "W' = W + B·A, where B is (d×r) and A is (r×k), with rank r ≪ d."
)

t = doc.add_table(rows=6, cols=2)
t.style = 'Table Grid'
add_header_row(t, ["LoRA Hyperparameter", "Value"])
for i, row in enumerate([
    ("Rank (r)", "32"),
    ("Alpha (α)", "64"),
    ("Dropout", "0.1"),
    ("Target modules", "q_proj, k_proj, v_proj, o_proj, fc1, fc2"),
    ("Trainable parameters", "~37M / 859M total  (4.31%)"),
]):
    add_row(t, i+1, row, center_cols=[1])

add_heading(doc, "3.3  SemanticHead", 2)
doc.add_paragraph(
    "Rather than using SAM3's mask decoder output, this work captures the vision encoder's "
    "FPN feature map (fpn_hidden_states[0]: shape B×256×288×288) via a forward hook "
    "and feeds it into a lightweight SemanticHead:"
)
for item in [
    "Conv2d(256 → 128) + BatchNorm + ReLU",
    "Conv2d(128 → 128) + BatchNorm + ReLU",
    "Conv2d(128 → 40)  — 40-class output (including unlabeled class 0)",
]:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(item).font.size = Pt(10)
doc.add_paragraph(
    "Output shape: (B, 40, 288, 288). Trained with class-weighted CrossEntropy loss. "
    "This approach directly produces a multi-class softmax output — eliminating the "
    "cross-talk problem observed with binary BCE training."
)

add_heading(doc, "3.4  Important Architectural Note", 2)
doc.add_paragraph(
    "In this design, SAM3 is used as a feature extractor rather than a prompted "
    "segmentation model. The mask decoder and geometry encoder are frozen and not "
    "involved in the inference pipeline. The LoRA adaptation modifies the vision "
    "encoder's attention layers, resulting in richer coral-specific FPN features "
    "that the SemanticHead classifies."
)

# ── 4. Experimental Phases ─────────────────────────────────────────────────────
add_heading(doc, "4. Experimental Phases", 1)

add_heading(doc, "4.1  Approach A — Binary BCE (Initial Attempt)", 2)
doc.add_paragraph(
    "The initial approach used separate binary BCE loss for each class: the model "
    "produced 39 independent sigmoid scores per pixel, and argmax selected the class. "
    "This introduced a fundamental cross-talk problem: classes are independent, "
    "so phantom high scores for absent classes dominated the argmax."
)
p = doc.add_paragraph()
run = p.add_run("Result: mIoU ≈ 8%  (10% subset, 20 epochs)")
run.bold = True
run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)

add_heading(doc, "4.2  Approach B — SemanticHead + CrossEntropy (Main Approach)", 2)
doc.add_paragraph(
    "The root cause was identified: binary independent classes needed to be replaced "
    "by a single 40-class CrossEntropy output. SAM3's FPN[0] feature (256 channels, "
    "288×288 resolution) is an ideal representation for semantic segmentation. "
    "A forward hook captured this feature and a SemanticHead was attached."
)
p = doc.add_paragraph()
run = p.add_run("Result: mIoU = 21.79%  (10% subset) — 2.7× improvement over Approach A")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.3  Quick Wins Package", 2)
doc.add_paragraph("Five improvements were applied on top of Approach B:")
for title_str, desc in [
    ("Class Weighting",
     "w_i = 1/(freq+1e-6)^0.25, normalized, clamp(max=10). "
     "Fourth-root smoothing boosts rare classes without over-penalizing dominant ones. "
     "Example gains: clam 0%→60.5%, sea cucumber 13%→45.1%."),
    ("Underwater Augmentation (Albumentations)",
     "RandomScale(±30/+50%), HorizontalFlip, ColorJitter(brightness=0.2, saturation=0.15, hue=0.05), "
     "GaussianBlur, GaussNoise. Preserves the characteristic blue-green color dominance of coral imagery."),
    ("Cosine LR Schedule + Warmup",
     "LinearLR warmup (5 epochs) → CosineAnnealingLR. Stable early learning, gradual annealing."),
    ("Dice Loss",
     "CE + 0.5 × MultiClassDice. Dice loss improves segmentation of small and rare objects."),
    ("Sliding Window Inference",
     "Sam3Processor resizes images to ~1008×1008, discarding half the image. "
     "Sliding window (1024×1024 windows, overlap=0.5, Gaussian blending) processes the full 1024×2048 image."),
]:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(f"{title_str}: ").bold = True
    p.add_run(desc).font.size = Pt(10)

p = doc.add_paragraph()
run = p.add_run("Result: mIoU = 27.8%  (10% subset) — +6 points")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.4  Phase 7 — 30% Subset (455 images)", 2)
doc.add_paragraph(
    "Training data was increased to 30% to validate the Quick Wins trend. "
    "LoRA rank was increased from 16 to 32, alpha from 32 to 64. "
    "Class weights were recomputed on the 30% subset."
)
p = doc.add_paragraph()
run = p.add_run("Result: mIoU ≈ 34% (val) — strong scaling trend confirmed")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.5  Phase 8 — Full Training (100%, 1,517 images)", 2)
doc.add_paragraph("Final training configuration:")

t = doc.add_table(rows=11, cols=2)
t.style = 'Table Grid'
add_header_row(t, ["Hyperparameter", "Value"])
for i, row in enumerate([
    ("Batch size", "2  (gradient_accumulation=4 → effective batch size = 8)"),
    ("Epochs", "80  (early stopping patience = 25)"),
    ("Learning rate", "5e-5 (peak), 1e-7 (minimum, cosine schedule)"),
    ("Warmup", "5 epochs (LinearLR 0.01→1.0)"),
    ("Weight decay", "0.01  (AdamW)"),
    ("Mixed precision", "FP16 (Automatic Mixed Precision)"),
    ("Crop size", "1024×1024 (random crop from 1024×2048)"),
    ("Class weights", "Full train set, ^0.25 smoothing, clamp(max=10)"),
    ("Best checkpoint", f"Epoch {best_epoch['epoch']}  (val_loss = {best_epoch['val_loss']:.4f})"),
    ("Total training time", "~10 hours  (NVIDIA RTX 4090)"),
]):
    add_row(t, i+1, row, center_cols=[1])

# ── 5. Results ─────────────────────────────────────────────────────────────────
add_heading(doc, "5. Results", 1)

add_heading(doc, "5.1  Core Metrics", 2)
t = doc.add_table(rows=3, cols=4)
t.style = 'Table Grid'
add_header_row(t, ["Split", "mIoU", "Pixel Accuracy", "Classes Evaluated"])
for i, row in enumerate([
    ("Validation  (166 images)", f"{val_miou:.2f}%", "79.30%", "39 / 39"),
    ("Test  (392 images)", f"{test_miou:.2f}%", f"{test_pixacc:.2f}%", "39 / 39"),
]):
    add_row(t, i+1, row, center_cols=[1, 2, 3], highlight=(i == 1))
doc.add_paragraph()

add_heading(doc, "5.2  Comparison with Coralscapes Paper Baselines", 2)
t = doc.add_table(rows=4, cols=4)
t.style = 'Table Grid'
add_header_row(t, ["Model", "Test mIoU", "Trainable Params", "Difference"])
for i, row in enumerate([
    ("SegFormer-B5 + LoRA  (Sauder et al.)", "52.8%", "~4M", "—"),
    ("DPT-DINOv2-G + LoRA  (Sauder et al.)", "54.5%", "~4M", "—"),
    ("SAM3 + LoRA  (this work)", f"{test_miou:.2f}%", "~37M  (4.31%)", "+6.7 / +5.0 points"),
]):
    add_row(t, i+1, row, center_cols=[1, 2, 3], highlight=(i == 2))
doc.add_paragraph()

add_heading(doc, "5.3  Per-Class IoU — Test Set", 2)
sorted_classes = sorted(per_class.items(), key=lambda x: -x[1])
n = len(sorted_classes)
half = (n + 1) // 2

t = doc.add_table(rows=half+1, cols=4)
t.style = 'Table Grid'
add_header_row(t, ["Class", "IoU", "Class", "IoU"])
for i in range(half):
    c1, v1 = sorted_classes[i]
    c2, v2 = sorted_classes[i + half] if i + half < n else ("", None)
    row = t.rows[i+1]
    vals = [c1, f"{v1*100:.1f}%", c2, f"{v2*100:.1f}%" if v2 is not None else ""]
    fill = 'DCE6F1' if i % 2 == 0 else 'FFFFFF'
    for j, val in enumerate(vals):
        cell = row.cells[j]
        cell.text = val
        p = cell.paragraphs[0]
        run = p.runs[0]
        run.font.size = Pt(8.5)
        if j in [1, 3]:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade_cell(cell, fill)
doc.add_paragraph()

add_heading(doc, "5.4  Training Curve Summary", 2)
doc.add_paragraph(
    f"Training converged stably over 80 epochs. "
    f"The best validation loss was achieved at epoch {best_epoch['epoch']} "
    f"(val_loss = {best_epoch['val_loss']:.4f}). "
    f"Training loss decreased from 4.21 to 0.36."
)

t = doc.add_table(rows=7, cols=4)
t.style = 'Table Grid'
add_header_row(t, ["Epoch", "Train Loss", "Val Loss", "Learning Rate"])
for i, ep in enumerate([0, 10, 20, 57, 70, 79]):
    r = history[ep]
    add_row(t, i+1,
            [ep, f"{r['train_loss']:.4f}", f"{r['val_loss']:.4f}", f"{r['lr']:.2e}"],
            center_cols=[0, 1, 2, 3], highlight=(ep == 57))

# ── 6. Recommendations ────────────────────────────────────────────────────────
add_heading(doc, "6. Recommendations and Future Work", 1)

for i, (title_str, desc) in enumerate([
    ("Test-Time Augmentation (TTA)",
     "4-flip TTA (original + horizontal flip + vertical flip + both) with averaged logits. "
     "Estimated gain: +1–2 mIoU points. Infrastructure already exists in evaluation/tta.py — "
     "simply remove the --no-tta flag in the evaluation script."),
    ("Full-Image Training",
     "Current training used 1024×1024 random crops from 1024×2048 images. "
     "Training with the full image via sliding-window-based patch extraction "
     "could improve coverage of boundary regions, at the cost of ~2× training time."),
    ("Higher LoRA Rank",
     "Rank=32 achieved 59.5% mIoU. Rank=64 or rank=128 would provide more capacity; "
     "however, VRAM demand increases and batch size may need to be reduced."),
    ("Deeper SemanticHead / Multi-Scale FPN Fusion",
     "The current head uses 3 convolutional layers on a single FPN scale. "
     "Fusing multi-scale FPN features (fpn_hidden_states[0,1,2]) and using a "
     "deeper decoder (e.g., DeepLabV3+-style ASPP) could further improve boundary accuracy."),
    ("Class-Aware Cropping",
     "Rare classes (other coral dead: 7.2%, table acropora dead: 15.3%) are underrepresented. "
     "Oversampling crops that contain these rare classes could improve their per-class IoU."),
    ("Longer Training / Adjusted Schedule",
     "Val loss bottomed at epoch 57, but train loss was still decreasing at epoch 79 (0.36). "
     "Training for 100–120 epochs or using a more aggressive cosine decay (min_lr=1e-8) "
     "may yield additional improvements."),
    ("Promptable Segmentation Mode",
     "The current architecture uses SAM3 purely as a feature extractor. "
     "To enable interactive prompting (user clicks → fine-grained instance mask), "
     "the mask decoder and geometry encoder would need to be fine-tuned with "
     "class-specific box/point prompts derived from ground-truth masks during training. "
     "This would yield a hybrid system: automatic semantic segmentation + "
     "interactive instance refinement."),
], 1):
    p = doc.add_paragraph()
    p.add_run(f"{i}. {title_str}").bold = True
    doc.add_paragraph(desc)

# ── 7. Technical Setup ────────────────────────────────────────────────────────
add_heading(doc, "7. Technical Setup", 1)

t = doc.add_table(rows=8, cols=2)
t.style = 'Table Grid'
add_header_row(t, ["Component", "Version / Value"])
for i, row in enumerate([
    ("GPU", "NVIDIA GeForce RTX 4090  (24 GB VRAM)"),
    ("CUDA", "12.x"),
    ("PyTorch", "2.1+"),
    ("HuggingFace Transformers", "4.45+"),
    ("PEFT (LoRA)", "0.10+"),
    ("Albumentations", "2.0.8"),
    ("Dataset", "EPFL-ECEO/coralscapes  (HuggingFace Hub)"),
]):
    add_row(t, i+1, row, center_cols=[1])
doc.add_paragraph()
doc.add_paragraph(
    "The project is organized as fully modular Python packages: "
    "data/, model/, training/, evaluation/, scripts/, configs/. "
    "All hyperparameters are stored in YAML configuration files — "
    "no hard-coded values in the source code."
)

# Footer
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("SAM3+LoRA on Coralscapes  |  April 2026  |  Ömer Söylemez")
run.font.size = Pt(8)
run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)

out_path = "outputs/experiment_report_en.docx"
doc.save(out_path)
print(f"Report saved: {out_path}")
