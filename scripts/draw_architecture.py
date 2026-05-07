"""SAM3+LoRA mimari diyagramı."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.patheffects as pe

fig, ax = plt.subplots(1, 1, figsize=(18, 13))
ax.set_xlim(0, 18)
ax.set_ylim(0, 13)
ax.axis('off')
ax.set_facecolor('#F8F9FA')
fig.patch.set_facecolor('#F8F9FA')

# ── Renk paleti ───────────────────────────────────────────────────────────────
C_FROZEN   = '#B0BEC5'   # donuk gri
C_LORA     = '#42A5F5'   # mavi  (LoRA var)
C_OURS     = '#66BB6A'   # yeşil (bizim eklediğimiz)
C_INPUT    = '#FFA726'   # turuncu (girdi)
C_OUTPUT   = '#EF5350'   # kırmızı (çıktı)
C_HOOK     = '#AB47BC'   # mor (hook)
C_ARROW    = '#455A64'
C_ARROW_H  = '#AB47BC'


def box(ax, x, y, w, h, color, text, fontsize=9, text2=None, alpha=1.0, radius=0.3):
    rect = FancyBboxPatch((x, y), w, h,
                          boxstyle=f"round,pad=0.05,rounding_size={radius}",
                          facecolor=color, edgecolor='white',
                          linewidth=2, alpha=float(alpha), zorder=3)
    ax.add_patch(rect)
    ty = y + h/2 + (0.15 if text2 else 0)
    ax.text(x + w/2, ty, text, ha='center', va='center',
            fontsize=float(fontsize), fontweight='bold', color='white', zorder=4)
    if text2:
        ax.text(x + w/2, y + h/2 - 0.2, text2, ha='center', va='center',
                fontsize=7.5, color='white', alpha=0.9, zorder=4)


def arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=2, style='->', label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color,
                                lw=lw, connectionstyle='arc3,rad=0.0'),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx+0.1, my, label, fontsize=7, color=color, zorder=6,
                fontstyle='italic')


def curved_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=2, rad=0.3, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=lw, connectionstyle=f'arc3,rad={rad}'),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my+0.2, label, fontsize=7, color=color, zorder=6,
                ha='center', fontstyle='italic')


# ══════════════════════════════════════════════════════════════════════════════
# BAŞLIK
# ══════════════════════════════════════════════════════════════════════════════
ax.text(9, 12.5, 'SAM3 + LoRA + SemanticHead — Mimari Diyagramı',
        ha='center', va='center', fontsize=15, fontweight='bold', color='#263238')

# ══════════════════════════════════════════════════════════════════════════════
# GİRDİ BLOKLARI
# ══════════════════════════════════════════════════════════════════════════════
# Görüntü girişi
box(ax, 0.3, 10.8, 2.2, 0.9, C_INPUT, 'Görüntü', 10,
    '1024×2048 PIL')

# Sam3Processor
box(ax, 0.3, 9.4, 2.2, 0.9, C_INPUT, 'Sam3Processor', 9,
    'pixel_values\n(B,3,1008,1008)')

arrow(ax, 1.4, 10.8, 1.4, 10.3)
arrow(ax, 1.4, 9.4, 1.4, 8.9)

# Text (dummy)
box(ax, 0.3, 8.1, 2.2, 0.7, C_FROZEN, '"coral"', 9,
    'dummy text prompt', alpha=0.7)
arrow(ax, 1.4, 8.1, 1.4, 7.75)

# ══════════════════════════════════════════════════════════════════════════════
# SAM3 DETECTOR MODEL KUTUSU (büyük çerçeve)
# ══════════════════════════════════════════════════════════════════════════════
sam3_frame = FancyBboxPatch((3.0, 1.5), 11.5, 10.0,
                             boxstyle="round,pad=0.1,rounding_size=0.4",
                             facecolor='#ECEFF1', edgecolor='#90A4AE',
                             linewidth=2.5, alpha=0.6, zorder=1)
ax.add_patch(sam3_frame)
ax.text(8.25, 11.3, 'SAM3  detector_model', ha='center', va='center',
        fontsize=11, color='#37474F', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#ECEFF1',
                  edgecolor='#90A4AE', linewidth=1.5))

# ── Vision Encoder (LoRA) ─────────────────────────────────────────────────────
box(ax, 3.5, 8.5, 3.5, 1.5, C_LORA, 'Vision Encoder', 11,
    'ViT-H  (LoRA: q,k,v,o,fc1,fc2)\nrank=32, α=64, 4.31% trainable')

arrow(ax, 2.5, 9.25, 3.5, 9.25, lw=2.5)  # pixel_values → VE
ax.text(2.95, 9.38, 'pixel_values', fontsize=7.5, color=C_ARROW,
        ha='center', fontstyle='italic')

# FPN çıkışları
box(ax, 3.5, 6.2, 1.5, 0.75, C_LORA, 'FPN[0]', 9,
    '(B,256,288,288)', alpha=0.9)
box(ax, 5.2, 6.2, 1.5, 0.75, C_FROZEN, 'FPN[1]', 9,
    '(B,256,144,144)', alpha=0.6)
box(ax, 6.9, 6.2, 1.5, 0.75, C_FROZEN, 'FPN[2]', 9,
    '(B,256, 72, 72)', alpha=0.6)

arrow(ax, 4.5, 8.5, 4.25, 6.95, lw=1.8)
arrow(ax, 5.25, 8.5, 5.95, 6.95, lw=1.2, color='#90A4AE')
arrow(ax, 6.0, 8.5, 7.65, 6.95, lw=1.2, color='#90A4AE')

# ── HOOK ─────────────────────────────────────────────────────────────────────
hook_rect = FancyBboxPatch((3.0, 5.55), 2.2, 0.55,
                            boxstyle="round,pad=0.05,rounding_size=0.2",
                            facecolor=C_HOOK, edgecolor='white',
                            linewidth=2, alpha=0.9, zorder=4)
ax.add_patch(hook_rect)
ax.text(4.1, 5.82, '⚡ forward_hook  →  _fpn_features', ha='center',
        va='center', fontsize=8.5, fontweight='bold', color='white', zorder=5)
arrow(ax, 4.25, 6.2, 4.25, 6.1, color=C_HOOK, lw=2.5)

# ── Text Encoder ──────────────────────────────────────────────────────────────
box(ax, 3.5, 4.0, 2.5, 1.0, C_FROZEN, 'Text Encoder', 9,
    'CLIP-style\n(frozen)', alpha=0.7)
curved_arrow(ax, 1.4, 8.1,  4.0, 5.0, color='#90A4AE', lw=1.5, rad=-0.3)
# text encoder → detr encoder
arrow(ax, 5.0, 4.5,  6.0, 4.5, color='#90A4AE', lw=1.2)

# ── DETR Encoder ─────────────────────────────────────────────────────────────
box(ax, 6.0, 4.0, 2.2, 1.0, C_FROZEN, 'DETR Encoder', 9,
    '(frozen)', alpha=0.7)
# VE → DETR Enc
curved_arrow(ax, 5.25, 8.5,  7.1, 5.0, color='#90A4AE', lw=1.2, rad=0.2)

# ── DETR Decoder ─────────────────────────────────────────────────────────────
box(ax, 6.0, 2.5, 2.2, 1.0, C_FROZEN, 'DETR Decoder', 9,
    '(frozen)', alpha=0.7)
arrow(ax, 7.1, 4.0, 7.1, 3.5, color='#90A4AE', lw=1.2)

# ── Geometry Encoder ─────────────────────────────────────────────────────────
box(ax, 9.0, 4.0, 2.5, 1.0, C_FROZEN, 'Geometry Encoder', 9,
    'box/point prompts\n(frozen)', alpha=0.7)

# ── Mask Decoder ─────────────────────────────────────────────────────────────
box(ax, 9.0, 2.5, 2.5, 1.0, C_FROZEN, 'Mask Decoder', 9,
    'binary masks\n(frozen)', alpha=0.7)
arrow(ax, 10.25, 4.0, 10.25, 3.5, color='#90A4AE', lw=1.2)
arrow(ax, 8.2, 3.0, 9.0, 3.0, color='#90A4AE', lw=1.2)

# ── Tracker (tamamen donduruldu) ──────────────────────────────────────────────
box(ax, 12.0, 8.5, 2.0, 1.0, C_FROZEN, 'Tracker Model', 9,
    '+ Tracker Neck\n(frozen)', alpha=0.6)
ax.text(13.0, 7.9, '↑ video tracking\n(kullanılmıyor)', ha='center',
        fontsize=7.5, color='#90A4AE', fontstyle='italic')

# ══════════════════════════════════════════════════════════════════════════════
# BİZİM EKLEDİKLERİMİZ
# ══════════════════════════════════════════════════════════════════════════════
# SemanticHead
box(ax, 3.5, 3.8, 2.5, 1.4, C_OURS, 'SemanticHead', 11,
    'Conv(256→128)+BN+ReLU\nConv(128→128)+BN+ReLU\nConv(128→40)')

# Hook → SemanticHead
arrow(ax, 4.25, 5.55, 4.25, 5.2, color=C_HOOK, lw=2.5)

# SemanticHead → logits output
box(ax, 3.5, 2.0, 2.5, 1.1, C_OUTPUT, 'Logits', 11,
    '(B, 40, 288, 288)\nCrossEntropy + Dice loss')
arrow(ax, 4.75, 3.8, 4.75, 3.1, color=C_OURS, lw=2.5)

# Inference arrow
box(ax, 0.3, 2.0, 2.2, 1.1, C_OUTPUT, 'Semantic Map', 10,
    'argmax → (H, W)\nsliding window')
arrow(ax, 3.5, 2.55, 2.5, 2.55, color=C_OUTPUT, lw=2.5)
ax.text(3.0, 2.72, 'upsample\n1024×2048', ha='center', fontsize=7.5,
        color=C_OUTPUT, fontstyle='italic')

# SAM3 interactive output
box(ax, 12.5, 2.5, 2.8, 1.0, C_FROZEN, 'pred_masks', 9,
    '(B,200,288,288)\nbinary instance masks', alpha=0.75)
arrow(ax, 11.5, 3.0, 12.5, 3.0, color='#90A4AE', lw=1.5)
ax.text(12.0, 2.25, '← box prompt ile\n   (interaktif mod)', ha='center',
        fontsize=7.5, color='#90A4AE', fontstyle='italic')

# ══════════════════════════════════════════════════════════════════════════════
# LEGEND
# ══════════════════════════════════════════════════════════════════════════════
legend_x, legend_y = 14.8, 10.5
ax.text(legend_x + 1.4, legend_y + 0.3, 'AÇIKLAMA', ha='center',
        fontsize=10, fontweight='bold', color='#263238')

items = [
    (C_INPUT,  'Girdi / Ön-işleme'),
    (C_LORA,   'LoRA fine-tuned\n(eğitilebilir)'),
    (C_OURS,   'Bizim eklediğimiz\n(SemanticHead)'),
    (C_HOOK,   'Forward Hook\n(FPN yakalama)'),
    (C_FROZEN, 'Dondurulmuş\n(no grad)'),
    (C_OUTPUT, 'Çıktı'),
]
for i, (color, label) in enumerate(items):
    ry = legend_y - i*1.0
    rect = FancyBboxPatch((legend_x, ry - 0.3), 0.6, 0.55,
                          boxstyle="round,pad=0.05,rounding_size=0.1",
                          facecolor=color, edgecolor='white', linewidth=1.5, zorder=3)
    ax.add_patch(rect)
    ax.text(legend_x + 0.8, ry, label, va='center', fontsize=8.5,
            color='#263238')

# ══════════════════════════════════════════════════════════════════════════════
# ÖZET METİN
# ══════════════════════════════════════════════════════════════════════════════
summary = (
    "Eğitim: LoRA(vision_encoder) + SemanticHead  →  CrossEntropy + Dice\n"
    "Inference: pixel_values → hook → FPN[0] → SemanticHead → argmax → sliding window → semantic map\n"
    "Toplam parametre: ~859M  |  Eğitilebilir: ~37M (%4.31)  |  Test mIoU: %59.50"
)
ax.text(9, 0.6, summary, ha='center', va='center', fontsize=9,
        color='#37474F',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                  edgecolor='#90A4AE', linewidth=1.5, alpha=0.9))

plt.tight_layout(pad=0.5)
plt.savefig('outputs/architecture_diagram.png', dpi=180, bbox_inches='tight',
            facecolor='#F8F9FA')
print('Kaydedildi: outputs/architecture_diagram.png')
plt.show()
