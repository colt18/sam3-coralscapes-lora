"""Debug: binary IoU vs argmax IoU uyumsuzluğunu teşhis et."""

import sys, torch
import numpy as np
from pathlib import Path
from PIL import Image
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import Sam3Processor, AutoModel
from peft import get_peft_model
from model.lora_setup import apply_lora, LoRASetupConfig
from data.class_mapping import ID2LABEL, VALID_CLASS_IDS
from evaluation.auto_segment import segment_image_auto
from evaluation.metrics import compute_iou_per_class

CHECKPOINT = "runs/phase7-30pct/best_model.pt"
device = torch.device("cuda")

# --- Model yükle ---
print("Model yükleniyor...")
processor = Sam3Processor.from_pretrained("facebook/sam3")
model = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16).to(device)
for p in model.tracker_model.parameters(): p.requires_grad = False
for p in model.tracker_neck.parameters(): p.requires_grad = False
lora_cfg = LoRASetupConfig(rank=16, alpha=32, dropout=0.0)
model.detector_model = apply_lora(model.detector_model, lora_cfg)
ckpt = torch.load(CHECKPOINT, map_location=device)
model.detector_model.load_state_dict(ckpt["lora_state_dict"], strict=False)
model.detector_model.eval()
print(f"Checkpoint yüklendi: {CHECKPOINT}\n")

# --- Val'dan en çok sınıf içeren görüntüyü bul ---
print("Val görüntüsü seçiliyor (en fazla sınıf içeren)...")
ds = load_dataset("EPFL-ECEO/coralscapes")["validation"]

best_idx, best_n = 0, 0
for i in range(min(50, len(ds))):
    lbl = np.array(ds[i]["label"])
    n = len(set(lbl.flatten().tolist()) - {0})
    if n > best_n:
        best_n = n
        best_idx = i

sample = ds[best_idx]
image = sample["image"].convert("RGB")
gt = np.array(sample["label"], dtype=np.int64)
present = sorted(set(gt.flatten().tolist()) - {0})
print(f"Seçilen görüntü index={best_idx}, içindeki sınıflar ({len(present)}): {[ID2LABEL[c] for c in present]}\n")

# ============================================================
# TEST 1: Tek sınıf binary IoU
# En fazla pikseli olan sınıfı seç
# ============================================================
target_class = max(present, key=lambda c: (gt == c).sum())
print(f"{'='*60}")
print(f"TEST 1: Binary IoU — tek sınıf: '{ID2LABEL[target_class]}' (class {target_class})")
print(f"{'='*60}")

gt_binary = (gt == target_class).astype(np.int64)
gt_area = gt_binary.sum()
print(f"GT mask area: {gt_area} px ({100*gt_area/gt.size:.1f}%)")

with torch.no_grad():
    inputs = processor(images=image, text=[ID2LABEL[target_class]], return_tensors="pt")
    inputs_gpu = {k: (v.to(device).half() if v.dtype==torch.float32 else v.to(device)) for k,v in inputs.items()}
    out = model.detector_model(**inputs_gpu)
    seg = out["semantic_seg"]  # (1,1,288,288)
    score_raw = seg[0,0].cpu().float().numpy()
    score_sigmoid = torch.sigmoid(seg[0,0].cpu().float()).numpy()

print(f"semantic_seg logit range: [{score_raw.min():.3f}, {score_raw.max():.3f}]")
print(f"semantic_seg sigmoid range: [{score_sigmoid.min():.3f}, {score_sigmoid.max():.3f}]")

import torch.nn.functional as F
import torch
pred_288 = torch.sigmoid(torch.from_numpy(score_raw)).numpy()
pred_resized = np.array(Image.fromarray((pred_288*255).astype(np.uint8)).resize(
    (gt.shape[1], gt.shape[0]), Image.BILINEAR)) / 255.0

for thresh in [0.3, 0.4, 0.5, 0.6]:
    pred_bin = (pred_resized > thresh).astype(np.int64)
    inter = (pred_bin & gt_binary).sum()
    union = (pred_bin | gt_binary).sum()
    iou = inter/union if union > 0 else 0.0
    print(f"  threshold={thresh}: pred_area={pred_bin.sum()}px, Binary IoU={iou:.4f}")

# ============================================================
# TEST 2: 39 sınıfın tümü için binary IoU (tek tek inference)
# ============================================================
print(f"\n{'='*60}")
print("TEST 2: Tüm 39 sınıf binary IoU (sigmoid > 0.5 eşiği)")
print(f"{'='*60}")

class_binary_iou = {}
class_score_stats = {}
with torch.no_grad():
    for c in VALID_CLASS_IDS:
        gt_c = (gt == c).astype(np.int64)
        inputs = processor(images=image, text=[ID2LABEL[c]], return_tensors="pt")
        inputs_gpu = {k: (v.to(device).half() if v.dtype==torch.float32 else v.to(device)) for k,v in inputs.items()}
        out = model.detector_model(**inputs_gpu)
        score = torch.sigmoid(out["semantic_seg"][0,0].cpu().float()).numpy()
        score_stats = (score.min(), score.max(), score.mean())
        class_score_stats[c] = score_stats

        # Resize to GT size
        pred = np.array(Image.fromarray((score*255).astype(np.uint8)).resize(
            (gt.shape[1], gt.shape[0]), Image.BILINEAR)) / 255.0
        pred_bin = (pred > 0.5).astype(np.int64)
        inter = (pred_bin & gt_c).sum()
        union = (pred_bin | gt_c).sum()
        if union > 0:
            class_binary_iou[c] = inter / union
        else:
            class_binary_iou[c] = None  # not present

present_iou = {c: v for c,v in class_binary_iou.items() if v is not None}
sorted_iou = sorted(present_iou.items(), key=lambda x: -x[1])

print("Sıralı binary IoU (yalnızca GT'de mevcut sınıflar):")
for c, iou in sorted_iou:
    mn, mx, me = class_score_stats[c]
    print(f"  {c:2d} {ID2LABEL[c]:<35s} IoU={iou:.4f}  score=[{mn:.3f},{mx:.3f}] mean={me:.3f}")

mean_binary_iou = np.mean([v for v in present_iou.values()])
print(f"\nOrtalama binary IoU (mevcut sınıflar): {mean_binary_iou:.4f}")

# ============================================================
# TEST 3: Mod A argmax vs binary IoU karşılaştırması
# ============================================================
print(f"\n{'='*60}")
print("TEST 3: Mod A argmax IoU vs Binary IoU karşılaştırması")
print(f"{'='*60}")

# Argmax için tüm score'ları topla
print("Argmax için 39 skor toplanıyor...")
score_vol = np.zeros((40, gt.shape[0], gt.shape[1]), dtype=np.float32)
with torch.no_grad():
    for c in VALID_CLASS_IDS:
        inputs = processor(images=image, text=[ID2LABEL[c]], return_tensors="pt")
        inputs_gpu = {k: (v.to(device).half() if v.dtype==torch.float32 else v.to(device)) for k,v in inputs.items()}
        out = model.detector_model(**inputs_gpu)
        score = torch.sigmoid(out["semantic_seg"][0,0].cpu().float()).numpy()
        score_resized = np.array(Image.fromarray((score*255).astype(np.uint8)).resize(
            (gt.shape[1], gt.shape[0]), Image.BILINEAR)) / 255.0
        score_vol[c] = score_resized

score_vol[0] = 0.1  # background

# Score istatistikleri — TÜM sınıfların ortalaması
print("\nScore istatistikleri (39 sınıf, tüm pikseller):")
for c in present:
    print(f"  {c:2d} {ID2LABEL[c]:<35s} min={score_vol[c].min():.3f} max={score_vol[c].max():.3f} mean={score_vol[c].mean():.3f}")

pred_argmax = score_vol.argmax(axis=0)

print(f"\nArgmax prediction unique classes: {sorted(set(pred_argmax.flatten().tolist()))}")
print(f"GT unique classes: {sorted(set(gt.flatten().tolist()))}")

print("\nClass-by-class IoU karşılaştırması:")
print(f"{'Class':<35s} {'Binary IoU':>12} {'Argmax IoU':>12} {'Diff':>8}")
print("-"*70)
for c in present:
    gt_c = (gt == c).astype(np.int64)
    pred_c = (pred_argmax == c).astype(np.int64)
    inter = (pred_c & gt_c).sum()
    union = (pred_c | gt_c).sum()
    argmax_iou = inter/union if union > 0 else 0.0
    bin_iou = present_iou.get(c, 0.0)
    diff = argmax_iou - bin_iou
    print(f"  {c:2d} {ID2LABEL[c]:<33s} {bin_iou:>12.4f} {argmax_iou:>12.4f} {diff:>+8.4f}")

# ============================================================
# TEST 4: Argmax kod özeti
# ============================================================
print(f"\n{'='*60}")
print("TEST 4: auto_segment.py argmax mantığı")
print(f"{'='*60}")
print("""
Kod özeti (evaluation/auto_segment.py, segment_image_auto fonksiyonu):

1. Her valid sınıf (1-39) için:
   - Sam3Processor ile image + text prompt → inputs
   - detector_model(**inputs) → out['semantic_seg']  shape: (1,1,288,288)
   - torch.sigmoid(out['semantic_seg']) → score (0-1 arası)

2. score_vol[class_id] = score  → shape: (40, 288, 288)
   score_vol[0] = 0.1  (background sabit düşük skor)

3. pred_288 = score_vol.argmax(dim=0)  → shape: (288, 288)
   - NOT: sigmoid skorlar birbirinden bağımsız (softmax DEĞİL)
   - Yani birden fazla sınıf aynı piksel için yüksek skor verebilir
   - Argmax sadece EN YÜKSEK skorlu sınıfı seçer

4. pred_288 → NEAREST resize → output_size

SORU: Sigmoid skorlar mutually exclusive mi?
- HAYIR. Model binary BCE ile eğitildi, her sınıf bağımsız 0-1 skor üretir.
- Tüm sınıflar aynı piksel için ~0.7 skor üretebilir.
- Bu durumda argmax rastgele gibi davranır.
""")

mean_scores_per_class = {c: score_vol[c].mean() for c in VALID_CLASS_IDS}
top5 = sorted(mean_scores_per_class.items(), key=lambda x: -x[1])[:5]
print("En yüksek ortalama sigmoid skoruna sahip 5 sınıf:")
for c, s in top5:
    print(f"  {c:2d} {ID2LABEL[c]:<35s} mean_score={s:.4f}")

all_scores_at_pixel = score_vol[:, gt.shape[0]//2, gt.shape[1]//2]
print(f"\nOrta piksel ({gt.shape[0]//2},{gt.shape[1]//2}) için tüm sınıf skorları:")
sorted_pixel = sorted(enumerate(all_scores_at_pixel), key=lambda x: -x[1])
for c, s in sorted_pixel[:10]:
    if c > 0:
        print(f"  class={c} {ID2LABEL[c]:<35s} score={s:.4f}")
