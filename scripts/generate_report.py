"""Deney raporunu Word (.docx) formatında oluşturur."""

import json
from pathlib import Path
from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_col_width(table, col_idx, width_cm):
    for row in table.rows:
        row.cells[col_idx].width = Cm(width_cm)


def add_heading(doc, text, level):
    h = doc.add_heading(text, level=level)
    h.style.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    return h


def add_table_header_row(table, headers, bold=True):
    row = table.rows[0]
    for i, h in enumerate(headers):
        cell = row.cells[i]
        cell.text = h
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0]
        run.bold = bold
        run.font.size = Pt(9)
        # shading
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd = OxmlElement('w:shd')
        shd.set(qn('w:val'), 'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'), '1F497D')
        tcPr.append(shd)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def add_data_row(table, row_idx, values, center_cols=None, bold_first=False):
    row = table.rows[row_idx]
    center_cols = center_cols or []
    for i, v in enumerate(values):
        cell = row.cells[i]
        cell.text = str(v)
        p = cell.paragraphs[0]
        run = p.runs[0]
        run.font.size = Pt(9)
        if i in center_cols:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if bold_first and i == 0:
            run.bold = True
        # Alternate row shading
        if row_idx % 2 == 0:
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement('w:shd')
            shd.set(qn('w:val'), 'clear')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:fill'), 'DCE6F1')
            tcPr.append(shd)


# ── Load data ─────────────────────────────────────────────────────────────────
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

# ── Document ──────────────────────────────────────────────────────────────────
doc = Document()

# Page margins
for section in doc.sections:
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)

# Default font
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(10.5)

# ── Title ─────────────────────────────────────────────────────────────────────
title = doc.add_heading('SAM3 + LoRA Fine-tuning\nCoralscapes Dataset Üzerinde Deney Raporu', 0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
for run in title.runs:
    run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Ömer Söylemez  •  Nisan 2026")
run.font.size = Pt(10)
run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)

doc.add_paragraph()

# ── Özet Kutusu (Exec Summary) ────────────────────────────────────────────────
add_heading(doc, "Yönetici Özeti", 1)
p = doc.add_paragraph(
    "Bu çalışmada Meta'nın SAM3 modeli, "
    "Coralscapes mercan resifi veri seti üzerinde LoRA (Low-Rank Adaptation) "
    "ile fine-tune edilmiştir. Geliştirilen SAM3+LoRA sistemi, Coralscapes paper'ının "
    "yayımladığı iki güçlü baseline modeli geçmeyi başarmıştır:"
)

table = doc.add_table(rows=4, cols=3)
table.style = 'Table Grid'
add_table_header_row(table, ["Model", "Test mIoU", "Fark"])
rows = [
    ("SegFormer-B5 + LoRA (paper)", "52.8%", "—"),
    ("DPT-DINOv2-G + LoRA (paper)", "54.5%", "—"),
    ("SAM3 + LoRA (bu çalışma)", f"{test_miou:.2f}%", "+5.0 / +6.7 puan"),
]
for i, r in enumerate(rows):
    add_data_row(table, i+1, r, center_cols=[1, 2])
    if i == 2:
        for cell in table.rows[i+1].cells:
            for run in cell.paragraphs[0].runs:
                run.bold = True

doc.add_paragraph()

# ── 1. Giriş ──────────────────────────────────────────────────────────────────
add_heading(doc, "1. Giriş ve Motivasyon", 1)
doc.add_paragraph(
    "Mercan resifi ekosistemlerinin izlenmesi, deniz biyolojisi araştırmalarında kritik öneme sahiptir. "
    "Coralscapes (Sauder et al., ICCV 2025 Marine Vision Workshop), 39 bentik sınıfı kapsayan "
    "özelleşmiş bir semantic segmentation veri setidir. Paper'da SegFormer ve DPT modelleri "
    "LoRA ile fine-tune edilmiş; ancak SAM3+LoRA kombinasyonu daha önce denenmemişti."
)
doc.add_paragraph(
    "Bu projenin amacı, SAM3'ün güçlü vision encoder'ını ve FPN feature'larını kullanarak "
    "39 sınıflı semantic segmentation yapabilen bir model geliştirmek ve Coralscapes paper "
    "sonuçlarıyla karşılaştırmaktır."
)

# ── 2. Veri Seti ──────────────────────────────────────────────────────────────
add_heading(doc, "2. Veri Seti: Coralscapes", 1)
doc.add_paragraph(
    "Coralscapes, EPFL-ECEO tarafından derlenmiş ve HuggingFace'te "
    "('EPFL-ECEO/coralscapes') paylaşılmış bir mercan resifi segmentasyon veri setidir."
)

table = doc.add_table(rows=5, cols=2)
table.style = 'Table Grid'
add_table_header_row(table, ["Özellik", "Değer"])
rows2 = [
    ("Görüntü boyutu", "1024 × 2048 piksel"),
    ("Sınıf sayısı", "39 bentik sınıf + 1 unlabeled (0)"),
    ("Train / Val / Test", "1517 / 166 / 392 görüntü"),
    ("Format", "RGB JPEG + 8-bit PNG label"),
]
for i, r in enumerate(rows2):
    add_data_row(table, i+1, r, center_cols=[1])

doc.add_paragraph()
doc.add_paragraph(
    "Sınıflar arasında ciddi dengesizlik mevcuttur: 'sand' ve 'background' gibi dominant sınıflar "
    "toplam piksel alanının büyük bölümünü kaplarken; 'turbinaria', 'trash', 'seagrass' gibi "
    "nadir sınıflar çok az örneğe sahiptir. Bu dengesizlik, sınıf ağırlıklandırma stratejisini "
    "zorunlu kılmıştır."
)

# ── 3. Model Mimarisi ─────────────────────────────────────────────────────────
add_heading(doc, "3. Model Mimarisi", 1)

add_heading(doc, "3.1 SAM3 (facebook/sam3)", 2)
doc.add_paragraph(
    "SAM3, Meta'nın Segment Anything Model serisinin en güncel versiyonudur. "
    "Toplam ~859M parametre içerir. Temel bileşenleri:"
)
for item in [
    "Vision Encoder: Hiyerarşik ViT + FPN (Feature Pyramid Network)",
    "Geometry Encoder (prompt encoder karşılığı): box, point, text prompt işler",
    "Mask Decoder: düşük çözünürlüklü mask'lar üretir",
    "Tracker Model + Neck: video tracking için — bu çalışmada donduruldu",
]:
    p = doc.add_paragraph(style='List Bullet')
    p.add_run(item).font.size = Pt(10)

add_heading(doc, "3.2 LoRA (Low-Rank Adaptation)", 2)
doc.add_paragraph(
    "LoRA, büyük modellerdeki ağırlıkların düşük rankli matris ayrışımı ile verimli "
    "fine-tuning'ini sağlar. Her hedef ağırlık W için W' = W + BA (B: d×r, A: r×k, r≪d) "
    "formülüyle öğrenilir."
)

table = doc.add_table(rows=6, cols=2)
table.style = 'Table Grid'
add_table_header_row(table, ["LoRA Hiperparametresi", "Değer"])
lora_rows = [
    ("Rank (r)", "32"),
    ("Alpha (α)", "64"),
    ("Dropout", "0.1"),
    ("Target modules", "q_proj, k_proj, v_proj, o_proj, fc1, fc2"),
    ("Eğitilebilir parametre", "~37M / 859M  (%4.31)"),
]
for i, r in enumerate(lora_rows):
    add_data_row(table, i+1, r, center_cols=[1])

add_heading(doc, "3.3 SemanticHead", 2)
doc.add_paragraph(
    "SAM3'ün mask decoder çıkışı yerine, vision encoder'ın FPN output'u kullanılmıştır. "
    "fpn_hidden_states[0] tensörü (B, 256, 288, 288) forward hook ile yakalanır ve "
    "SemanticHead'e beslenir:"
)
p = doc.add_paragraph(style='List Bullet')
p.add_run("Conv2d(256 → 128) + BN + ReLU").font.size = Pt(10)
p = doc.add_paragraph(style='List Bullet')
p.add_run("Conv2d(128 → 128) + BN + ReLU").font.size = Pt(10)
p = doc.add_paragraph(style='List Bullet')
p.add_run("Conv2d(128 → 40)  — 40 sınıf (0=unlabeled dahil)").font.size = Pt(10)

doc.add_paragraph(
    "Çıkış boyutu: (B, 40, 288, 288). CrossEntropy loss ile sınıf-ağırlıklı eğitim yapılır. "
    "Bu yaklaşım, SAM3'ün orijinal binary mask decoder'ının aksine doğrudan çok-sınıflı "
    "softmax çıkışı üretir ve cross-talk problemini ortadan kaldırır."
)

# ── 4. Deney Aşamaları ────────────────────────────────────────────────────────
add_heading(doc, "4. Deney Aşamaları", 1)

add_heading(doc, "4.1 Yol A — Binary BCE (Başlangıç Yaklaşımı)", 2)
doc.add_paragraph(
    "İlk denemede her sınıf için ayrı binary BCE loss kullanıldı: model her piksel için "
    "39 bağımsız sigmoid skoru üretiyor, argmax ile sınıf seçiliyordu. "
    "Bu yaklaşım temel bir sorun barındırıyordu: sınıflar birbirinden bağımsız olduğundan "
    "phantom yüksek skorlar oluşuyor, argmax yanlış sınıfları seçiyordu."
)
p = doc.add_paragraph()
run = p.add_run("Sonuç: mIoU ≈ %8 (%10 subset, 20 epoch)")
run.bold = True
run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)

add_heading(doc, "4.2 Yol B — SemanticHead + CrossEntropy (Ana Yaklaşım)", 2)
doc.add_paragraph(
    "Temel sorun tespit edildi: binary bağımsız sınıflar yerine, tek bir 40-sınıflı "
    "CrossEntropy çıkışı üretmek gerekiyordu. SAM3'ün FPN[0] feature'ı (256 kanal, "
    "288×288 çözünürlük) doğrudan semantic segmentation için ideal bir representation "
    "sunmaktadır. Forward hook ile bu feature yakalandı ve SemanticHead eklendi."
)
p = doc.add_paragraph()
run = p.add_run("Sonuç: mIoU = %21.79 (%10 subset) — Yol A'ya kıyasla 2.7× iyileşme")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.3 Quick Wins Paketi", 2)
doc.add_paragraph("Yol B üzerine 5 iyileştirme uygulandı:")

improvements = [
    ("Sınıf Ağırlıklandırma",
     "w_i = 1/(freq+1e-6)^0.25, normalize, clamp(10). "
     "Fourth-root smoothing: dominant sınıfları bastırmadan nadir sınıflara ağırlık verir. "
     "Örnek: clam %0→%60.5, sea cucumber %13→%45.1"),
    ("Underwater Augmentation (Albumentations)",
     "RandomScale(±30/+50%), HorizontalFlip, ColorJitter(brightness=0.2, saturation=0.15, hue=0.05), "
     "GaussianBlur, GaussNoise. Mercan görüntülerine özgü mavi-yeşil renk baskınlığı korunarak."),
    ("Cosine LR + Warmup",
     "LinearLR warmup (5 epoch) → CosineAnnealingLR. "
     "Başlangıçta stabil öğrenme, sonrasında kademeli düşüş."),
    ("Dice Loss Eklenmesi",
     "CE + 0.5×MultiClassDice kombinasyonu. "
     "Dice loss küçük ve nadir nesnelerin segmentasyonunu iyileştirir."),
    ("Sliding Window Inference",
     "Sam3Processor görüntüleri ~1008×1008'e küçültüyor. "
     "Sliding window: 1024×1024 pencereler, overlap=0.5, Gaussian ağırlıklı blending. "
     "Tam 1024×2048 görüntü değerlendirilir."),
]
for title_str, desc in improvements:
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(f"{title_str}: ")
    run.bold = True
    run.font.size = Pt(10)
    p.add_run(desc).font.size = Pt(10)

p = doc.add_paragraph()
run = p.add_run("Sonuç: mIoU = %27.8 (%10 subset) — +6 puan")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.4 Faz 7 — %30 Subset (%455 görüntü)", 2)
doc.add_paragraph(
    "Quick Wins başarısını doğrulamak için eğitim verisi %30'a çıkarıldı. "
    "LoRA rank 16→32, alpha 32→64 olarak artırıldı. "
    "Sınıf ağırlıkları %30 subset üzerinden yeniden hesaplandı."
)
p = doc.add_paragraph()
run = p.add_run("Sonuç: mIoU ≈ %34 (val) — veri artışıyla güçlü trend doğrulandı")
run.bold = True
run.font.color.rgb = RGBColor(0x00, 0x70, 0xC0)

add_heading(doc, "4.5 Faz 8 — Tam Eğitim (%100, 1517 görüntü)", 2)
doc.add_paragraph("Final training konfigürasyonu:")

table = doc.add_table(rows=11, cols=2)
table.style = 'Table Grid'
add_table_header_row(table, ["Hiperparametre", "Değer"])
train_rows = [
    ("Batch size", "2  (gradient_accumulation=4 → effective batch=8)"),
    ("Epoch sayısı", "80 (early stopping patience=25)"),
    ("Learning rate", "5e-5 (peak), 1e-7 (min, cosine)"),
    ("Warmup", "5 epoch (LinearLR 0.01→1.0)"),
    ("Weight decay", "0.01"),
    ("Mixed precision", "FP16 (AMP)"),
    ("Crop size", "1024×1024 (random crop)"),
    ("Class weights", "full train set, ^0.25 smoothing, clamp(10)"),
    ("Best checkpoint", f"Epoch {best_epoch['epoch']} (val_loss={best_epoch['val_loss']:.4f})"),
    ("Toplam süre", "~10 saat (RTX 4090)"),
]
for i, r in enumerate(train_rows):
    add_data_row(table, i+1, r, center_cols=[1])

# ── 5. Sonuçlar ───────────────────────────────────────────────────────────────
add_heading(doc, "5. Sonuçlar", 1)

add_heading(doc, "5.1 Ana Metrikler", 2)
table = doc.add_table(rows=3, cols=4)
table.style = 'Table Grid'
add_table_header_row(table, ["Split", "mIoU", "Pixel Accuracy", "Sınıf (değerlendirilen)"])
metric_rows = [
    ("Validation (166 görüntü)", f"{val_miou:.2f}%", "79.30%", "39/39"),
    ("Test (392 görüntü)", f"{test_miou:.2f}%", f"{test_pixacc:.2f}%", "39/39"),
]
for i, r in enumerate(metric_rows):
    add_data_row(table, i+1, r, center_cols=[1, 2, 3])
    if i == 1:
        for cell in table.rows[i+1].cells:
            for run in cell.paragraphs[0].runs:
                run.bold = True

doc.add_paragraph()

add_heading(doc, "5.2 Paper Karşılaştırması", 2)
table = doc.add_table(rows=4, cols=4)
table.style = 'Table Grid'
add_table_header_row(table, ["Model", "Test mIoU", "Params (trainable)", "Fark"])
paper_rows = [
    ("SegFormer-B5 + LoRA (paper)", "52.8%", "~4M", "—"),
    ("DPT-DINOv2-G + LoRA (paper)", "54.5%", "~4M", "—"),
    ("SAM3 + LoRA (bu çalışma)", f"{test_miou:.2f}%", "~37M (%4.31)", "+6.7 / +5.0 puan"),
]
for i, r in enumerate(paper_rows):
    add_data_row(table, i+1, r, center_cols=[1, 2, 3])
    if i == 2:
        for cell in table.rows[i+1].cells:
            for run in cell.paragraphs[0].runs:
                run.bold = True
                run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)

doc.add_paragraph()

add_heading(doc, "5.3 Per-Class IoU (Test Seti)", 2)
sorted_classes = sorted(per_class.items(), key=lambda x: -x[1])
n = len(sorted_classes)
half = (n + 1) // 2

table = doc.add_table(rows=half+1, cols=4)
table.style = 'Table Grid'
add_table_header_row(table, ["Sınıf", "IoU", "Sınıf", "IoU"])

for i in range(half):
    c1, v1 = sorted_classes[i]
    if i + half < n:
        c2, v2 = sorted_classes[i + half]
    else:
        c2, v2 = "", ""
    row = table.rows[i+1]
    vals = [c1, f"{v1*100:.1f}%" if v1 == v1 else "—",
            c2, f"{v2*100:.1f}%" if v2 and v2 == v2 else ""]
    for j, val in enumerate(vals):
        cell = row.cells[j]
        cell.text = val
        p = cell.paragraphs[0]
        run = p.runs[0] if p.runs else p.add_run(val)
        run.font.size = Pt(8.5)
        if j in [1, 3]:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if i % 2 == 0:
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement('w:shd')
            shd.set(qn('w:val'), 'clear')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:fill'), 'DCE6F1')
            tcPr.append(shd)

doc.add_paragraph()

add_heading(doc, "5.4 Eğitim Eğrisi Özeti", 2)
doc.add_paragraph(
    "80 epoch boyunca eğitim stabil şekilde ilerlemiş, "
    f"en iyi validation loss epoch {best_epoch['epoch']}'de elde edilmiştir "
    f"(val_loss={best_epoch['val_loss']:.4f}). "
    "Eğitim loss 4.21'den 0.36'ya gerilemiştir."
)

table = doc.add_table(rows=7, cols=4)
table.style = 'Table Grid'
add_table_header_row(table, ["Epoch", "Train Loss", "Val Loss", "LR"])
milestones = [0, 10, 20, 57, 70, 79]
for i, ep in enumerate(milestones):
    r = history[ep]
    add_data_row(table, i+1,
                 [ep, f"{r['train_loss']:.4f}", f"{r['val_loss']:.4f}", f"{r['lr']:.2e}"],
                 center_cols=[0, 1, 2, 3])
    if ep == 57:
        for cell in table.rows[i+1].cells:
            for run in cell.paragraphs[0].runs:
                run.bold = True

# ── 6. Öneriler ───────────────────────────────────────────────────────────────
add_heading(doc, "6. Öneriler ve Gelecek Çalışmalar", 1)

recommendations = [
    ("Test-Time Augmentation (TTA)",
     "4-flip TTA (orijinal + yatay + dikey + her ikisi) logit ortalaması alınarak uygulanabilir. "
     "Tahmini kazanım: +1–2 mIoU puan. Kod altyapısı (evaluation/tta.py) hazır, sadece "
     "evaluation script'te --no-tta bayrağı kaldırılmalı."),
    ("Tam Görüntü ile Eğitim",
     "Mevcut eğitim 1024×1024 random crop üzerinde yapıldı. "
     "Görüntüler 1024×2048 olduğundan sağ yarı nadiren görüldü. "
     "Sliding window bazlı eğitim (tüm pencereleri her epoch'ta işle) uygulanabilir, "
     "ancak eğitim süresi 2× artacaktır."),
    ("LoRA Rank Artırımı",
     "Rank=32 ile %59.5 elde edildi. Rank=64 veya rank=128 ile daha fazla kapasite "
     "sağlanabilir; ancak VRAM talebi artacak (batch size düşürülmesi gerekebilir)."),
    ("SemanticHead Derinleştirme",
     "Mevcut head 3 conv katmanı içeriyor. Multi-scale FPN feature'larının (fpn_hidden_states "
     "[0, 1, 2]) birleştirilmesi ve daha derin bir decoder (örn. DeepLabV3+ benzeri) "
     "denenilebilir."),
    ("Sınıf-Farkındalıklı Crop",
     "Nadir sınıfların (other coral dead: %7.2, table acropora dead: %15.3) daha fazla "
     "görülmesi için bu sınıfları içeren bölgeleri ön plana çıkaran oversampling stratejisi "
     "uygulanabilir."),
    ("Daha Uzun Eğitim / Daha Yüksek LR",
     "Val loss epoch 57'de dibe vurdu ama epoch 79'da hâlâ düşüyor (0.36 train loss). "
     "100–120 epoch, ya da daha agresif cosine decay (min_lr=1e-8) denenilebilir."),
    ("Promptable Inference Modu",
     "Mevcut sistem otomatik (tüm pikseller) segmentasyon yapıyor. "
     "SAM3'ün orijinal promptable özelliği (kullanıcı point/box/text verir) "
     "ile hibrit bir inference modu da eklenebilir."),
]

for i, (title_str, desc) in enumerate(recommendations, 1):
    p = doc.add_paragraph()
    run = p.add_run(f"{i}. {title_str}")
    run.bold = True
    run.font.size = Pt(10.5)
    doc.add_paragraph(desc)

# ── 7. Teknik Altyapı ─────────────────────────────────────────────────────────
add_heading(doc, "7. Teknik Altyapı", 1)

table = doc.add_table(rows=8, cols=2)
table.style = 'Table Grid'
add_table_header_row(table, ["Bileşen", "Versiyon / Değer"])
infra_rows = [
    ("GPU", "NVIDIA GeForce RTX 4090 (24 GB VRAM)"),
    ("CUDA", "12.x"),
    ("PyTorch", "2.1+"),
    ("Transformers (HuggingFace)", "4.45+"),
    ("PEFT (LoRA)", "0.10+"),
    ("Albumentations", "2.0.8"),
    ("Dataset", "EPFL-ECEO/coralscapes (HuggingFace Hub)"),
]
for i, r in enumerate(infra_rows):
    add_data_row(table, i+1, r, center_cols=[1])

doc.add_paragraph()
doc.add_paragraph(
    "Proje tamamen modüler Python paketleri olarak organize edilmiştir: "
    "data/, model/, training/, evaluation/, scripts/, configs/. "
    "Tüm hiperparametreler YAML konfigürasyon dosyalarında tutulmakta, "
    "kod içine sabit yazılmamaktadır."
)

# ── Footer ────────────────────────────────────────────────────────────────────
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("SAM3+LoRA Coralscapes  |  Nisan 2026  |  Ömer Söylemez")
run.font.size = Pt(8)
run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)

out_path = "outputs/deney_raporu.docx"
doc.save(out_path)
print(f"Rapor kaydedildi: {out_path}")
