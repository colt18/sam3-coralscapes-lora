# SAM3 + LoRA Fine-tuning on Coralscapes Dataset
## Proje İlerleme Raporu

**Tarih:** Nisan 2026  
**Kullanıcı:** omersoylemez  
**Platform:** Linux, NVIDIA RTX 4090 (25.2 GB VRAM)

---

## 1. Projenin Amacı

Bu projenin amacı, Meta'nın **SAM3** (Segment Anything Model 3) modelini, **Coralscapes** mercan resifi segmentasyon veri seti üzerinde **LoRA (Low-Rank Adaptation)** yöntemi ile fine-tune etmektir.

Coralscapes veri seti, EPFL-ECEO tarafından hazırlanmış olup denizaltı görüntülerinde **39 bentik sınıfı** (mercan türleri, algler, kum, balık vb.) piksel düzeyinde etiketlemektedir. SAM3 + LoRA kombinasyonu bu veri seti üzerinde daha önce denenmemiştir; projenin özgün katkısı bu kombinasyonu gerçekleştirmek ve sonuçları literatürdeki SegFormer-LoRA ve DPT-LoRA ile karşılaştırmaktır.

### Hedefler

- SAM3 modelini Coralscapes'in 39 sınıfına uyarlamak
- Hem otomatik (semantic segmentation) hem de interaktif (promptable) kullanım sunmak
- mIoU metriğinde Coralscapes paper'ındaki benchmark sonuçlarına yaklaşmak

---

## 2. Veri Seti

| Özellik | Değer |
|---------|-------|
| Kaynak | HuggingFace: `EPFL-ECEO/coralscapes` |
| Train | 1517 görüntü |
| Validation | 166 görüntü |
| Test | 392 görüntü |
| Görüntü boyutu | 2048 × 1024 piksel |
| Sınıf sayısı | 39 (+ 1 unlabeled = 40 toplam) |
| Label formatı | 8-bit grayscale PNG, piksel değeri = sınıf ID |

### Sınıf Örnekleri
`sand`, `rubble`, `background`, `branching alive`, `branching dead`, `acropora alive`, `massive/meandering alive`, `turbinaria`, `millepora`, `sponge`, `anemone`, `fish`, `sea urchin`, `crown of thorn` ve daha fazlası.

---

## 3. Model ve Yöntem

### 3.1 SAM3 (Segment Anything Model 3)

SAM3, Meta'nın geliştirdiği, hem görüntü hem de video segmentasyonu yapabilen, metin/nokta/kutu prompt'larını destekleyen büyük bir vision-language modelidir.

- **Parametre sayısı:** ~859 milyon
- **HuggingFace:** `facebook/sam3` (gated model)
- **Mimari bileşenler:**
  - Vision Encoder (ViT-H tabanlı)
  - Text Encoder (CLIP tabanlı)
  - Mask Decoder
  - DETR Encoder/Decoder

### 3.2 LoRA (Low-Rank Adaptation)

LoRA, büyük modelleri verimli şekilde fine-tune etmek için kullanılan bir yöntemdir. Orijinal ağırlıklar dondurulur; her hedef Linear katmanına paralel olarak iki küçük matris (A ve B, rank=r) eklenir ve yalnızca bu matrisler eğitilir.

```
W' = W + (B × A) × (alpha / r)
```

| LoRA Parametresi | Değer |
|-----------------|-------|
| Rank (r) | 16 |
| Alpha | 32 |
| Dropout | 0.1 |
| Target modules | q_proj, k_proj, v_proj, o_proj, fc1, fc2 |
| Trainable params | ~18.7 milyon (%2.18) |
| Toplam params | ~859 milyon |

> **Not:** SAM3 HuggingFace versiyonunda attention output katmanı `out_proj` değil `o_proj` olarak adlandırılmıştır. Bu model incelemesi sırasında keşfedilmiş kritik bir bulgudur.

### 3.3 Hibrit Prompt Yaklaşımı

**Eğitim:** Her görüntüden, ground truth mask üzerinde bağlı bileşen analizi yapılarak sınıf başına sentetik promptlar üretilir:
- **Text prompt:** Sınıf ismi (örn. `"branching alive"`)
- **Box prompt:** Bounding box (normalize koordinatlar)
- **Point prompt:** Bileşen centroid'i

**Inference Mod A (Otomatik Semantic Segmentation):**
39 sınıfın text prompt'ları sırayla modele verilir. Her sınıf için `semantic_seg` çıktısından sigmoid skoru alınır. Tüm sınıflar üzerinde argmax uygulanarak piksel bazlı sınıf haritası oluşturulur. mIoU hesabı için kullanılır.

**Inference Mod B (İnteraktif Segmentasyon):**
Kullanıcının verdiği text/box/point prompt'u ile tek bir obje segmente edilir.

---

## 4. Teknik Altyapı

### 4.1 Kurulum

| Bileşen | Versiyon |
|---------|---------|
| Python | 3.10 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.6.2 |
| PEFT | 0.19.1 |
| Datasets | 4.8.4 |
| CUDA | 13.0 |
| Conda env | `sam3coral` |

### 4.2 Proje Klasör Yapısı

```
sam3-coralscapes-lora/
├── configs/                    # YAML konfigürasyon dosyaları
│   ├── data_config.yaml
│   ├── lora_config.yaml
│   ├── training_config.yaml
│   ├── subset_10pct.json       # Stratified %10 subset indeksleri
│   └── subset_30pct.json       # Stratified %30 subset indeksleri
├── data/                       # Veri pipeline modülleri
│   ├── class_mapping.py        # 40 sınıf ID ↔ label ↔ renk
│   ├── prompt_generator.py     # Sentetik prompt üretimi
│   ├── coralscapes_dataset.py  # PyTorch Dataset class'ı
│   └── sliding_window.py       # Inference için kayan pencere
├── model/                      # Model modülleri
│   ├── sam3_loader.py          # SAM3 yükleme
│   └── lora_setup.py           # PEFT LoRA enjeksiyonu
├── training/                   # Eğitim modülleri
│   ├── losses.py               # Dice + BCE loss
│   └── trainer.py              # Trainer class (wandb, checkpoint, resume)
├── evaluation/                 # Değerlendirme modülleri
│   ├── metrics.py              # mIoU, per-class IoU, pixel accuracy
│   ├── auto_segment.py         # Mod A: otomatik segmentasyon
│   └── interactive_segment.py  # Mod B: interaktif segmentasyon
├── scripts/                    # Çalıştırılabilir scriptler
│   ├── train.py                # Ana eğitim scripti
│   ├── evaluate.py             # Değerlendirme scripti
│   └── prepare_subset.py       # Stratified subset oluşturma
├── docs/
│   └── architecture.md         # Mimari kararlar ve bulgular
├── runs/                       # Eğitim checkpoint'leri
│   ├── mini-test/
│   ├── phase6-10pct/
│   └── phase7-30pct/           # (devam ediyor)
└── outputs/                    # Değerlendirme sonuçları
    ├── smoke-eval/
    └── phase6-eval/
```

### 4.3 Eğitim Konfigürasyonu

| Parametre | Değer |
|-----------|-------|
| Batch size | 1 |
| Gradient accumulation | 8 (effective batch = 8) |
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| LR scheduler | Cosine warmup |
| Mixed precision | float16 (AMP) |
| Crop size | 1024 × 1024 |
| Early stopping patience | 15 epoch |
| Checkpoint | Her BEST val_loss'ta |

---

## 5. Tamamlanan Fazlar

### Faz 0: Ortam Kurulumu ✅
- Miniconda kurulumu ve `sam3coral` conda ortamı oluşturuldu
- Tüm bağımlılıklar yüklendi
- GPU testi: RTX 4090, 25.2 GB VRAM, CUDA aktif
- HuggingFace login ve `facebook/sam3` erişimi doğrulandı
- Coralscapes dataset testi: 1517/166/392 görüntü, 2048×1024px

### Faz 1: Referans Repo Analizi ✅
İki referans repo incelendi:
- **Sompote/sam3_lora:** LoRA injection mantığı, target module isimleri
- **eceo-epfl/coralscapesScripts:** 40 sınıf mapping, sliding window inference kodu

**Kritik bulgu:** SAM3 HF modelinde attention output katmanı `o_proj` (referans repoda `out_proj` olarak geçiyor — bu versiyona özgü bir farktır).

### Faz 2: Veri Pipeline'ı ✅
- `class_mapping.py`: 40 sınıf ID ↔ label ↔ RGB renk tam mapping
- `prompt_generator.py`: Ground truth mask'tan bağlı bileşen analizi ile text/box/point prompt üretimi
- `coralscapes_dataset.py`: Augmentation destekli PyTorch Dataset (random crop 1024×1024, horizontal flip, color jitter)
- `sliding_window.py`: ~%50 overlap'li Gaussian-weighted sliding window inference

### Faz 3: Model + LoRA Kurulumu ✅
- `Sam3Processor` ile `detector_model.forward()` API'si keşfedildi
- PEFT ile LoRA enjeksiyonu: **%2.18 trainable parametre** (18.7M / 859M)
- Forward pass ve backward pass testi başarılı
- VRAM ölçümü: yüklü 1.85 GB, training sırasında 2.39 GB

**Önemli mimari kararlar:**
- `AutoModel` değil, `model.detector_model` kullanılıyor (image segmentation için)
- `Sam3Processor` kullanılıyor (video processor değil)
- `semantic_seg` çıktısı (1, 1, 288×288) eğitim hedefi olarak kullanılıyor
- `tracker_model` ve `tracker_neck` donduruldu (video bileşenleri, kullanılmıyor)

### Faz 4: Eğitim Pipeline'ı ✅
- `losses.py`: Dice Loss + BCE Loss kombinasyonu
- `trainer.py`: Mixed precision, gradient accumulation, cosine LR, checkpoint, early stopping
- `train.py`: CLI, subset desteği, wandb desteği
- **Mini test (20 img, 5 epoch):** val_loss 1.71 → 1.12, pipeline doğrulandı

### Faz 5: Evaluation Pipeline'ı ✅
- `auto_segment.py`: 39 text prompt → argmax → semantic segmentation (Mod A)
- `interactive_segment.py`: Kullanıcı prompt'u → binary mask (Mod B)
- `metrics.py`: mIoU, per-class IoU, pixel accuracy, confusion matrix
- `evaluate.py`: Test set üzerinde tam değerlendirme, JSON + CSV çıktı

**Base model smoke test (10 görüntü, eğitimsiz):**
- mIoU: %5.1, Pixel Accuracy: %41.0

### Faz 6: %10 Subset Eğitimi ✅
- **Veri:** 152 train görüntüsü (stratified, 39/39 sınıf kapsandı)
- **Eğitim:** 50 epoch, ~60 dakika
- **Best checkpoint:** Epoch 36, val_loss = 0.882

| Epoch | Train Loss | Val Loss |
|-------|-----------|---------|
| 0 | 1.845 | 1.873 |
| 10 | 0.951 | 1.014 |
| 20 | 0.947 | 1.040 |
| 36 | 0.844 | **0.882** (BEST) |
| 49 | 0.843 | 0.936 |

**Değerlendirme sonuçları (30 val görüntüsü):**

| Metrik | Base Model | Faz 6 (%10) |
|--------|-----------|------------|
| mIoU | %5.1 | **%6.3** |
| Pixel Accuracy | %41.0 | %41.7 |
| background | %41.7 | %62.7 |
| massive/meandering alive | %6.6 | %18.2 |
| algae covered substrate | %0.0 | %12.9 |
| rubble | %0.0 | %16.9 |
| other coral alive | %0.1 | %8.5 |

---

## 6. Devam Eden Faz

### Faz 7: %30 Subset Eğitimi 🔄 (Çalışıyor)
- **Veri:** 455 train görüntüsü (stratified, 39/39 sınıf)
- **Hedef:** Daha fazla veriyle mIoU artışını doğrula
- **Tahmini süre:** 10-15 saat
- **Beklenti:** mIoU > %10

---

## 7. Yapılacak Fazlar

### Faz 8: Tam Eğitim (%100) — Yakında
- **Veri:** 1517 train görüntüsü (tam HF split)
- **Epoch:** 100 (early stopping ile ~40-60'ta durması bekleniyor)
- **Tahmini süre:** 30-50 saat
- **Hyperparametreler:** Faz 7 sonuçlarına göre gerekirse lr/rank ayarı
- **Beklenti:** mIoU > %20

### Faz 9: Final Çıktılar
1. **Eğitilmiş model:** LoRA ağırlıkları (~50 MB), HF formatında kayıt
2. **Test seti değerlendirmesi:** 392 test görüntüsü, mIoU + per-class IoU
3. **Paper karşılaştırma tablosu:**

| Model | mIoU |
|-------|------|
| SegFormer-B5 + LoRA | (Coralscapes paper'dan) |
| DPT-DINOv2-G + LoRA | (Coralscapes paper'dan) |
| **SAM3 + LoRA (bu çalışma)** | TBD |

4. **Demo notebook:** `notebooks/inference_demo.ipynb` — kullanıcı kendi görüntüsünü yükleyip hem Mod A hem Mod B deneyebilir
5. **README:** Kurulum, kullanım, sonuçlar, mimari

---

## 8. Zaman Çizelgesi

| Faz | Durum | Süre |
|-----|-------|------|
| Faz 0: Ortam | ✅ Tamamlandı | ~1 saat |
| Faz 1: Repo Analizi | ✅ Tamamlandı | ~30 dakika |
| Faz 2: Veri Pipeline | ✅ Tamamlandı | ~1 saat |
| Faz 3: Model + LoRA | ✅ Tamamlandı | ~30 dakika |
| Faz 4: Eğitim Loop | ✅ Tamamlandı | ~30 dakika |
| Faz 5: Evaluation | ✅ Tamamlandı | ~30 dakika |
| Faz 6: %10 Eğitim | ✅ Tamamlandı | ~1 saat |
| Faz 7: %30 Eğitim | 🔄 Devam ediyor | ~10-15 saat |
| Faz 8: %100 Eğitim | ⏳ Bekliyor | ~30-50 saat |
| Faz 9: Final Çıktılar | ⏳ Bekliyor | ~2 saat |

---

## 9. Teknik Notlar

### Kritik Keşifler
1. **`o_proj` vs `out_proj`:** SAM3 HF versiyonu attention output için `o_proj` kullanıyor. Referans implementasyonlar `out_proj` diyor — bunu kullanırsanız LoRA hiçbir şeye enjekte edilmez.
2. **`detector_model` kullanımı:** `AutoModel.from_pretrained('facebook/sam3')` bir video modeli döndürür. Image segmentation için `model.detector_model` kullanılmalı.
3. **`Sam3Processor`:** `AutoProcessor` değil, `Sam3Processor` kullanılmalı.
4. **`semantic_seg` çıktısı:** Model başına bir text prompt verildiğinde `(1, 1, 288, 288)` binary mask çıktısı üretiliyor. Eğitim hedefi bu.
5. **VRAM verimliliği:** Float16 + AMP ile training VRAM kullanımı sadece ~2.4 GB. RTX 4090'ın kapasitesinin çok altında.

### Olası İyileştirmeler (Faz 8 Öncesi)
- **LoRA rank artırma:** rank=32 denenebilir (nadir sınıflar için)
- **Class-aware crop:** Nadir sınıfların (turbinaria, crown of thorn) görülme sıklığını artırmak için
- **Focal loss:** Class imbalance için Dice+BCE'ye ek olarak
- **Batch size artırma:** Gradient accumulation=16 ile effective batch=16 denenebilir

---

*Rapor Claude Code (claude-sonnet-4-6) tarafından oluşturulmuştur.*
