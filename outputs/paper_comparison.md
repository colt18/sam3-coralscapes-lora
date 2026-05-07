# SAM3+LoRA vs Coralscapes Paper — Karşılaştırma Tablosu

## Özet

| Model | mIoU (Test) | Pixel Acc | LoRA Params | Training Set |
|-------|:-----------:|:---------:|:-----------:|:------------:|
| SegFormer-B5 + LoRA | 52.8% | — | ~4M | 100% |
| DPT-DINOv2-G + LoRA | 54.5% | — | ~4M | 100% |
| **SAM3 + LoRA (ours)** | **59.50%** | **82.97%** | **~37M** | **100%** |

**SAM3+LoRA, her iki paper baseline'ını geçiyor:**
- SegFormer-B5+LoRA üzerinde: **+6.7 mIoU puan**
- DPT-DINOv2-G+LoRA üzerinde: **+5.0 mIoU puan**

---

## Model Detayları

### SAM3 + LoRA (bu çalışma)
- **Base model:** facebook/sam3 (~859M params total)
- **LoRA:** rank=32, alpha=64, target=[q_proj,k_proj,v_proj,o_proj,fc1,fc2]
- **Trainable params:** ~37M / 859M (~4.31%)
- **SemanticHead:** FPN[0] (256ch, 288×288) → Conv(256→128→40)
- **Loss:** CrossEntropy(class_weights^0.25) + 0.5×MultiClassDice
- **Training:** 80 epochs, cosine LR (5e-5 → 1e-7), 5-epoch warmup, batch=2, accum=4
- **Augmentation:** Albumentations underwater (ColorJitter, GaussianBlur, GaussNoise, RandomScale, HFlip)
- **Inference:** Sliding window 1024×1024, overlap=0.5, Gaussian blending, no TTA
- **Best checkpoint:** Epoch 57 (val_loss=1.0103)

### Coralscapes Paper Baselines (Sauder et al., ICCV 2025)
- **SegFormer-B5+LoRA:** 52.8% mIoU
- **DPT-DINOv2-G+LoRA:** 54.5% mIoU
- Training data: full Coralscapes train set (1517 images)
- Evaluation: full test set (392 images), sliding window

---

## Per-Class IoU — SAM3+LoRA (Test Set)

| Class | IoU |
|-------|----:|
| turbinaria | 93.76% |
| crown of thorn | 85.10% |
| pocillopora alive | 84.71% |
| human | 82.94% |
| background | 82.84% |
| sea cucumber | 81.98% |
| meandering alive | 81.84% |
| other coral bleached | 81.63% |
| sand | 80.95% |
| millepora | 79.51% |
| transect line | 78.91% |
| massive/meandering alive | 78.10% |
| transect tools | 77.70% |
| massive/meandering bleached | 75.94% |
| rubble | 70.82% |
| fish | 69.56% |
| meandering bleached | 69.49% |
| algae covered substrate | 66.21% |
| dark | 63.45% |
| table acropora alive | 62.95% |
| clam | 61.27% |
| sea urchin | 59.03% |
| unknown hard substrate | 58.67% |
| seagrass | 56.84% |
| other coral alive | 55.95% |
| branching dead | 54.65% |
| acropora alive | 53.72% |
| anemone | 45.78% |
| branching bleached | 45.71% |
| sponge | 42.54% |
| stylophora alive | 39.80% |
| other animal | 39.27% |
| meandering dead | 38.74% |
| branching alive | 30.29% |
| massive/meandering dead | 26.12% |
| dead clam | 23.87% |
| trash | 17.55% |
| table acropora dead | 15.27% |
| other coral dead | 7.22% |
| **mIoU** | **59.50%** |

---

## Aşamalı Gelişim Tablosu

| Faz | Data | mIoU (val) | Notlar |
|-----|------|:----------:|--------|
| Faz 5 (Yol A - BCE) | 10% | ~8% | Binary classification, cross-talk problemi |
| Faz 5 (Yol B - SemanticHead) | 10% | 21.79% | CrossEntropy, softmax, FPN[0] |
| Faz 5+QW (Quick Wins) | 10% | 27.8% | Class weights + underwater aug + cosine LR |
| Faz 7 (Phase 7) | 30% | ~34%* | Sliding window + full-res eval |
| Faz 8 (Phase 8) | 100% | 49.57% | 1517 train imgs, best epoch 57 |
| Faz 8 (Phase 8) | 100% | **59.50%** | Test set (392 imgs) |

*Phase 7 val result estimated; exact figure from run log.

---

## Teknik Notlar

### Neden SAM3+LoRA başarılı?
1. **SAM3'ün FPN feature'ları** (fpn_hidden_states[0], 256ch, 288×288) semantik segmentasyon için çok zengin
2. **Class-weighted loss** nadir sınıfları (turbinaria, clam, sea cucumber) öğrenmesini sağladı
3. **Underwater augmentation** domain-specific overfitting'i azalttı
4. **Sliding window inference** tam çözünürlüklü değerlendirme (1024×2048) sağladı
5. **Fourth-root smoothing** (^0.25) + clamp(10): dominant sınıfları bastırmadan nadir sınıflara ağırlık verdi

### Kısıtlamalar
- TTA (Test-Time Augmentation) henüz uygulanmadı — ~1-2% ek kazanım bekleniyor
- Training sadece 1024×1024 random crop ile — tam 1024×2048 training denenebilir
- SAM3 parametrelerinin çoğu donduruldu (tracker, neck) — daha fazla LoRA target
