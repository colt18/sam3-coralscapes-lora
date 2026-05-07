# SAM3 + LoRA on Coralscapes — Mimari Kararlar

## 1. Referans Repoların Analizi

### 1.1 Sompote/sam3_lora

**Kullandığı SAM3:** `sam3/` klasörü içinde kendi lokal kopyası (HuggingFace değil)

**LoRA implementasyonu:**
- PEFT kullanmıyor; custom `LinearWithLoRA` wrapping yaklaşımı
- `inject_lora_into_model()` → tüm named module'ları gezer, eşleşen `nn.Linear`'ları `LinearWithLoRA` ile replace eder
- Target modules (full config): `q_proj`, `k_proj`, `v_proj`, `out_proj`, `fc1`, `fc2`
- rank=16, alpha=32, dropout=0.1

**Training loop:**
- SAM3'ün kendi native Hydra-based trainer'ı
- COCO JSON formatında dataset
- SAM3'ün kendi loss fonksiyonları (focal + dice + box)

**Bizim yaklaşımımızdan farkı:**
- Native SAM3 repo'ya bağımlı, HF transformers değil
- COCO format data gerektirir
- Hydra config sistemi karmaşık
- HF `facebook/sam3` ile doğrudan uyumsuz

**Bizim için alacağımız:** LoRA injection mantığı, target module listesi, config değerleri

---

### 1.2 eceo-epfl/coralscapesScripts

**Sınıf mapping (40 entry, 0=unlabeled + 39 gerçek sınıf):**

```
0: unlabeled          1: seagrass           2: trash
3: other coral dead   4: other coral bleached  5: sand
6: other coral alive  7: human              8: transect tools
9: fish               10: algae covered substrate  11: other animal
12: unknown hard substrate  13: background   14: dark
15: transect line     16: massive/meandering bleached  17: massive/meandering alive
18: rubble            19: branching bleached  20: branching dead
21: millepora         22: branching alive   23: massive/meandering dead
24: clam              25: acropora alive    26: sea cucumber
27: turbinaria        28: table acropora alive  29: sponge
30: anemone           31: pocillopora alive  32: table acropora dead
33: meandering bleached  34: stylophora alive  35: sea urchin
36: meandering alive  37: meandering dead   38: crown of thorn
39: dead clam
```

**Sliding window inference:**
- crop_size = (1024, 1024)
- Grid: `h_grids = round(1.5 * h_img / h_crop)` → yaklaşık %33 overlap
- Average pooling (basit sayaç normalizasyonu)
- Bizim için doğrudan adapte edilebilir

**Veri formatı:**
- HuggingFace `EPFL-ECEO/coralscapes` kullanıyoruz (lokal dosya değil)
- Label: 8-bit grayscale PNG, 0-39 pixel değerleri, boyut 2048×1024

---

## 2. Bizim Mimarimiz

### 2.1 Temel Kararlar

| Karar | Seçim | Gerekçe |
|-------|-------|---------|
| SAM3 kaynağı | `facebook/sam3` (HuggingFace) | Erişim onaylı, standart API |
| LoRA kütüphanesi | PEFT (HuggingFace) | HF ekosistemiyle uyumlu, daha az kod |
| Data kaynağı | `EPFL-ECEO/coralscapes` (HF datasets) | Doğrudan stream, disk yönetimi kolay |
| Training framework | PyTorch + Accelerate | Esnek, PEFT ile uyumlu |

### 2.2 Veri Akışı

```
HF Coralscapes Dataset
        |
        v
CoralscapesDataset (PyTorch)
  - image: PIL → tensor (3, 1024, 1024) [random crop]
  - label: PIL → tensor (1024, 1024) [0-39]
  - prompts: PromptGenerator
      ├── text_prompt: "branching alive"
      ├── box_prompt: [x1, y1, x2, y2]  (connected component bbox)
      └── point_prompt: [cx, cy]         (centroid)
        |
        v
SAM3Processor (HF)
  - pixel_values, input_ids, input_boxes, input_points
        |
        v
SAM3 Model (HF) + LoRA (PEFT)
  - Vision Encoder: ViT-H → image embeddings
  - Text Encoder: CLIP-like → text embeddings
  - Mask Decoder: → predicted masks (256x256, bilinear up to 1024x1024)
        |
        v
Loss: Dice Loss + BCE Loss
        |
        v
Optimizer: AdamW + Cosine LR
```

### 2.3 Inference Akışı

**Mod A — Otomatik Semantic Segmentation (mIoU için):**
```
Test Image (2048×1024)
        |
        v
Sliding Window (1024×1024 crops, ~%33 overlap)
  Her crop için:
    39 sınıf text prompt → 39 mask tahmini → confidence scores
        |
        v
Argmax over confidence → tek 39-class mask (crop boyutunda)
        |
        v
Average blending → tam görüntü mask (2048×1024)
        |
        v
mIoU / per-class IoU hesapla
```

**Mod B — Interaktif Segmentation:**
```
Image + User Prompt (point / box / text)
        |
        v
SAM3 + LoRA → mask + confidence
        |
        v
Overlay görselleştirme
```

---

## 3. LoRA Konfigürasyonu

HF `facebook/sam3` model katman isimlerini `model.named_modules()` ile doğrulayacağız (Faz 3). Referans repoya göre beklenen target modules:

- Vision Encoder: `q_proj`, `k_proj`, `v_proj`, `out_proj`
- Mask Decoder MLP'leri: `fc1` veya `linear1`, `fc2` veya `linear2`
- Text Encoder: `q_proj`, `k_proj`, `v_proj`

PEFT `LoraConfig`:
```python
LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
    bias="none",
)
```

---

## 4. Klasör → Modül Eşleşmesi

| Modül | Alındığı Yer | Bizim Katkımız |
|-------|-------------|----------------|
| `data/class_mapping.py` | coralscapesScripts id2label | Düzenleme, doğrulama |
| `data/prompt_generator.py` | Yeni | Sentetik prompt üretimi |
| `data/coralscapes_dataset.py` | HF datasets API | Prompt entegrasyonu |
| `data/sliding_window.py` | coralscapesScripts inference.py | SAM3 uyarlaması |
| `model/sam3_loader.py` | HF transformers | Standart yükleme |
| `model/lora_setup.py` | sam3_lora LoRAConfig | PEFT'e çevrildi |
| `training/losses.py` | Yeni | Dice + BCE |
| `training/trainer.py` | Yeni | HF Accelerate tabanlı |
| `evaluation/` | Yeni | mIoU, per-class IoU |

---

## 5. Kritik Soru: Sınıf İsimleri (Kullanıcı Onayı Bekliyor)

Text prompt olarak ne kullanalım? coralscapesScripts'ten gelen isimler:

- `"branching alive"` → `"branching coral"` mı, yoksa olduğu gibi mi?
- `"massive/meandering alive"` → SAM3 metin encoder'ı "/" karakterini iyi işler mi?
- `"other coral alive"` → yeterince spesifik mi?

**Öneri:** Orijinal isimleri kullan, "/" olan sınıflar için " or " ile değiştir.
Örn: `"massive/meandering alive"` → `"massive or meandering coral alive"`
