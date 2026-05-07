# SAM3 + LoRA Fine-tuning on Coralscapes Dataset

> **Bu dosya Claude Code için ana talimat dosyasıdır. Her oturumun başında bu dosyayı baştan sona oku.**

---

## 0. Hızlı Özet (TL;DR)

**Amaç:** Meta'nın SAM3 modelini, Coralscapes mercan resifi dataset'i üzerinde **LoRA (Low-Rank Adaptation)** ile fine-tune etmek. Sonuç: hem otomatik semantic segmentation (mIoU benchmarking için) hem de promptable segmentation (interaktif kullanım) yapabilen tek bir model.

**Donanım:** Linux makine, NVIDIA RTX 4090 (24GB VRAM), 128GB sistem RAM, CUDA kurulu.

**Kullanıcı:** `omersoylemez` (wandb), Linux user `work`. Proje klasörü: `~/sam3-coralscapes-lora`.

**Temel kural:** Her büyük adımdan önce dur, plan paylaş, kullanıcıdan onay al. Belirsizlik varsa varsayma — sor.

---

## 1. Proje Bağlamı

### Neden Bu Proje?

Coralscapes paper'ı (Sauder et al., ICCV 2025 Marine Vision Workshop) zaten SegFormer ve DPT modellerini LoRA ile fine-tune etmiş. Ama **SAM3 + LoRA kombinasyonu Coralscapes üzerinde henüz yapılmamış**. Bu proje:

1. SAM3'ü Coralscapes'in 39 bentik sınıfına adapte eder
2. Hem otomatik hem promptable kullanım sunar
3. Coralscapes paper'ındaki SegFormer-LoRA / DPT-LoRA sonuçlarıyla karşılaştırılabilir

### Hibrit Yaklaşım: Hem Mask Hem Prompt

Bu proje **promptable semantic segmentation** yaklaşımı kullanır:

- **Eğitim:** Her training görüntüsünden, ground truth mask'tan sentetik prompt'lar (text + box + point) üretilir. Model bu prompt'lara göre maske tahmin eder.
- **Inference Mod A (otomatik):** Test görüntüsüne 39 sınıfın hepsi text prompt olarak verilir, çıkışlar argmax ile birleştirilir → semantic segmentation çıktısı, mIoU hesaplanır.
- **Inference Mod B (interaktif):** Kullanıcı kendi prompt'unu (point/box/text) verir, o instance segmente edilir.

---

## 2. Kaynaklar

### Repolar
- **SAM3 LoRA implementasyonu (referans):** https://github.com/Sompote/sam3_lora
- **Coralscapes scripts (data loader, sliding window inference):** https://github.com/eceo-epfl/coralscapesScripts

### Dataset
- **HuggingFace:** `EPFL-ECEO/coralscapes`
- **Yapı:** train (1517 img), val (166 img), test (392 img), 39 sınıf, 1024×2048 px
- **Yükleme:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("EPFL-ECEO/coralscapes")
  ```

### Model
- **HuggingFace:** `facebook/sam3` (gated, kullanıcının erişimi onaylandı)

### Paper
- arXiv: 2503.20000
- Karşılaştırma için **per-class IoU ve mIoU tabloları** paper'ın 4. bölümünde.

---

## 3. Çalışma Prensipleri (KRİTİK — HER OTURUMDA UYGULA)

### 3.1 Plan-First Yaklaşımı
- İlk turda **kod yazma**, sadece detaylı plan sun. Kullanıcı onayladıktan sonra başla.
- Her büyük faz başlangıcında alt-planı paylaş, onay al.

### 3.2 Aşama-Aşama Çalışma
- Faz tamamlanmadan diğer faza geçme.
- Her faz sonunda: **(a) ne yapıldı, (b) ne çıktı, (c) bir sonraki adım** özetini ver.
- Faz sonunda git commit at (`feat: faz X tamamlandı - <açıklama>`).

### 3.3 Smoke Test Önceliği
- Yeni kod parçası yazınca **10 görüntülük mini test ile** doğrula.
- Asla "yazdım, çalışıyordur" varsayma. Çalıştır, çıktıyı gör.

### 3.4 Subset Stratejisi
- **Faz 0 (smoke):** 10-20 görüntü, sadece pipeline'ı doğrula
- **Faz 3 (debug):** %10 (~150 train img), hyperparam ayarla
- **Faz 4 (validation):** %30 (~450 train img), trend gör
- **Faz 5 (final):** %100, prod eğitim

### 3.5 Belirsizlik Kuralı
- Path, dosya yapısı, sınıf eşleştirmesi, hyperparam değeri vs. **belirsizse SOR.** Varsayma.
- Özellikle dikkat:
  - SAM3 mask decoder API'sı (versiyona göre değişebilir)
  - Coralscapes label formatı (8-bit PNG, sınıf ID'leri)
  - LoRA target_modules isimleri (model versiyonuna göre değişebilir)

### 3.6 Kaynak Yönetimi
- 4090 24GB VRAM. Eğitim sırasında `nvidia-smi` ile sürekli izle.
- OOM olursa: önce `batch_size=1`, sonra `gradient_accumulation_steps` artır, sonra crop boyutunu küçült.
- Disk: dataset ~5GB, model ~5GB, checkpoint'ler ~500MB her biri. En az 50GB boş alan olsun.

### 3.7 Modüler Kod Kuralı
Kullanıcı **modüler ve temiz kod** istedi. Bu projede:
- Her modül bir dosyada (örn. `data/coralscapes_loader.py`, `data/prompt_generator.py`, `model/lora_setup.py`)
- Her fonksiyon docstring'li
- Konfigürasyon **YAML dosyalarında** (kod içine sabit yazma)
- README dosyası: kurulum, kullanım, mimari açıklama
- Type hints kullan (Python 3.10+)

---

## 4. Aşamalı Plan

> **Her fazdan sonra DUR, kullanıcıya rapor ver, onay bekle.**

### Faz 0: Ortam Kurulumu ve Sanity Check
**Hedef:** Her şey çalışıyor mu doğrula, kod yazma.

**Adımlar:**
1. Proje klasörünü oluştur: `~/sam3-coralscapes-lora`
2. Git repo başlat: `git init`, `.gitignore` ekle (large files, checkpoints, data)
3. Conda env oluştur:
   ```bash
   conda create -n sam3coral python=3.10 -y
   conda activate sam3coral
   ```
4. Kullanıcıdan login'leri yap (NOT: kullanıcı **kendisi** girecek, sen token isteme):
   ```bash
   hf auth login        # kullanıcı interaktif girer
   wandb login          # kullanıcı interaktif girer
   ```
5. Bağımlılıkları kur (modüler, requirements.txt):
   ```
   torch>=2.1
   torchvision
   transformers>=4.45
   peft>=0.10
   datasets
   accelerate
   wandb
   pyyaml
   pillow
   numpy
   scikit-image
   matplotlib
   tqdm
   jupyter
   ```
6. **GPU/CUDA testi:**
   ```python
   import torch
   assert torch.cuda.is_available()
   print(torch.cuda.get_device_name(0))  # 'NVIDIA GeForce RTX 4090' beklenir
   ```
7. **HF erişim testi:**
   ```bash
   huggingface-cli whoami
   python -c "from transformers import AutoModel; m = AutoModel.from_pretrained('facebook/sam3'); print('SAM3 OK')"
   ```
8. **Dataset testi:**
   ```python
   from datasets import load_dataset
   ds = load_dataset("EPFL-ECEO/coralscapes")
   print(len(ds["train"]), len(ds["validation"]), len(ds["test"]))
   img = ds["train"][0]["image"]
   lbl = ds["train"][0]["label"]
   print(img.size, lbl.size)
   ```

**Çıktı:** Tüm kontroller başarılı, kullanıcıya "ortam hazır" raporu.

**Onay sorusu:** "Faz 0 tamam. Faz 1'e geçeyim mi?"

---

### Faz 1: Repository Klonlama ve Kod Anlama
**Hedef:** İki referans repo'yu indir, yapısını anla, hangi parçaları kullanacağımızı netleştir.

**Adımlar:**
1. Referans repoları **ayrı bir `references/` klasörüne** klonla (kendi kodumuzla karışmasın):
   ```bash
   mkdir references && cd references
   git clone https://github.com/Sompote/sam3_lora.git
   git clone https://github.com/eceo-epfl/coralscapesScripts.git
   ```
2. **Sompote/sam3_lora**'yı analiz et:
   - LoRA target modules nasıl tanımlanmış? (`q_proj`, `k_proj`, `v_proj`, `fc1`, `fc2`)
   - Hangi model bileşenlerine LoRA uygulanıyor (vision_encoder, mask_decoder)
   - Training loop yapısı nasıl?
   - Prompt formatı (text/box/point) nasıl handle ediliyor?
3. **coralscapesScripts**'i analiz et:
   - Sliding window inference kodu nerede? (`scripts/` veya `coralscapesScripts/segmentation/`)
   - Class mapping (39 sınıf → ID) nerede tanımlı?
   - Data augmentation pipeline nasıl?
4. **Mimari kararları belge:**
   - `docs/architecture.md` oluştur, şunları yaz:
     - Hangi parçayı hangi repodan alıyoruz
     - Bizim eklediğimiz katma değer (hibrit prompt yaklaşımı)
     - Veri akışı diyagramı (text only, ASCII)

**Çıktı:** `docs/architecture.md` dosyası, iki repo lokal kopyaları.

**Onay sorusu:** "Mimari kararları yazdım. İncelemek ister misin? Faz 2'ye geçeyim mi?"

---

### Faz 2: Veri Pipeline'ı (Coralscapes → Promptable Format)
**Hedef:** Coralscapes dataset'ini SAM3'ün beklediği (image, prompt, mask) üçlüsüne dönüştüren modüler bir loader yaz.

**Adımlar:**
1. **Sınıf haritalama:**
   - `data/class_mapping.py`: 39 sınıf ID → İngilizce isim (text prompt için)
   - Coralscapes paper Section 3 veya `coralscapesScripts/configs/` içinden çek
   - **Kullanıcıya göster, doğrula** (özellikle "hard coral" gibi sınıf grupları)

2. **Prompt generator modülü:**
   - `data/prompt_generator.py`
   - Bir mask + sınıf ID alır, şunları üretir:
     - Text prompt: sınıf ismi
     - Box prompt: connected component bounding box'ı
     - Point prompt: connected component centroid
   - **Tek görüntüden birden fazla örnek üretir** (her sınıf+component için bir örnek)
   - Konfigürasyon: kaç prompt türü kullanılacak (text/box/point/karışık), per-image max örnek sayısı

3. **PyTorch Dataset class'ı:**
   - `data/coralscapes_dataset.py`
   - HuggingFace dataset'inden alır, prompt generator ile zenginleştirir
   - Augmentation: random crop (1024×1024), random horizontal flip, color jitter
   - **Crop'tan sonra prompt'lar yeniden hesaplanır** (kritik!)
   - DataLoader ile uyumlu (`__getitem__`, `__len__`)

4. **Sliding window inference utility'si:**
   - `data/sliding_window.py`
   - coralscapesScripts'ten esinlenerek, 1024×2048 görüntüyü 1024×1024 pencerelere böl
   - Overlap %33-50, Gaussian weighted blending
   - Inference için, eğitim için DEĞİL

5. **Smoke test:**
   - 10 görüntülük subset oluştur
   - Tüm pipeline'ı çalıştır, çıktıları görselleştir (`notebooks/00_data_smoke_test.ipynb`)
   - Beklenen: image + mask + prompts overlay'i, görsel kontrol

**Çıktı:**
- `data/` klasörü: class_mapping, prompt_generator, coralscapes_dataset, sliding_window modülleri
- `notebooks/00_data_smoke_test.ipynb`: görsel doğrulama
- `configs/data_config.yaml`: tüm data hyperparametreleri

**Onay sorusu:** "Data pipeline hazır, smoke test sonuçlarını gör. Faz 3'e geçeyim mi?"

---

### Faz 3: Model Setup ve LoRA Konfigürasyonu
**Hedef:** SAM3 modelini yükle, LoRA katmanlarını ekle, forward pass'in çalıştığını doğrula.

**Adımlar:**
1. **Model yükleme modülü:**
   - `model/sam3_loader.py`
   - HuggingFace'ten SAM3'ü yükler (model + processor)
   - GPU'ya gönderir, eval mode'da test eder

2. **LoRA setup:**
   - `model/lora_setup.py`
   - PEFT kütüphanesi ile LoRA config oluşturur
   - **Target modules tespit:**
     - `print(model)` ile katman isimlerini gör
     - `q_proj`, `k_proj`, `v_proj`, `out_proj`, MLP katmanları
     - vision_encoder + mask_decoder'a uygula
     - DETR encoder/decoder'a UYGULAMA (Sompote default'u)
   - Trainable parameter ratio'yu yazdır (~%1 olmalı)

3. **Konfigürasyon dosyası:**
   - `configs/lora_config.yaml`:
     ```yaml
     lora:
       rank: 16
       alpha: 32
       dropout: 0.1
       target_modules: [q_proj, k_proj, v_proj, fc1, fc2]
       apply_to_vision_encoder: true
       apply_to_mask_decoder: true
       apply_to_detr_encoder: false
       apply_to_detr_decoder: false
     ```

4. **Forward pass smoke test:**
   - 1 görüntü + 1 text prompt ile forward yap
   - Çıkış shape kontrolü
   - Backward pass test (loss.backward() çalışıyor mu)
   - VRAM kullanımını ölç (`nvidia-smi`)

5. **Beklenen VRAM:** ~12-16GB inference, ~18-22GB training (batch_size=1, 1024×1024)

**Çıktı:**
- `model/` modülü
- `configs/lora_config.yaml`
- `notebooks/01_model_smoke_test.ipynb`

**Onay sorusu:** "Model + LoRA hazır, forward pass çalışıyor, VRAM X GB. Faz 4'e geçeyim mi?"

---

### Faz 4: Eğitim Loop'u ve Mini Eğitim (Faz 0 Subset)
**Hedef:** Training pipeline'ı yaz, **20 görüntülük subset ile 5 epoch** çalıştır, pipeline doğrula.

**Adımlar:**
1. **Loss fonksiyonu:**
   - `training/losses.py`
   - Dice Loss + BCE Loss kombinasyonu (mask tahmini için)
   - Class imbalance için weighted sampling stratejisi (yoksa `Turbinaria` gibi nadir sınıflar göz ardı edilir)

2. **Trainer class'ı:**
   - `training/trainer.py`
   - Eğitim loop'u, validation loop'u
   - Wandb integration (kullanıcı: `omersoylemez`)
   - Checkpoint kayıt: her N epoch + en iyi val mIoU
   - **Resume training** desteği (kesinti olursa devam)
   - Mixed precision (`torch.cuda.amp`) — VRAM tasarrufu
   - Gradient accumulation desteği

3. **Konfigürasyon:**
   - `configs/training_config.yaml`:
     ```yaml
     training:
       batch_size: 1
       gradient_accumulation_steps: 8  # effective batch = 8
       num_epochs: 100
       learning_rate: 5e-5
       weight_decay: 0.01
       warmup_steps: 500
       mixed_precision: true
       crop_size: [1024, 1024]
       checkpoint_every_n_epochs: 5
       early_stopping_patience: 15
     wandb:
       project: sam3-coralscapes-lora
       entity: omersoylemez
     ```

4. **Mini eğitim:**
   - 20 train + 5 val subset ile 5 epoch
   - Loss düşüyor mu, mIoU artıyor mu kontrol
   - Wandb dashboard'una bak, kullanıcıya link ver

**Çıktı:**
- `training/` modülü
- `configs/training_config.yaml`
- Wandb run linki
- `runs/mini-test/` checkpoint klasörü

**Onay sorusu:** "Mini eğitim tamamlandı. Loss eğrisi mantıklı, mIoU X. Faz 5'e (full eval pipeline) geçeyim mi yoksa parametre ayarı gerekir mi?"

---

### Faz 5: Evaluation Pipeline ve mIoU Hesaplama
**Hedef:** Test setinde hem otomatik (Mod A) hem interaktif (Mod B) inference yapan, mIoU/per-class IoU raporlayan modül.

**Adımlar:**
1. **Otomatik segmentation (Mod A):**
   - `evaluation/auto_segment.py`
   - Bir test görüntüsü için: 39 sınıfı tek tek text prompt olarak ver
   - Sliding window ile her prompt için tahmin
   - Confidence-based argmax ile birleştir → tek 39-sınıflı maske
   - Ground truth ile karşılaştır

2. **Metrik hesaplama:**
   - `evaluation/metrics.py`
   - mIoU (mean IoU)
   - Per-class IoU
   - Pixel accuracy
   - F1 score
   - Confusion matrix

3. **Interaktif segmentation (Mod B):**
   - `evaluation/interactive_segment.py`
   - Görüntü + prompt (point/box/text) → mask
   - Demo notebook için kullanılacak

4. **Test set evaluation:**
   - `scripts/evaluate.py`
   - Tüm test set'i (392 img) Mod A ile gez
   - Sonuç tablosu: per-class IoU + mIoU
   - JSON ve CSV olarak kaydet

5. **Smoke test:** 10 test görüntüsünde dene, mantıklı sonuç çıkıyor mu kontrol

**Çıktı:**
- `evaluation/` modülü
- `scripts/evaluate.py`
- Mini eval sonuç tablosu

**Onay sorusu:** "Evaluation pipeline hazır, 10 görüntüde mIoU X. Faz 6 (gerçek eğitim) zamanı. Subset stratejisi: %10 → %30 → %100 sırasıyla mı gidelim?"

---

### Faz 6: %10 Subset Eğitimi
**Hedef:** ~150 train görüntüsünde tam pipeline ile eğitim, hyperparam ayarı.

**Adımlar:**
1. Stratified subset oluştur (her sınıftan örnek olsun)
2. Tam config ile eğit (50 epoch, early stopping ile)
3. Wandb'da takip
4. Final model'i test set'te değerlendir
5. Sonuçları kullanıcıya rapor:
   - Train/val loss eğrileri
   - mIoU
   - Per-class IoU (özellikle nadir sınıflar)

**Beklenen süre:** 4090'da ~3-6 saat

**Onay sorusu:** "%10 sonuçları: mIoU X. Hyperparam ayarı (lr, rank vs.) gerekli mi yoksa %30'a geçiyor muyuz?"

---

### Faz 7: %30 Subset Eğitimi
**Hedef:** ~450 train görüntüsünde eğitim, %10 ile karşılaştır, trend doğrula.

**Beklenen süre:** ~10-15 saat. Kullanıcı genelde gece başlatır.

**Onay sorusu:** "%30 sonuçları: mIoU X (%10'da Y idi). Trend mantıklı mı? Tam eğitime geçelim mi?"

---

### Faz 8: Tam Eğitim (%100)
**Hedef:** 1517 train görüntüsünde final eğitim.

**Adımlar:**
1. Hyperparametreleri %30 sonuçlarına göre finalize et
2. 100 epoch (early stopping ile genelde 40-60'ta durur)
3. Sürekli checkpoint, wandb takibi
4. Test set evaluation

**Beklenen süre:** ~30-50 saat. Birkaç gün sürer, kesinti durumunda resume.

---

### Faz 9: Final Çıktılar
**Hedef:** Kullanıcıya 3 deliverable teslim et.

**Çıktı 1: Eğitilmiş Checkpoint + Eval Sonuçları**
- `outputs/final_model/` — LoRA ağırlıkları (~50MB)
- `outputs/eval_results.json` — tüm metrikler
- `outputs/eval_results.csv` — paper formatında tablo

**Çıktı 2: Inference Notebook**
- `notebooks/inference_demo.ipynb`
- Kullanıcı kendi resmini yükler, hem Mod A hem Mod B kullanabilir
- Görsel çıktılar (mask overlay, renkli segmentation)

**Çıktı 3: Paper Karşılaştırma Tablosu**
- `outputs/paper_comparison.md`
- Coralscapes paper Tablo X'ten SegFormer-LoRA, DPT-LoRA sonuçlarını al
- Yan yana koy: SegFormer-B5+LoRA vs DPT-DINOv2-G+LoRA vs **SAM3+LoRA (bizim)**
- Hem mIoU hem per-class IoU

**Genel README:**
- `README.md`
- Proje açıklaması, kurulum, kullanım, sonuçlar
- Mimari diyagramı (ASCII)
- Atıflar (Coralscapes paper, SAM3 paper)

---

## 5. Klasör Yapısı (Hedef)

```
~/sam3-coralscapes-lora/
├── CLAUDE.md                      # bu dosya
├── README.md                      # proje overview
├── requirements.txt
├── .gitignore
├── configs/
│   ├── data_config.yaml
│   ├── lora_config.yaml
│   └── training_config.yaml
├── data/
│   ├── __init__.py
│   ├── class_mapping.py
│   ├── prompt_generator.py
│   ├── coralscapes_dataset.py
│   └── sliding_window.py
├── model/
│   ├── __init__.py
│   ├── sam3_loader.py
│   └── lora_setup.py
├── training/
│   ├── __init__.py
│   ├── losses.py
│   └── trainer.py
├── evaluation/
│   ├── __init__.py
│   ├── auto_segment.py
│   ├── interactive_segment.py
│   └── metrics.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── prepare_subset.py
├── notebooks/
│   ├── 00_data_smoke_test.ipynb
│   ├── 01_model_smoke_test.ipynb
│   └── inference_demo.ipynb
├── docs/
│   └── architecture.md
├── references/                    # klonlanmış referans repolar
│   ├── sam3_lora/
│   └── coralscapesScripts/
├── runs/                          # eğitim checkpoint'leri (.gitignore)
└── outputs/                       # final çıktılar
    ├── final_model/
    ├── eval_results.json
    ├── eval_results.csv
    └── paper_comparison.md
```

---

## 6. Karar Noktaları (Kullanıcıya MUTLAKA Sor)

Aşağıdaki durumlarda kod yazmadan önce kullanıcıya sor:

1. **Sınıf isimleri:** 39 sınıfın text prompt versiyonları (örn. "hard coral" mı "stony coral" mı). Coralscapes paper'ından çek, doğrula.
2. **Augmentation seçimi:** Underwater görüntüler için color jitter agresif olmamalı. Mavi-yeşil dominant, dikkat.
3. **Class imbalance stratejisi:** Weighted sampling mi, focal loss mu, oversampling mi?
4. **LoRA rank:** 16 default ama 39 sınıf için 32 daha iyi olabilir. Faz 4 sonucuna göre karar.
5. **Crop strateji:** Random crop mu, sınıf-aware crop mu (nadir sınıfları garantili gör)?
6. **Mod A inference stratejisi:** 39 prompt'u ardışık mı, batched mı (VRAM izin verirse)?
7. **Hyperparam değişiklikleri:** %10 sonucu kötüyse ne değişecek? Kullanıcıyla konuş.

---

## 7. Kısıtlar (NE YAPMA)

- **Token'ları koda gömme.** `hf auth login` ve `wandb login` interaktif.
- **Büyük dosyaları git'e koyma.** Checkpoint'ler, dataset, model dosyaları `.gitignore`'a.
- **`pip install` yaparken `--break-system-packages` kullanma.** Conda env içinde çalışıyoruz, gereksiz.
- **Kullanıcının onayı olmadan tam eğitim başlatma.** Faz 6 ve sonrası uzun. Onay al.
- **Hyperparam'ları sessizce değiştirme.** Bir parametre değiştireceksen kullanıcıya sor, neden değiştirdiğini açıkla.
- **Hata gizleme.** Bir şey çalışmıyorsa raporla, kendi kendine workaround yapma.
- **`references/` içindeki repoları modifiye etme.** Sadece referans, kopyala-uyarla.

---

## 8. Sıkça Karşılaşılan Sorunlar (Önceden Hazırlık)

| Sorun | Çözüm |
|-------|-------|
| OOM (CUDA out of memory) | `batch_size=1`, `gradient_accumulation_steps` artır, mixed precision aç, crop küçült |
| SAM3 erişim hatası | `hf auth login` yeniden yap, gated model erişimini kontrol et |
| Wandb login hatası | `wandb login --relogin` |
| Yavaş data loading | `num_workers=4`, `pin_memory=True`, `persistent_workers=True` |
| NaN loss | learning rate düşür, gradient clipping ekle |
| Düşük mIoU | class weighting, daha fazla prompt çeşidi, augmentation azalt |
| Bazı sınıflar hiç tespit edilmiyor | oversample nadir sınıflar, focal loss |

---

## 9. İlk Oturum Akışı

İlk başlattığında şunu yap:

1. Bu dosyayı baştan sona oku.
2. **Hiç kod yazma.** Sadece kullanıcıya şunu söyle:
   - "CLAUDE.md'yi okudum, planı anladım."
   - "Faz 0 ile başlıyorum: ortam kurulumu ve sanity check."
   - "Önce klasör yapısını oluşturup conda env kuracağım, sonra HF/Wandb login için seni bekleyeceğim."
3. Onay aldıktan sonra Faz 0'a başla.

---

## 10. İletişim Stili

- Türkçe konuş (kullanıcı Türkçe yazıyor).
- Teknik terimleri İngilizce bırakabilirsin (LoRA, fine-tuning, mIoU vb.).
- Kısa, net, somut ol. Boş yere uzatma.
- Belirsizse sor — varsayma.
- Hata olursa şeffaf raporla, çözüm öner.

---

**Son Not:** Bu proje akademik/araştırma kalitesinde. Sonuçlar yayınlanabilir veya GitHub'a açık konabilir. Kod kalitesi, dokümantasyon ve reproducibility önemli.

Başarılar.
