"""SAM3 + LoRA — İnteraktif Segmentasyon Arayüzü (Gradio).

Kullanım:
    python app.py

Özellikler:
  - Görüntü yükle (dosya veya Coralscapes dataset)
  - Otomatik semantic segmentation (SemanticHead)
  - İnteraktif SAM3 refinement:
      Box modu    : tıklama merkezinde kutu oluşturur
      + Nokta     : foreground point (yeşil)
      - Nokta     : background point (kırmızı)
  - Her prompt değişikliğinde SAM3 otomatik çalışır
  - Promptları temizle, sonucu kaydet
"""

from __future__ import annotations
import sys, yaml, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))

from model.lora_setup import LoRASetupConfig, apply_lora
from model.semantic_head import SemanticHead, SAM3WithSemanticHead
from evaluation.sliding_window_semantic import sliding_window_semantic
from data.class_mapping import ID2LABEL, NUM_CLASSES
from data.crop_utils import crop_for_sam3

# ── Konfigürasyon ─────────────────────────────────────────────────────────────
CHECKPOINT  = "outputs/final_model/best_model.pt"
LORA_CONFIG = "configs/lora_config.yaml"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR  = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ── Renk paleti ───────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

np.random.seed(42)
PALETTE = np.zeros((NUM_CLASSES, 3), dtype=np.uint8)
PALETTE[0] = [20, 20, 20]
_cmap = cm.get_cmap("tab20", NUM_CLASSES)
for _i in range(1, NUM_CLASSES):
    PALETTE[_i] = (np.array(_cmap(_i)[:3]) * 255).astype(np.uint8)

# ── Model yükleme (startup'ta bir kez) ────────────────────────────────────────
print(f"Model yükleniyor ({DEVICE})...")
with open(LORA_CONFIG) as f:
    _lr = yaml.safe_load(f)["lora"]

from transformers import Sam3Processor, Sam3TrackerProcessor, Sam3TrackerModel, AutoModel

processor = Sam3Processor.from_pretrained("facebook/sam3", local_files_only=True)
tracker_processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3", local_files_only=True)
base = AutoModel.from_pretrained("facebook/sam3", dtype=torch.float16, local_files_only=True).to(DEVICE)
for p in base.tracker_model.parameters():  p.requires_grad = False
for p in base.tracker_neck.parameters():   p.requires_grad = False

_lora_cfg = LoRASetupConfig(
    rank=_lr["rank"], alpha=_lr["alpha"],
    dropout=_lr["dropout"], target_modules=_lr["target_modules"],
)
base.detector_model = apply_lora(base.detector_model, _lora_cfg)

head = SemanticHead(in_channels=256, num_classes=NUM_CLASSES,
                    hidden_channels=128).to(DEVICE).float()
sem_model = SAM3WithSemanticHead(base.detector_model, head)
sem_model.register_encoder_hook()

_ckpt = torch.load(CHECKPOINT, map_location=DEVICE)
_cur  = sem_model.detector_model.state_dict()
_cur.update({k: v for k, v in _ckpt["lora_state_dict"].items() if k in _cur})
sem_model.detector_model.load_state_dict(_cur)
sem_model.semantic_head.load_state_dict(_ckpt["semantic_head_state_dict"])
sem_model.detector_model.eval()
sem_model.semantic_head.eval()
print(f"Checkpoint yüklendi — epoch {_ckpt['epoch']} ✓")

# ── SAM2-tarzı point segmentation (Sam3TrackerModel, image-only) ───────────────
print("Sam3TrackerModel yükleniyor (point segmentation)...")
tracker_sa = Sam3TrackerModel.from_pretrained(
    "facebook/sam3", local_files_only=True, dtype=torch.float16
).to(DEVICE).eval()
print("Sam3TrackerModel hazır ✓")

# ── Başlangıçta otomatik yüklenecek görüntü (test split, idx=2) ───────────────
DEFAULT_SPLIT = "test"
DEFAULT_IDX   = 2
print(f"Default dataset yükleniyor ({DEFAULT_SPLIT} split, idx={DEFAULT_IDX})...")
from datasets import load_dataset as _load_dataset
_default_ds   = _load_dataset("EPFL-ECEO/coralscapes")
_default_img  = _default_ds[DEFAULT_SPLIT][DEFAULT_IDX]["image"].convert("RGB")
_default_info = (f"Split: {DEFAULT_SPLIT} | Index: {DEFAULT_IDX} | "
                 f"Boyut: {_default_img.size[0]}×{_default_img.size[1]}")
print(f"  ✓ {_default_info}")

# ── Yardımcı fonksiyonlar ─────────────────────────────────────────────────────

def colorize(pred_map: np.ndarray, bg: Image.Image | None = None,
             alpha: float = 0.55) -> Image.Image:
    color = PALETTE[pred_map]                   # (H, W, 3)
    if bg is not None:
        bg_np = np.array(bg.resize((pred_map.shape[1], pred_map.shape[0]),
                                   Image.BILINEAR)).astype(float)
        m = (pred_map > 0)[..., None]
        color = (bg_np * (1 - alpha * m) + color * alpha * m).astype(np.uint8)
    return Image.fromarray(color)


def draw_prompts_on(img: Image.Image, points: list, box: tuple | None) -> Image.Image:
    """Noktaları ve box'ı görüntü üzerine çiz."""
    out  = img.copy()
    draw = ImageDraw.Draw(out)
    r    = max(6, min(img.width, img.height) // 120)
    for x, y, label in points:
        c = (0, 220, 0) if label == 1 else (220, 30, 30)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c, outline="white", width=2)
    if box is not None:
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=(255, 210, 0), width=3)
    return out


def run_sam3(img_pil: Image.Image, points: list[tuple[int, int, int]]):
    """SAM2-tarzı interaktif segmentasyon: SAM3'ün tracker_model branch'i.

    İlk noktanın çevresinden 1008×1008 sabit crop alınır, tüm pos/neg noktalar
    crop koordinatlarına çevrilip `base.tracker_model`'e verilir. 3 candidate
    mask'ten en yüksek IoU skorlu seçilir.

    Args:
        img_pil: orijinal görüntü (PIL).
        points: [(x, y, label), ...] — label 1=pozitif, 0=negatif.
                Boş liste verilirse (None, 0.0) döner.

    Returns:
        (H_orig, W_orig) bool mask veya None, float iou_score.
    """
    if not points:
        return None, 0.0

    W_orig, H_orig = img_pil.size
    cx0, cy0, _ = points[0]  # ilk nokta crop merkezini belirler

    crop_arr, _, (x_min, y_min, x_max, y_max) = crop_for_sam3(img_pil, cx0, cy0)
    crop_h, crop_w = crop_arr.shape[:2]
    crop_pil = Image.fromarray(crop_arr)

    # Tüm noktaları crop koordinatlarına çevir
    local_pts: list[list[float]] = []
    local_lbls: list[int] = []
    for x, y, lbl in points:
        lx = x - x_min
        ly = y - y_min
        if 0 <= lx < crop_w and 0 <= ly < crop_h:  # crop dışı noktayı atla
            local_pts.append([float(lx), float(ly)])
            local_lbls.append(int(lbl))

    if not local_pts:
        return None, 0.0

    # Tracker processor: (B=1, point_batch=1, num_points, 2)
    inputs = tracker_processor(
        images=crop_pil,
        input_points=[[local_pts]],
        input_labels=[[local_lbls]],
        return_tensors="pt",
    )

    with torch.no_grad():
        out = tracker_sa(
            pixel_values = inputs["pixel_values"].half().to(DEVICE),
            input_points = inputs["input_points"].half().to(DEVICE),
            input_labels = inputs["input_labels"].to(DEVICE),
            multimask_output = True,
        )

    # pred_masks: (1, 1, 3, 256, 256) low-res logits — IoU'su en yüksek olanı seç
    iou_scores  = out.iou_scores[0, 0].float().cpu()         # (3,)
    pred_masks  = out.pred_masks[0, 0].float().cpu()         # (3, 256, 256)
    best_idx    = int(iou_scores.argmax().item())
    score       = float(iou_scores[best_idx].item())
    raw         = pred_masks[best_idx]                       # (256, 256) logits

    mask_crop = (
        F.interpolate(raw.unsqueeze(0).unsqueeze(0),
                      size=(crop_h, crop_w), mode="bilinear", align_corners=False)
        .squeeze().sigmoid().numpy() > 0.5
    )
    full_mask = np.zeros((H_orig, W_orig), dtype=bool)
    full_mask[y_min:y_max, x_min:x_max] = mask_crop

    return full_mask, score


def make_class_legend(coarse_map: np.ndarray) -> str:
    unique, counts = np.unique(coarse_map, return_counts=True)
    total = coarse_map.size
    pairs = sorted(
        [(int(c), int(n)) for c, n in zip(unique, counts) if c > 0],
        key=lambda x: x[1], reverse=True,
    )
    rows = []
    for cls_id, count in pairs:
        r, g, b = (int(v) for v in PALETTE[cls_id])
        name = ID2LABEL.get(cls_id, "?")
        pct  = count / total * 100
        rows.append(
            f'<div style="display:flex;align-items:center;gap:7px;padding:2px 0">'
            f'<span style="display:inline-block;width:13px;height:13px;border-radius:3px;'
            f'background:rgb({r},{g},{b});flex-shrink:0;border:1px solid rgba(255,255,255,0.25)"></span>'
            f'<span style="font-size:13px">[{cls_id:2d}] {name}'
            f' <span style="color:#888">({pct:.1f}%)</span></span>'
            f'</div>'
        )
    header = f'<div style="font-weight:600;margin-bottom:5px">{len(pairs)} sınıf tespit edildi</div>'
    return header + "".join(rows)

# ── Gradio callback'leri ──────────────────────────────────────────────────────

def cb_segment(img_pil):
    """Semantic segmentation çalıştır."""
    if img_pil is None:
        return None, None, None, "⚠ Görüntü yüklenmedi.", [], None, ""

    W, H = img_pil.size
    logits = sliding_window_semantic(
        img_pil, sem_model, processor, DEVICE, window_size=1024, overlap=0.5
    )
    coarse = (
        F.interpolate(logits.unsqueeze(0), size=(H, W),
                      mode="bilinear", align_corners=False)
        .squeeze(0).argmax(0).numpy().astype(np.int64)
    )
    overlay = colorize(coarse, bg=img_pil)
    legend  = make_class_legend(coarse)
    status  = "✓ Segmentasyon tamamlandı. Harita üzerine tıklayarak SAM3 ile refine et."
    return overlay, coarse.tolist(), overlay, status, [], None, legend


def cb_click(img_pil, coarse_list, points, box, mode, radius, evt: gr.SelectData):
    """Harita üzerine tıklandığında SAM3 tracker'ı (SAM2-tarzı) çalıştır.

    Noktalar birikir — pozitif tıklamalar mask'i genişletir, negatif tıklamalar
    yanlış seçilen bölgeleri çıkarır. İlk tıklama crop merkezini belirler.
    """
    if coarse_list is None or img_pil is None:
        return None, points, box, "⚠ Önce 'Segmentle'ye bas."

    coarse = np.array(coarse_list, dtype=np.int64)
    x, y   = int(evt.index[0]), int(evt.index[1])
    H, W   = coarse.shape

    # Negatif/Pozitif mod seçimi
    label = 0 if mode == "➖ Negatif Nokta" else 1
    new_pts = list(points) + [(x, y, label)]

    mask, score = run_sam3(img_pil, new_pts)
    if mask is None:
        return None, new_pts, None, "⚠ Crop dışında nokta."

    # İlk pozitif noktanın sınıfı (status mesajı için)
    fx, fy, _ = new_pts[0]
    cls_id   = int(coarse[min(fy, H-1), min(fx, W-1)])
    cls_name = ID2LABEL.get(cls_id, "unlabeled")
    color    = PALETTE[cls_id] if cls_id > 0 else np.array([255, 80, 0], dtype=np.uint8)

    arr  = np.array(img_pil).copy()
    arr[mask] = (arr[mask].astype(float) * 0.30 + color.astype(float) * 0.70).astype(np.uint8)

    result = draw_prompts_on(Image.fromarray(arr), new_pts, None)

    n_pos = sum(1 for _, _, l in new_pts if l == 1)
    n_neg = sum(1 for _, _, l in new_pts if l == 0)
    status = (
        f"Sınıf: {cls_id} — {cls_name} | "
        f"IoU: {score:.2f} | "
        f"Maske: {mask.mean()*100:.1f}% piksel | "
        f"Noktalar: {n_pos}✚ {n_neg}✖"
    )
    return result, new_pts, None, status


def cb_clear(img_pil, coarse_list):
    """Tüm promptları temizle, coarse map'i tekrar göster."""
    if coarse_list is None or img_pil is None:
        return None, [], None, "Temizlendi."
    overlay = colorize(np.array(coarse_list, dtype=np.int64), bg=img_pil)
    return overlay, [], None, "Promptlar temizlendi."


def cb_save(refined_img, coarse_list):
    """Sonucu kaydet."""
    saved = []
    if refined_img is not None:
        p = OUTPUT_DIR / "gradio_refined.png"
        Image.fromarray(refined_img).save(p)
        saved.append(str(p))
    if coarse_list is not None:
        p = OUTPUT_DIR / "gradio_coarse.npy"
        np.save(p, np.array(coarse_list, dtype=np.int64))
        saved.append(str(p))
    return "Kaydedildi: " + ", ".join(saved) if saved else "Kaydedilecek bir şey yok."


# ── Hover tooltip JS (palette → sınıf adı) ───────────────────────────────────
_pal_js   = "[[" + "],[".join(",".join(str(int(v)) for v in PALETTE[i])
                              for i in range(NUM_CLASSES)) + "]]"
_names_js = json.dumps({str(i): ID2LABEL.get(i, f"sınıf {i}")
                        for i in range(NUM_CLASSES)}, ensure_ascii=False)
_tooltip_js = f"""
(function() {{
  const PAL   = {_pal_js};
  const NAMES = {_names_js};

  function colorToClass(r, g, b) {{
    let best = -1, bestDist = 45;
    for (let i = 1; i < PAL.length; i++) {{
      const d = Math.abs(r-PAL[i][0]) + Math.abs(g-PAL[i][1]) + Math.abs(b-PAL[i][2]);
      if (d < bestDist) {{ bestDist = d; best = i; }}
    }}
    return best;
  }}

  const tip = document.createElement('div');
  tip.style.cssText = [
    'display:none','position:fixed','z-index:99999',
    'background:rgba(15,15,15,0.93)','color:#fff',
    'padding:5px 12px','border-radius:8px',
    'font-size:13px','font-weight:500','font-family:sans-serif',
    'pointer-events:none','white-space:nowrap',
    'border:1px solid rgba(255,255,255,0.18)',
    'box-shadow:0 3px 12px rgba(0,0,0,0.55)'
  ].join(';');
  document.body.appendChild(tip);

  const cv = document.createElement('canvas');
  const cx = cv.getContext('2d', {{willReadFrequently:true}});
  let lastSrc = null;
  let hideTimer = null;
  let rafId = null;
  let lastE = null;

  function scheduleHide() {{
    if (hideTimer) return;
    hideTimer = setTimeout(() => {{ tip.style.display='none'; hideTimer=null; }}, 150);
  }}
  function cancelHide() {{
    if (hideTimer) {{ clearTimeout(hideTimer); hideTimer=null; }}
  }}

  function process() {{
    rafId = null;
    const e = lastE; if (!e) return;
    const path = e.composedPath ? e.composedPath() : [e.target];
    const el = path.find(n => n && n.tagName === 'IMG' && n.naturalWidth);
    if (!el) {{ scheduleHide(); return; }}
    try {{
      if (el.src !== lastSrc) {{
        cv.width=el.naturalWidth; cv.height=el.naturalHeight;
        cx.drawImage(el, 0, 0); lastSrc=el.src;
      }}
      const rect = el.getBoundingClientRect();
      const px = Math.floor((e.clientX-rect.left)*el.naturalWidth/rect.width);
      const py = Math.floor((e.clientY-rect.top)*el.naturalHeight/rect.height);
      if (px<0||py<0||px>=cv.width||py>=cv.height) {{ scheduleHide(); return; }}
      const d = cx.getImageData(px, py, 1, 1).data;
      const cls = colorToClass(d[0], d[1], d[2]);
      cancelHide();
      if (cls >= 0) {{
        const col = PAL[cls];
        tip.innerHTML =
          '<span style="display:inline-block;width:10px;height:10px;border-radius:2px;' +
          'background:rgb('+col[0]+','+col[1]+','+col[2]+');margin-right:6px;vertical-align:middle;"></span>' +
          '['+cls+'] '+(NAMES[String(cls)]||'?');
        tip.style.display='block';
        tip.style.left=(e.clientX+14)+'px';
        tip.style.top=(e.clientY-36)+'px';
      }} else {{ scheduleHide(); }}
    }} catch(err) {{
      /* canvas erişim hatası */
    }}
  }}

  document.addEventListener('mousemove', function(e) {{
    lastE = e;
    if (!rafId) rafId = requestAnimationFrame(process);
  }});
}})();
"""

# ── Arayüz ────────────────────────────────────────────────────────────────────
with gr.Blocks(title="SAM3 + LoRA Segmentasyon") as demo:
    gr.HTML(f"<script>{_tooltip_js}</script>")
    gr.Markdown("# 🐠 SAM3 + LoRA — İnteraktif Mercan Segmentasyonu")
    gr.Markdown(
        "**Kullanım:** Görüntü yükle → Segmentle → harita üzerine tıkla (SAM3 refine eder)"
    )

    # ── State ─────────────────────────────────────────────────────────────────
    st_coarse  = gr.State(None)         # (H, W) int list
    st_points  = gr.State([])           # [(x,y,label), ...]
    st_box     = gr.State(None)         # (x1,y1,x2,y2)
    st_ds      = gr.State(_default_ds)  # startup'ta yüklü

    # ── Dataset yükleme yardımcısı ────────────────────────────────────────────
    def load_from_dataset(split, idx, ds_state):
        if ds_state is None:
            from datasets import load_dataset
            ds_state = load_dataset("EPFL-ECEO/coralscapes")
        split_key = {"test": "test", "val": "validation", "train": "train"}[split]
        ds   = ds_state[split_key]
        idx  = max(0, min(int(idx), len(ds) - 1))
        sample = ds[idx]
        img  = sample["image"].convert("RGB")
        info = f"Split: {split} | Index: {idx} | Boyut: {img.size[0]}×{img.size[1]}"
        return img, ds_state, info

    with gr.Row():
        # ── Sol sütun: yükleme + kontroller ───────────────────────────────────
        with gr.Column(scale=1):
            img_input   = gr.Image(label="Görüntü Yükle (dosya)", type="pil",
                                   image_mode="RGB", value=_default_img)

            with gr.Accordion("📂 Dataset'ten Yükle", open=False):
                ds_split = gr.Radio(["test", "val", "train"], value=DEFAULT_SPLIT,
                                    label="Split")
                ds_idx   = gr.Number(value=DEFAULT_IDX, label="Index", precision=0,
                                     minimum=0, maximum=391)
                btn_load_ds = gr.Button("Yükle", size="sm")
                ds_info  = gr.Textbox(label="", interactive=False, lines=1,
                                      value=_default_info)

                btn_load_ds.click(
                    fn=load_from_dataset,
                    inputs=[ds_split, ds_idx, st_ds],
                    outputs=[img_input, st_ds, ds_info],
                )

            btn_segment = gr.Button("▶ Segmentle", variant="primary", size="lg")

            gr.Markdown("---")
            gr.Markdown("### Tıklama Modu")
            mode_radio = gr.Radio(
                choices=["➕ Pozitif Nokta", "➖ Negatif Nokta"],
                value="➕ Pozitif Nokta", label="",
                info="Pozitif = mask'e dahil et, Negatif = yanlış seçileni çıkar.",
            )
            # cb_click imza uyumu için tutulan no-op slider
            box_radius = gr.Slider(20, 400, value=100, step=10, visible=False)

            gr.Markdown("---")
            with gr.Row():
                btn_clear = gr.Button("🗑 Promptları Temizle")
                btn_save  = gr.Button("💾 Kaydet")
            status_box = gr.Textbox(label="Durum", interactive=False, lines=2)

        # ── Orta sütun: coarse semantic map ───────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### Semantic Harita  *(tıkla → SAM3 refine)*")
            img_coarse = gr.Image(label="", interactive=False)
            legend_box = gr.HTML(label="Tespit Edilen Sınıflar")

        # ── Sağ sütun: SAM3 refined ───────────────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### SAM3 Refined Mask")
            img_refined = gr.Image(label="", interactive=False)

    # ── Bağlantılar ───────────────────────────────────────────────────────────
    btn_segment.click(
        fn=cb_segment,
        inputs=[img_input],
        outputs=[img_coarse, st_coarse, img_refined, status_box, st_points, st_box, legend_box],
    )

    img_coarse.select(
        fn=cb_click,
        inputs=[img_input, st_coarse, st_points, st_box, mode_radio, box_radius],
        outputs=[img_refined, st_points, st_box, status_box],
    )

    btn_clear.click(
        fn=cb_clear,
        inputs=[img_input, st_coarse],
        outputs=[img_coarse, st_points, st_box, status_box],
    )

    btn_save.click(
        fn=cb_save,
        inputs=[img_refined, st_coarse],
        outputs=[status_box],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False,
                theme=gr.themes.Soft())
