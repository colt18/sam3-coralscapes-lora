"""Train setinin tüm label map'lerinden class weights hesaplar.

Formül: w_i = 1 / (freq_i + 1e-6)^0.25  (fourth-root smoothing)
Normalize: weights / weights.mean(), clamp(max=10)
Class 0 (unlabeled) ağırlığı 0 olarak bırakılır.
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.class_mapping import NUM_CLASSES


def compute_weights(split: str = "train", indices_path: str | None = None) -> dict:
    from datasets import load_dataset
    print("Dataset yükleniyor...")
    ds = load_dataset("EPFL-ECEO/coralscapes")[split]

    if indices_path:
        import json as _json
        with open(indices_path) as f:
            indices = _json.load(f)["indices"]
        ds = ds.select(indices)
        print(f"{len(ds)} görüntü (subset)")
    else:
        print(f"{len(ds)} görüntü (full {split})")

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for sample in tqdm(ds, desc="pixel sayımı"):
        lbl = np.array(sample["label"], dtype=np.int64)
        for c in range(NUM_CLASSES):
            counts[c] += int((lbl == c).sum())

    total = counts.sum()
    freq = counts / total

    # fourth-root smoothing (daha yumuşak, orta-sıklık sınıfları korur)
    weights = 1.0 / np.power(freq + 1e-6, 0.25)
    weights[0] = 0.0  # unlabeled ignore
    weights = weights / weights[1:].mean()
    weights = np.clip(weights, 0.0, 10.0)  # hiçbir sınıf 10x'ten fazla ağırlık almasın

    result = {
        "counts": counts.tolist(),
        "freq": freq.tolist(),
        "weights": weights.tolist(),
        "formula": "1/(freq+1e-6)^0.25, normalized, clamp(max=10), class0=0",
        "num_classes": NUM_CLASSES,
        "split": split,
        "num_images": len(ds),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--subset-indices", default="configs/subset_10pct.json")
    parser.add_argument("--output", default="configs/class_weights.json")
    parser.add_argument("--full-train", action="store_true", help="Tüm train set (subset değil)")
    args = parser.parse_args()

    indices = None if args.full_train else args.subset_indices
    result = compute_weights(args.split, indices)

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nClass weights kaydedildi: {args.output}")
    print(f"Non-zero weights range: {min(w for w in result['weights'] if w > 0):.3f} — {max(result['weights']):.3f}")
    print("\nEn yüksek ağırlıklı 5 sınıf (nadir):")
    from data.class_mapping import ID2LABEL
    sorted_idx = sorted(range(1, NUM_CLASSES), key=lambda i: -result['weights'][i])
    for i in sorted_idx[:5]:
        print(f"  {ID2LABEL[i]:<35} freq={result['freq'][i]*100:.3f}%  w={result['weights'][i]:.2f}")
    print("\nEn düşük ağırlıklı 5 sınıf (dominant):")
    for i in sorted_idx[-5:]:
        print(f"  {ID2LABEL[i]:<35} freq={result['freq'][i]*100:.2f}%  w={result['weights'][i]:.3f}")


if __name__ == "__main__":
    main()
