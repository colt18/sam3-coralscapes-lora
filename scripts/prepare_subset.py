"""Create stratified train subsets ensuring each class is represented."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.class_mapping import VALID_CLASS_IDS


def build_stratified_subset(
    ds,
    n_samples: int,
    min_per_class: int = 1,
    seed: int = 42,
) -> list[int]:
    """Select indices so every present class appears at least min_per_class times.

    Strategy:
    1. For each class, collect all image indices that contain it.
    2. Round-robin: pick one image per class (covering all 39 classes).
    3. Fill remaining quota randomly from the rest.
    """
    rng = np.random.default_rng(seed)

    print("Scanning class coverage...")
    class_to_indices: dict[int, list[int]] = defaultdict(list)
    for i, sample in enumerate(tqdm(ds)):
        label = np.array(sample["label"])
        for c in VALID_CLASS_IDS:
            if np.any(label == c):
                class_to_indices[c].append(i)

    selected: set[int] = set()

    # First pass: ensure min_per_class coverage
    for c in VALID_CLASS_IDS:
        candidates = class_to_indices.get(c, [])
        if not candidates:
            continue
        picks = rng.choice(candidates, size=min(min_per_class, len(candidates)), replace=False)
        selected.update(picks.tolist())

    # Fill remaining quota randomly
    remaining = [i for i in range(len(ds)) if i not in selected]
    rng.shuffle(remaining)
    needed = max(0, n_samples - len(selected))
    selected.update(remaining[:needed])

    result = sorted(selected)[:n_samples]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, required=True)
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Loading dataset...")
    ds = load_dataset("EPFL-ECEO/coralscapes")["train"]

    indices = build_stratified_subset(ds, args.n_samples, seed=args.seed)

    # Report class coverage
    print(f"\nSelected {len(indices)} images")
    covered = set()
    for i in indices:
        label = np.array(ds[i]["label"])
        for c in VALID_CLASS_IDS:
            if np.any(label == c):
                covered.add(c)
    print(f"Classes covered: {len(covered)}/39")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"indices": indices, "n_samples": len(indices), "seed": args.seed}, f)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
