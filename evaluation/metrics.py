"""Segmentation metrics: mIoU, per-class IoU, pixel accuracy."""

from __future__ import annotations

import numpy as np


def compute_iou_per_class(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int = 40,
    ignore_index: int = 0,
) -> dict[int, float]:
    """Compute per-class IoU, skipping ignore_index and absent classes.

    Args:
        pred: (H, W) predicted class IDs
        gt:   (H, W) ground truth class IDs
        num_classes: total number of classes including background
        ignore_index: class ID to exclude from metrics (default 0 = unlabeled)

    Returns:
        dict mapping class_id -> IoU (only classes present in gt or pred)
    """
    iou_per_class: dict[int, float] = {}
    for c in range(num_classes):
        if c == ignore_index:
            continue
        pred_c = pred == c
        gt_c = gt == c
        intersection = (pred_c & gt_c).sum()
        union = (pred_c | gt_c).sum()
        if union == 0:
            continue  # class absent in both pred and gt — skip
        iou_per_class[c] = float(intersection) / float(union)
    return iou_per_class


def compute_miou(iou_per_class: dict[int, float]) -> float:
    if not iou_per_class:
        return 0.0
    return float(np.mean(list(iou_per_class.values())))


def compute_pixel_accuracy(
    pred: np.ndarray,
    gt: np.ndarray,
    ignore_index: int = 0,
) -> float:
    valid = gt != ignore_index
    if valid.sum() == 0:
        return 0.0
    return float((pred[valid] == gt[valid]).sum()) / float(valid.sum())


def accumulate_confusion_matrix(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int = 40,
    ignore_index: int = 0,
) -> np.ndarray:
    """Add one image's predictions to a running confusion matrix."""
    mask = gt != ignore_index
    conf = np.bincount(
        num_classes * gt[mask].astype(int) + pred[mask].astype(int),
        minlength=num_classes ** 2,
    ).reshape(num_classes, num_classes)
    return conf


def miou_from_confusion(conf: np.ndarray, ignore_index: int = 0) -> tuple[float, dict[int, float]]:
    """Compute mIoU from accumulated confusion matrix."""
    iou_per_class: dict[int, float] = {}
    for c in range(conf.shape[0]):
        if c == ignore_index:
            continue
        tp = conf[c, c]
        fn = conf[c, :].sum() - tp
        fp = conf[:, c].sum() - tp
        denom = tp + fn + fp
        if denom == 0:
            continue
        iou_per_class[c] = float(tp) / float(denom)
    miou = float(np.mean(list(iou_per_class.values()))) if iou_per_class else 0.0
    return miou, iou_per_class
