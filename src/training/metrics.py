"""Evaluation metrics: macro accuracy, per-class, per-device."""

import torch
import numpy as np
from collections import defaultdict
from sklearn.metrics import confusion_matrix, accuracy_score

from ..data.dataset import CLASSES, DEVICES


def compute_metrics(all_preds: list, all_labels: list, all_devices: list = None) -> dict:
    """Compute macro accuracy, per-class accuracy, and optionally per-device accuracy.

    Args:
        all_preds: List of predicted class indices.
        all_labels: List of ground truth class indices.
        all_devices: Optional list of device indices.

    Returns:
        Dict with 'macro_acc', 'per_class_acc', 'per_device_acc', 'confusion_matrix'.
    """
    preds = np.array(all_preds)
    labels = np.array(all_labels)

    # Overall accuracy
    overall_acc = accuracy_score(labels, preds)

    # Per-class accuracy
    per_class_acc = {}
    for i, cls_name in enumerate(CLASSES):
        mask = labels == i
        if mask.sum() > 0:
            per_class_acc[cls_name] = (preds[mask] == labels[mask]).mean()
        else:
            per_class_acc[cls_name] = 0.0

    macro_acc = np.mean(list(per_class_acc.values()))

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=list(range(len(CLASSES))))

    result = {
        "overall_acc": overall_acc,
        "macro_acc": macro_acc,
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm,
    }

    # Per-device accuracy
    if all_devices is not None:
        devices = np.array(all_devices)
        per_device_acc = {}
        for i, dev_name in enumerate(DEVICES):
            mask = devices == i
            if mask.sum() > 0:
                per_device_acc[dev_name] = (preds[mask] == labels[mask]).mean()
        result["per_device_acc"] = per_device_acc

    return result


def format_metrics(metrics: dict) -> str:
    """Format metrics dict as a readable string."""
    lines = []
    lines.append(f"Macro Accuracy: {metrics['macro_acc']:.4f}")
    lines.append(f"Overall Accuracy: {metrics['overall_acc']:.4f}")

    lines.append("\nPer-class accuracy:")
    for cls, acc in metrics["per_class_acc"].items():
        lines.append(f"  {cls:20s}: {acc:.4f}")

    if "per_device_acc" in metrics:
        lines.append("\nPer-device accuracy:")
        for dev, acc in metrics["per_device_acc"].items():
            lines.append(f"  {dev:5s}: {acc:.4f}")

    return "\n".join(lines)
