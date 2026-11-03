"""Dependency-free multiclass metrics with explicit macro averaging."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def classification_metrics(
    targets: Sequence[int] | torch.Tensor,
    predictions: Sequence[int] | torch.Tensor,
    *,
    class_names: Sequence[str],
) -> dict[str, object]:
    """Return accuracy, macro metrics, per-class scores, and row-true confusion matrix.

    Macro values are unweighted means across every configured class, including
    classes with zero support. Undefined precision/recall values are zero.
    Confusion matrix rows are true labels and columns are predicted labels.
    """
    target_tensor = torch.as_tensor(targets, dtype=torch.int64).reshape(-1).cpu()
    prediction_tensor = torch.as_tensor(predictions, dtype=torch.int64).reshape(-1).cpu()
    if target_tensor.numel() == 0:
        raise ValueError("Metrics require at least one target/prediction pair")
    if target_tensor.numel() != prediction_tensor.numel():
        raise ValueError("Targets and predictions must have the same number of elements")
    num_classes = len(class_names)
    if num_classes <= 0:
        raise ValueError("At least one class name is required")
    if torch.any(target_tensor < 0) or torch.any(target_tensor >= num_classes):
        raise ValueError("Target class index is outside the configured class range")
    if torch.any(prediction_tensor < 0) or torch.any(prediction_tensor >= num_classes):
        raise ValueError("Predicted class index is outside the configured class range")

    matrix = torch.bincount(
        target_tensor * num_classes + prediction_tensor,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    true_positive = matrix.diag().to(torch.float64)
    support = matrix.sum(dim=1).to(torch.float64)
    predicted_count = matrix.sum(dim=0).to(torch.float64)
    precision = torch.where(predicted_count > 0, true_positive / predicted_count.clamp_min(1), 0.0)
    recall = torch.where(support > 0, true_positive / support.clamp_min(1), 0.0)
    f1 = torch.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    }
    return {
        "accuracy": float(true_positive.sum() / target_tensor.numel()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "class_names": list(class_names),
        "averaging_policy": "macro: unweighted mean over all configured classes; undefined class scores are zero",
    }
