"""
Quantitative Evaluation Metrics for Semantic Segmentation and Traversability Estimation.
Computes mIoU, Per-Class IoU, Pixel Accuracy, Traversability F1-Score, and Calibration Error.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import torch

from src.data.class_mapping import RELLIS3D_CLASSES, TRAVERSABILITY_CLASSES, IGNORE_INDEX


class SegmentationMetrics:
    """
    Accumulates confusion matrix across evaluation batches to compute:
    - Pixel Accuracy (PA)
    - Per-Class IoU
    - Mean IoU (mIoU)
    - Frequency-Weighted IoU (FWIoU)
    """
    def __init__(self, num_classes: int = 20, class_names: Optional[List[str]] = None, ignore_index: int = 255):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray):
        """
        Updates confusion matrix with batch predictions and targets.
        Args:
            pred: (H, W) or (B, H, W) numpy array of predicted class IDs.
            target: (H, W) or (B, H, W) numpy array of ground truth class IDs.
        """
        pred = pred.flatten()
        target = target.flatten()

        mask = (target >= 0) & (target < self.num_classes) & (target != self.ignore_index)
        pred_valid = pred[mask]
        target_valid = target[mask]

        indices = self.num_classes * target_valid + pred_valid
        counts = np.bincount(indices, minlength=self.num_classes ** 2)
        self.confusion_matrix += counts.reshape((self.num_classes, self.num_classes))

    def compute(self) -> Dict[str, float]:
        """Returns dictionary of global and per-class metrics."""
        cm = self.confusion_matrix
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        denom = tp + fp + fn
        iou_per_class = np.divide(tp, denom, out=np.zeros_like(tp, dtype=float), where=denom != 0)

        # Valid classes with at least one target ground truth pixel
        valid_classes = cm.sum(axis=1) > 0
        miou = float(np.mean(iou_per_class[valid_classes])) if np.any(valid_classes) else 0.0

        total_pixels = cm.sum()
        pixel_accuracy = float(tp.sum() / total_pixels) if total_pixels > 0 else 0.0

        results = {
            "mIoU": miou,
            "Pixel_Accuracy": pixel_accuracy
        }

        # Add per-class IoU breakdown
        for idx, name in enumerate(self.class_names):
            if idx < len(iou_per_class):
                results[f"IoU_{name}"] = float(iou_per_class[idx])

        return results


class TraversabilityMetrics:
    """
    Computes precision, recall, F1, and accuracy for 3-class traversability
    (Traversable, Non-Traversable, Uncertain/Risk).
    """
    def __init__(self, ignore_index: int = 255):
        self.num_classes = 3
        self.ignore_index = ignore_index
        self.cm = np.zeros((3, 3), dtype=np.int64)

    def reset(self):
        self.cm.fill(0)

    def update(self, pred: np.ndarray, target: np.ndarray):
        pred = pred.flatten()
        target = target.flatten()

        mask = (target >= 0) & (target < 3) & (target != self.ignore_index)
        pv = pred[mask]
        tv = target[mask]

        indices = 3 * tv + pv
        counts = np.bincount(indices, minlength=9)
        self.cm += counts.reshape((3, 3))

    def compute(self) -> Dict[str, float]:
        tp = np.diag(self.cm)
        fp = self.cm.sum(axis=0) - tp
        fn = self.cm.sum(axis=1) - tp

        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
        f1_denom = precision + recall
        f1 = np.divide(2 * precision * recall, f1_denom, out=np.zeros_like(precision), where=f1_denom != 0)

        total = self.cm.sum()
        accuracy = float(tp.sum() / total) if total > 0 else 0.0

        results = {
            "Traversability_Accuracy": accuracy,
            "Traversable_Precision": float(precision[0]),
            "Traversable_Recall": float(recall[0]),
            "Traversable_F1": float(f1[0]),
            "NonTraversable_F1": float(f1[1]),
            "Uncertain_F1": float(f1[2]),
            "Mean_Traversability_F1": float(np.mean(f1))
        }
        return results
