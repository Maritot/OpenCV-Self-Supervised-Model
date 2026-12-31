"""
Publication-Quality Plotting for Data-Efficiency Benchmarks.
Generates performance degradation curves (100% -> 5%) and per-class retention graphs.
"""

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_label_efficiency_curve(
    results_supervised: Dict[str, float],
    results_ssl: Dict[str, float],
    output_path: str = "label_efficiency_curve.png",
    metric_name: str = "mIoU"
):
    """
    Plots performance degradation across 100%, 25%, 10%, and 5% labeled regimes.
    Args:
        results_supervised: e.g. {"100%": 0.54, "25%": 0.46, "10%": 0.38, "5%": 0.28}
        results_ssl: e.g. {"100%": 0.58, "25%": 0.53, "10%": 0.49, "5%": 0.44}
    """
    fractions = ["100%", "25%", "10%", "5%"]
    x = np.arange(len(fractions))

    sup_vals = [results_supervised.get(k, 0.0) * 100 for k in fractions]
    ssl_vals = [results_ssl.get(k, 0.0) * 100 for k in fractions]

    plt.figure(figsize=(8, 5), dpi=300)
    plt.plot(x, sup_vals, marker='o', linewidth=2.5, markersize=8, color="#E74C3C", label="Supervised Baseline (ResNet-50)")
    plt.plot(x, ssl_vals, marker='s', linewidth=2.5, markersize=8, color="#2ECC71", label="Proposed Self-Supervised (DINOv2)")

    plt.title(f"Label-Efficiency Benchmark: Performance Retention under Limited Labels", fontsize=12, fontweight="bold")
    plt.xlabel("Percentage of Labeled Training Data Available", fontsize=11)
    plt.ylabel(f"{metric_name} (%)", fontsize=11)
    plt.xticks(x, fractions, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()
    print(f"[Visualization] Saved efficiency curve to {output_path}")


def plot_per_class_comparison(
    classes: List[str],
    sup_ious: List[float],
    ssl_ious: List[float],
    title: str = "Per-Class IoU at 5% Labeled Training Regime",
    output_path: str = "per_class_5pct.png"
):
    """
    Bar chart comparing individual terrain classes between Supervised and SSL at extreme low-data.
    """
    x = np.arange(len(classes))
    width = 0.38

    plt.figure(figsize=(14, 6), dpi=300)
    plt.bar(x - width/2, [v * 100 for v in sup_ious], width, label="Supervised (5% Data)", color="#E74C3C")
    plt.bar(x + width/2, [v * 100 for v in ssl_ious], width, label="DINOv2 SSL (5% Data)", color="#2ECC71")

    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Off-Road Semantic Classes", fontsize=11)
    plt.ylabel("IoU (%)", fontsize=11)
    plt.xticks(x, classes, rotation=45, ha="right", fontsize=9)
    plt.legend(frameon=True, fontsize=10)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out)
    plt.close()
    print(f"[Visualization] Saved per-class chart to {output_path}")
