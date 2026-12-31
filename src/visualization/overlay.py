"""
OpenCV Visualization Engine for Off-Road Autonomous Robotics.
Generates alpha-blended overlays, traversability affordance maps, and uncertainty heatmaps.
"""

from typing import Tuple, Optional
import numpy as np
import cv2

from src.data.class_mapping import (
    colorize_semantic_mask,
    colorize_traversability_mask,
    TRAVERSABILITY_CLASSES,
    TRAVERSABILITY_COLOR_MAP
)


def create_alpha_overlay(
    image: np.ndarray,
    color_mask: np.ndarray,
    alpha: float = 0.55
) -> np.ndarray:
    """
    Blends a colored mask over an RGB background image.
    Args:
        image: (H, W, 3) uint8 image.
        color_mask: (H, W, 3) uint8 colorized mask.
        alpha: Transparency weight of overlay (0.0 = original, 1.0 = solid color).
    Returns:
        blended: (H, W, 3) uint8 image.
    """
    return cv2.addWeighted(color_mask, alpha, image, 1.0 - alpha, 0)


def create_uncertainty_heatmap(uncertainty_map: np.ndarray) -> np.ndarray:
    """
    Converts a normalized [0, 1] uncertainty / risk float array into a Jet heatmap.
    Args:
        uncertainty_map: (H, W) float array with values between 0.0 and 1.0.
    Returns:
        heatmap_rgb: (H, W, 3) uint8 color heatmap.
    """
    u_uint8 = np.clip(uncertainty_map * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(u_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap_rgb


def create_dashboard_panel(
    image_rgb: np.ndarray,
    semantic_mask: np.ndarray,
    traversability_mask: np.ndarray,
    uncertainty_map: Optional[np.ndarray] = None,
    title: str = "Self-Supervised Off-Road Scene Understanding"
) -> np.ndarray:
    """
    Constructs a 2x2 multi-panel robotics telemetry dashboard:
    [ Top-Left: Original RGB ]         [ Top-Right: Semantic Segmentation ]
    [ Bottom-Left: Traversability Map ] [ Bottom-Right: Uncertainty / Risk Heatmap ]
    """
    h, w, _ = image_rgb.shape

    # Colorize masks
    sem_color = colorize_semantic_mask(semantic_mask)
    sem_overlay = create_alpha_overlay(image_rgb, sem_color, alpha=0.5)

    trav_color = colorize_traversability_mask(traversability_mask)
    trav_overlay = create_alpha_overlay(image_rgb, trav_color, alpha=0.55)

    if uncertainty_map is not None:
        unc_heatmap = create_uncertainty_heatmap(uncertainty_map)
        unc_panel = create_alpha_overlay(image_rgb, unc_heatmap, alpha=0.6)
    else:
        unc_panel = trav_color

    # Add text labels on panels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image_rgb, "1. Camera Input", (20, 35), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(sem_overlay, "2. Semantic Segmentation", (20, 35), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(trav_overlay, "3. Traversability Affordance", (20, 35), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(unc_panel, "4. Predictive Uncertainty / Risk", (20, 35), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    # Stitch panels into 2x2 grid
    top_row = np.hstack([image_rgb, sem_overlay])
    bottom_row = np.hstack([trav_overlay, unc_panel])
    dashboard = np.vstack([top_row, bottom_row])

    return dashboard
