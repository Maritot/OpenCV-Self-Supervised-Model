"""
Interactive Robotics Vision Visualizer.
Runs inference on test frames, produces traversability affordances and risk/entropy maps,
and outputs a multi-panel telemetry dashboard image using OpenCV.
"""

import os
import sys
from pathlib import Path

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import cv2
import torch
from PIL import Image

from src.data.transforms import SegmentationTransform
from src.data.class_mapping import semantic_to_traversability
from src.models.decoders import DINOv2Segmentor
from src.models.traversability_head import compute_predictive_entropy
from src.visualization.overlay import create_dashboard_panel


def run_visualizer_demo(
    image_path: str,
    checkpoint_path: str = "runs/exp_dinov2_100pct/best_model.pth",
    output_path: str = "runs/demo_dashboard.png",
    device: str = "cpu"
):
    print(f"[*] Loading model checkpoint from: {checkpoint_path}")
    model = DINOv2Segmentor(model_name="dinov2_vits14", num_classes=20, decoder_type="mlp", freeze_backbone=True)
    if Path(checkpoint_path).exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Load and preprocess input image
    image_pil = Image.open(image_path).convert("RGB")
    transform = SegmentationTransform(target_size=(448, 448), is_training=False)
    image_tensor, _ = transform(image_pil)
    image_tensor = image_tensor.unsqueeze(0).to(device) # (1, 3, H, W)

    with torch.no_grad():
        logits = model(image_tensor)
        preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        entropy = compute_predictive_entropy(logits).squeeze(0).cpu().numpy()

    # Compute traversability mask
    trav_mask = semantic_to_traversability(preds)

    # Convert original resized image for OpenCV blending
    img_cv = cv2.resize(np.array(image_pil), (448, 448))

    # Generate 2x2 dashboard panel
    dashboard = create_dashboard_panel(
        image_rgb=img_cv,
        semantic_mask=preds,
        traversability_mask=trav_mask,
        uncertainty_map=entropy,
        title="DINOv2 Self-Supervised Traversability"
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(dashboard, cv2.COLOR_RGB2BGR))
    print(f"[SUCCESS] Telemetry dashboard generated and saved to: {output_path}")


if __name__ == "__main__":
    test_img = "data/rellis3d/00000/pylon_camera_node/00000.jpg"
    if Path(test_img).exists():
        run_visualizer_demo(image_path=test_img)
    else:
        print("[!] No sample image found at test path.")
