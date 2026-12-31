"""
PyTorch Dataset implementation for the RELLIS-3D Off-Road Autonomous Robotics Benchmark.
Handles RGB camera frames, dense semantic masks, and derived traversability labels.
Includes automated synthetic sample generation for testing and offline development.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from src.data.class_mapping import (
    semantic_to_traversability,
    rgb_to_semantic_mask,
    NUM_SEMANTIC_CLASSES,
    IGNORE_INDEX
)
from src.data.transforms import SegmentationTransform


class Rellis3DDataset(Dataset):
    """
    RELLIS-3D Dataset Loader.
    Loads paired RGB images and semantic ground truth annotations.
    """
    def __init__(
        self,
        root_dir: str,
        split_file: Optional[str] = None,
        sequence_ids: Optional[List[str]] = None,
        target_size: Tuple[int, int] = (448, 448),
        is_training: bool = True,
        color_masks: bool = False
    ):
        """
        Args:
            root_dir: Root directory containing RELLIS-3D data.
            split_file: Optional path to a text file containing list of image/mask pairs.
            sequence_ids: Optional list of sequences to include (e.g. ['00000', '00001']).
            target_size: (height, width) for model input. Default (448, 448) is divisible by ViT patch 14.
            is_training: True for training augmentations; False for deterministic eval.
            color_masks: True if masks are RGB-colored; False if masks are single-channel class IDs.
        """
        self.root_dir = Path(root_dir)
        self.split_file = split_file
        self.target_size = target_size
        self.is_training = is_training
        self.color_masks = color_masks

        self.transform = SegmentationTransform(
            target_size=target_size,
            is_training=is_training,
            hflip_prob=0.5 if is_training else 0.0,
            color_jitter=is_training
        )

        self.samples: List[Tuple[Path, Path]] = []
        self._load_dataset_index(sequence_ids)

    def _load_dataset_index(self, sequence_ids: Optional[List[str]]):
        """Loads file pairs either from split file or by scanning sequence directories."""
        if self.split_file and os.path.isfile(self.split_file):
            with open(self.split_file, "r") as f:
                lines = [line.strip().split() for line in f if line.strip()]
                for item in lines:
                    if len(item) >= 2:
                        img_path = self.root_dir / item[0]
                        mask_path = self.root_dir / item[1]
                        if img_path.exists() and mask_path.exists():
                            self.samples.append((img_path, mask_path))
            return

        # Scan sequence directories if root_dir exists
        if self.root_dir.exists():
            target_seqs = sequence_ids if sequence_ids else [
                d.name for d in self.root_dir.iterdir() if d.is_dir() and d.name.isdigit()
            ]
            for seq in target_seqs:
                seq_dir = self.root_dir / seq
                img_dir = seq_dir / "pylon_camera_node"
                mask_dir = seq_dir / ("pylon_camera_node_label_color" if self.color_masks else "pylon_camera_node_label_id")

                if img_dir.exists() and mask_dir.exists():
                    img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
                    for img_p in img_files:
                        mask_p = mask_dir / (img_p.stem + ".png")
                        if mask_p.exists():
                            self.samples.append((img_p, mask_p))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path = self.samples[idx]

        # Load RGB image
        image = Image.open(img_path).convert("RGB")

        # Load mask
        mask_raw = Image.open(mask_path)
        if self.color_masks or mask_raw.mode == "RGB":
            mask_np = rgb_to_semantic_mask(np.array(mask_raw))
        else:
            mask_np = np.array(mask_raw, dtype=np.int64)

        # Apply spatial/photometric transformations
        image_tensor, mask_tensor = self.transform(image, mask_np)

        # Generate traversability mask from semantic mask
        trav_tensor = semantic_to_traversability(mask_tensor)

        return {
            "image": image_tensor,
            "semantic_mask": mask_tensor,
            "traversability_mask": trav_tensor,
            "image_path": str(img_path)
        }

    @staticmethod
    def create_synthetic_dataset(
        output_dir: str,
        num_samples: int = 16,
        image_size: Tuple[int, int] = (640, 360)
    ) -> str:
        """
        Creates a miniature synthetic dataset for unit testing, pipeline validation,
        and offline development without requiring full RELLIS-3D download.
        """
        out_path = Path(output_dir)
        seq_dir = out_path / "00000"
        img_dir = seq_dir / "pylon_camera_node"
        mask_dir = seq_dir / "pylon_camera_node_label_id"

        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        w, h = image_size
        for i in range(num_samples):
            # Synthetic off-road scene: sky top, grass middle, dirt trail bottom, tree/rock obstacle
            img_arr = np.zeros((h, w, 3), dtype=np.uint8)
            mask_arr = np.zeros((h, w), dtype=np.uint8)

            # Sky (class 6)
            sky_h = h // 4
            img_arr[:sky_h, :] = [180, 130, 70] # BGR/RGB
            mask_arr[:sky_h, :] = 6

            # Grass (class 2)
            img_arr[sky_h:, :] = [30, 120, 30]
            mask_arr[sky_h:, :] = 2

            # Dirt path in middle (class 1)
            path_w = w // 3
            left = (w - path_w) // 2
            img_arr[sky_h:, left:left+path_w] = [60, 90, 140]
            mask_arr[sky_h:, left:left+path_w] = 1

            # Puddle or mud patch on path (class 17 or 18)
            puddle_y = int(h * 0.7)
            puddle_r = int(h * 0.1)
            img_arr[puddle_y-puddle_r:puddle_y+puddle_r, left+20:left+path_w-20] = [180, 100, 50]
            mask_arr[puddle_y-puddle_r:puddle_y+puddle_r, left+20:left+path_w-20] = 17

            # Add random noise
            noise = np.random.randint(-15, 15, img_arr.shape)
            img_arr = np.clip(img_arr.astype(int) + noise, 0, 255).astype(np.uint8)

            img_file = img_dir / f"{i:05d}.jpg"
            mask_file = mask_dir / f"{i:05d}.png"

            Image.fromarray(img_arr).save(img_file)
            Image.fromarray(mask_arr).save(mask_file)

        return str(out_path)
