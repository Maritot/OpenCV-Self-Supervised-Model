"""
Generates reproducible, sequence-stratified limited-label splits.
Implements the 100%, 25%, 10%, and 5% data-efficiency regimes for RELLIS-3D.
"""

import os
from pathlib import Path
from typing import List, Tuple, Dict
import random


def generate_data_efficiency_splits(
    dataset_root: str,
    output_dir: str = "splits",
    fractions: List[float] = [1.0, 0.25, 0.10, 0.05],
    test_sequence: str = "00003",
    seed: int = 42
) -> Dict[str, str]:
    """
    Scans dataset_root, partitions sequences into Train / Test,
    and creates subsampled split files for data-efficiency experiments.

    Args:
        dataset_root: Path to RELLIS-3D root directory.
        output_dir: Directory where split text files are saved.
        fractions: List of training data fractions to generate.
        test_sequence: Dedicated sequence reserved for final testing.
        seed: Random seed for deterministic reproducibility.

    Returns:
        Dictionary mapping split names to generated file paths.
    """
    random.seed(seed)
    root = Path(dataset_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pairs: List[Tuple[str, str]] = []
    train_pairs: List[Tuple[str, str]] = []
    test_pairs: List[Tuple[str, str]] = []

    # Collect pairs across sequences
    seq_dirs = sorted([d for d in root.iterdir() if d.is_dir() and d.name.isdigit()])
    for seq_d in seq_dirs:
        img_dir = seq_d / "pylon_camera_node"
        mask_dir = seq_d / "pylon_camera_node_label_id"
        if not mask_dir.exists():
            mask_dir = seq_d / "pylon_camera_node_label_color"

        if img_dir.exists() and mask_dir.exists():
            img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
            for img_f in img_files:
                mask_f = mask_dir / (img_f.stem + ".png")
                if mask_f.exists():
                    rel_img = str(img_f.relative_to(root)).replace("\\", "/")
                    rel_mask = str(mask_f.relative_to(root)).replace("\\", "/")
                    pair = (rel_img, rel_mask)
                    all_pairs.append(pair)
                    if seq_d.name == test_sequence:
                        test_pairs.append(pair)
                    else:
                        train_pairs.append(pair)

    # Fallback if only one sequence exists (e.g. synthetic or single test sequence)
    if not test_pairs and all_pairs:
        random.shuffle(all_pairs)
        n_test = max(1, int(len(all_pairs) * 0.2))
        test_pairs = all_pairs[:n_test]
        train_pairs = all_pairs[n_test:]

    # Write test split
    test_path = out_dir / "test.txt"
    with open(test_path, "w") as f:
        for img, mask in test_pairs:
            f.write(f"{img} {mask}\n")

    manifest: Dict[str, str] = {"test": str(test_path)}

    # Shuffle train pairs deterministically
    shuffled_train = list(train_pairs)
    random.shuffle(shuffled_train)
    total_train = len(shuffled_train)

    for frac in fractions:
        frac_pct = int(frac * 100)
        split_name = f"train_{frac_pct:03d}"
        n_samples = max(1, int(total_train * frac))
        subset = shuffled_train[:n_samples]

        split_file = out_dir / f"{split_name}.txt"
        with open(split_file, "w") as f:
            for img, mask in subset:
                f.write(f"{img} {mask}\n")

        manifest[split_name] = str(split_file)
        print(f"Generated split {split_name}: {len(subset)} / {total_train} samples ({frac*100:.1f}%)")

    return manifest
