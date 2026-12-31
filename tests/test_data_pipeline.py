"""
Unit tests for RELLIS-3D dataset, class mapping, traversability projection, and split generation.
"""

import os
import shutil
import tempfile
import numpy as np
import torch
import pytest

from src.data.class_mapping import (
    semantic_to_traversability,
    colorize_semantic_mask,
    colorize_traversability_mask,
    rgb_to_semantic_mask,
    NUM_SEMANTIC_CLASSES,
    NUM_TRAVERSABILITY_CLASSES,
    IGNORE_INDEX
)
from src.data.rellis3d_dataset import Rellis3DDataset
from src.data.split_generator import generate_data_efficiency_splits


def test_semantic_to_traversability():
    # Test array with dirt (1 -> 0), tree (3 -> 1), mud (18 -> 2), void (0 -> 255)
    sem_array = np.array([[1, 3], [18, 0]], dtype=np.int64)
    trav_array = semantic_to_traversability(sem_array)

    assert trav_array[0, 0] == 0, "Dirt must map to Traversable (0)"
    assert trav_array[0, 1] == 1, "Tree must map to Non-traversable (1)"
    assert trav_array[1, 0] == 2, "Mud must map to Uncertain/Risk (2)"
    assert trav_array[1, 1] == IGNORE_INDEX, "Void must map to Ignore Index (255)"

    # Test tensor
    sem_tensor = torch.from_numpy(sem_array)
    trav_tensor = semantic_to_traversability(sem_tensor)
    assert trav_tensor[0, 0].item() == 0
    assert trav_tensor[0, 1].item() == 1
    assert trav_tensor[1, 0].item() == 2
    assert trav_tensor[1, 1].item() == IGNORE_INDEX


def test_colorization():
    sem_mask = np.zeros((32, 32), dtype=np.int64)
    sem_mask[0:16, :] = 1 # dirt
    sem_mask[16:, :] = 3  # tree

    rgb_vis = colorize_semantic_mask(sem_mask)
    assert rgb_vis.shape == (32, 32, 3)
    assert rgb_vis.dtype == np.uint8

    trav_mask = semantic_to_traversability(sem_mask)
    trav_vis = colorize_traversability_mask(trav_mask)
    assert trav_vis.shape == (32, 32, 3)
    assert trav_vis.dtype == np.uint8


def test_synthetic_dataset_and_splits():
    temp_dir = tempfile.mkdtemp()
    splits_dir = tempfile.mkdtemp()
    try:
        data_root = Rellis3DDataset.create_synthetic_dataset(temp_dir, num_samples=10, image_size=(160, 90))
        dataset = Rellis3DDataset(root_dir=data_root, target_size=(112, 112), is_training=False)

        assert len(dataset) == 10
        sample = dataset[0]
        assert "image" in sample
        assert "semantic_mask" in sample
        assert "traversability_mask" in sample
        assert sample["image"].shape == (3, 112, 112)
        assert sample["semantic_mask"].shape == (112, 112)
        assert sample["traversability_mask"].shape == (112, 112)

        # Test split generator
        splits = generate_data_efficiency_splits(dataset_root=data_root, output_dir=splits_dir)
        assert "train_100" in splits
        assert "train_025" in splits
        assert "train_010" in splits
        assert "train_005" in splits
        assert "test" in splits
        assert os.path.exists(splits["test"])
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        shutil.rmtree(splits_dir, ignore_errors=True)
