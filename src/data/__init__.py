"""Data engineering and dataset loaders for RELLIS-3D off-road vision."""

from src.data.class_mapping import (
    RELLIS3D_CLASSES,
    RELLIS3D_COLOR_MAP,
    COLOR_TO_CLASS_MAP,
    TRAVERSABILITY_CLASSES,
    TRAVERSABILITY_COLOR_MAP,
    CLASS_TO_TRAVERSABILITY,
    NUM_SEMANTIC_CLASSES,
    NUM_TRAVERSABILITY_CLASSES,
    IGNORE_INDEX,
    semantic_to_traversability,
    colorize_semantic_mask,
    colorize_traversability_mask,
    rgb_to_semantic_mask
)
from src.data.transforms import SegmentationTransform
from src.data.rellis3d_dataset import Rellis3DDataset
from src.data.split_generator import generate_data_efficiency_splits

__all__ = [
    "RELLIS3D_CLASSES",
    "RELLIS3D_COLOR_MAP",
    "COLOR_TO_CLASS_MAP",
    "TRAVERSABILITY_CLASSES",
    "TRAVERSABILITY_COLOR_MAP",
    "CLASS_TO_TRAVERSABILITY",
    "NUM_SEMANTIC_CLASSES",
    "NUM_TRAVERSABILITY_CLASSES",
    "IGNORE_INDEX",
    "semantic_to_traversability",
    "colorize_semantic_mask",
    "colorize_traversability_mask",
    "rgb_to_semantic_mask",
    "SegmentationTransform",
    "Rellis3DDataset",
    "generate_data_efficiency_splits"
]
