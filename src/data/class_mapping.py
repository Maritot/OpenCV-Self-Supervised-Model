"""
RELLIS-3D Semantic Classes and Traversability Affordance Mappings.
Provides lookup tables, color palettes, and tensor/numpy conversion functions.
"""

from typing import Dict, Tuple, List, Union
import numpy as np
import torch

# RELLIS-3D standard 20 classes
RELLIS3D_CLASSES: List[str] = [
    "void",         # 0
    "dirt",         # 1
    "grass",        # 2
    "tree",         # 3
    "pole",         # 4
    "water",        # 5
    "sky",          # 6
    "vehicle",      # 7
    "object",       # 8
    "asphalt",      # 9
    "building",     # 10
    "log",          # 11
    "person",       # 12
    "fence",        # 13
    "bush",         # 14
    "concrete",     # 15
    "barrier",      # 16
    "puddle",       # 17
    "mud",          # 18
    "rubble"        # 19
]

NUM_SEMANTIC_CLASSES = len(RELLIS3D_CLASSES)

# RGB Color palette for RELLIS-3D 20 classes
RELLIS3D_COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (0, 0, 0),         # void (unlabeled)
    1: (108, 64, 20),     # dirt
    2: (0, 102, 0),       # grass
    3: (0, 255, 0),       # tree
    4: (153, 153, 153),   # pole
    5: (0, 0, 255),       # water
    6: (70, 130, 180),    # sky
    7: (0, 0, 142),       # vehicle
    8: (220, 20, 60),     # object
    9: (128, 64, 128),    # asphalt
    10: (70, 70, 70),     # building
    11: (150, 100, 100),  # log
    12: (255, 0, 0),      # person
    13: (64, 64, 64),     # fence
    14: (107, 142, 35),   # bush
    15: (190, 153, 153),  # concrete
    16: (250, 170, 30),   # barrier
    17: (100, 149, 237),  # puddle
    18: (139, 69, 19),    # mud
    19: (178, 34, 34)     # rubble
}

# Reverse color lookup for parsing colored masks
COLOR_TO_CLASS_MAP: Dict[Tuple[int, int, int], int] = {
    color: cid for cid, color in RELLIS3D_COLOR_MAP.items()
}

# Traversability Affordance Definitions:
# 0: Traversable (safe, low resistance)
# 1: Non-Traversable / Obstacle (collision risk or impassable)
# 2: Uncertain / Risk (water, mud, deep puddle, thick bush - risk of immobilization)
# 255: Ignore / Void
TRAVERSABILITY_CLASSES: List[str] = [
    "Traversable",       # 0
    "Non-Traversable",   # 1
    "Uncertain_Risk"     # 2
]

NUM_TRAVERSABILITY_CLASSES = 3
IGNORE_INDEX = 255

CLASS_TO_TRAVERSABILITY: Dict[int, int] = {
    0: IGNORE_INDEX,     # void -> ignore
    1: 0,                # dirt -> traversable
    2: 0,                # grass -> traversable
    3: 1,                # tree -> non-traversable
    4: 1,                # pole -> non-traversable
    5: 2,                # water -> uncertain/risk
    6: 1,                # sky -> non-traversable (unreachable)
    7: 1,                # vehicle -> non-traversable
    8: 1,                # object -> non-traversable
    9: 0,                # asphalt -> traversable
    10: 1,               # building -> non-traversable
    11: 1,               # log -> non-traversable
    12: 1,               # person -> non-traversable
    13: 1,               # fence -> non-traversable
    14: 2,               # bush -> uncertain/risk
    15: 0,               # concrete -> traversable
    16: 1,               # barrier -> non-traversable
    17: 2,               # puddle -> uncertain/risk
    18: 2,               # mud -> uncertain/risk
    19: 1                # rubble -> non-traversable
}

# Visualization colors for Traversability
# 0 (Traversable): Vibrant Emerald Green
# 1 (Non-traversable): Coral Red
# 2 (Uncertain/Risk): Amber / Golden Yellow
TRAVERSABILITY_COLOR_MAP: Dict[int, Tuple[int, int, int]] = {
    0: (46, 204, 113),   # Green
    1: (231, 76, 60),    # Red
    2: (241, 196, 15),   # Yellow
    IGNORE_INDEX: (40, 40, 40) # Dark Charcoal
}


def semantic_to_traversability(
    semantic_mask: Union[np.ndarray, torch.Tensor]
) -> Union[np.ndarray, torch.Tensor]:
    """
    Projects dense semantic class predictions or labels into traversability affordances.
    Args:
        semantic_mask: Shape (H, W) or (B, H, W) containing class IDs [0..19].
    Returns:
        traversability_mask: Shape (H, W) or (B, H, W) with {0: Traversable, 1: Non-Traversable, 2: Risk, 255: Ignore}.
    """
    if isinstance(semantic_mask, torch.Tensor):
        trav_mask = torch.full_like(semantic_mask, fill_value=IGNORE_INDEX, dtype=torch.long)
        for class_id, trav_id in CLASS_TO_TRAVERSABILITY.items():
            trav_mask[semantic_mask == class_id] = trav_id
        return trav_mask
    else:
        trav_mask = np.full(semantic_mask.shape, fill_value=IGNORE_INDEX, dtype=np.int64)
        for class_id, trav_id in CLASS_TO_TRAVERSABILITY.items():
            trav_mask[semantic_mask == class_id] = trav_id
        return trav_mask


def colorize_semantic_mask(semantic_mask: np.ndarray) -> np.ndarray:
    """
    Maps 2D semantic class IDs to a 3-channel RGB image for visualization.
    Args:
        semantic_mask: (H, W) numpy array of class IDs.
    Returns:
        rgb_vis: (H, W, 3) uint8 RGB image.
    """
    h, w = semantic_mask.shape
    rgb_vis = np.zeros((h, w, 3), dtype=np.uint8)
    for cid, color in RELLIS3D_COLOR_MAP.items():
        rgb_vis[semantic_mask == cid] = color
    return rgb_vis


def colorize_traversability_mask(trav_mask: np.ndarray) -> np.ndarray:
    """
    Maps 2D traversability labels to a 3-channel RGB image for visualization.
    Args:
        trav_mask: (H, W) numpy array of traversability IDs {0, 1, 2, 255}.
    Returns:
        rgb_vis: (H, W, 3) uint8 RGB image.
    """
    h, w = trav_mask.shape
    rgb_vis = np.zeros((h, w, 3), dtype=np.uint8)
    for tid, color in TRAVERSABILITY_COLOR_MAP.items():
        rgb_vis[trav_mask == tid] = color
    return rgb_vis


def rgb_to_semantic_mask(rgb_mask: np.ndarray) -> np.ndarray:
    """
    Converts an RGB color-coded ground-truth mask to a 2D class-ID index mask.
    Args:
        rgb_mask: (H, W, 3) uint8 RGB image.
    Returns:
        mask_2d: (H, W) int64 mask with class indices.
    """
    h, w, _ = rgb_mask.shape
    mask_2d = np.zeros((h, w), dtype=np.int64)
    for color, cid in COLOR_TO_CLASS_MAP.items():
        matches = np.all(rgb_mask == np.array(color, dtype=np.uint8), axis=-1)
        mask_2d[matches] = cid
    return mask_2d
