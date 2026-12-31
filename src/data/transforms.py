"""
Data transformations and augmentations for off-road RGB images and semantic masks.
Preserves pixel-level mask integrity during geometric transformations.
"""

from typing import Tuple, Optional
import random
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SegmentationTransform:
    """
    Joint transformation for an RGB Image and corresponding 2D Semantic Mask.
    Ensures spatial consistency (flips, crops, scales) between image and mask.
    """
    def __init__(
        self,
        target_size: Tuple[int, int] = (448, 448), # (height, width)
        is_training: bool = True,
        hflip_prob: float = 0.5,
        color_jitter: bool = True
    ):
        self.target_size = target_size
        self.is_training = is_training
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter

    def __call__(
        self,
        image: Image.Image,
        mask: Optional[np.ndarray] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            image: PIL Image (RGB)
            mask: Optional (H, W) numpy array of class indices
        Returns:
            image_tensor: (3, H_target, W_target) normalized float32 tensor
            mask_tensor: (H_target, W_target) int64 tensor or None
        """
        # Resize image using bilinear interpolation
        image = TF.resize(image, self.target_size, interpolation=TF.InterpolationMode.BILINEAR)

        if mask is not None:
            # Resize mask using nearest neighbor interpolation to preserve categorical IDs
            mask_pil = Image.fromarray(mask.astype(np.int32))
            mask_pil = TF.resize(mask_pil, self.target_size, interpolation=TF.InterpolationMode.NEAREST)
            mask_arr = np.array(mask_pil, dtype=np.int64)

        # Apply random horizontal flip during training
        if self.is_training and random.random() < self.hflip_prob:
            image = TF.hflip(image)
            if mask is not None:
                mask_arr = np.fliplr(mask_arr).copy()

        # Photometric augmentations on RGB only
        if self.is_training and self.color_jitter:
            if random.random() < 0.5:
                brightness = random.uniform(0.8, 1.2)
                image = TF.adjust_brightness(image, brightness)
            if random.random() < 0.5:
                contrast = random.uniform(0.8, 1.2)
                image = TF.adjust_contrast(image, contrast)

        # Convert image to tensor and normalize with ImageNet stats
        image_tensor = TF.to_tensor(image) # scales to [0.0, 1.0]
        image_tensor = TF.normalize(image_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        mask_tensor = torch.from_numpy(mask_arr).long() if mask is not None else None

        return image_tensor, mask_tensor
