"""
Supervised Baseline: DeepLabV3+ with ResNet-50 backbone.
Standard benchmark for semantic segmentation in autonomous driving and off-road robotics.
"""

from typing import Optional
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.models.segmentation.deeplabv3 import DeepLabHead


class SupervisedDeepLabV3(nn.Module):
    """
    Supervised DeepLabV3 model with ResNet-50 backbone.
    Can be initialized with ImageNet-1k pretrained weights or trained from scratch.
    """
    def __init__(
        self,
        num_classes: int = 20,
        pretrained: bool = True
    ):
        super().__init__()
        weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
        self.model = deeplabv3_resnet50(weights=weights)

        # Replace classification head to match target classes (e.g. 20 for RELLIS-3D)
        in_channels = 2048 # ResNet50 layer4 output
        self.model.classifier = DeepLabHead(in_channels, num_classes)

        # Remove auxiliary classifier to save memory and match inference speed
        self.model.aux_classifier = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: RGB tensor (B, 3, H, W)
        Returns:
            logits: (B, num_classes, H, W)
        """
        output = self.model(x)
        return output["out"]
