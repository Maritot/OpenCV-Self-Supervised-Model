"""
Dense prediction decoders for self-supervised feature representations.
Implements Linear Probe, Multi-Layer Perceptron (MLP), and Complete DINOv2 Segmentation Models.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.dinov2_extractor import DINOv2FeatureExtractor


class LinearDecoder(nn.Module):
    """
    Linear Probe Decoder: Evaluates raw linear separability of self-supervised representations.
    Maps feature channels directly to num_classes using a 1x1 convolution.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            features: (B, in_channels, H_feat, W_feat)
            target_size: (H_out, W_out)
        Returns:
            logits: (B, num_classes, H_out, W_out)
        """
        logits = self.classifier(features)
        logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class MLPDecoder(nn.Module):
    """
    Lightweight All-MLP Decoder for dense semantic prediction.
    Applies channel projection, non-linear activation, spatial smoothing, and upsampling.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 256,
        num_classes: int = 20,
        dropout: float = 0.1
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )
        self.classifier = nn.Conv2d(hidden_dim, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        x = self.proj(features)
        logits = self.classifier(x)
        logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class DINOv2Segmentor(nn.Module):
    """
    Complete Self-Supervised Dense Segmentation Model.
    Integrates DINOv2 backbone with a choice of decoder (linear or MLP).
    """
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        num_classes: int = 20,
        decoder_type: str = "mlp",
        freeze_backbone: bool = True
    ):
        super().__init__()
        self.encoder = DINOv2FeatureExtractor(model_name=model_name, freeze_backbone=freeze_backbone)
        in_channels = self.encoder.embed_dim

        if decoder_type == "linear":
            self.decoder = LinearDecoder(in_channels=in_channels, num_classes=num_classes)
        else:
            self.decoder = MLPDecoder(in_channels=in_channels, hidden_dim=256, num_classes=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input RGB tensor (B, 3, H, W)
        Returns:
            logits: Output logits (B, num_classes, H, W)
        """
        target_size = (x.shape[2], x.shape[3])
        features = self.encoder(x)
        logits = self.decoder(features, target_size=target_size)
        return logits
