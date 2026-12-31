"""
Traversability and Risk-Aware Uncertainty Estimation.
Translates semantic features into navigation affordances and predictive entropy heatmaps.
"""

from typing import Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.class_mapping import NUM_TRAVERSABILITY_CLASSES, NUM_SEMANTIC_CLASSES


class MultiTaskTraversabilityHead(nn.Module):
    """
    Multi-task dense head predicting both detailed semantic classes (20)
    and navigation traversability affordances (3: Traversable, Non-traversable, Uncertain).
    """
    def __init__(self, in_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )
        self.semantic_classifier = nn.Conv2d(hidden_dim, NUM_SEMANTIC_CLASSES, kernel_size=1)
        self.traversability_classifier = nn.Conv2d(hidden_dim, NUM_TRAVERSABILITY_CLASSES, kernel_size=1)

    def forward(
        self,
        features: torch.Tensor,
        target_size: Tuple[int, int]
    ) -> Dict[str, torch.Tensor]:
        feat = self.shared(features)

        sem_logits = self.semantic_classifier(feat)
        sem_logits = F.interpolate(sem_logits, size=target_size, mode="bilinear", align_corners=False)

        trav_logits = self.traversability_classifier(feat)
        trav_logits = F.interpolate(trav_logits, size=target_size, mode="bilinear", align_corners=False)

        # Predictive entropy for risk/uncertainty estimation
        uncertainty = compute_predictive_entropy(trav_logits)

        return {
            "semantic_logits": sem_logits,
            "traversability_logits": trav_logits,
            "uncertainty": uncertainty
        }


def compute_predictive_entropy(logits: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Computes Shannon entropy across class probabilities for each pixel.
    High entropy indicates ambiguous / hazardous terrain (e.g. puddles, deep mud, thin vegetation).

    Args:
        logits: (B, C, H, W) tensor
    Returns:
        entropy: (B, H, W) tensor normalized between [0, 1]
    """
    probs = F.softmax(logits, dim=1)
    c = logits.shape[1]
    entropy = -torch.sum(probs * torch.log(probs + eps), dim=1)
    max_entropy = torch.log(torch.tensor(float(c), device=logits.device))
    normalized_entropy = entropy / (max_entropy + eps)
    return normalized_entropy
