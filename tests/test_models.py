"""
Unit tests for model architectures, forward passes, and evaluation metrics.
"""

import numpy as np
import torch
import pytest

from src.models.dinov2_extractor import SurrogateViT, DINOv2FeatureExtractor
from src.models.decoders import LinearDecoder, MLPDecoder, DINOv2Segmentor
from src.models.traversability_head import MultiTaskTraversabilityHead, compute_predictive_entropy
from src.evaluation.metrics import SegmentationMetrics, TraversabilityMetrics


def test_surrogate_vit_forward():
    vit = SurrogateViT(embed_dim=384, patch_size=14)
    dummy_input = torch.randn(2, 3, 112, 112) # 112 / 14 = 8 patches
    out = vit.forward_features(dummy_input)
    assert "x_norm_patchtokens" in out
    tokens = out["x_norm_patchtokens"]
    assert tokens.shape == (2, 8 * 8, 384)


def test_linear_and_mlp_decoders():
    b, c, h, w = 2, 384, 8, 8
    target_size = (112, 112)
    features = torch.randn(b, c, h, w)

    linear_dec = LinearDecoder(in_channels=384, num_classes=20)
    out_linear = linear_dec(features, target_size=target_size)
    assert out_linear.shape == (2, 20, 112, 112)

    mlp_dec = MLPDecoder(in_channels=384, hidden_dim=128, num_classes=20)
    out_mlp = mlp_dec(features, target_size=target_size)
    assert out_mlp.shape == (2, 20, 112, 112)


def test_multitask_head_and_entropy():
    features = torch.randn(2, 384, 8, 8)
    head = MultiTaskTraversabilityHead(in_channels=384, hidden_dim=64)
    outputs = head(features, target_size=(112, 112))

    assert "semantic_logits" in outputs
    assert "traversability_logits" in outputs
    assert "uncertainty" in outputs
    assert outputs["semantic_logits"].shape == (2, 20, 112, 112)
    assert outputs["traversability_logits"].shape == (2, 3, 112, 112)
    assert outputs["uncertainty"].shape == (2, 112, 112)
    assert torch.all(outputs["uncertainty"] >= 0.0)
    assert torch.all(outputs["uncertainty"] <= 1.0001)


def test_metrics_computation():
    seg_m = SegmentationMetrics(num_classes=4, class_names=["c0", "c1", "c2", "c3"], ignore_index=255)
    pred = np.array([[0, 1], [2, 3]])
    target = np.array([[0, 1], [2, 3]])
    seg_m.update(pred, target)
    res = seg_m.compute()
    assert res["mIoU"] == 1.0
    assert res["Pixel_Accuracy"] == 1.0

    trav_m = TraversabilityMetrics(ignore_index=255)
    trav_pred = np.array([[0, 1], [2, 0]])
    trav_target = np.array([[0, 1], [2, 1]])
    trav_m.update(trav_pred, trav_target)
    trav_res = trav_m.compute()
    assert trav_res["Traversability_Accuracy"] == 0.75
