"""
DINOv2 Self-Supervised Visual Feature Extractor.
Extracts dense patch tokens from DINOv2 ViT models (e.g. ViT-S/14, ViT-B/14)
and reshapes them into 2D spatial feature representations for dense prediction.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2FeatureExtractor(nn.Module):
    """
    Wraps Meta's DINOv2 Vision Transformer for dense semantic segmentation.
    Supports ViT-S/14 (D=384) and ViT-B/14 (D=768).
    """
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        freeze_backbone: bool = True,
        patch_size: int = 14
    ):
        super().__init__()
        self.model_name = model_name
        self.freeze_backbone = freeze_backbone
        self.patch_size = patch_size

        # Load backbone via torch.hub with fallback
        self.backbone = self._load_backbone(model_name)
        self.embed_dim = self.backbone.embed_dim

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def _load_backbone(self, model_name: str) -> nn.Module:
        """Loads DINOv2 model from torch.hub or creates an architecture fallback."""
        try:
            model = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True, verbose=False)
            return model
        except Exception as e:
            print(f"[Warning] Could not load '{model_name}' from torch.hub ({e}). Creating modular ViT surrogate.")
            # Fallback ViT module with matching interface for offline testing
            embed_dim = 384 if "vits" in model_name else 768
            return SurrogateViT(embed_dim=embed_dim, patch_size=self.patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: RGB tensor of shape (B, 3, H, W). H and W should be divisible by patch_size (14).
        Returns:
            features: Spatial feature map of shape (B, embed_dim, H // 14, W // 14).
        """
        b, c, h, w = x.shape
        pad_h = (self.patch_size - (h % self.patch_size)) % self.patch_size
        pad_w = (self.patch_size - (w % self.patch_size)) % self.patch_size

        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            h, w = x.shape[2], x.shape[3]

        grid_h = h // self.patch_size
        grid_w = w // self.patch_size

        if self.freeze_backbone:
            with torch.no_grad():
                features_dict = self.backbone.forward_features(x)
                # DINOv2 forward_features returns dict with 'x_norm_patchtokens'
                if isinstance(features_dict, dict) and "x_norm_patchtokens" in features_dict:
                    patch_tokens = features_dict["x_norm_patchtokens"]
                elif hasattr(self.backbone, "get_intermediate_layers"):
                    layers = self.backbone.get_intermediate_layers(x, n=1, return_class_token=False)
                    patch_tokens = layers[0]
                else:
                    patch_tokens = features_dict
        else:
            features_dict = self.backbone.forward_features(x)
            if isinstance(features_dict, dict) and "x_norm_patchtokens" in features_dict:
                patch_tokens = features_dict["x_norm_patchtokens"]
            elif hasattr(self.backbone, "get_intermediate_layers"):
                layers = self.backbone.get_intermediate_layers(x, n=1, return_class_token=False)
                patch_tokens = layers[0]
            else:
                patch_tokens = features_dict

        # Reshape patch tokens (B, grid_h * grid_w, D) -> (B, D, grid_h, grid_w)
        patch_tokens = patch_tokens.permute(0, 2, 1).reshape(b, self.embed_dim, grid_h, grid_w)
        return patch_tokens


class SurrogateViT(nn.Module):
    """
    Offline/Fallback surrogate Vision Transformer maintaining identical forward_features interface.
    Used for unit testing and CPU validation when downloading weights is offline.
    """
    def __init__(self, embed_dim: int = 384, patch_size: int = 14):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_features(self, x: torch.Tensor) -> dict:
        b, c, h, w = x.shape
        x_proj = self.proj(x) # (B, D, H/14, W/14)
        gh, gw = x_proj.shape[2], x_proj.shape[3]
        tokens = x_proj.flatten(2).permute(0, 2, 1) # (B, gh*gw, D)
        tokens = self.norm(tokens)
        return {"x_norm_patchtokens": tokens}
