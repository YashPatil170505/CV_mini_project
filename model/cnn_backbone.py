"""
model/cnn_backbone.py

ResNet18-based CNN Backbone for Number Plate Feature Extraction.

WHY ResNet18?
  - Pretrained on ImageNet → already knows edges, shapes, textures
  - Residual (skip) connections prevent vanishing gradients
  - Much better feature quality than a custom CNN trained from scratch
  - Output is a strong 28-step sequence for the CTC Transformer
"""

import torch
import torch.nn as nn
from torchvision import models


class ResNet18Backbone(nn.Module):
    """
    ResNet18 feature extractor adapted for license plate OCR.

    Input:  (B, 3, 64, 224)   — normalized plate images
    Output: (B, 28, 512)      — 28 time-steps, each a 512-dim feature vector

    Architecture:
      ResNet18 (pretrained, ImageNet) → strip final FC & AvgPool
      → AdaptiveAvgPool to (2, 28)
      → reshape to (B, 28, 512*2)
      → Linear projection → (B, 28, 512)
    """

    def __init__(self, feature_dim=512, pretrained=True):
        super().__init__()

        # Load pretrained ResNet18
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

        # Remove the final AvgPool + FC layers (we don't need classification)
        # Keep: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4
        self.feature_extractor = nn.Sequential(
            resnet.conv1,     # 3 → 64
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,   # /2
            resnet.layer1,    # 64
            resnet.layer2,    # 128, /2
            resnet.layer3,    # 256, /2
            resnet.layer4,    # 512, /2
        )

        # After ResNet layers on (64, 224) input:
        # Height: 64/32 = 2, Width: 224/32 = 7  → too narrow
        # We use AdaptiveAvgPool to stretch width to 28 time-steps
        self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 28))

        # Project (512*2) → feature_dim
        self.projection = nn.Sequential(
            nn.Linear(512 * 2, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.GELU(),
        )

        self.feature_dim = feature_dim

    def forward(self, x):
        """
        x:      (B, 3, 64, 224)
        return: (B, 28, feature_dim)
        """
        feat = self.feature_extractor(x)      # (B, 512, H, W)
        feat = self.adaptive_pool(feat)        # (B, 512, 2, 28)

        B, C, H, W = feat.shape
        feat = feat.permute(0, 3, 1, 2)       # (B, 28, 512, 2)
        feat = feat.reshape(B, W, C * H)       # (B, 28, 1024)

        feat = self.projection(feat)           # (B, 28, 512)
        return feat


# ── Backward compatibility alias ──────────────────────────────────────────────
# The rest of the code uses CNNBackbone, so we keep the name
CNNBackbone = ResNet18Backbone


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = ResNet18Backbone(feature_dim=512, pretrained=False)
    x = torch.randn(2, 3, 64, 224)
    out = model(x)
    print(f"ResNet18 Backbone output: {out.shape}")
    # Expected: torch.Size([2, 28, 512])
