import torch
import torch.nn as nn


class PixelPatchCNN(nn.Module):
  """Compact 2D CNN specialist for per-pixel land-cover classification from multi-band patches."""

  def __init__(
      self, in_channels=17, num_classes=9, dropout=0.2, base_channels=64
  ):
    super().__init__()
    # Two 3x3 conv blocks capture local spatial texture + cross-band spectral combinations
    self.features = nn.Sequential(
        nn.Conv2d(
            in_channels, base_channels, kernel_size=3, padding=1, bias=False
        ),
        nn.BatchNorm2d(base_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(
            base_channels,
            base_channels * 2,
            kernel_size=3,
            padding=1,
            bias=False,
        ),
        nn.BatchNorm2d(base_channels * 2),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(base_channels * 2, num_classes),
    )

  def forward(self, x):
    # x shape: (batch_size, 17, patch_size, patch_size)
    feat = self.features(x)
    return self.classifier(feat)