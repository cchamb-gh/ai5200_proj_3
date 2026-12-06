import torch
import torch.nn as nn

class PixelPatchCNN(nn.Module):

  def __init__(self, in_channels=17, num_classes=9):
    super().__init__()
    self.features = nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1)),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes)
    )

  def forward(self, x):
    # x shape: (batch_size, 17, 3, 3)
    feat = self.features(x)
    return self.classifier(feat)