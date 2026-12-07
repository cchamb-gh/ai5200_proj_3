import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class GeneralistPatchCNN(nn.Module):
  """Pretrained CNN generalist adapted for multi-channel Sentinel-2 patches."""

  def __init__(
      self,
      in_channels: int = 17,
      num_classes: int = 9,
      pretrained: bool = True,
      upsample_size: int | None = 64,
  ):
    super().__init__()
    self.upsample_size = upsample_size

    # Map 17 input channels (12 S2 bands + 5 indices) -> 3 channels
    self.channel_adapter = nn.Conv2d(in_channels, 3, kernel_size=1, bias=False)

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    backbone = resnet18(weights=weights)
    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)
    self.backbone = backbone

  def set_backbone_trainable(self, trainable: bool) -> None:
    """Toggle gradients on the pretrained backbone while keeping adapter & head trainable."""
    for name, param in self.backbone.named_parameters():
      if not name.startswith("fc."):
        param.requires_grad = trainable

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x: (B, C, H_p, W_p) -> raw logits: (B, num_classes)
    x = self.channel_adapter(x)
    if self.upsample_size is not None and x.shape[-2:] != (
        self.upsample_size,
        self.upsample_size,
    ):
      x = F.interpolate(
          x,
          size=(self.upsample_size, self.upsample_size),
          mode="bilinear",
          align_corners=False,
      )
    return self.backbone(x)