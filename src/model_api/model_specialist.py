import torch
import torch.nn as nn
import torch.nn.functional as F



class BasicCNN(nn.Module):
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


## Function signatures
# nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True)
# nn.Linear(in_features, out_features, bias=True)
# nn.GroupNorm(num_groups, num_channels)
# nn.BatchNorm(num_features)

class BareBones(nn.Module):
    def __init__(self, in_channels=17, base_channels=64, num_classes=9, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(base_channels, num_classes)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = self.flatten(x)
        return self.fc(x)
        
        

class Model3(nn.Module):
    def __init__(self, in_channels=17, base_channels=64, num_classes=9, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(base_channels)
        self.conv2 = nn.Conv2d(base_channels, base_channels*2, 3, padding=1, bias=False)
        self.norm1_2 = nn.BatchNorm2d(base_channels*2)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear((base_channels*2)*3*3, num_classes)
 
    def forward(self, x):
        h = self.conv1(x)  # (e, base_channels, 3, 3)
        x = F.relu(self.norm1(h))  # (e, base_channels, 3, 3)
        h = self.conv2(x)  # (e, base_channels*2, 3, 3)
        x = F.relu(self.norm1_2(h))  # (e, base_channels*2, 3, 3)
        x = self.dropout(F.avg_pool2d(x, 1).flatten(1))  # (e, (base_channels*2)*3*3)
        return self.fc(x)

class PreNormConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, 32)
        self.conv1 = nn.Conv2d(32, 32, 3, padding=1)
        self.norm2 = nn.GroupNorm(1, 32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)

    def forward(self, x):
        a = F.relu(self.norm1(x))  # (e, 32, 14, 14)
        h = self.conv1(a)  # (e, 32, 14, 14)
        a = F.relu(self.norm2(h))  # (e, 32, 14, 14)
        h = self.conv2(a)  # (e, 32, 14, 14)
        return x + h


class ResCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 5, padding=2)
        self.block1 = PreNormConvBlock()
        self.block2 = PreNormConvBlock()
        self.block3 = PreNormConvBlock()
        self.norm = nn.GroupNorm(1, 32)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = F.max_pool2d(self.stem(x), 2)  # (e, 32, 14, 14)
        y = F.max_pool2d(self.block1(x), 2)  # (e, 32, 7, 7)
        x = self.block2(y)  # (e, 32, 7, 7)
        x = self.block3(x)  # (e, 32, 7, 7)
        x = F.relu(self.norm(x))  # (e, 32, 7, 7)
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


if __name__ == "__main__":
    model = ResCNN()
    print(sum(p.numel() for p in model.parameters()), "parameters")
    out = model(torch.randn(8, 3, 28, 28))
    print(out.shape)  # expected torch.Size([8, 10])




class Model4(nn.Module):
    def __init__(self, in_channels=17, num_classes=9, dropout=0.2, base_channels=64):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(base_channels)
        self.norm2 = nn.BatchNorm(base_channels * 2)
        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(base_channels, base_channels * 2, 
            kernel_size=3, padding=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base_channels * 2, num_classes)

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = self.flatten(self.pool(x))
        x = self.dropout(x)
        return self.fc(x)

