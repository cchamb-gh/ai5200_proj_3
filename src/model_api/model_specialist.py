import torch
import torch.nn as nn
import torch.nn.functional as F


class Model4(nn.Module):
    """CNN specialist for per-pixel land-cover classification from multi-band patches.
    
    Created in Torch Canvas. See diagram here:
    https://www.jessetnroberts.com/torch-canvas/#zip=xVbRjps6EP0VNE-9lXcFNiGEhz70vf2BahUZ7AQnYBMDSXZX-ffKJAt2vM1uFak3L0SGw5w5zJyZV5C05pDBD8V4FQOC9rnOVdVC9gocshQBWwoJGcYYwQqyBQIFWRQiEHJZlFRKbh6O5ghy2nLrKIkRyL5eFhVtW94O0CI6nxf4ciWXawxZhKCMIItwiqDEkC1OCKRiBvnrFQSDDCTh6T6pAUH33BjWQjZ9BwiOkEVx9BgjeIYsCUMEDdW0HrK4JHg0uZV0gHEUWOxRQFBAzEtFV5nbcDqht4g4KV8aNkUslNxfB5zhxA5o5HLUQaD6zmAjQLCFDEywttOCmTeaw4ayy79c0BayFa1ajqDTVLaNajkbjy7Z2GwR7Km-ps06nKuJNi08mcg8tVmvDOtWVD0gYKKGDB6iD6OsCV6L2-KQMPbEGYS4aIL_nSYibbbNTU2iWXK3JrU-bNa3NUmxLwmeJCH_ThK1WRf9TUkekvsl6es0PE5RVN-NbUvm8SMOrd_svaq5pKMG1HttSmZ1y_IphFS6vs4knjmyb4U00O-0K8qfSteYjSkN9bnWqm_awQK5uZrcPikrmYtmfbjNJv0sF3Inl1T3enubCybhZ9ngO9mUTUE3ExvNz558qxauKrChXce1KUMeFEEZHIKHbwEPvgz__zMtI174GyvVfYrVZraeWyZfCcmpvkkq9TuYfCVfydjFpdemQgpzg_EV7StTyOZgSfX6TOuFa7U8Azrd8zN4eQENGfC_k3on2538q6Su6mBIq5y8usT_d0p6m-rdO3b1p4-E77Uu0h5qrqeITKtGfeBdV0OkgSx8xB_l-ISAs7W97HA83--0ma4rrWp3-1HOatIo3UEWjqw5SeJjNbOQ0xajHLf0kQvdJM92zNFYlbNX-Eja7hZHO-a4gihnV_CRua5JYyPHtUI5DuYjizTJtc12NDvlTHwfyQ5Jh-2Y43KgnCnuI3lV7g42chz4yvF-H7kK9VbabMcxoZxh7CPFkUkbOc1t5biqj9yGjDnfczRg5Tifj-w2UcFs5GiSyulFH9knh42t0NS2yukpH7nPuXixkWP7KcfSfORhQZvERo7up5wV5A35NI2xX08I8koVW9OuJwT8eH7o9XT6DQ
    
    """

    def __init__(self, in_channels=17, num_classes=9, dropout=0.2, base_channels=64, patch_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, base_channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(base_channels)
        self.conv2 = nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(base_channels)
        self.conv3 = nn.Conv2d(base_channels, base_channels, 3, padding=1, bias=False)
        self.norm3 = nn.BatchNorm2d(base_channels)
        self.fc1 = nn.Linear(base_channels * patch_size * patch_size, 128, bias=False)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, num_classes, bias=False)

    def forward(self, x):
        h = self.conv1(x)  # (e, 64, 3, 3)
        a = F.silu(self.norm1(h))  # (e, 64, 3, 3)
        h = self.conv2(a)  # (e, 64, 3, 3)
        a = F.silu(self.norm2(h))  # (e, 64, 3, 3)
        h = self.conv3(a)  # (e, 64, 3, 3)
        x = F.silu(self.norm3(h)).flatten(1)  # (e, 576)
        a = F.silu(self.fc1(x))  # (e, 128)
        h = self.drop(a)  # (e, 128)
        return self.fc2(h)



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




#########################################################################################################
## Below here are early attempts and experiments. Some I wrote. Some I found online or adapted from
## CNNs I saw in Torch Canvas. These aren't used in the final project submission, but I'm keeping them
## around for reference and posterity.
## --Clay
#########################################################################################################

## Function signatures
# nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True)
# nn.Linear(in_features, out_features, bias=True)
# nn.GroupNorm(num_groups, num_channels)
# nn.BatchNorm(num_features)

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


