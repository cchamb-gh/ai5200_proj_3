import torch
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window


class FastPatchDataset(Dataset):

  def __init__(self, norm_img, labels, coords, patch_size=3):
    self.norm_img = norm_img
    self.labels = labels
    self.coords = coords
    self.patch_size = patch_size

  def __len__(self):
    return len(self.coords)

  def __getitem__(self, idx):
    r, c = int(self.coords[idx, 0]), int(self.coords[idx, 1])
    # Because norm_img is already padded by pad = patch_size // 2,
    # (r, c) in unpadded space maps directly to top-left (r, c) in norm_img
    patch = self.norm_img[:, r : r + self.patch_size, c : c + self.patch_size]
    y = int(self.labels[r, c])
    return torch.from_numpy(patch), torch.tensor(y, dtype=torch.long)



#  0    B1 Coastal Aerosol    443 nm  60 m    Aerosol scattering and water quality
#  1    B2 Blue               490 nm  10 m    Atmospheric correction and soil/vegetation contrast
#  2    B3 Green              560 nm  10 m    Peak vegetation reflectance and water body detection
#  3    B4 Red                665 nm  10 m    Chlorophyll absorption
#  4    B5 Red Edge 1         705 nm  20 m    Early vegetation stress and chlorophyll content
#  5    B6 Red Edge 2         740 nm  20 m    Canopy structure and leaf area
#  6    B7 Red Edge 3         783 nm  20 m    Biomass and leaf area estimation
#  7    B8 NIR (Broad)        842 nm  10 m    High-resolution biomass and water boundaries
#  8    B8A NIR (Narrow)      865 nm  20 m    Precise vegetation reflectance without water vapor interference
#  9    B9 Water Vapour       945 nm  60 m    Atmospheric water vapor correction
# 10    B11 SWIR 1           1610 nm  20 m    Plant moisture, snow/cloud separation, and urban mapping
# 11    B12 SWIR 2           2190 nm  20 m    Burn severity, soil moisture, and mineral mapping

def add_s2_spectral_indices(s2_img):
    """ Given a scaled S2 image (UINT16 and scaled by 10000), unscale and add spectral indices useful in
    landcover classification. These include:
    Index      Sentinel-2 Bands (Approx.)                  Formula 
    1. NDVI    B8 (NIR) & B4 (Red)                    (B8 - B4) / (B8 + B4)
    2. NDRE    B8A (Narrow NIR) & B5 (Red Edge 1)     (B8A - B5) / (B8A + B5)
    3. MNDWI   B3 (Green) & B11 (SWIR 1)              (B3 - B11) / (B3 + B11)
    4. NDBI    B11 (SWIR 1) & B8 (NIR)                (B11 - B8) / (B11 + B8)
    5. NDMI    B8 (NIR) & B11 (SWIR 1)                (B8 - B11) / (B8 + B11)
    """
    
    # unscale
    unscaled = s2_img.astype(np.float32, copy=False) / np.float32(10000.0)

    # label the bands for easier readability
    B3 = unscaled[2] # green
    B4 = unscaled[3] # red
    B5 = unscaled[4] # red edge 1
    B8 = unscaled[7] # NIR (Broad)
    B8A = unscaled[8] # NIR (Narrow)
    B11 = unscaled[10] # SWIR 1

    eps = 1e-9
    
    NDVI = (B8 - B4) / (B8 + B4 + eps)
    NDRE = (B8A - B5) / (B8A + B5 + eps)
    MNDWI = (B3 - B11) / (B3 + B11 + eps)
    NDBI = (B11 - B8) / (B11 + B8 + eps)
    NDMI = (B8 - B11) / (B8 + B11 + eps)

    num_new_indices = 5
    c, h, w = unscaled.shape
    out = np.empty((c + num_new_indices, h, w), dtype=np.float32)
    out[:c] = unscaled

    out[c] = NDVI
    out[c + 1] = NDRE
    out[c + 2] = MNDWI
    out[c + 3] = NDBI
    out[c + 4] = NDMI
    
    return out

data_path = Path("../../data/cropped")
training_path_s2 = Path(data_path, "training_s2.tif")
training_path_labels = Path(data_path, "training_labels.tif")

testing_path_s2 = Path(data_path, "testing_s2.tif")
testing_path_labels = Path(data_path, "testing_labels.tif")

print(f"training s2 tif {training_path_s2.resolve()}\n    exists: {training_path_s2.exists()}")
print(f"training label tif {training_path_labels.resolve()}\n exists: {training_path_labels.exists()}")
print(f"testing s2 tif {testing_path_s2.resolve()}\n    exists: {testing_path_s2.exists()}")
print(f"testing label tif {testing_path_labels.resolve()}\n    exists: {testing_path_labels.exists()}")

training_path_s2 = str(training_path_s2.resolve())
training_path_labels = str(training_path_labels.resolve())
testing_path_s2 = str(testing_path_s2.resolve())
testing_path_labels = str(testing_path_labels.resolve())

label_path = training_path_labels
image_path = training_path_s2

with rasterio.open(label_path) as lbl_src:
  labels = lbl_src.read(1)
  height, width = labels.shape

# s2 images are stored as UINT16 and scaled by 10000
with rasterio.open(image_path) as img_src:
  num_bands = img_src.count
  img_all = img_src.read().astype(np.uint16)  # (12, H, W)
  nodata_vals = img_src.nodatavals

# Valid pixel mask: classes 0..8 and no nodata across any band
valid_mask = (labels >= 0) & (labels <= 8)
for b in range(num_bands):
  nd = nodata_vals[b]
  if nd is not None:
    valid_mask &= img_all[b] != nd


# unscale so we have a float
img_all = add_s2_spectral_indices(img_all)

num_bands = img_all.shape[0]

band_mean = np.zeros(num_bands, dtype=np.float32)
band_std = np.zeros(num_bands, dtype=np.float32)

# get means and stdevs for training and val sets only
for c in range(num_bands):
  vals = img_all[c][train_mask]
  band_mean[c] = vals.mean()
  band_std[c] = max(vals.std(), 1e-6)
  print(f"band {c + 1}: mean {band_mean[c]:.04f}, stdev {band_std[c]:.04f}")


## Save the band means and stdevs because we'll need them for normalizing test data later

## Need to handle edges of image since we're using 3x3 patches

pad = 1  # for 3x3 patches
# Pad spatial axes (H, W) with band means so borders stay neutral after normalization
padded_img = np.empty(
    (num_bands, height + 2 * pad, width + 2 * pad), dtype=np.float32
)
for c in range(len(nodata_vals)):
  padded_img[c] = np.pad(
      img_all[c],
      pad_width=pad,
      mode="constant",
      constant_values=float(band_mean[c]),
  )
  # Replace any in-bounds nodata with that band's training mean
  nd = nodata_vals[c]
  if nd is not None:
    nd_pos = np.where(img_all[c] == nd)
    padded_img[c, nd_pos[0] + pad, nd_pos[1] + pad] = band_mean[c]


# normalize each band of the s2 image
norm_img = (padded_img - band_mean[:, None, None]) / band_std[:, None, None]


train_ds = FastPatchDataset(norm_img, labels, train_coords, patch_size=3)
val_ds = FastPatchDataset(norm_img, labels, val_coords, patch_size=3)

train_loader = DataLoader(
    train_ds, batch_size=1024, shuffle=True, num_workers=0, pin_memory=False
)
val_loader = DataLoader(
    val_ds, batch_size=1024, shuffle=False, num_workers=0, pin_memory=False
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"using device: {device}")

