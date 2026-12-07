from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
from torch.utils.data import DataLoader, Dataset


LAND_COVER_CLASSES = {
    0: "water",
    1: "trees",
    2: "grass",
    3: "flooded vegetation",
    4: "crops",
    5: "shrub and scrub",
    6: "built",
    7: "bare",
    8: "snow and ice",
}


class FastPatchDataset(Dataset):
  """PyTorch Dataset that slices fixed-size patches from a padded, normalized raster."""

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
  """Given a scaled S2 image (UINT16 and scaled by 10000), unscale and add spectral indices useful in
    landcover classification. These include:
    Index      Sentinel-2 Bands (Approx.)                  Formula 
    1. NDVI    B8 (NIR) & B4 (Red)                    (B8 - B4) / (B8 + B4)
    2. NDRE    B8A (Narrow NIR) & B5 (Red Edge 1)     (B8A - B5) / (B8A + B5)
    3. MNDWI   B3 (Green) & B11 (SWIR 1)              (B3 - B11) / (B3 + B11)
    4. NDBI    B11 (SWIR 1) & B8 (NIR)                (B11 - B8) / (B11 + B8)
    5. NDMI    B8 (NIR) & B11 (SWIR 1)                (B8 - B11) / (B8 - B11)
    """

  # unscale
  unscaled = s2_img.astype(np.float32, copy=False) / np.float32(10000.0)

  # label the bands for easier readability
  B3 = unscaled[2]  # green
  B4 = unscaled[3]  # red
  B5 = unscaled[4]  # red edge 1
  B8 = unscaled[7]  # NIR (Broad)
  B8A = unscaled[8]  # NIR (Narrow)
  B11 = unscaled[10]  # SWIR 1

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


def build_valid_mask(raw_s2_img, nodata_vals, labels=None, num_classes=9):
  """Build a boolean mask where pixels are finite, not nodata across all bands, and optionally in 0..num_classes-1."""
  num_bands, height, width = raw_s2_img.shape
  if labels is not None:
    valid_mask = (labels >= 0) & (labels < num_classes)
  else:
    valid_mask = np.ones((height, width), dtype=bool)

  for c in range(num_bands):
    band = raw_s2_img[c]
    nd = nodata_vals[c] if nodata_vals and c < len(nodata_vals) else None

    band_valid = np.isfinite(band)
    if nd is not None:
      if np.isnan(nd):
        band_valid &= ~np.isnan(band)
      else:
        band_valid &= band != nd
    valid_mask &= band_valid

  return valid_mask


def create_spatial_splits(valid_mask, val_fraction=0.2, block_size=64, seed=42):
  """Partition valid pixels into spatially disjoint train and validation blocks to prevent spatial leakage."""
  height, width = valid_mask.shape
  n_rows = (height + block_size - 1) // block_size
  n_cols = (width + block_size - 1) // block_size

  rng = np.random.default_rng(seed)
  block_ids = np.arange(n_rows * n_cols)
  rng.shuffle(block_ids)

  n_val_blocks = max(1, int(round(len(block_ids) * val_fraction)))
  val_block_set = set(block_ids[:n_val_blocks].tolist())

  val_region = np.zeros((height, width), dtype=bool)
  for bid in val_block_set:
    br, bc = divmod(bid, n_cols)
    r0, r1 = br * block_size, min((br + 1) * block_size, height)
    c0, c1 = bc * block_size, min((bc + 1) * block_size, width)
    val_region[r0:r1, c0:c1] = True

  train_mask = valid_mask & (~val_region)
  val_mask = valid_mask & val_region

  train_coords = np.column_stack(np.where(train_mask))
  val_coords = np.column_stack(np.where(val_mask))
  return train_mask, val_mask, train_coords, val_coords


def pad_and_normalize_image(
    img_all, band_mean, band_std, patch_size=3, raw_s2_img=None, nodata_vals=None
):
  """Pad spatial axes by patch_size // 2 using band means, replace interior nodata/non-finite values, and z-score normalize."""
  num_bands, height, width = img_all.shape
  # Need to handle edges of image since we're using patch_size x patch_size patches
  pad = patch_size // 2

  # Pad spatial axes (H, W) with band means so borders stay neutral after normalization
  padded_img = np.empty(
      (num_bands, height + 2 * pad, width + 2 * pad), dtype=np.float32
  )

  # Original loop only iterated len(nodata_vals) (12), leaving derived index bands (12..16) uninitialized:
  # for c in range(len(nodata_vals)):
  for c in range(num_bands):
    mean_val = float(band_mean[c])
    padded_img[c] = np.pad(
        img_all[c],
        pad_width=pad,
        mode="constant",
        constant_values=mean_val,
    )

    # Replace any in-bounds nodata with that band's training mean
    nd = nodata_vals[c] if nodata_vals and c < len(nodata_vals) else None
    ref_band = (
        raw_s2_img[c]
        if (raw_s2_img is not None and c < raw_s2_img.shape[0])
        else img_all[c]
    )
    if nd is not None:
      if np.isnan(nd):
        nd_rows, nd_cols = np.where(np.isnan(ref_band))
      else:
        nd_rows, nd_cols = np.where(ref_band == nd)
      padded_img[c, nd_rows + pad, nd_cols + pad] = mean_val

    # Also replace any non-finite interior values (e.g., inf/-inf) with training mean
    bad_rows, bad_cols = np.where(~np.isfinite(img_all[c]))
    if len(bad_rows) > 0:
      padded_img[c, bad_rows + pad, bad_cols + pad] = mean_val

  # normalize each band of the s2 image
  norm_img = (padded_img - band_mean[:, None, None]) / band_std[:, None, None]
  return norm_img

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir(data_dir="data/cropped"):
  """Resolve data_dir against CWD first, then repository root, so CLI, notebooks, and sbatch all work."""
  p = Path(data_dir)
  if p.is_absolute():
    return p.resolve()
  if (Path.cwd() / p).exists():
    return (Path.cwd() / p).resolve()
  return (REPO_ROOT / p).resolve()

def prepare_train_val_data(
    data_dir="data/cropped",
    patch_size=3,
    batch_size=1024,
    val_fraction=0.2,
    block_size=64,
    seed=42,
    num_workers=0,
):
  """Load training rasters, compute spectral indices, fit train-only normalization stats, and build train/val DataLoaders."""
  data_path = resolve_data_dir(data_dir)
  training_path_s2 = Path(data_path, "training_s2.tif")
  training_path_labels = Path(data_path, "training_labels.tif")

  print(
      f"training s2 tif {training_path_s2.resolve()}\n    exists:"
      f" {training_path_s2.exists()}"
  )
  print(
      f"training label tif {training_path_labels.resolve()}\n exists:"
      f" {training_path_labels.exists()}"
  )

  label_path = str(training_path_labels.resolve())
  image_path = str(training_path_s2.resolve())

  with rasterio.open(label_path) as lbl_src:
    labels = lbl_src.read(1)
    height, width = labels.shape

  # s2 images are stored as UINT16 and scaled by 10000
  with rasterio.open(image_path) as img_src:
    raw_s2 = img_src.read().astype(np.uint16)  # (12, H, W)
    nodata_vals = img_src.nodatavals

  # Valid pixel mask: classes 0..8 and no nodata across any band
  valid_mask = build_valid_mask(
      raw_s2, nodata_vals, labels=labels, num_classes=len(LAND_COVER_CLASSES)
  )

  # Original script assumed train_mask, train_coords, and val_coords already existed in scope:
  # vals = img_all[c][train_mask]
  train_mask, val_mask, train_coords, val_coords = create_spatial_splits(
      valid_mask, val_fraction=val_fraction, block_size=block_size, seed=seed
  )

  # unscale so we have a float and add derived spectral indices
  img_all = add_s2_spectral_indices(raw_s2)
  num_bands = img_all.shape[0]

  band_mean = np.zeros(num_bands, dtype=np.float32)
  band_std = np.zeros(num_bands, dtype=np.float32)

  # get means and stdevs for training set only (avoid leaking validation stats)
  for c in range(num_bands):
    vals = img_all[c][train_mask]
    band_mean[c] = vals.mean()
    band_std[c] = max(vals.std(), 1e-6)
    print(f"band {c + 1}: mean {band_mean[c]:.04f}, stdev {band_std[c]:.04f}")

  # Save the band means and stdevs because we'll need them for normalizing test data later
  norm_img = pad_and_normalize_image(
      img_all,
      band_mean,
      band_std,
      patch_size=patch_size,
      raw_s2_img=raw_s2,
      nodata_vals=nodata_vals,
  )

  train_ds = FastPatchDataset(
      norm_img, labels, train_coords, patch_size=patch_size
  )
  val_ds = FastPatchDataset(norm_img, labels, val_coords, patch_size=patch_size)

  train_loader = DataLoader(
      train_ds,
      batch_size=batch_size,
      shuffle=True,
      num_workers=num_workers,
      pin_memory=False,
  )
  val_loader = DataLoader(
      val_ds,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=False,
  )

  return {
      "train_loader": train_loader,
      "val_loader": val_loader,
      "train_ds": train_ds,
      "val_ds": val_ds,
      "norm_img": norm_img,
      "labels": labels,
      "valid_mask": valid_mask,
      "train_mask": train_mask,
      "val_mask": val_mask,
      "band_mean": band_mean,
      "band_std": band_std,
      "num_bands": num_bands,
      "height": height,
      "width": width,
      "image_path": image_path,
  }


def prepare_test_data(
    band_mean,
    band_std,
    data_dir="data/cropped",
    patch_size=3,
    batch_size=1024,
    num_workers=0,
):
  """Load test rasters, compute spectral indices, pad/normalize using TRAINING stats, and build test DataLoader."""
  data_path = resolve_data_dir(data_dir)
  testing_path_s2 = Path(data_path, "testing_s2.tif")
  testing_path_labels = Path(data_path, "testing_labels.tif")

  print(
      f"testing s2 tif {testing_path_s2.resolve()}\n    exists:"
      f" {testing_path_s2.exists()}"
  )
  print(
      f"testing label tif {testing_path_labels.resolve()}\n    exists:"
      f" {testing_path_labels.exists()}"
  )

  with rasterio.open(str(testing_path_s2.resolve())) as src:
    raw_test_img = src.read().astype(np.uint16)  # scaled integers, shape C x H x W
    nodata_vals = src.nodatavals
    profile = src.profile.copy()

  with rasterio.open(str(testing_path_labels.resolve())) as lbl_src:
    test_labels = lbl_src.read(1)
    test_lbl_height, test_lbl_width = test_labels.shape

  # build a valid mask (True where pixel is finite and not nodata across all bands)
  valid_mask = build_valid_mask(raw_test_img, nodata_vals, labels=None)
  all_valid_coords = np.column_stack(np.where(valid_mask))
  print(f"valid test pixels: {len(all_valid_coords):,}")

  test_img = add_s2_spectral_indices(raw_test_img)

  # Normalize using TRAINING mean and std (never test set stats)
  norm_test_img = pad_and_normalize_image(
      test_img,
      band_mean,
      band_std,
      patch_size=patch_size,
      raw_s2_img=raw_test_img,
      nodata_vals=nodata_vals,
  )

  test_ds = FastPatchDataset(
      norm_test_img, test_labels, all_valid_coords, patch_size=patch_size
  )
  test_loader = DataLoader(
      test_ds,
      batch_size=batch_size,
      shuffle=False,
      num_workers=num_workers,
      pin_memory=False,
  )

  return {
      "test_loader": test_loader,
      "test_ds": test_ds,
      "norm_test_img": norm_test_img,
      "test_labels": test_labels,
      "valid_mask": valid_mask,
      "all_valid_coords": all_valid_coords,
      "profile": profile,
      "height": test_lbl_height,
      "width": test_lbl_width,
      "image_path": str(testing_path_s2.resolve()),
  }