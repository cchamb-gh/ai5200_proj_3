model = PixelPatchCNN(in_channels=img_all.shape[0], num_classes=9).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

epochs = 4
best_val_acc = 0.0

for epoch in range(1, epochs + 1):
  print("starting epoch ", epoch)
  # --- Train ---
  model.train()
  train_loss = 0.0
  for x_batch, y_batch in train_loader:
    #print("getting batch")
    x_batch = x_batch.to(device, non_blocking=True)
    y_batch = y_batch.to(device, non_blocking=True)

    optimizer.zero_grad()
    logits = model(x_batch)
    loss = criterion(logits, y_batch)
    loss.backward()
    optimizer.step()

    train_loss += loss.item() * len(y_batch)

  train_loss /= len(train_ds)
  print("train loss", train_loss)

  # --- Validate ---
  model.eval()
  val_correct = 0
  val_total = 0
  with torch.no_grad():
    for x_batch, y_batch in val_loader:
      x_batch = x_batch.to(device, non_blocking=True)
      y_batch = y_batch.to(device, non_blocking=True)
      preds = model(x_batch).argmax(dim=1)
      val_correct += (preds == y_batch).sum().item()
      val_total += len(y_batch)

  val_acc = val_correct / max(val_total, 1)
  if val_acc > best_val_acc:
    best_val_acc = val_acc
    torch.save(model.state_dict(), "best_pixel_patch_cnn.pt")

  print(
      f"Epoch {epoch:02d}/{epochs:02d} | "
      f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}"
  )


model.load_state_dict(torch.load("best_pixel_patch_cnn.pt", map_location=device))
model.eval()

all_valid_coords = np.column_stack(np.where(valid_mask))
pred_map = np.full((height, width), fill_value=255, dtype=np.uint8)

batch_size = 2048
with torch.no_grad():
  for start in range(0, len(all_valid_coords), batch_size):
    batch_coords = all_valid_coords[start : start + batch_size]
    patches = np.stack(
        [norm_img[:, r : r + 3, c : c + 3] for r, c in batch_coords], axis=0
    )
    x_batch = torch.from_numpy(patches).to(device)
    preds = model(x_batch).argmax(dim=1).cpu().numpy().astype(np.uint8)

    rows = batch_coords[:, 0]
    cols = batch_coords[:, 1]
    pred_map[rows, cols] = preds

with rasterio.open(image_path) as src:
  out_profile = src.profile.copy()
  out_profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")
  with rasterio.open("predicted_classes.tif", "w", **out_profile) as dst:
    dst.write(pred_map, 1)

## Need to pad test image just like we did the training image so we can get valid predictions along the image edges

pad # pad defined above prior to training
with rasterio.open(testing_path_s2) as src:
    test_img = src.read().astype(np.uint16) # scaled integers, shape C x H X W
    nodata_vals = src.nodatavals
    profile = src.profile.copy()

with rasterio.open(testing_path_labels) as lbl_src:
  test_labels = lbl_src.read(1)
  test_lbl_height, test_lbl_width = test_labels.shape


num_bands, height, width = test_img.shape

# build a valid mask (True where pixel is finite and not nodata across all bands)
valid_mask = np.ones((height, width), dtype=bool)
for c in range(num_bands):
    band = test_img[c]
    nd = nodata_vals[c] if nodata_vals and c < len(nodata_vals) else None

    band_valid = np.isfinite(band)
    if nd is not None:
        if np.isnan(nd):
            band_valid &= ~np.isnan(band)
        else:
            band_valid &= band != nd
    valid_mask &= band_valid

all_valid_coords = np.column_stack(np.where(valid_mask))
print(f"valid test pixels: {len(all_valid_coords):,}")

test_img = add_s2_spectral_indices(test_img)
num_bands = test_img.shape[0]

# pad spatial axes with training band mean so borders stay neutral
padded_test = np.empty(
    (num_bands, height + 2 * pad, width + 2 * pad), dtype=np.float32
)
for c in range(num_bands):
    mean_val = float(band_mean[c])
    padded_test[c] = np.pad(
        test_img[c],
        pad_width=pad,
        mode="constant",
        constant_values=mean_val
    )

# replace any interior nodata pixels with the training mean
nd = nodata_vals[c] if nodata_vals and c < len(nodata_vals) else None

if nd is not None:
    if np.isnan(nd):
      nd_rows, nd_cols = np.where(np.isnan(test_img[c]))
    else:
      nd_rows, nd_cols = np.where(test_img[c] == nd)
    padded_test[c, nd_rows + pad, nd_cols + pad] = mean_val

# Also replace any non-finite interior values (e.g., inf/-inf) with training mean
bad_rows, bad_cols = np.where(~np.isfinite(test_img[c]))
if len(bad_rows) > 0:
    padded_test[c, bad_rows + pad, bad_cols + pad] = mean_val

# Normalize using TRAINING mean and std (never test set stats)
norm_test_img = (padded_test - band_mean[:, None, None]) / band_std[
    :, None, None
]

test_ds = FastPatchDataset(norm_test_img, test_labels, all_valid_coords, patch_size=3)


test_loader = DataLoader(
    test_ds, batch_size=1024, shuffle=False, num_workers=0, pin_memory=False
)
