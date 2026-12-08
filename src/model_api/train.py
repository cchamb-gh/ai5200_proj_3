import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import rasterio
import torch
import torch.nn as nn

from src.model_api.data import (
    LAND_COVER_CLASSES,
    prepare_test_data,
    prepare_train_val_data,
)
from src.model_api.evaluate import evaluate_model
from src.model_api.model_specialist import BasicCNN, Model3, BareBones
from src.model_api.model_generalist import GeneralistPatchCNN
from src.model_api.model_generalist import GeneralistPatchCNN


def set_seed(seed=38506):
def set_seed(seed=38506):
  """Fix random seeds across Python, NumPy, and PyTorch for reproducible runs."""
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs=4,
    lr=1e-3,
    weight_decay=1e-4,
    checkpoint_path="checkpoints/best_pixel_patch_cnn.pt",
    band_mean=None,
    band_std=None,
    ckpt_meta=None
):
  """Train model with AdamW, evaluate on val_loader each epoch, save best weights, and return history."""
  ckpt_path = Path(checkpoint_path)
  ckpt_path.parent.mkdir(parents=True, exist_ok=True)

  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(
      model.parameters(), lr=lr, weight_decay=weight_decay
  )

  best_val_acc = 0.0
  history = {"train_loss": [], "val_acc": []}

  for epoch in range(1, epochs + 1):
    print("starting epoch ", epoch)
    # --- Train ---
    model.train()
    train_loss = 0.0
    train_total = 0
    for x_batch, y_batch in train_loader:
      # print("getting batch")
      x_batch = x_batch.to(device, non_blocking=True)
      y_batch = y_batch.to(device, non_blocking=True)

      optimizer.zero_grad()
      logits = model(x_batch)
      loss = criterion(logits, y_batch)
      loss.backward()
      optimizer.step()

      train_loss += loss.item() * len(y_batch)
      train_total += len(y_batch)

    train_loss /= max(train_total, 1)
    # print("train loss", train_loss)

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
    history["train_loss"].append(float(train_loss))
    history["val_acc"].append(float(val_acc))

    if val_acc > best_val_acc:
      best_val_acc = val_acc
      torch.save(
          {
              "model_state_dict": model.state_dict(),
              "band_mean": (
                  np.asarray(band_mean, dtype=np.float32)
                  if band_mean is not None
                  else None
              ),
              "band_std": (
                  np.asarray(band_std, dtype=np.float32)
                  if band_std is not None
                  else None
              ),
              "meta": ckpt_meta or {},
          },
          ckpt_path,
      )

    print(
        f"Epoch {epoch:02d}/{epochs:02d} | "
        f"Train Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}"
    )

  return history, best_val_acc


def predict_full_raster(
    model,
    norm_img,
    valid_mask,
    reference_image_path,
    output_tif_path="outputs/predicted_classes.tif",
    patch_size=3,
    batch_size=2048,
    device=None,
):
  """Run batched patch inference over all valid pixels in a padded raster and write a single-band GeoTIFF."""
  if device is None:
    device = next(model.parameters()).device

  model.eval()
  height, width = valid_mask.shape
  all_valid_coords = np.column_stack(np.where(valid_mask))
  pred_map = np.full((height, width), fill_value=255, dtype=np.uint8)

  with torch.no_grad():
    for start in range(0, len(all_valid_coords), batch_size):
      batch_coords = all_valid_coords[start : start + batch_size]
      patches = np.stack(
          [
              norm_img[:, r : r + patch_size, c : c + patch_size]
              for r, c in batch_coords
          ],
          axis=0,
      )
      x_batch = torch.from_numpy(patches).to(device)
      preds = model(x_batch).argmax(dim=1).cpu().numpy().astype(np.uint8)

      rows = batch_coords[:, 0]
      cols = batch_coords[:, 1]
      pred_map[rows, cols] = preds

  out_path = Path(output_tif_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with rasterio.open(reference_image_path) as src:
    out_profile = src.profile.copy()
    out_profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")
    with rasterio.open(out_path, "w", **out_profile) as dst:
      dst.write(pred_map, 1)

  return pred_map


def parse_args(argv=None):
  """Parse CLI arguments so training can be driven from Slurm batch scripts or notebooks."""
  parser = argparse.ArgumentParser(
      description="Train and evaluate Sentinel-2 land-cover classifier."
  )
  parser.add_argument("--data-dir", type=str, default="data/cropped")
  parser.add_argument("--data-dir", type=str, default="data/cropped")
  parser.add_argument("--patch-size", type=int, default=3)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--epochs", type=int, default=4)
  parser.add_argument("--lr", type=float, default=1e-3)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--dropout", type=float, default=0.2)
  parser.add_argument("--val-fraction", type=float, default=0.2)
  parser.add_argument("--block-size", type=int, default=64)
  parser.add_argument("--seed", type=int, default=38506)
  parser.add_argument("--run-name", type=str, default="best_pixel_patch_cnn")
  parser.add_argument("--eval-test", action="store_true")
  parser.add_argument("--save-pred-tif", action="store_true")
  parser.add_argument(
    "--model-type",
    type=str,
    default="specialist",
    choices=["specialist", "generalist"],
    help="Model family to train: specialist CNN or generalist backbone.",
  )
  parser.add_argument(
    "--freeze-backbone",
    action="store_true",
    help=(
        "Freeze pretrained generalist backbone weights; train adapter and head"
        " only."
    ),
  )
  parser.add_argument(
      "--no-pretrained",
      action="store_true",
      help="Initialize generalist backbone with random weights instead of pretrained.",
  )
  parser.add_argument(
      "--upsample-size",
      type=int,
      default=64,
      help=(
          "Spatial size (H=W) to resize small patches before the generalist"
          " backbone."
      ),
)
  parser.add_argument(
    "--model-type",
    type=str,
    default="specialist",
    choices=["specialist", "generalist"],
    help="Model family to train: specialist CNN or generalist backbone.",
  )
  parser.add_argument(
    "--freeze-backbone",
    action="store_true",
    help=(
        "Freeze pretrained generalist backbone weights; train adapter and head"
        " only."
    ),
  )
  parser.add_argument(
      "--no-pretrained",
      action="store_true",
      help="Initialize generalist backbone with random weights instead of pretrained.",
  )
  parser.add_argument(
      "--upsample-size",
      type=int,
      default=64,
      help=(
          "Spatial size (H=W) to resize small patches before the generalist"
          " backbone."
      ),
)
  return parser.parse_args(argv)


def main(argv=None):
  """End-to-end entry point for training, optional raster export, and test evaluation."""
  args = parse_args(argv)
  set_seed(args.seed)

  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  print(f"using device: {device}")

  t0 = time.time()
  train_data = prepare_train_val_data(
      data_dir=args.data_dir,
      patch_size=args.patch_size,
      batch_size=args.batch_size,
      val_fraction=args.val_fraction,
      block_size=args.block_size,
      seed=args.seed,


  )

  if args.model_type == "generalist":
    model = GeneralistPatchCNN(
        in_channels=train_data["num_bands"],
        num_classes=len(LAND_COVER_CLASSES),
        pretrained=not args.no_pretrained,
        upsample_size=args.upsample_size,
    ).to(device)
    if args.freeze_backbone:
      model.set_backbone_trainable(False)
  else:
    # Your existing specialist CNN constructor
    model = BareBones(
        in_channels=train_data["num_bands"],
        num_classes=len(LAND_COVER_CLASSES),
        patch_size=args.patch_size,
    ).to(device)


  # model = BareBones(
  #   in_channels=train_data["num_bands"],
  #   num_classes = len(LAND_COVER_CLASSES),
  #   base_channels=32
  # ).to(device)

  if args.model_type == "generalist":
    model = GeneralistPatchCNN(
        in_channels=train_data["num_bands"],
        num_classes=len(LAND_COVER_CLASSES),
        pretrained=not args.no_pretrained,
        upsample_size=args.upsample_size,
    ).to(device)
    if args.freeze_backbone:
      model.set_backbone_trainable(False)
  else:
    # Your existing specialist CNN constructor
    model = BareBones(
        in_channels=train_data["num_bands"],
        num_classes=len(LAND_COVER_CLASSES),
        patch_size=args.patch_size,
    ).to(device)


  # model = BareBones(
  #   in_channels=train_data["num_bands"],
  #   num_classes = len(LAND_COVER_CLASSES),
  #   base_channels=32
  # ).to(device)

    # model = BasicCNN(
    # model = BasicCNN(
  #     in_channels=train_data["num_bands"],
  #     num_classes=len(LAND_COVER_CLASSES),
  #     dropout=args.dropout,
  # ).to(device)

  # model = Model3(
  #   in_channels=train_data["num_bands"],
  #   num_classes=len(LAND_COVER_CLASSES),
  #   dropout=args.dropout,
  # ).to(device)


  ckpt_meta = {
        "run_name": args.run_name,
        "model_type": args.model_type,
        "freeze_backbone": args.freeze_backbone,
        "no_pretrained": args.no_pretrained,
        "upsample_size": args.upsample_size,
        "patch_size": args.patch_size,
        "num_bands": train_data["num_bands"],
        "num_classes": len(LAND_COVER_CLASSES),
  }

  ckpt_path = Path("checkpoints") / f"{args.run_name}.pt"
  history, best_val_acc = train_model(
      model=model,
      train_loader=train_data["train_loader"],
      val_loader=train_data["val_loader"],
      device=device,
      band_mean=train_data["band_mean"],
      band_std=train_data["band_std"],
      ckpt_meta=ckpt_meta,
      epochs=args.epochs,
      lr=args.lr,
      weight_decay=args.weight_decay,
      checkpoint_path=ckpt_path,
  )

  ckpt = torch.load(ckpt_path, map_location=device)
  model.load_state_dict(ckpt["model_state_dict"])
  model.eval()

  if args.save_pred_tif:
    predict_full_raster(
        model=model,
        norm_img=train_data["norm_img"],
        valid_mask=train_data["valid_mask"],
        reference_image_path=train_data["image_path"],
        output_tif_path=f"outputs/{args.run_name}_predicted_classes.tif",
        patch_size=args.patch_size,
        device=device,
    )

  test_summary = None
  if args.eval_test:
    test_data = prepare_test_data(
        band_mean=train_data["band_mean"],
        band_std=train_data["band_std"],
        data_dir=args.data_dir,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
    )
    eval_out = evaluate_model(
        model=model,
        test_loader=test_data["test_loader"],
        classes=LAND_COVER_CLASSES,
        device=device,
        verbose=True,
    )
    test_summary = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in eval_out.items()
    }

  # Save structured run metrics so Jupyter notebooks can plot curves & confusion matrices
  metrics_path = Path("outputs/metrics") / f"{args.run_name}.json"
  metrics_path.parent.mkdir(parents=True, exist_ok=True)
  summary = {
      "run_name": args.run_name,
      "config": vars(args),
      "trainable_params": sum(
          p.numel() for p in model.parameters() if p.requires_grad
      ),
      "elapsed_seconds": round(time.time() - t0, 2),
      "best_val_acc": float(best_val_acc),
      "history": history,
      "test": test_summary,
  }
  with open(metrics_path, "w") as f:
    json.dump(summary, f, indent=2)

  return summary


if __name__ == "__main__":
  main()