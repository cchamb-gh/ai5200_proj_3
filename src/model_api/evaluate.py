num_classes = len(classes)  # 9
# Accumulate on GPU (or CPU if model/data is on CPU)
cm_gpu = torch.zeros(
    (num_classes, num_classes), dtype=torch.int64, device=device
)

model.eval()
with torch.no_grad():
  for images, labels in test_loader:
    images = images.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)

    outputs = model(images)
    predictions = outputs.argmax(dim=1)

    # Filter out any unlabeled/nodata pixels outside 0..num_classes-1
    valid = (labels >= 0) & (labels < num_classes)
    y_t = labels[valid]
    y_p = predictions[valid]

    if y_t.numel() > 0:
      idx = y_t * num_classes + y_p
      batch_cm = torch.bincount(idx, minlength=num_classes * num_classes)
      cm_gpu += batch_cm.reshape(num_classes, num_classes)

# Move only the tiny 9x9 matrix to CPU once at the end
cm = cm_gpu.cpu().numpy()

import numpy as np

total_pixels = cm.sum()
correct_pixels = np.trace(cm)
overall_acc = correct_pixels / max(total_pixels, 1)

print(
    f"Overall Accuracy: {overall_acc:.4f} ({overall_acc * 100:.2f}%) | "
    f"{correct_pixels:,}/{total_pixels:,} pixels\n"
)

print(
    f"{'ID':>2}  {'Class':<20}  {'Support':>10}  {'Recall':>8}  {'Precision':>9}"
)
print("-" * 57)

recalls = []
for cid, name in classes.items():
  tp = cm[cid, cid]
  support = cm[cid, :].sum()  # TP + FN
  pred_total = cm[:, cid].sum()  # TP + FP

  recall = tp / support if support > 0 else np.nan
  precision = tp / pred_total if pred_total > 0 else np.nan
  if not np.isnan(recall):
    recalls.append(recall)

  rec_str = f"{recall:8.4f}" if not np.isnan(recall) else "     N/A"
  prec_str = f"{precision:9.4f}" if not np.isnan(precision) else "      N/A"
  print(f"{cid:>2}  {name:<20}  {support:>10,}  {rec_str}  {prec_str}")

macro_recall = float(np.mean(recalls)) if recalls else np.nan
print(f"\nMacro-Averaged Recall: {macro_recall:.4f}")