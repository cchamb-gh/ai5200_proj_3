import numpy as np
import torch


def compute_confusion_matrix_gpu(model, data_loader, num_classes, device):
  """Accumulate a (num_classes, num_classes) confusion matrix on GPU and return as a CPU NumPy array."""
  # Accumulate on GPU (or CPU if model/data is on CPU)
  cm_gpu = torch.zeros(
      (num_classes, num_classes), dtype=torch.int64, device=device
  )

  model.eval()
  with torch.no_grad():
    for images, labels in data_loader:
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
  return cm_gpu.cpu().numpy()


def summarize_confusion_matrix(cm, classes, verbose=True):
  """Compute overall accuracy, macro recall, and per-class precision/recall/support from a confusion matrix."""
  total_pixels = int(cm.sum())
  correct_pixels = int(np.trace(cm))
  overall_acc = float(correct_pixels / max(total_pixels, 1))

  if verbose:
    print(
        f"Overall Accuracy: {overall_acc:.4f} ({overall_acc * 100:.2f}%) | "
        f"{correct_pixels:,}/{total_pixels:,} pixels\n"
    )
    print(
        f"{'ID':>2}  {'Class':<20}  {'Support':>10}  {'Recall':>8}  {'Precision':>9}"
    )
    print("-" * 57)

  recalls = []
  per_class = {}
  for cid, name in classes.items():
    tp = int(cm[cid, cid])
    support = int(cm[cid, :].sum())  # TP + FN
    pred_total = int(cm[:, cid].sum())  # TP + FP

    recall = float(tp / support) if support > 0 else np.nan
    precision = float(tp / pred_total) if pred_total > 0 else np.nan
    if not np.isnan(recall):
      recalls.append(recall)

    per_class[cid] = {
        "name": name,
        "support": support,
        "recall": None if np.isnan(recall) else recall,
        "precision": None if np.isnan(precision) else precision,
    }

    if verbose:
      rec_str = f"{recall:8.4f}" if not np.isnan(recall) else "     N/A"
      prec_str = f"{precision:9.4f}" if not np.isnan(precision) else "      N/A"
      print(f"{cid:>2}  {name:<20}  {support:>10,}  {rec_str}  {prec_str}")

  macro_recall = float(np.mean(recalls)) if recalls else np.nan
  if verbose:
    print(f"\nMacro-Averaged Recall: {macro_recall:.4f}")

  return {
      "overall_accuracy": overall_acc,
      "macro_recall": None if np.isnan(macro_recall) else macro_recall,
      "correct_pixels": correct_pixels,
      "total_pixels": total_pixels,
      "per_class": per_class,
  }


def evaluate_model(model, test_loader, classes, device, verbose=True):
  """Run end-to-end evaluation on test_loader and return the confusion matrix and metric summary."""
  cm = compute_confusion_matrix_gpu(
      model=model,
      data_loader=test_loader,
      num_classes=len(classes),
      device=device,
  )
  metrics = summarize_confusion_matrix(cm, classes=classes, verbose=verbose)
  metrics["confusion_matrix"] = cm
  return metrics