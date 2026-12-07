"""Public API for Sentinel-2 per-pixel land-cover classification."""

from src.model_api.data import (
    FastPatchDataset,
    LAND_COVER_CLASSES,
    add_s2_spectral_indices,
    build_valid_mask,
    create_spatial_splits,
    pad_and_normalize_image,
    prepare_test_data,
    prepare_train_val_data,
)
from src.model_api.evaluate import (
    compute_confusion_matrix_gpu,
    evaluate_model,
    summarize_confusion_matrix,
)
from src.model_api.model_specialist import PixelPatchCNN

# import the training functions in my classes and notebooks
# from src.model_api.train import (
#     main as run_training,
#     parse_args,
#     predict_full_raster,
#     set_seed,
#     train_model,
# )

__all__ = [
    "FastPatchDataset",
    "LAND_COVER_CLASSES",
    "PixelPatchCNN",
    "add_s2_spectral_indices",
    "build_valid_mask",
    "compute_confusion_matrix_gpu",
    "create_spatial_splits",
    "evaluate_model",
    "pad_and_normalize_image",
    "parse_args",
    "predict_full_raster",
    "prepare_test_data",
    "prepare_train_val_data",
    "run_training",
    "set_seed",
    "summarize_confusion_matrix",
    "train_model",
]