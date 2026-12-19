"""Canonical schema constants for the pipeline's .h5 / .npz / manifest artifacts.

Single source of truth so every reader/writer across scripts/ and src/utils/
agrees on key names. Does not change any on-disk schema by itself -- it only
centralizes the string literals that were previously hardcoded per-file.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- .h5 feature files
FEATURE_KEY = "features"
COORDS_KEY = "coords"
X_KEY = "x"
Y_KEY = "y"
PATCH_ID_KEY = "patch_id"
SLIDE_ID_KEY = "slide_id"
PATIENT_ID_KEY = "patient_id"
ENCODER_KEY = "encoder"
FEAT_DIM_KEY = "feat_dim"
N_PATCHES_KEY = "n_patches"

# --------------------------------------------------------------------------- .npz anomaly score files
ANOMALY_SCORE_KEY = "anomaly_score"
KNN_SCORE_KEY = "knn_score"
VLM_SCORE_KEY = "vlm_score"
KNN_DISTANCE_KEY = "knn_distance"
SCORE_SOURCE_KEY = "score_source"

# --------------------------------------------------------------------------- optional extended score
# keys (ANOMALY_SCORING session). All optional / additive: absence must never
# break a reader that only knows the keys above. Written only when the
# corresponding CLI flag is explicitly enabled (safe defaults = not written).
CONFORMAL_FLAG_KEY = "conformal_flag"
CONFORMAL_THRESHOLD_KEY = "conformal_threshold"
FUSED_LOGIT_KEY = "fused_logit"
EB_SCORE_KEY = "eb_score"

# --------------------------------------------------------------------------- patch manifest CSV
PATCH_MANIFEST_FIELDS = (
    "patch_id",
    "slide_id",
    "x",
    "y",
    "level",
    "size",
    "tissue_ratio",
    "path",
)
