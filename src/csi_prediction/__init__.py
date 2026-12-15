"""
Complex CSI Prediction Package (Phase 03):
- GRUComplexCSIPredictor
- PersistenceCSIPredictor
- LinearAR1CSIPredictor
- Dataset & Anti-Leakage Split utilities
- Accuracy Evaluation Metrics (NMSE, RMSE, Cosine Similarity)
"""

from .dataset import (
    complex_to_real_imag,
    real_imag_to_complex,
    build_sliding_window_dataset,
    split_chronological_no_leakage,
    generate_independent_splits,
)
from .metrics import (
    compute_nmse_linear,
    compute_nmse_db,
    compute_rmse,
    compute_complex_cosine_similarity,
    evaluate_prediction_accuracy,
    theoretical_persistence_nmse,
    theoretical_ar1_lmmse_nmse,
)
from .baselines import PersistenceCSIPredictor, LinearAR1CSIPredictor
from .gru_predictor import GRUComplexCSIPredictor

__all__ = [
    "complex_to_real_imag",
    "real_imag_to_complex",
    "build_sliding_window_dataset",
    "split_chronological_no_leakage",
    "generate_independent_splits",
    "compute_nmse_linear",
    "compute_nmse_db",
    "compute_rmse",
    "compute_complex_cosine_similarity",
    "evaluate_prediction_accuracy",
    "theoretical_persistence_nmse",
    "theoretical_ar1_lmmse_nmse",
    "PersistenceCSIPredictor",
    "LinearAR1CSIPredictor",
    "GRUComplexCSIPredictor",
]

