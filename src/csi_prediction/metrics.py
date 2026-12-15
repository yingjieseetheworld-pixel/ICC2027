"""
Accuracy Verification Metrics for Complex CSI Prediction (Phase 03):
- Normalized Mean Square Error (NMSE in linear and dB)
- Root Mean Square Error (RMSE)
- Complex Cosine Similarity (Phase & Spatial Alignment)
- Theoretical NMSE bounds for Jakes' Gauss-Markov channel
"""

from typing import Dict
import numpy as np


def compute_nmse_linear(H_pred: np.ndarray, H_true: np.ndarray, eps: float = 1e-18) -> float:
    """
    Compute Normalized Mean Square Error (NMSE) in linear scale:
        NMSE = sum ||H_pred - H_true||_F^2 / sum ||H_true||_F^2
    Works on both complex128 tensors and real/imag float64 tensors.
    """
    err_power = float(np.sum(np.abs(H_pred - H_true) ** 2))
    true_power = float(np.sum(np.abs(H_true) ** 2))
    return err_power / max(true_power, eps)


def compute_nmse_db(H_pred: np.ndarray, H_true: np.ndarray, eps: float = 1e-18) -> float:
    """
    Compute Normalized Mean Square Error in decibels (dB):
        NMSE_dB = 10 * log10(NMSE_linear)
    """
    nmse_lin = compute_nmse_linear(H_pred, H_true, eps=eps)
    return float(10.0 * np.log10(max(nmse_lin, eps)))


def compute_rmse(H_pred: np.ndarray, H_true: np.ndarray) -> float:
    """
    Compute Root Mean Square Error (RMSE) per complex channel entry:
        RMSE = sqrt( mean( |H_pred - H_true|^2 ) )
    """
    return float(np.sqrt(np.mean(np.abs(H_pred - H_true) ** 2)))


def compute_complex_cosine_similarity(
    H_pred: np.ndarray, H_true: np.ndarray, eps: float = 1e-18
) -> float:
    """
    Compute average complex inner-product cosine similarity across samples:
        CosSim = E[ |<H_pred, H_true>_F| / (||H_pred||_F * ||H_true||_F) ]
    Measures accuracy of both spatial direction and relative phase.
    """
    N = H_pred.shape[0]
    p_flat = H_pred.reshape(N, -1)
    t_flat = H_true.reshape(N, -1)

    inner = np.abs(np.sum(p_flat * np.conj(t_flat), axis=-1))
    norm_p = np.linalg.norm(p_flat, axis=-1)
    norm_t = np.linalg.norm(t_flat, axis=-1)
    cos_per_sample = inner / np.maximum(norm_p * norm_t, eps)
    return float(np.mean(cos_per_sample))


def evaluate_prediction_accuracy(H_pred: np.ndarray, H_true: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive accuracy verification dictionary for predicted complex CSI.
    """
    nmse_lin = compute_nmse_linear(H_pred, H_true)
    nmse_db = 10.0 * np.log10(max(nmse_lin, 1e-18))
    rmse_val = compute_rmse(H_pred, H_true)
    cos_sim = compute_complex_cosine_similarity(H_pred, H_true)
    return {
        "nmse_linear": float(nmse_lin),
        "nmse_db": float(nmse_db),
        "rmse": float(rmse_val),
        "cosine_similarity": float(cos_sim),
    }


def theoretical_persistence_nmse(rho: float, pilot_snr_db: float) -> Dict[str, float]:
    """
    Analytical expected NMSE of the Persistence predictor (H_hat_{t+1} = H_obs_t)
    under Jakes' Gauss-Markov channel:
        E[|tilde_H_t + z_t - tilde_H_{t+1}|^2] / E[|tilde_H_{t+1}|^2]
        = 2 * (1 - rho) + sigma_pilot^2
    """
    sigma_pilot_sq = 10.0 ** (-pilot_snr_db / 10.0)
    nmse_lin = 2.0 * (1.0 - float(rho)) + sigma_pilot_sq
    return {
        "nmse_linear": float(nmse_lin),
        "nmse_db": float(10.0 * np.log10(max(nmse_lin, 1e-18))),
    }


def theoretical_ar1_lmmse_nmse(rho: float, pilot_snr_db: float) -> Dict[str, float]:
    """
    Analytical expected NMSE of the optimal single-tap linear predictor
    H_hat_{t+1} = w_opt * H_obs_t, where w_opt = rho / (1 + sigma_pilot^2):
        NMSE_AR1 = 1 - rho^2 / (1 + sigma_pilot^2)
    Note: Multi-step predictors (such as GRU over window L) can achieve even lower
    NMSE when pilot noise is present by filtering temporal history across L lags!
    """
    sigma_pilot_sq = 10.0 ** (-pilot_snr_db / 10.0)
    nmse_lin = 1.0 - (float(rho) ** 2) / (1.0 + sigma_pilot_sq)
    return {
        "nmse_linear": float(nmse_lin),
        "nmse_db": float(10.0 * np.log10(max(nmse_lin, 1e-18))),
    }

