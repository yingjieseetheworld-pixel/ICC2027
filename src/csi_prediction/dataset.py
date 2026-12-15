"""
Complex CSI Dataset Construction, Complex-to-Real/Imag Bijection,
and Anti-Data-Leakage Temporal Splitting (Phase 03).
"""

from typing import Dict, Optional, Tuple
import numpy as np

from ..system_model.config import SystemConfig
from ..system_model.channel import JakesMIMOChannel


def complex_to_real_imag(H_complex: np.ndarray) -> np.ndarray:
    """
    Bijective mapping from a complex array of shape (..., D_1, ..., D_m)
    to a real-valued array of shape (..., 2 * prod(D_i)) by concatenating
    flattened real and imaginary parts along the last axis.
    """
    H_arr = np.asarray(H_complex, dtype=np.complex128)
    real_part = np.real(H_arr)
    imag_part = np.imag(H_arr)
    return np.concatenate([real_part, imag_part], axis=-1).astype(np.float64)


def real_imag_to_complex(X_real: np.ndarray, last_dim_complex: Optional[int] = None) -> np.ndarray:
    """
    Inverse bijective mapping from concatenated real/imaginary array of shape (..., 2 * M)
    back to complex128 array of shape (..., M).
    """
    X_arr = np.asarray(X_real, dtype=np.float64)
    total_last = X_arr.shape[-1]
    if total_last % 2 != 0:
        raise ValueError(f"Last dimension must be even for real/imag split, got {total_last}.")
    half = total_last // 2 if last_dim_complex is None else last_dim_complex
    real_part = X_arr[..., :half]
    imag_part = X_arr[..., half : 2 * half]
    return (real_part + 1j * imag_part).astype(np.complex128)


def tensor_to_per_entry_sequence(H_traj: np.ndarray) -> np.ndarray:
    """
    Reshape a complex channel trajectory of shape (T, K, N_r, N_t)
    into per-spatial-channel complex sequences of shape (K * N_r * N_t, T, 2)
    where the last dimension is [Re(h_{k,r,t}), Im(h_{k,r,t})], OR
    into full-MIMO-vector sequences of shape (T, 2 * K * N_r * N_t).
    """
    T, K, N_r, N_t = H_traj.shape
    flat_complex = H_traj.reshape(T, K * N_r * N_t)
    return complex_to_real_imag(flat_complex)  # Shape: (T, 2 * K * N_r * N_t)


def build_sliding_window_dataset(
    H_obs_traj: np.ndarray,
    H_target_traj: np.ndarray,
    window_len: int,
) -> Dict[str, np.ndarray]:
    """
    Construct strictly causal one-step-ahead sliding windows of length L:
        Input window:  H_obs[t - L + 1 : t + 1]   (indices t-L+1 ... t inclusive)
        Target label:  H_target[t + 1]            (index t+1)

    Args:
        H_obs_traj: Observed (possibly noisy) complex CSI trajectory of shape (T, K, N_r, N_t).
        H_target_traj: Ground-truth clean complex CSI trajectory of shape (T, K, N_r, N_t).
        window_len: History window length L >= 1.

    Returns:
        Dictionary with:
            - 'X_complex': shape (N_samples, L, K, N_r, N_t) complex128
            - 'Y_complex': shape (N_samples, K, N_r, N_t) complex128
            - 'X_real': shape (N_samples, L, 2 * K * N_r * N_t) float64
            - 'Y_real': shape (N_samples, 2 * K * N_r * N_t) float64
            - 'time_indices': target time slot indices t+1 in [L, T-1]
    """
    if H_obs_traj.shape != H_target_traj.shape:
        raise ValueError("H_obs_traj and H_target_traj must have identical shapes.")
    T, K, N_r, N_t = H_obs_traj.shape
    if window_len < 1 or T <= window_len:
        raise ValueError(
            f"Trajectory length T={T} must be strictly greater than window_len L={window_len}."
        )

    num_samples = T - window_len
    X_complex = np.zeros((num_samples, window_len, K, N_r, N_t), dtype=np.complex128)
    Y_complex = np.zeros((num_samples, K, N_r, N_t), dtype=np.complex128)
    time_indices = np.zeros(num_samples, dtype=np.int64)

    for i in range(num_samples):
        # Window covers [i, i + window_len - 1], target is at (i + window_len)
        X_complex[i] = H_obs_traj[i : i + window_len]
        Y_complex[i] = H_target_traj[i + window_len]
        time_indices[i] = i + window_len

    feat_dim_complex = K * N_r * N_t
    X_real = complex_to_real_imag(X_complex.reshape(num_samples, window_len, feat_dim_complex))
    Y_real = complex_to_real_imag(Y_complex.reshape(num_samples, feat_dim_complex))

    return {
        "X_complex": X_complex,
        "Y_complex": Y_complex,
        "X_real": X_real,
        "Y_real": Y_real,
        "time_indices": time_indices,
    }


def split_chronological_no_leakage(
    H_obs_traj: np.ndarray,
    H_target_traj: np.ndarray,
    window_len: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Split a single long time series chronologically into Train, Val, and Test sets
    with a strict guard gap of `window_len` slots between segments so that NO raw
    time step in Train ever appears in Val/Test input windows or targets.
    """
    T = H_obs_traj.shape[0]
    n_train_end = int(T * train_ratio)
    n_val_start = n_train_end + window_len
    n_val_end = n_val_start + int(T * val_ratio)
    n_test_start = n_val_end + window_len

    if n_test_start + window_len + 2 > T:
        raise ValueError("Trajectory is too short for chronological split with guard gaps.")

    train_data = build_sliding_window_dataset(
        H_obs_traj[:n_train_end], H_target_traj[:n_train_end], window_len
    )
    val_data = build_sliding_window_dataset(
        H_obs_traj[n_val_start:n_val_end], H_target_traj[n_val_start:n_val_end], window_len
    )
    test_data = build_sliding_window_dataset(
        H_obs_traj[n_test_start:], H_target_traj[n_test_start:], window_len
    )

    # Adjust global time indices for verification auditing
    val_data["global_time_indices"] = val_data["time_indices"] + n_val_start
    test_data["global_time_indices"] = test_data["time_indices"] + n_test_start
    train_data["global_time_indices"] = train_data["time_indices"].copy()

    return {
        "train": train_data,
        "val": val_data,
        "test": test_data,
    }


def generate_independent_splits(
    config: SystemConfig,
    doppler_freq_hz: float,
    pilot_snr_db: float,
    train_steps: int = 1200,
    val_steps: int = 400,
    test_steps: int = 600,
    base_seed: int = 1000,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Generate completely independent Train, Val, and Test trajectories using distinct
    random seeds to guarantee zero data leakage while preserving identical Doppler & SNR statistics.
    """
    window_len = config.csi_history_len

    ch_train = JakesMIMOChannel(config=config, doppler_freq_hz=doppler_freq_hz, seed=base_seed + 1)
    traj_train = ch_train.generate_trajectory(train_steps, pilot_snr_db=pilot_snr_db)

    ch_val = JakesMIMOChannel(config=config, doppler_freq_hz=doppler_freq_hz, seed=base_seed + 2)
    traj_val = ch_val.generate_trajectory(val_steps, pilot_snr_db=pilot_snr_db)

    ch_test = JakesMIMOChannel(config=config, doppler_freq_hz=doppler_freq_hz, seed=base_seed + 3)
    traj_test = ch_test.generate_trajectory(test_steps, pilot_snr_db=pilot_snr_db)

    return {
        "train": build_sliding_window_dataset(
            traj_train["H_obs_small"], traj_train["H_small"], window_len
        ),
        "val": build_sliding_window_dataset(
            traj_val["H_obs_small"], traj_val["H_small"], window_len
        ),
        "test": build_sliding_window_dataset(
            traj_test["H_obs_small"], traj_test["H_small"], window_len
        ),
    }

