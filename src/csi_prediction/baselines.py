"""
Baseline Complex CSI Predictors for Phase 03 Benchmarking:
1. PersistenceCSIPredictor (Delayed / Outdated CSI: H_hat_{t+1} = H_obs_t)
2. LinearAR1CSIPredictor (1-tap Linear Autoregressive Predictor: H_hat_{t+1} = w_1 * H_obs_t)
"""

import numpy as np


class PersistenceCSIPredictor:
    """
    Persistence Model (Outdated / Delayed CSI Baseline):
        H_hat_{t+1} = H_obs_{t}
    Takes the last observed complex channel matrix in the history window of length L.
    """

    def fit(self, X_complex: np.ndarray, Y_complex: np.ndarray) -> "PersistenceCSIPredictor":
        return self

    def predict(self, X_complex: np.ndarray) -> np.ndarray:
        """
        Args:
            X_complex: Complex history window tensor of shape (N, L, K, N_r, N_t).
        Returns:
            H_pred: Predicted complex channel tensor of shape (N, K, N_r, N_t).
        """
        return X_complex[:, -1].copy()


class LinearAR1CSIPredictor:
    """
    First-Order Linear Autoregressive (AR(1)) Complex Channel Predictor:
        H_hat_{t+1} = a_1 * H_obs_{t}
    Estimates complex scalar coefficient a_1 via Minimum Mean Square Error (Yule-Walker)
     strictly on the training set.
    """

    def __init__(self, reg_lambda: float = 1e-6) -> None:
        self.reg_lambda = float(reg_lambda)
        self.coeff_: complex = 1.0 + 0.0j

    def fit(self, X_complex: np.ndarray, Y_complex: np.ndarray) -> "LinearAR1CSIPredictor":
        x_last = X_complex[:, -1].reshape(-1)
        y_target = Y_complex.reshape(-1)
        num = np.sum(y_target * np.conj(x_last))
        den = np.sum(np.abs(x_last) ** 2) + self.reg_lambda
        self.coeff_ = complex(num / den)
        return self

    def predict(self, X_complex: np.ndarray) -> np.ndarray:
        return (self.coeff_ * X_complex[:, -1]).astype(np.complex128)


class KalmanLMMSECSIPredictor:
    """
    Causal Kalman / LMMSE Filter for Complex Gauss-Markov AR(1) Fading:
        h_t = rho * h_{t-1} + sqrt(1 - rho^2) * e_t,  y_t = h_t + n_t,  n_t ~ CN(0, sigma_p^2)
    Runs exact Bayes-optimal recursive filtering across the L-step noisy pilot window
    and outputs the one-step-ahead MMSE prediction h_hat_{t+1|t} = rho * h_hat_{t|t}.
    """

    def __init__(self, rho: float, pilot_snr_db: float = 15.0) -> None:
        self.rho = float(rho)
        self.sigma_p2 = float(10.0 ** (-pilot_snr_db / 10.0))

    def predict_single_window(self, window_complex: np.ndarray) -> np.ndarray:
        """
        Args:
            window_complex: shape (L, K, N_r, N_t)
        Returns:
            h_pred: shape (K, N_r, N_t)
        """
        L = window_complex.shape[0]
        rho = self.rho
        sp2 = self.sigma_p2
        q_proc = max(1.0 - rho * rho, 0.0)

        # Posterior initialization from first noisy pilot (prior variance = 1.0)
        k0 = 1.0 / (1.0 + sp2)
        h_est = k0 * window_complex[0]
        p_var = (1.0 - k0) * 1.0

        for tau in range(1, L):
            h_pred = rho * h_est
            p_pred = (rho * rho) * p_var + q_proc
            k_gain = p_pred / (p_pred + sp2)
            h_est = h_pred + k_gain * (window_complex[tau] - h_pred)
            p_var = (1.0 - k_gain) * p_pred

        return (rho * h_est).astype(np.complex128)

    def predict(self, X_complex: np.ndarray) -> np.ndarray:
        """
        Args:
            X_complex: shape (N, L, K, N_r, N_t)
        Returns:
            H_pred: shape (N, K, N_r, N_t)
        """
        return np.stack([self.predict_single_window(w) for w in X_complex], axis=0)


