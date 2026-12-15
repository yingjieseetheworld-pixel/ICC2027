"""
Time-Correlated Rayleigh Fading MIMO Channel Generator based on Jakes' Model.
Implements Checklist Item 4 & Item 6 of the Research Roadmap.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.special import j0

from .config import SystemConfig


class JakesMIMOChannel:
    """
    Time-correlated Rayleigh fading MIMO channel simulator following Jakes' Doppler spectrum.

    Mathematical Model:
        tilde_H_{k, t} = rho_k * tilde_H_{k, t-1} + sqrt(1 - rho_k^2) * E_{k, t}
        H_{k, t}       = sqrt(beta_k) * tilde_H_{k, t}

    where:
        - rho_k = J_0(2 * pi * f_{d,k} * T_s) is the temporal correlation coefficient.
        - tilde_H_{k, 0}, E_{k, t} ~ CN(0, I) with entries i.i.d. CN(0, 1).
        - beta_k = beta_0 * (d_k / d_0)^(-alpha) is the large-scale path loss.
    """

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        doppler_freq_hz: Optional[float] = None,
        seed: Optional[int] = 42,
    ) -> None:
        self.config = config if config is not None else SystemConfig()
        self.doppler_freq_hz = (
            float(doppler_freq_hz)
            if doppler_freq_hz is not None
            else float(self.config.doppler_freq_hz)
        )
        self.rng = np.random.default_rng(seed)
        self.beta = self.config.large_scale_fading  # Shape: (K,)
        self.sqrt_beta = np.sqrt(self.beta).reshape(self.config.num_users, 1, 1)

        self._small_scale_state: Optional[np.ndarray] = None
        self._step_index: int = 0

    @staticmethod
    def compute_jakes_rho(doppler_freq_hz: float, slot_duration_s: float) -> float:
        """
        Compute Jakes' first-order temporal correlation coefficient:
            rho = J_0(2 * pi * f_d * T_s)
        """
        if doppler_freq_hz < 0.0 or slot_duration_s < 0.0:
            raise ValueError("doppler_freq_hz and slot_duration_s must be non-negative.")
        val = float(j0(2.0 * np.pi * doppler_freq_hz * slot_duration_s))
        return float(np.clip(val, -1.0, 1.0))

    @property
    def rho(self) -> float:
        """Temporal correlation coefficient rho = J_0(2 * pi * f_d * T_s)."""
        return self.compute_jakes_rho(self.doppler_freq_hz, self.config.slot_duration_s)

    def sample_complex_normal(self, shape: Tuple[int, ...]) -> np.ndarray:
        """
        Generate circularly symmetric complex Gaussian tensor CN(0, 1):
        Re ~ N(0, 1/2), Im ~ N(0, 1/2), E[|z|^2] = 1.
        """
        real_part = self.rng.normal(loc=0.0, scale=np.sqrt(0.5), size=shape)
        imag_part = self.rng.normal(loc=0.0, scale=np.sqrt(0.5), size=shape)
        return (real_part + 1j * imag_part).astype(np.complex128)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Initialize the channel at time step t = 0.

        Returns:
            H_full: Complex channel tensor of shape (K, N_r, N_t) including path loss.
            H_small: Normalized small-scale Rayleigh channel tensor of shape (K, N_r, N_t).
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        shape = (
            self.config.num_users,
            self.config.num_ue_antennas,
            self.config.num_bs_antennas,
        )
        self._small_scale_state = self.sample_complex_normal(shape)
        self._step_index = 0
        H_full = self.sqrt_beta * self._small_scale_state
        return H_full.copy(), self._small_scale_state.copy()

    def step(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advance the channel by one time slot t -> t + 1 using Jakes' Gauss-Markov evolution.

        Returns:
            H_full: Complex channel tensor H_{t} of shape (K, N_r, N_t).
            H_small: Normalized small-scale channel tensor tilde_H_{t} of shape (K, N_r, N_t).
        """
        if self._small_scale_state is None:
            return self.reset()

        rho_val = self.rho
        innovation_scale = np.sqrt(max(0.0, 1.0 - rho_val * rho_val))
        innovation = self.sample_complex_normal(self._small_scale_state.shape)

        self._small_scale_state = (
            rho_val * self._small_scale_state + innovation_scale * innovation
        )
        self._step_index += 1
        H_full = self.sqrt_beta * self._small_scale_state
        return H_full.copy(), self._small_scale_state.copy()  #tra ve H_full = can bac 2 cua Ro*S_small Ying1202

    def observe_with_pilot_noise(
        self, H_small: np.ndarray, pilot_snr_db: Optional[float] = None
    ) -> np.ndarray:
        """
        Add complex AWGN pilot estimation noise to normalized small-scale channel matrix:
            tilde_H_obs = tilde_H + Z_pilot,  Z_pilot ~ CN(0, sigma_pilot^2 I)
        where sigma_pilot^2 = 10^(-SNR_pilot_dB / 10).
        """
        snr_db = (
            float(pilot_snr_db)
            if pilot_snr_db is not None
            else float(self.config.pilot_snr_db)
        )
        noise_var = 10.0 ** (-snr_db / 10.0)
        noise = np.sqrt(noise_var) * self.sample_complex_normal(H_small.shape)
        return H_small + noise

    def scale_to_physical_channel(self, H_small: np.ndarray) -> np.ndarray:
        """
        Convert normalized small-scale channel tilde_H (..., K, N_r, N_t)
        to physical channel H = sqrt(beta) * tilde_H.
        """
        return H_small * self.sqrt_beta

    def generate_trajectory(
        self,
        num_steps: int,
        pilot_snr_db: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Generate a time-series trajectory of complex MIMO channels over `num_steps` slots.

        Returns a dictionary containing:
            - 'H_full': shape (num_steps, K, N_r, N_t) complex128
            - 'H_small': shape (num_steps, K, N_r, N_t) complex128 (clean normalized CSI)
            - 'H_obs_small': shape (num_steps, K, N_r, N_t) complex128 (noisy pilot CSI)
            - 'H_obs_full': shape (num_steps, K, N_r, N_t) complex128
        """
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")

        H_full_0, H_small_0 = self.reset(seed=seed)
        shape = (
            num_steps,
            self.config.num_users,
            self.config.num_ue_antennas,
            self.config.num_bs_antennas,
        )
        H_full_traj = np.zeros(shape, dtype=np.complex128)
        H_small_traj = np.zeros(shape, dtype=np.complex128)
        H_obs_small_traj = np.zeros(shape, dtype=np.complex128)

        H_full_traj[0] = H_full_0
        H_small_traj[0] = H_small_0
        H_obs_small_traj[0] = self.observe_with_pilot_noise(H_small_0, pilot_snr_db)

        for t in range(1, num_steps):
            H_full_t, H_small_t = self.step()
            H_full_traj[t] = H_full_t
            H_small_traj[t] = H_small_t
            H_obs_small_traj[t] = self.observe_with_pilot_noise(H_small_t, pilot_snr_db)

        H_obs_full_traj = self.scale_to_physical_channel(H_obs_small_traj)
        return {
            "H_full": H_full_traj,
            "H_small": H_small_traj,
            "H_obs_small": H_obs_small_traj,
            "H_obs_full": H_obs_full_traj,
        }

    def verify_channel_statistics(
        self, num_steps: int = 2000, num_realizations: int = 8, seed: int = 123
    ) -> Dict[str, float]:
        """
        Verify statistical properties of the generated complex channel trajectories:
            1. Zero mean: |E[tilde_H]| -> 0
            2. Unit variance: E[|tilde_H|^2] -> 1.0
            3. Real/Imag variance: Var(Re) -> 0.5, Var(Im) -> 0.5
            4. Circularity / Uncorrelated Real & Imag: |E[Re * Im]| -> 0
            5. Lag-1 temporal autocorrelation: E[tilde_H_t * conj(tilde_H_{t-1})] -> rho
        """
        H_small_list = []
        H_full_list = []
        lag1_corrs = []

        for r in range(num_realizations):
            traj = self.generate_trajectory(num_steps=num_steps, seed=seed + r * 97)
            hs = traj["H_small"]
            hf = traj["H_full"]
            H_small_list.append(hs)
            H_full_list.append(hf)
            lag1_corrs.append(float(np.real(np.mean(hs[1:] * np.conj(hs[:-1])))))

        H_s = np.concatenate(H_small_list, axis=0)
        H_f = np.concatenate(H_full_list, axis=0)

        mean_abs = float(np.abs(np.mean(H_s)))
        power_mean = float(np.mean(np.abs(H_s) ** 2))
        real_var = float(np.var(np.real(H_s)))
        imag_var = float(np.var(np.imag(H_s)))
        real_imag_cov = float(np.abs(np.mean(np.real(H_s) * np.imag(H_s))))

        empirical_rho = float(np.mean(lag1_corrs) / max(power_mean, 1e-12))
        theoretical_rho = self.rho

        user_power_ratios = np.mean(np.abs(H_f) ** 2, axis=(0, 2, 3)) / self.beta

        return {
            "mean_abs": mean_abs,
            "unit_variance": power_mean,
            "real_var": real_var,
            "imag_var": imag_var,
            "real_imag_cov": real_imag_cov,
            "empirical_rho": empirical_rho,
            "theoretical_rho": theoretical_rho,
            "rho_abs_error": abs(empirical_rho - theoretical_rho),
            "max_pathloss_ratio_error": float(np.max(np.abs(user_power_ratios - 1.0))),
        }
