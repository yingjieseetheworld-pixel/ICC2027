"""
System Configuration for Downlink MIMO-NOMA (Phase 2 System Model Spec v1.0).
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class SystemConfig:
    """
    Configuration parameters for the Downlink MIMO-NOMA system model,
    strictly following Section 3 & Section 4 of the Research Roadmap.
    """

    # Topology & Antenna Configuration (Section 3, Page 2)
    num_bs_antennas: int = 4          # N_t: 4 transmit antennas at Base Station
    num_users: int = 4                # K: 4 users (UEs)
    num_ue_antennas: int = 2          # N_r: 2 receive antennas per UE
    num_groups: int = 2               # G: 2 NOMA groups (also 2 MAPPO agents)

    # User Grouping: Group 0 -> UEs [0, 1], Group 1 -> UEs [2, 3]
    # In each group, index 0 is the Far (Weak) UE and index 1 is the Near (Strong) UE by default
    user_groups: List[Tuple[int, int]] = field(
        default_factory=lambda: [(0, 1), (2, 3)]
    )

    # Distances of UEs from BS in meters: (Far UE, Near UE) per group
    user_distances_m: Tuple[float, ...] = (110.0, 35.0, 125.0, 40.0)

    # Large-Scale Path Loss Parameters
    reference_distance_m: float = 1.0
    reference_path_loss_db: float = 30.0  # PL_0 at 1m (dB) -> beta_0 = 1e-3
    path_loss_exponent: float = 3.2       # alpha

    # Carrier, Bandwidth, and Time-Slot Parameters
    carrier_freq_hz: float = 2.4e9        # f_c = 2.4 GHz
    bandwidth_hz: float = 1.0e6           # B = 1 MHz
    slot_duration_s: float = 1.0e-3       # T_s = 1 ms
    doppler_freq_hz: float = 30.0         # Default maximum Doppler shift f_d (Hz)

    # Noise & Power Parameters (Section 4, Page 3)
    noise_power_w: float = 1.0e-13        # sigma_n^2 = -100 dBm (1e-13 W)
    max_tx_power_w: float = 1.0           # P_max = 1.0 W (30 dBm)
    pa_efficiency: float = 0.38           # eta = 0.38 (Power Amplifier efficiency)
    circuit_power_w: float = 1.0          # P_c = 1.0 W (Static hardware power)

    # QoS, SIC, and Reward Shaping Parameters (Section 5, Page 4-5)
    min_rate_bps: float = 1.0e6           # R_k^min = 1.0 Mbps per user
    sic_power_margin_ratio: float = 0.05  # Minimum power gap ratio delta_sic / (P_max/G)
    residual_sic_factor: float = 0.0      # xi_sic in [0, 1] (0 = ideal cancellation when SIC succeeds)
    ee_reference_bit_per_joule: float = 1.0e7  # EE_ref (10 Mbit/Joule) for reward normalization
    lambda_qos: float = 2.0               # Penalty weight lambda_q
    lambda_sic: float = 2.0               # Penalty weight lambda_s

    # GRU CSI Prediction Window Length (Section 4 - Phase 03, Page 3)
    csi_history_len: int = 8              # L = 8 time steps
    pilot_snr_db: float = 20.0            # Default pilot observation SNR (dB)

    # Numerical Stability Constant
    eps: float = 1.0e-30

    def __post_init__(self) -> None:
        if self.num_bs_antennas <= 0:
            raise ValueError("num_bs_antennas (N_t) must be positive.")
        if self.num_ue_antennas <= 0:
            raise ValueError("num_ue_antennas (N_r) must be positive.")
        if self.num_users <= 0 or self.num_groups <= 0:
            raise ValueError("num_users (K) and num_groups (G) must be positive.")
        if self.num_users % self.num_groups != 0:
            raise ValueError("num_users (K) must be divisible by num_groups (G).")
        if len(self.user_distances_m) != self.num_users:
            raise ValueError("Length of user_distances_m must equal num_users (K).")
        if not (0.0 < self.pa_efficiency <= 1.0):
            raise ValueError("pa_efficiency (eta) must be in (0, 1].")
        if self.max_tx_power_w <= 0.0 or self.circuit_power_w <= 0.0:
            raise ValueError("Power parameters P_max and P_c must be strictly positive.")
        if self.noise_power_w <= 0.0:
            raise ValueError("noise_power_w must be strictly positive.")

    @property
    def users_per_group(self) -> int:
        """Number of users per NOMA group M = K / G."""
        return self.num_users // self.num_groups

    @property
    def large_scale_fading(self) -> np.ndarray:
        """
        Compute large-scale path loss coefficients beta_k = beta_0 * (d_k / d_0)^(-alpha).
        Returns array of shape (K,).
        """
        beta_0 = 10.0 ** (-self.reference_path_loss_db / 10.0)
        distances = np.asarray(self.user_distances_m, dtype=np.float64)
        return beta_0 * np.power(distances / self.reference_distance_m, -self.path_loss_exponent)

    @property
    def min_sinr_linear(self) -> float:
        """Minimum required SINR threshold gamma_min = 2^(R_min / B) - 1."""
        return float(2.0 ** (self.min_rate_bps / self.bandwidth_hz) - 1.0)