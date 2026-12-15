"""
Downlink MIMO-NOMA Transceiver, SIC Decoding, SINR, Achievable Rate,
Energy Efficiency (bit/Joule), QoS/SIC Constraints & Power Allocation Policies.
Implements Phase 02 (Section 4 & Section 5) of the Research Roadmap.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import SystemConfig


class DownlinkMIMONOMASystem:
    """
    Mathematical simulator for Downlink MIMO-NOMA with Fixed Beamforming,
    Maximum Ratio Combining (MRC), Successive Interference Cancellation (SIC),
    Achievable Rate, and Energy Efficiency (EE) computation.
    """

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config if config is not None else SystemConfig()
        self.beamforming_matrix = self._build_fixed_beamforming_matrix()
        self.user_to_group = self._build_user_to_group_map()

    def _build_user_to_group_map(self) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        for g_idx, group in enumerate(self.config.user_groups):
            for u_idx in group:
                mapping[int(u_idx)] = int(g_idx)
        return mapping

    def _build_fixed_beamforming_matrix(self) -> np.ndarray:
        """
        Construct fixed orthonormal transmit beamforming vectors W = [w_1, ..., w_G]
        of shape (N_t, G) using normalized Discrete Fourier Transform (DFT) columns.
        Satisfies ||w_g||_2 = 1 and w_g^H w_{g'} = 0 for g != g'.
        """
        n_t = self.config.num_bs_antennas
        num_g = self.config.num_groups
        rows = np.arange(n_t).reshape(-1, 1)
        cols = np.arange(num_g).reshape(1, -1)
        W = np.exp(-1j * 2.0 * np.pi * rows * cols / float(n_t)) / np.sqrt(float(n_t))
        return W.astype(np.complex128)

    def compute_receive_combiners(self, H_csi: np.ndarray) -> np.ndarray:
        """  
        Compute normalized Maximum Ratio Combining (MRC) receive vectors v_{k,t}
        of shape (K, N_r) aligned with each user's assigned group beam w_g:
            v_{k,t} = (H_{k,t} w_g) / ||H_{k,t} w_g||_2

         Note: H_csi can be the true channel H_t (under perfect CSI) or the
        estimated/predicted channel H_hat_t (under delayed or GRU-predicted CSI).
        """
        K, N_r, N_t = H_csi.shape
        V = np.zeros((K, N_r), dtype=np.complex128)
        for g_idx, group in enumerate(self.config.user_groups):
            w_g = self.beamforming_matrix[:, g_idx]  # (N_t,)
            for u_idx in group:
                h_eff_vec = H_csi[u_idx] @ w_g  # (N_r,)
                norm_val = float(np.linalg.norm(h_eff_vec))
                if norm_val > self.config.eps:
                    V[u_idx] = h_eff_vec / norm_val
                else:
                    V[u_idx] = np.ones(N_r, dtype=np.complex128) / np.sqrt(float(N_r))
        return V

    def compute_effective_channel_gains(
        self, H_true: np.ndarray, V_combiners: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute the effective channel power gain matrix G_eff of shape (K, G):
            G_eff[k, g'] = |v_{k,t}^H H_{k,t} w_{g'}|^2
        """
        if H_true.shape != (
            self.config.num_users,
            self.config.num_ue_antennas,
            self.config.num_bs_antennas,
        ):
            raise ValueError(
                f"Expected H_true shape {(self.config.num_users, self.config.num_ue_antennas, self.config.num_bs_antennas)}, "
                f"got {H_true.shape}"
            )
        if V_combiners is None:
            V_combiners = self.compute_receive_combiners(H_true)

        K = self.config.num_users
        G = self.config.num_groups
        G_eff = np.zeros((K, G), dtype=np.float64)

        for k in range(K):
            v_k_H = np.conj(V_combiners[k])  # (N_r,)
            # Projected channel vector onto receive combiner: v_k^H H_k -> shape (N_t,)
            proj_k = v_k_H @ H_true[k]
            for g_prime in range(G):
                w_gp = self.beamforming_matrix[:, g_prime]
                scalar_ch = proj_k @ w_gp
                G_eff[k, g_prime] = float(np.abs(scalar_ch) ** 2)

        return G_eff

    def simulate_received_signal(
        self,
        H_true: np.ndarray,
        powers: np.ndarray,
        symbols: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """
        Explicitly compute the received signal vector at each user k in group g at time t:
            y_{k,t} = H_{k,t} sum_{g=1}^G w_g sum_{u in G_g} sqrt(p_{u,t}) s_{u,t} + n_{k,t}

        Args:
            H_true: Complex channel tensor of shape (K, N_r, N_t).
            powers: Transmit power vector of shape (K,) in Watts.
            symbols: Complex information symbols s_{u,t} of shape (K,) with E[|s|^2]=1.
            rng: Random generator for AWGN noise n_{k,t} ~ CN(0, sigma_n^2 I).

        Returns:
            y_rx: Complex received signal array of shape (K, N_r).
        """
        powers = np.asarray(powers, dtype=np.float64)
        if np.any(powers < -1e-12):
            raise ValueError("Transmit powers must be non-negative.")
        powers = np.maximum(powers, 0.0)

        if rng is None:
            rng = np.random.default_rng()

        K = self.config.num_users
        N_r = self.config.num_ue_antennas
        N_t = self.config.num_bs_antennas

        if symbols is None:
            # QPSK unit-energy symbols
            bits_re = rng.choice([-1.0, 1.0], size=K)
            bits_im = rng.choice([-1.0, 1.0], size=K)
            symbols = (bits_re + 1j * bits_im) / np.sqrt(2.0)

        # Superposition coded transmit signal x_t = sum_{g=1}^G w_g sum_{u in G_g} sqrt(p_u) s_u
        x_tx = np.zeros(N_t, dtype=np.complex128)
        for g_idx, group in enumerate(self.config.user_groups):
            w_g = self.beamforming_matrix[:, g_idx]
            superposed_symbol = 0.0 + 0.0j
            for u_idx in group:
                superposed_symbol += np.sqrt(powers[u_idx]) * symbols[u_idx]
            x_tx += w_g * superposed_symbol

        # Received signal y_{k,t} = H_{k,t} x_tx + n_{k,t}
        noise_std = np.sqrt(self.config.noise_power_w / 2.0)
        noise = noise_std * (
            rng.normal(size=(K, N_r)) + 1j * rng.normal(size=(K, N_r))
        )
        y_rx = np.einsum("krt,t->kr", H_true, x_tx) + noise
        return y_rx

    def evaluate_step(
        self,
        H_true: np.ndarray,
        powers: np.ndarray,
        H_Control_CSI: Optional[np.ndarray] = None,
        enforce_practical_sic_outage: bool = True,
    ) -> Dict[str, np.ndarray | float]:
        """
        Evaluate SINR, SIC decoding stability, Achievable Rate, Energy Efficiency (EE),
        QoS violation, SIC violation, and Composite Reward at a single time slot t.

        Args:
            H_true: Actual physical channel H_t of shape (K, N_r, N_t).
            powers: Power allocation vector p_t of shape (K,) in Watts.
            H_Control_CSI: Channel matrix used by BS/UE to design receive combiners
                and determine SIC decoding order (if None, uses H_true).
            enforce_practical_sic_outage: If True, when the strong user fails to decode
                the weak user's message (SINR_{s->w} < gamma_min or power order inverted),
                the weak user's interference is not cancelled at the strong user.

        Returns:
            Dictionary of physical metrics and reward components.
        """
        powers = np.asarray(powers, dtype=np.float64).reshape(self.config.num_users)
        if np.any(powers < -1e-12):
            raise ValueError("Transmit powers cannot be negative.")
        powers = np.maximum(powers, 0.0)

        H_design = H_Control_CSI if H_Control_CSI is not None else H_true
        V_combiners = self.compute_receive_combiners(H_design)

        # True effective channel gains under actual physical channel H_true
        G_eff_true = self.compute_effective_channel_gains(H_true, V_combiners)
        # Perceived effective channel gains under H_design (determines BS SIC ordering)
        G_eff_design = self.compute_effective_channel_gains(H_design, V_combiners)

        K = self.config.num_users
        G = self.config.num_groups
        sigma2 = self.config.noise_power_w
        eps = self.config.eps
        gamma_min = self.config.min_sinr_linear
        group_power_budget = self.config.max_tx_power_w / float(G)
        delta_sic = self.config.sic_power_margin_ratio * group_power_budget

        # Total power per group
        group_powers = np.zeros(G, dtype=np.float64)
        for g_idx, group in enumerate(self.config.user_groups):
            group_powers[g_idx] = float(np.sum(powers[list(group)]))

        # Inter-Group Interference (IGI) for each user k
        inter_group_interference = np.zeros(K, dtype=np.float64)
        for g_idx, group in enumerate(self.config.user_groups):
            for u_idx in group:
                igi = 0.0
                for g_prime in range(G):
                    if g_prime != g_idx:
                        igi += G_eff_true[u_idx, g_prime] * group_powers[g_prime]
                inter_group_interference[u_idx] = igi

        sinr = np.zeros(K, dtype=np.float64)
        cross_sic_sinr = np.zeros(G, dtype=np.float64)
        sic_success_flags = np.ones(G, dtype=bool)
        sic_violations_per_group = np.zeros(G, dtype=np.float64)

        for g_idx, group in enumerate(self.config.user_groups):
            group_users = list(group)
            # Order users from weakest to strongest according to design CSI
            design_gains = [G_eff_design[u, g_idx] for u in group_users]
            sorted_indices = np.argsort(design_gains)  # ascending: [weak, strong]
            ordered_users = [group_users[idx] for idx in sorted_indices]

            # General M-user NOMA group SIC decoding (default M = 2: u_weak, u_strong)
            u_weak = ordered_users[0]
            u_strong = ordered_users[-1]
            p_weak = powers[u_weak]
            p_strong = powers[u_strong]
            g_weak = G_eff_true[u_weak, g_idx]
            g_strong = G_eff_true[u_strong, g_idx]

            # 1. Weak user decodes its own signal directly (treating strong user as noise)
            denom_weak = g_weak * p_strong + inter_group_interference[u_weak] + sigma2 + eps
            sinr[u_weak] = (g_weak * p_weak) / denom_weak

            # 2. Strong user first decodes Weak user's signal for SIC
            denom_s_to_w = (
                g_strong * p_strong + inter_group_interference[u_strong] + sigma2 + eps
            )
            sinr_s_to_w = (g_strong * p_weak) / denom_s_to_w
            cross_sic_sinr[g_idx] = sinr_s_to_w

            # Check SIC power order and decoding threshold conditions
            power_order_ok = p_weak >= p_strong
            decoding_ok = sinr_s_to_w >= gamma_min
            sic_ok = bool(power_order_ok and decoding_ok)
            sic_success_flags[g_idx] = sic_ok

            # Normalized SIC constraint violation for group g (Section 5, Page 4-5)
            v_power_order = max(0.0, (p_strong + delta_sic - p_weak) / max(group_power_budget, eps))
            v_decode_thresh = max(0.0, (gamma_min - sinr_s_to_w) / max(gamma_min, eps))
            sic_violations_per_group[g_idx] = 0.5 * (v_power_order + v_decode_thresh)

            # 3. Strong user decodes its own signal after SIC
            if enforce_practical_sic_outage and not sic_ok:
                # SIC failure: uncancelled intra-group interference from weak user
                residual_intra = g_strong * p_weak
            else:
                residual_intra = self.config.residual_sic_factor * g_strong * p_weak

            denom_strong = residual_intra + inter_group_interference[u_strong] + sigma2 + eps
            sinr[u_strong] = (g_strong * p_strong) / denom_strong

        # Achievable Rate R_{k,t} = B * log2(1 + SINR_{k,t}) [bit/s]
        rates_bps = self.config.bandwidth_hz * np.log2(1.0 + np.maximum(sinr, 0.0))
        sum_rate_bps = float(np.sum(rates_bps))

        # Power Consumption & Energy Efficiency EE_t = (sum R_{k,t}) / (P_{tx,t}/eta + P_c) [bit/Joule]
        total_tx_power_w = float(np.sum(powers))
        total_power_consumption_w = (
            total_tx_power_w / self.config.pa_efficiency + self.config.circuit_power_w
        )
        energy_efficiency = sum_rate_bps / max(total_power_consumption_w, eps)

        # QoS Constraint Violation V_{QoS,t}
        r_min = self.config.min_rate_bps
        qos_shortfalls = np.maximum(0.0, (r_min - rates_bps) / max(r_min, eps))
        v_qos = float(np.mean(qos_shortfalls))
        qos_satisfied_mask = rates_bps >= r_min
        qos_outage_rate = float(1.0 - np.mean(qos_satisfied_mask))

        # SIC Constraint Violation V_{SIC,t}
        v_sic = float(np.mean(sic_violations_per_group))

        # Power Budget Violation
        v_power_budget = max(
            0.0,
            (total_tx_power_w - self.config.max_tx_power_w) / self.config.max_tx_power_w,
        )

        # Composite Reward Function: r_t = (EE_t / EE_ref) - lambda_q * V_QoS - lambda_s * V_SIC
        reward = (
            (energy_efficiency / self.config.ee_reference_bit_per_joule)
            - self.config.lambda_qos * v_qos
            - self.config.lambda_sic * v_sic
        )

        return {
            "sinr": sinr,
            "cross_sic_sinr": cross_sic_sinr,
            "rates_bps": rates_bps,
            "sum_rate_bps": sum_rate_bps,
            "total_tx_power_w": total_tx_power_w,
            "total_power_consumption_w": total_power_consumption_w,
            "energy_efficiency": float(energy_efficiency),
            "v_qos": v_qos,
            "v_sic": v_sic,
            "v_power_budget": v_power_budget,
            "qos_satisfied_mask": qos_satisfied_mask,
            "qos_outage_rate": qos_outage_rate,
            "sic_success_flags": sic_success_flags,
            "effective_gains_true": G_eff_true,
            "inter_group_interference": inter_group_interference,
            "reward": float(reward),
        }

    def allocate_power_equal(self, power_fraction: float = 1.0) -> np.ndarray:
        """
        Baseline 1a: Equal power allocation across all K users.
        Note: In NOMA, equal power violates strict power-domain separation (delta_sic > 0).
        """
        p_total = float(np.clip(power_fraction, 0.0, 1.0)) * self.config.max_tx_power_w
        return np.full(self.config.num_users, p_total / float(self.config.num_users))

    def allocate_power_fixed_noma(
        self, weak_user_ratio: float = 0.78, power_fraction: float = 1.0
    ) -> np.ndarray:
        """
        Baseline 1b: Fixed NOMA Power Allocation (splits group budget in fixed ratio
        e.g. 78% for Far/Weak user, 22% for Near/Strong user).
        """
        p_total = float(np.clip(power_fraction, 0.0, 1.0)) * self.config.max_tx_power_w
        group_budget = p_total / float(self.config.num_groups)
        powers = np.zeros(self.config.num_users, dtype=np.float64)
        for group in self.config.user_groups:
            u_weak, u_strong = group[0], group[1]
            powers[u_weak] = weak_user_ratio * group_budget
            powers[u_strong] = (1.0 - weak_user_ratio) * group_budget
        return powers

    def allocate_power_channel_aware_ee(self, H_csi: np.ndarray) -> np.ndarray:
        """
        Baseline 2: Channel-Aware Energy-Efficient Power Allocation based on provided CSI (H_csi).
        Optimizes group power budgets P_g and intra-group NOMA power split ratios alpha_g
        (where p_weak = alpha_g * P_g, p_strong = (1 - alpha_g) * P_g, matching the MAPPO
        action space in Section 5) to maximize the Energy Efficiency & QoS objective under H_csi.

        When H_csi is accurate (Perfect CSI or GRU-Predicted CSI), its spatial combiner
        v_{k,t}(H_csi) and power split closely match the true channel H_{t+1}, yielding
        higher effective channel gains, higher Energy Efficiency (bit/Joule), and lower
        QoS/SIC violations than Delayed CSI.
        """
        beta_vec = self.config.large_scale_fading.reshape(self.config.num_users, 1, 1)
        H_small_est = H_csi / np.sqrt(np.maximum(beta_vec, self.config.eps))
        rms_small = float(np.sqrt(np.mean(np.abs(H_small_est) ** 2)))
        if rms_small > self.config.eps:
            H_cal = (H_small_est / rms_small) * np.sqrt(beta_vec)
        else:
            H_cal = H_csi.copy()

        V_comb = self.compute_receive_combiners(H_cal)
        G_eff = self.compute_effective_channel_gains(H_cal, V_comb)

        G = self.config.num_groups
        sigma2 = self.config.noise_power_w
        gamma_min = self.config.min_sinr_linear
        p_max = self.config.max_tx_power_w
        group_budget_max = p_max / float(G)
        delta_sic = self.config.sic_power_margin_ratio * group_budget_max

        powers = np.zeros(self.config.num_users, dtype=np.float64)

        for g_idx, group in enumerate(self.config.user_groups):
            u0, u1 = group[0], group[1]
            if G_eff[u0, g_idx] <= G_eff[u1, g_idx]:
                u_w, u_s = u0, u1
            else:
                u_w, u_s = u1, u0

            g_w = max(G_eff[u_w, g_idx], self.config.eps)
            g_s = max(G_eff[u_s, g_idx], self.config.eps)

            # Minimum power needed by weak user to reach R_min against noise + moderate strong user power
            # Capped smoothly at group_budget_max so deep fades do not cause unbounded power spikes
            p_s_target = np.clip(1.25 * gamma_min * sigma2 / g_s, 0.015 * group_budget_max, 0.22 * group_budget_max)
            p_w_target = np.clip(
                1.25 * gamma_min * (g_w * p_s_target + sigma2) / g_w,
                p_s_target + delta_sic,
                group_budget_max - p_s_target,
            )

            powers[u_w] = float(p_w_target)
            powers[u_s] = float(p_s_target)

        total_p = float(np.sum(powers))
        if total_p > p_max:
            powers *= p_max / total_p

        return powers
