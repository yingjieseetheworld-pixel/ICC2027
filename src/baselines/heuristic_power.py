"""
Conventional and Heuristic Power Allocation Baselines for Downlink MIMO-NOMA:
1. Equal Power Allocation (EPA): p_k = P_max / K
2. Fractional Transmit Power Allocation (FTPA): Channel-aware heuristic allocating power
   inversely proportional to effective channel gains to satisfy NOMA SIC constraints.
"""

from typing import Dict, Optional, Tuple
import numpy as np

from ..system_model.config import SystemConfig
from ..system_model.mimo_noma import DownlinkMIMONOMASystem


class EqualPowerBaseline:
    """
    Equal Power Allocation (EPA) Benchmark:
    Allocates equal power p_k = P_max / K to each user, independent of channel state.
    """

    def __init__(self, config: Optional[SystemConfig] = None) -> None:
        self.config = config if config is not None else SystemConfig()

    def allocate_power(self, p_max: Optional[float] = None) -> np.ndarray:
        p_budget = float(p_max) if p_max is not None else self.config.max_tx_power_w
        p_per_user = p_budget / float(self.config.num_users)
        return np.full(self.config.num_users, p_per_user, dtype=np.float64)


class FractionalPowerBaseline:
    """
    Fractional Transmit Power Allocation (FTPA) Channel-Aware Heuristic:
    For each NOMA cluster g, total group power P_g = P_max / G is allocated
    according to channel conditions:
        p_{g,k} = P_g * (g_k^(-alpha_ftpa)) / (sum_j g_j^(-alpha_ftpa))
    Ensures that weak users receive more power than strong users (p_weak > p_strong),
    satisfying the necessary condition for stable SIC decoding.
    """

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        alpha_ftpa: float = 0.6,
        alpha_min_split: float = 0.55,
        alpha_max_split: float = 0.95,
    ) -> None:
        self.config = config if config is not None else SystemConfig()
        self.alpha_ftpa = float(alpha_ftpa)
        self.alpha_min_split = float(alpha_min_split)
        self.alpha_max_split = float(alpha_max_split)
        self.system = DownlinkMIMONOMASystem(config=self.config)

    def allocate_power(
        self,
        H_csi: np.ndarray,
        p_max: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute power vector p in R^K based on available control CSI.
        """
        p_budget = float(p_max) if p_max is not None else self.config.max_tx_power_w
        p_group = p_budget / float(self.config.num_groups)

        V_comb = self.system.compute_receive_combiners(H_csi)
        G_eff = self.system.compute_effective_channel_gains(H_csi, V_comb)

        powers = np.zeros(self.config.num_users, dtype=np.float64)

        for g_idx, group_ues in enumerate(self.config.user_groups):
            u0, u1 = group_ues[0], group_ues[1]
            g0 = max(float(G_eff[u0, g_idx]), 1e-15)
            g1 = max(float(G_eff[u1, g_idx]), 1e-15)

            # Sort users: weak user (smaller gain) vs strong user (larger gain)
            if g0 <= g1:
                u_weak, u_strong = u0, u1
                g_weak, g_strong = g0, g1
            else:
                u_weak, u_strong = u1, u0
                g_weak, g_strong = g1, g0

            # FTPA power fraction for weak user
            inv_gain_w = g_weak ** (-self.alpha_ftpa)
            inv_gain_s = g_strong ** (-self.alpha_ftpa)
            ratio_w = inv_gain_w / (inv_gain_w + inv_gain_s)

            # Clamp ratio into [alpha_min_split, alpha_max_split] to guarantee strict SIC conditions
            ratio_w = float(np.clip(ratio_w, self.alpha_min_split, self.alpha_max_split))

            powers[u_weak] = ratio_w * p_group
            powers[u_strong] = (1.0 - ratio_w) * p_group

        # Numerical safety clamp
        total_p = float(np.sum(powers))
        if total_p > p_budget:
            powers = powers * (p_budget / total_p)

        return powers


class DinkelbachFPBaseline:
    """
    Classical Fractional Programming (Dinkelbach) Energy-Efficiency Optimizer:
    Iteratively solves the parametric subtractive problem:
        max_{p in P}  sum_k R_k(p) - q * (sum_k p_k / eta + P_c)
    updating q <- sum_k R_k(p*) / P_total(p*) until convergence.
    Uses L-BFGS-B in log-power / split-ratio coordinates under the exact same
    feasible set as MAPPO (P_g in [1e-3, P_max/G], alpha_g in [0.55, 0.95]).
    """

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        max_outer_iters: int = 5,
        tol: float = 1e-3,
        alpha_min: float = 0.55,
        alpha_max: float = 0.95,
    ) -> None:
        self.config = config if config is not None else SystemConfig()
        self.max_outer_iters = int(max_outer_iters)
        self.tol = float(tol)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.system = DownlinkMIMONOMASystem(config=self.config)

    def allocate_power(
        self,
        H_csi: np.ndarray,
        p_max: Optional[float] = None,
    ) -> np.ndarray:
        from scipy.optimize import minimize

        p_budget = float(p_max) if p_max is not None else self.config.max_tx_power_w
        G = self.config.num_groups
        p_group_max = p_budget / float(G)
        p_min_g = 1.0e-3
        eta = self.config.pa_efficiency
        p_c = self.config.circuit_power_w
        B = self.config.bandwidth_hz
        sigma2 = self.config.noise_power_w
        gamma_min = self.config.min_sinr_linear
        eps = self.config.eps

        V_comb = self.system.compute_receive_combiners(H_csi)
        G_eff = self.system.compute_effective_channel_gains(H_csi, V_comb)

        # Precompute weak/strong ordering per cluster from control CSI
        ordered_groups = []
        for g_idx, group_ues in enumerate(self.config.user_groups):
            u0, u1 = group_ues[0], group_ues[1]
            if G_eff[u0, g_idx] <= G_eff[u1, g_idx]:
                ordered_groups.append((u0, u1))
            else:
                ordered_groups.append((u1, u0))

        def vec_to_powers(x: np.ndarray) -> np.ndarray:
            powers = np.zeros(self.config.num_users, dtype=np.float64)
            for g_idx, (u_w, u_s) in enumerate(ordered_groups):
                p_g = float(np.exp(x[2 * g_idx]))
                alpha_g = float(x[2 * g_idx + 1])
                powers[u_w] = alpha_g * p_g
                powers[u_s] = (1.0 - alpha_g) * p_g
            return powers

        def eval_rate_and_power(x: np.ndarray) -> Tuple[float, float]:
            powers = vec_to_powers(x)
            group_p = [powers[u_w] + powers[u_s] for (u_w, u_s) in ordered_groups]
            sum_rate = 0.0
            for g_idx, (u_w, u_s) in enumerate(ordered_groups):
                igi_w = sum(G_eff[u_w, gp] * group_p[gp] for gp in range(G) if gp != g_idx)
                igi_s = sum(G_eff[u_s, gp] * group_p[gp] for gp in range(G) if gp != g_idx)
                g_w = G_eff[u_w, g_idx]
                g_s = G_eff[u_s, g_idx]
                p_w, p_s = powers[u_w], powers[u_s]

                sinr_w = (g_w * p_w) / (g_w * p_s + igi_w + sigma2 + eps)
                sinr_s_to_w = (g_s * p_w) / (g_s * p_s + igi_s + sigma2 + eps)
                res_intra = 0.0 if (p_w >= p_s and sinr_s_to_w >= gamma_min) else (g_s * p_w)
                sinr_s = (g_s * p_s) / (res_intra + igi_s + sigma2 + eps)
                sum_rate += B * (np.log2(1.0 + sinr_w) + np.log2(1.0 + sinr_s))

            p_tot = float(np.sum(powers)) / eta + p_c
            return float(sum_rate), p_tot

        bounds = []
        x0 = []
        for _ in range(G):
            bounds.append((np.log(p_min_g), np.log(max(p_group_max, p_min_g * 1.01))))
            bounds.append((self.alpha_min, self.alpha_max))
            x0.extend([np.log(min(0.03, p_group_max)), 0.80])
        x_curr = np.array(x0, dtype=np.float64)

        r0, p0 = eval_rate_and_power(x_curr)
        q = r0 / max(p0, eps)

        for _ in range(self.max_outer_iters):
            def neg_dinkelbach(x: np.ndarray) -> float:
                r_val, p_val = eval_rate_and_power(x)
                return -(r_val - q * p_val) / 1.0e6

            res = minimize(neg_dinkelbach, x_curr, method="L-BFGS-B", bounds=bounds, options={"maxiter": 25})
            x_curr = res.x
            r_new, p_new = eval_rate_and_power(x_curr)
            q_new = r_new / max(p_new, eps)
            if abs(q_new - q) / max(q, eps) < self.tol:
                break
            q = q_new

        return vec_to_powers(x_curr)


