"""
Multi-Agent Gymnasium/PettingZoo-Style Environment for Downlink MIMO-NOMA Power Allocation.
Implements Section 5 of the Research Roadmap:
- G = 2 NOMA Groups -> 2 MAPPO Agents
- Decentralized Observations o_{g,t}
- Centralized Global State s_t (for Centralized Critic)
- Continuous Actions a_{g,t} with Strict Power Budget Invariance
- Shared Reward Shaping: r_t = (EE_t / EE_ref) - lambda_q * V_QoS - lambda_s * V_SIC
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from ..system_model.config import SystemConfig
from ..system_model.channel import JakesMIMOChannel
from ..system_model.mimo_noma import DownlinkMIMONOMASystem
from ..csi_prediction.dataset import complex_to_real_imag


class MIMONOMAMultiAgentEnv:
    """
    Decentralized multi-agent reinforcement learning environment for Downlink MIMO-NOMA.
    Follows PettingZoo parallel environment design principles.
    """

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        episode_length: int = 50,
        doppler_freq_hz: float = 30.0,
        pilot_snr_db: float = 20.0,
        csi_mode: str = "perfect",  # "perfect" (Phase 04) or "custom" (Phase 05)
        seed: Optional[int] = 42,
    ) -> None:
        self.config = config if config is not None else SystemConfig()
        self.episode_length = int(episode_length)
        self.doppler_freq_hz = float(doppler_freq_hz)
        self.pilot_snr_db = float(pilot_snr_db)
        self.csi_mode = csi_mode

        self.channel = JakesMIMOChannel(
            config=self.config,
            doppler_freq_hz=self.doppler_freq_hz,
            seed=seed,
        )
        self.system = DownlinkMIMONOMASystem(config=self.config)

        self.agents: List[str] = [f"agent_{g}" for g in range(self.config.num_groups)]
        self.num_agents: int = len(self.agents)

        # Action space: 2 continuous actions per agent in [-1.0, 1.0]
        # action[0]: group total power P_g in [0, P_max / G]
        # action[1]: weak user power split ratio alpha_g in [0.55, 0.95]
        self.action_dim: int = 2
        self.alpha_min: float = 0.55
        self.alpha_max: float = 0.95

        # Observation dimensions
        # Per-agent observation: 2 users * (2 * N_r * N_t real/imag) + 2 gains + 2 prev_powers + 2 QoS + 2 one-hot ID = 40
        self.obs_dim: int = (
            self.config.users_per_group * (2 * self.config.num_ue_antennas * self.config.num_bs_antennas)
            + self.config.users_per_group  # Effective gains on own beam
            + self.config.users_per_group  # Previous allocated powers
            + self.config.users_per_group  # Target QoS rates
            + self.num_agents              # One-hot agent ID
        )

        # Global state dimension for Centralized Critic
        # All K users channel (K * 2 * N_r * N_t) + all effective gains (K * G) + prev powers (K) + QoS (K) + power left (1)
        self.state_dim: int = (
            self.config.num_users * (2 * self.config.num_ue_antennas * self.config.num_bs_antennas)
            + (self.config.num_users * self.config.num_groups)
            + self.config.num_users
            + self.config.num_users
            + 1
        )

        self._current_step: int = 0
        self._H_true_t: Optional[np.ndarray] = None
        self._H_control_t: Optional[np.ndarray] = None
        self._prev_powers: np.ndarray = np.zeros(self.config.num_users, dtype=np.float64)

    def _get_local_observation(self, g_idx: int, H_csi: np.ndarray) -> np.ndarray:
        """
        Build local observation vector o_{g,t} for Agent g.
        Contains:
            - Normalized channel components for members of group g
            - Effective channel gains on beam w_g
            - Previous power allocation for group members
            - Normalized target QoS requirement
            - One-hot agent identity
        """
        group_ues = list(self.config.user_groups[g_idx])
        V_comb = self.system.compute_receive_combiners(H_csi)
        G_eff = self.system.compute_effective_channel_gains(H_csi, V_comb)

        # 1. Complex channel components for group members
        H_group_small = H_csi[group_ues] / np.sqrt(
            np.maximum(self.config.large_scale_fading[group_ues].reshape(-1, 1, 1), 1e-18)
        )
        ch_feats = complex_to_real_imag(H_group_small.reshape(-1)).astype(np.float64)

        # 2. Effective channel gains on own group beam
        gains = G_eff[group_ues, g_idx]
        gains_norm = np.log10(np.maximum(gains, 1e-15)) / 5.0  # Normalized scale

        # 3. Previous power allocation (normalized by fixed reference 1.0 W for P_max invariance)
        p_prev = self._prev_powers[group_ues] / 1.0

        # 4. Target QoS rates
        qos_req = np.full(len(group_ues), self.config.min_rate_bps / self.config.bandwidth_hz)

        # 5. One-hot agent ID
        agent_id = np.zeros(self.num_agents, dtype=np.float64)
        agent_id[g_idx] = 1.0

        obs = np.concatenate([ch_feats, gains_norm, p_prev, qos_req, agent_id]).astype(np.float64)
        return obs

    def _get_global_state(self, H_csi: np.ndarray) -> np.ndarray:
        """
        Construct global state s_t for Centralized Critic.
        Contains complete network CSI, all inter-group gains, total power usage, and QoS requirements.
        """
        V_comb = self.system.compute_receive_combiners(H_csi)
        G_eff = self.system.compute_effective_channel_gains(H_csi, V_comb)

        H_all_small = H_csi / np.sqrt(
            np.maximum(self.config.large_scale_fading.reshape(-1, 1, 1), 1e-18)
        )
        all_ch = complex_to_real_imag(H_all_small.reshape(-1)).astype(np.float64)
        all_gains = (np.log10(np.maximum(G_eff, 1e-15)) / 5.0).reshape(-1)
        prev_p = self._prev_powers / 1.0
        qos_all = np.full(self.config.num_users, self.config.min_rate_bps / self.config.bandwidth_hz)
        power_left = np.array([max(0.0, 1.0 - float(np.sum(self._prev_powers)) / self.config.max_tx_power_w)])

        state = np.concatenate([all_ch, all_gains, prev_p, qos_all, power_left]).astype(np.float64)
        return state

    def reset(
        self,
        seed: Optional[int] = None,
        custom_H_true: Optional[np.ndarray] = None,
        custom_H_control: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """
        Reset environment at the beginning of an episode.
        """
        self._current_step = 0
        self._prev_powers = np.zeros(self.config.num_users, dtype=np.float64)

        if custom_H_true is not None:
            self._H_true_t = custom_H_true
            self._H_control_t = custom_H_control if custom_H_control is not None else custom_H_true
        else:
            H_full_0, _ = self.channel.reset(seed=seed)
            self._H_true_t = H_full_0
            if self.csi_mode == "perfect":
                self._H_control_t = H_full_0.copy()
            else:
                self._H_control_t = H_full_0.copy()

        observations = {
            self.agents[g]: self._get_local_observation(g, self._H_control_t)
            for g in range(self.num_agents)
        }
        global_state = self._get_global_state(self._H_control_t)
        return observations, global_state

    def action_to_power(self, actions: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Convert continuous actions a_{g,t} in [-1.0, 1.0]^2 to physical transmit power p_{k,t}.
        Guarantees:
            1. Total group power P_g in [0, P_max / G]
            2. Weak user power ratio alpha_g in [0.55, 0.95] (strictly p_weak > p_strong)
            3. Global transmit power sum_{k=1}^K p_{k,t} <= P_max is satisfied strictly!
        """
        if self._H_control_t is None:
            self.reset()
        assert self._H_control_t is not None

        powers = np.zeros(self.config.num_users, dtype=np.float64)
        p_group_max = self.config.max_tx_power_w / float(self.num_agents)

        p_min_g = 1.0e-3   # 1 mW (0 dBm) minimum per-cluster power
        p_ref_g = 1.0      # 1 W per-cluster log-scale upper reference

        for g_idx, agent_name in enumerate(self.agents):
            act = np.clip(actions[agent_name], -1.0, 1.0)
            # Log-scale sigmoid mapping to physical power [P_min, P_ref], strictly clipped at P_max / G
            u_p = 1.0 / (1.0 + np.exp(-3.0 * act[0]))
            u_alpha = 1.0 / (1.0 + np.exp(-3.0 * act[1]))

            # Physical group power P_g strictly satisfying P_g <= P_max / G (guarantees EE monotonicity)
            p_raw_g = p_min_g * ((p_ref_g / p_min_g) ** u_p)
            p_g = float(min(p_raw_g, p_group_max))
            # Intra-group weak user ratio alpha_g
            alpha_g = float(self.alpha_min + (self.alpha_max - self.alpha_min) * u_alpha)

            group_ues = self.config.user_groups[g_idx]
            # Order UEs by design channel gain: [weak, strong]
            V_comb = self.system.compute_receive_combiners(self._H_control_t)
            G_eff = self.system.compute_effective_channel_gains(self._H_control_t, V_comb)
            u0, u1 = group_ues[0], group_ues[1]
            u_weak, u_strong = (u0, u1) if G_eff[u0, g_idx] <= G_eff[u1, g_idx] else (u1, u0)

            powers[u_weak] = alpha_g * p_g
            powers[u_strong] = (1.0 - alpha_g) * p_g

        # Numerical safety projection
        total_p = float(np.sum(powers))
        if total_p > self.config.max_tx_power_w:
            powers = powers * (self.config.max_tx_power_w / total_p)

        return powers

    def step(
        self,
        actions: Dict[str, np.ndarray],
        custom_next_H_true: Optional[np.ndarray] = None,
        custom_next_H_control: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, Dict[str, float], Dict[str, bool], Dict[str, Union[float, np.ndarray]]]:
        """
        Execute one environment transition:
            1. Convert actions to physical powers p_t
            2. Evaluate Downlink MIMO-NOMA metrics on H_true_t
            3. Advance channel t -> t + 1
            4. Compute shared reward and local observations
        """
        powers = self.action_to_power(actions)
        self._prev_powers = powers.copy()

        # Evaluate physical communication performance
        eval_metrics = self.system.evaluate_step(
            H_true=self._H_true_t,
            powers=powers,
            H_Control_CSI=self._H_control_t,
            enforce_practical_sic_outage=True,
        )

        reward = float(eval_metrics["reward"])
        rewards = {agent: reward for agent in self.agents}

        self._current_step += 1
        done = bool(self._current_step >= self.episode_length)
        dones = {agent: done for agent in self.agents}

        # Advance channel
        if custom_next_H_true is not None:
            self._H_true_t = custom_next_H_true
            self._H_control_t = (
                custom_next_H_control if custom_next_H_control is not None else custom_next_H_true
            )
        else:
            H_next_full, _ = self.channel.step()
            self._H_true_t = H_next_full
            if self.csi_mode == "perfect":
                self._H_control_t = H_next_full.copy()
            else:
                self._H_control_t = H_next_full.copy()

        next_observations = {
            self.agents[g]: self._get_local_observation(g, self._H_control_t)
            for g in range(self.num_agents)
        }
        next_global_state = self._get_global_state(self._H_control_t)

        info = {
            "energy_efficiency": float(eval_metrics["energy_efficiency"]),
            "sum_rate_bps": float(eval_metrics["sum_rate_bps"]),
            "total_tx_power_w": float(eval_metrics["total_tx_power_w"]),
            "v_qos": float(eval_metrics["v_qos"]),
            "v_sic": float(eval_metrics["v_sic"]),
            "qos_outage_rate": float(eval_metrics["qos_outage_rate"]),
            "sic_success_rate": float(np.mean(eval_metrics["sic_success_flags"])),
            "powers": powers,
        }

        return next_observations, next_global_state, rewards, dones, info
