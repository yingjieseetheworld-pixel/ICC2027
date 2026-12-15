"""
End-to-End Integrated Pipeline: GRU Complex CSI Predictor + Multi-Agent PPO (MAPPO).
Implements Phase 05 of the Research Roadmap:
- Strictly causal information flow (No future data leakage into policy)
- 4 Benchmarking CSI modes: "gru_predicted", "delayed_csi", "linear_ar1", "perfect_csi"
- Comprehensive evaluation of Energy Efficiency (EE), QoS satisfaction, SIC stability, and Power.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from ..system_model.config import SystemConfig
from ..system_model.channel import JakesMIMOChannel
from ..system_model.mimo_noma import DownlinkMIMONOMASystem
from ..csi_prediction.gru_predictor import GRUComplexCSIPredictor
from ..csi_prediction.baselines import PersistenceCSIPredictor, LinearAR1CSIPredictor
from ..mappo.environment import MIMONOMAMultiAgentEnv
from ..mappo.mappo_agent import MAPPOAgent


class EndToEndGRUMAPPOPipeline:
    """
    Closed-loop integration pipeline connecting GRU-based complex channel prediction
    with Multi-Agent PPO decentralized power allocation in Downlink MIMO-NOMA.
    """

    def __init__(
        self,
        config: Optional[SystemConfig] = None,
        gru_checkpoint_path: Optional[Union[str, Path]] = None,
        mappo_checkpoint_path: Optional[Union[str, Path]] = None,
        doppler_freq_hz: float = 30.0,
        pilot_snr_db: float = 15.0,
        seed: int = 42,
    ) -> None:
        self.config = config if config is not None else SystemConfig()
        self.doppler_freq_hz = float(doppler_freq_hz)
        self.pilot_snr_db = float(pilot_snr_db)
        self.window_len = int(self.config.csi_history_len)

        # 1. Physics Engine: Channel & Downlink MIMO-NOMA Transceiver
        self.channel = JakesMIMOChannel(
            config=self.config,
            doppler_freq_hz=self.doppler_freq_hz,
            seed=seed,
        )
        self.system = DownlinkMIMONOMASystem(config=self.config)

        # 2. Base RL Environment (used for feature extraction and action mapping)
        self.env = MIMONOMAMultiAgentEnv(
            config=self.config,
            episode_length=100,
            doppler_freq_hz=self.doppler_freq_hz,
            pilot_snr_db=self.pilot_snr_db,
            seed=seed,
        )

        # 3. GRU Complex CSI Predictor
        self.gru = GRUComplexCSIPredictor(
            window_len=self.window_len,
            hidden_dim=16,
            mode="per_link",
            seed=seed,
        )
        if gru_checkpoint_path is not None and Path(gru_checkpoint_path).exists():
            self.gru.load_weights(gru_checkpoint_path)

        # 4. Linear AR(1) and Persistence Baselines
        self.persist_baseline = PersistenceCSIPredictor()
        self.ar1_baseline = LinearAR1CSIPredictor()

        # 5. Multi-Agent PPO Controller
        self.mappo = MAPPOAgent(
            obs_dim=self.env.obs_dim,
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            num_agents=self.env.num_agents,
            seed=seed,
        )
        if mappo_checkpoint_path is not None and Path(mappo_checkpoint_path).exists():
            self.mappo.load_checkpoint(mappo_checkpoint_path)

    def run_trajectory_evaluation(
        self,
        num_steps: int = 200,
        csi_mode: str = "gru_predicted",
        seed: Optional[int] = None,
        deterministic: bool = True,
    ) -> Dict[str, Union[float, List[float], np.ndarray]]:
        """
        Execute an end-to-end evaluation run over `num_steps` time slots.

        Supported csi_mode:
            - "gru_predicted": Predict H_hat_{t+1} using trained GRU on L past pilot observations.
            - "delayed_csi": Use outdated H_obs_{t} as control CSI.
            - "linear_ar1": Use single-step autoregressive linear prediction a_1 * H_obs_{t}.
            - "perfect_csi": Use true future channel H_{t+1} (Oracle benchmark).
        """
        valid_modes = ("gru_predicted", "delayed_csi", "linear_ar1", "perfect_csi")
        if csi_mode not in valid_modes:
            raise ValueError(f"csi_mode must be one of {valid_modes}, got {csi_mode}")

        total_steps = self.window_len + num_steps
        traj = self.channel.generate_trajectory(
            num_steps=total_steps,
            pilot_snr_db=self.pilot_snr_db,
            seed=seed,
        )

        H_true_full = traj["H_full"]           # Shape: (total_steps, K, N_r, N_t)
        H_small_true = traj["H_small"]         # Normalized clean small-scale channel
        H_small_obs = traj["H_obs_small"]      # Normalized noisy pilot channel

        # Fit AR(1) baseline strictly on the initial warm-up segment (zero test leakage)
        warmup_L = self.window_len
        if csi_mode == "linear_ar1":
            x_ar_fit = H_small_obs[:warmup_L - 1].reshape(warmup_L - 1, 1, self.config.num_users, self.config.num_ue_antennas, self.config.num_bs_antennas)
            y_ar_fit = H_small_true[1:warmup_L]
            self.ar1_baseline.fit(x_ar_fit, y_ar_fit)

        # Performance metric trackers
        ee_history: List[float] = []
        rate_history: List[float] = []
        qos_outage_history: List[float] = []
        sic_success_history: List[float] = []
        tx_power_history: List[float] = []
        reward_history: List[float] = []
        nmse_db_history: List[float] = []

        # Reset environment internal state
        self.env.reset(
            custom_H_true=H_true_full[warmup_L],
            custom_H_control=H_true_full[warmup_L],
        )

        for step_idx in range(num_steps):
            t_curr = warmup_L + step_idx          # Target step t+1 in trajectory
            t_past_start = t_curr - self.window_len

            # 1. Causal CSI History Window: [t-L+1 ... t]
            window_obs = H_small_obs[t_past_start : t_curr]  # Shape: (L, K, N_r, N_t)
            H_target_true = H_true_full[t_curr]              # Physical channel at t+1

            # 2. Extract Control CSI according to selected mode
            if csi_mode == "gru_predicted":
                h_small_hat = self.gru.predict_single_window(window_obs)
                H_control = self.channel.scale_to_physical_channel(h_small_hat)
                # Track prediction error NMSE (dB)
                err_pwr = np.sum(np.abs(H_control - H_target_true) ** 2)
                true_pwr = np.sum(np.abs(H_target_true) ** 2)
                nmse_db_history.append(float(10.0 * np.log10(max(err_pwr / max(true_pwr, 1e-18), 1e-18))))

            elif csi_mode == "delayed_csi":
                # Persistence: use observation at step t (last step in window)
                h_small_delayed = window_obs[-1]
                H_control = self.channel.scale_to_physical_channel(h_small_delayed)
                err_pwr = np.sum(np.abs(H_control - H_target_true) ** 2)
                true_pwr = np.sum(np.abs(H_target_true) ** 2)
                nmse_db_history.append(float(10.0 * np.log10(max(err_pwr / max(true_pwr, 1e-18), 1e-18))))

            elif csi_mode == "linear_ar1":
                win_5d = np.expand_dims(window_obs, axis=0)
                h_small_ar1 = self.ar1_baseline.predict(win_5d)[0]
                H_control = self.channel.scale_to_physical_channel(h_small_ar1)
                err_pwr = np.sum(np.abs(H_control - H_target_true) ** 2)
                true_pwr = np.sum(np.abs(H_target_true) ** 2)
                nmse_db_history.append(float(10.0 * np.log10(max(err_pwr / max(true_pwr, 1e-18), 1e-18))))

            elif csi_mode == "perfect_csi":
                H_control = H_target_true.copy()
                nmse_db_history.append(-100.0)

            # 3. Decentralized MAPPO Action Generation based on H_control
            obs_dict = {
                self.env.agents[g]: self.env._get_local_observation(g, H_control)
                for g in range(self.env.num_agents)
            }
            self.env._H_control_t = H_control

            actions, _ = self.mappo.select_actions(obs_dict, deterministic=deterministic)

            # 4. Map actions to transmit power p_{t+1}
            powers = self.env.action_to_power(actions)

            # 5. Physical measurement on actual channel H_target_true
            eval_metrics = self.system.evaluate_step(
                H_true=H_target_true,
                powers=powers,
                H_Control_CSI=H_control,
                enforce_practical_sic_outage=True,
            )

            # Update environment internal previous power
            self.env._prev_powers = powers.copy()

            ee_history.append(float(eval_metrics["energy_efficiency"]) / 1e6)  # Mbit/Joule
            rate_history.append(float(eval_metrics["sum_rate_bps"]) / 1e6)     # Mbps
            qos_outage_history.append(float(eval_metrics["qos_outage_rate"]) * 100.0)
            sic_success_history.append(float(np.mean(eval_metrics["sic_success_flags"])) * 100.0)
            tx_power_history.append(float(eval_metrics["total_tx_power_w"]))
            reward_history.append(float(eval_metrics["reward"]))

        return {
            "csi_mode": csi_mode,
            "mean_ee_mbit_per_joule": float(np.mean(ee_history)),
            "mean_sum_rate_mbps": float(np.mean(rate_history)),
            "mean_qos_outage_percent": float(np.mean(qos_outage_history)),
            "mean_sic_success_percent": float(np.mean(sic_success_history)),
            "mean_tx_power_w": float(np.mean(tx_power_history)),
            "mean_reward": float(np.mean(reward_history)),
            "mean_nmse_db": float(np.mean(nmse_db_history)),
            "ee_series": ee_history,
            "rate_series": rate_history,
            "qos_outage_series": qos_outage_history,
            "sic_success_series": sic_success_history,
        }
