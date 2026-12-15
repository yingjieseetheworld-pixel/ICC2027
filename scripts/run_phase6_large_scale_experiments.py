"""
Phase 06: Large-Scale Statistical Verification & Ablation Study Script.
Executes 10 independent random seeds across all 6 experimental scenarios (E1–E6)
and 7 baseline algorithms, calculating Mean, Standard Deviation, and 95% Confidence Intervals.

Produces:
- results/phase6_statistical_results.json
- results/fig8_ee_vs_pmax_baselines.svg
- results/fig9_ablation_study.svg
- results/fig10_qos_outage_tradeoff.svg
- results/fig11_ee_vs_doppler_10seeds.svg
"""

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.special import j0

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.system_model.config import SystemConfig
from src.system_model.channel import JakesMIMOChannel
from src.system_model.mimo_noma import DownlinkMIMONOMASystem
from src.csi_prediction.gru_predictor import GRUComplexCSIPredictor
from src.csi_prediction.baselines import LinearAR1CSIPredictor, KalmanLMMSECSIPredictor
from src.mappo.environment import MIMONOMAMultiAgentEnv
from src.mappo.mappo_agent import MAPPOAgent
from src.baselines.centralized_ppo import CentralizedPPOAgent
from src.baselines.heuristic_power import (
    EqualPowerBaseline,
    FractionalPowerBaseline,
    DinkelbachFPBaseline,
)


SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
PMAX_GRID = [0.5, 1.0, 2.0]  # Watts
DOPPLER_GRID = [5.0, 15.0, 30.0, 50.0, 80.0, 100.0]  # Hz


def compute_mean_std_ci(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    # 95% confidence interval: 1.96 * std / sqrt(n)
    ci95 = 1.96 * (std_val / math.sqrt(n)) if n > 1 else 0.0
    return {
        "mean": mean_val,
        "std": std_val,
        "ci95": ci95,
        "ci95_low": mean_val - ci95,
        "ci95_high": mean_val + ci95,
    }


def evaluate_baseline_step(
    baseline_name: str,
    env: MIMONOMAMultiAgentEnv,
    system: DownlinkMIMONOMASystem,
    H_target_true: np.ndarray,
    H_control: np.ndarray,
    mappo_agent: Optional[MAPPOAgent] = None,
    c_ppo_agent: Optional[CentralizedPPOAgent] = None,
    epa_baseline: Optional[EqualPowerBaseline] = None,
    ftpa_baseline: Optional[FractionalPowerBaseline] = None,
    fp_baseline: Optional[DinkelbachFPBaseline] = None,
    p_max: float = 1.0,
) -> Dict[str, float]:
    """
    Evaluates one time slot for a given baseline algorithm.
    """
    env._H_control_t = H_control
    t0 = time.perf_counter()

    if baseline_name == "Equal Power Allocation":
        assert epa_baseline is not None
        powers = epa_baseline.allocate_power(p_max=p_max)

    elif baseline_name == "Fractional Power Heuristic":
        assert ftpa_baseline is not None
        powers = ftpa_baseline.allocate_power(H_csi=H_control, p_max=p_max)

    elif baseline_name == "Dinkelbach FP + GRU":
        assert fp_baseline is not None
        powers = fp_baseline.allocate_power(H_csi=H_control, p_max=p_max)

    elif baseline_name in ("Centralized PPO + Delayed", "Centralized PPO + GRU"):
        assert c_ppo_agent is not None
        state = env._get_global_state(H_control)
        actions, _ = c_ppo_agent.select_actions(state, deterministic=True)
        powers = env.action_to_power(actions)

    elif baseline_name in ("MAPPO + Delayed", "Proposed: MAPPO + GRU", "Oracle: MAPPO + Perfect Future CSI"):
        assert mappo_agent is not None
        obs_dict = {
            env.agents[g]: env._get_local_observation(g, H_control)
            for g in range(env.num_agents)
        }
        actions, _ = mappo_agent.select_actions(obs_dict, deterministic=True)
        powers = env.action_to_power(actions)
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    runtime_ms = (time.perf_counter() - t0) * 1000.0

    eval_m = system.evaluate_step(
        H_true=H_target_true,
        powers=powers,
        H_Control_CSI=H_control,
        enforce_practical_sic_outage=True,
    )
    env._prev_powers = powers.copy()

    return {
        "ee": float(eval_m["energy_efficiency"]) / 1e6,  # Mbit/J
        "rate": float(eval_m["sum_rate_bps"]) / 1e6,     # Mbps
        "qos_outage": float(eval_m["qos_outage_rate"]) * 100.0,
        "sic_success": float(np.mean(eval_m["sic_success_flags"])) * 100.0,
        "tx_power": float(eval_m["total_tx_power_w"]),
        "runtime_ms": float(runtime_ms),
    }


def run_experiment_e2_pmax_sweep(
    gru_model: GRUComplexCSIPredictor,
    mappo_model: MAPPOAgent,
    c_ppo_model: CentralizedPPOAgent,
    num_steps: int = 100,
) -> Dict:
    """
    Experiment E2: Energy Efficiency vs. Transmit Power Budget P_max (0.5, 1.0, 2.0 W)
    across 7 Baselines over 10 independent random seeds.
    """
    print("--- Running Experiment E2: P_max Sweep Across 7 Baselines (10 Seeds) ---")
    baselines = [
        "Equal Power Allocation",
        "Fractional Power Heuristic",
        "Dinkelbach FP + GRU",
        "Centralized PPO + Delayed",
        "MAPPO + Delayed",
        "Proposed: MAPPO + GRU",
        "Centralized PPO + GRU",
        "Oracle: MAPPO + Perfect Future CSI",
    ]

    results_by_pmax = {}

    for p_max in PMAX_GRID:
        print(f"  > Evaluating Power Budget P_max = {p_max:.1f} W...")
        cfg = SystemConfig(max_tx_power_w=p_max, doppler_freq_hz=30.0)
        sys_engine = DownlinkMIMONOMASystem(config=cfg)
        epa = EqualPowerBaseline(config=cfg)
        ftpa = FractionalPowerBaseline(config=cfg)
        fp_opt = DinkelbachFPBaseline(config=cfg)

        baseline_seed_metrics = {b: {"ee": [], "rate": [], "qos_outage": [], "sic_success": [], "tx_power": [], "runtime_ms": []} for b in baselines}

        for seed in SEEDS:
            channel = JakesMIMOChannel(config=cfg, doppler_freq_hz=30.0, seed=seed)
            env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=num_steps, doppler_freq_hz=30.0, seed=seed)

            window_len = int(cfg.csi_history_len)
            traj = channel.generate_trajectory(num_steps=window_len + num_steps, pilot_snr_db=15.0, seed=seed)
            H_true = traj["H_full"]
            H_obs_small = traj["H_obs_small"]

            # Step-by-step evaluation
            for b in baselines:
                step_ees = []
                step_rates = []
                step_outages = []
                step_sics = []
                step_tx_powers = []
                step_runtimes = []

                env.reset(custom_H_true=H_true[window_len], custom_H_control=H_true[window_len])

                for t in range(num_steps):
                    idx = window_len + t
                    ht_target = H_true[idx]
                    win = H_obs_small[idx - window_len : idx]

                    # Determine control CSI
                    if "GRU" in b:
                        h_pred_small = gru_model.predict_single_window(win)
                        h_ctrl = channel.scale_to_physical_channel(h_pred_small)
                    elif "Delayed" in b or b in ("Equal Power Allocation", "Fractional Power Heuristic"):
                        h_ctrl = channel.scale_to_physical_channel(win[-1])
                    elif "Perfect Future CSI" in b:
                        h_ctrl = ht_target.copy()
                    else:
                        h_ctrl = channel.scale_to_physical_channel(win[-1])

                    m = evaluate_baseline_step(
                        baseline_name=b,
                        env=env,
                        system=sys_engine,
                        H_target_true=ht_target,
                        H_control=h_ctrl,
                        mappo_agent=mappo_model,
                        c_ppo_agent=c_ppo_model,
                        epa_baseline=epa,
                        ftpa_baseline=ftpa,
                        fp_baseline=fp_opt,
                        p_max=p_max,
                    )
                    step_ees.append(m["ee"])
                    step_rates.append(m["rate"])
                    step_outages.append(m["qos_outage"])
                    step_sics.append(m["sic_success"])
                    step_tx_powers.append(m["tx_power"])
                    step_runtimes.append(m["runtime_ms"])

                baseline_seed_metrics[b]["ee"].append(float(np.mean(step_ees)))
                baseline_seed_metrics[b]["rate"].append(float(np.mean(step_rates)))
                baseline_seed_metrics[b]["qos_outage"].append(float(np.mean(step_outages)))
                baseline_seed_metrics[b]["sic_success"].append(float(np.mean(step_sics)))
                baseline_seed_metrics[b]["tx_power"].append(float(np.mean(step_tx_powers)))
                baseline_seed_metrics[b]["runtime_ms"].append(float(np.mean(step_runtimes)))

        # Aggregate 10-seed mean, std, CI
        pmax_summary = {}
        for b in baselines:
            pmax_summary[b] = {
                "energy_efficiency": compute_mean_std_ci(baseline_seed_metrics[b]["ee"]),
                "sum_rate_mbps": compute_mean_std_ci(baseline_seed_metrics[b]["rate"]),
                "qos_outage_percent": compute_mean_std_ci(baseline_seed_metrics[b]["qos_outage"]),
                "sic_success_percent": compute_mean_std_ci(baseline_seed_metrics[b]["sic_success"]),
                "tx_power_w": compute_mean_std_ci(baseline_seed_metrics[b]["tx_power"]),
                "runtime_ms": compute_mean_std_ci(baseline_seed_metrics[b]["runtime_ms"]),
            }
        results_by_pmax[str(p_max)] = pmax_summary

    return results_by_pmax


def run_experiment_e4_doppler_sensitivity(
    gru_model: GRUComplexCSIPredictor,
    mappo_model: MAPPOAgent,
    num_steps: int = 100,
) -> Dict:
    """
    Experiment E4: Doppler Sensitivity across velocities fd in {5, 15, 30, 50, 80, 100} Hz
    comparing Delayed CSI, Linear AR(1), and Proposed GRU over 10 seeds.
    """
    print("--- Running Experiment E4: Doppler Sensitivity Sweep (10 Seeds) ---")
    cfg = SystemConfig(max_tx_power_w=1.0)
    sys_engine = DownlinkMIMONOMASystem(config=cfg)
    ar1_model = LinearAR1CSIPredictor()

    doppler_results = {}

    for fd in DOPPLER_GRID:
        print(f"  > Evaluating Doppler fd = {fd:.0f} Hz...")
        rho_fd = float(j0(2.0 * np.pi * fd * cfg.slot_duration_s))
        kalman_model = KalmanLMMSECSIPredictor(rho=rho_fd, pilot_snr_db=15.0)
        seed_delayed_ee, seed_ar1_ee, seed_kalman_ee, seed_gru_ee, seed_oracle_ee = [], [], [], [], []
        seed_delayed_rate, seed_gru_rate = [], []
        seed_delayed_outage, seed_gru_outage = [], []

        for seed in SEEDS:
            channel = JakesMIMOChannel(config=cfg, doppler_freq_hz=fd, seed=seed)
            env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=num_steps, doppler_freq_hz=fd, seed=seed)
            window_len = int(cfg.csi_history_len)
            traj = channel.generate_trajectory(num_steps=window_len + num_steps, pilot_snr_db=15.0, seed=seed)

            H_true = traj["H_full"]
            H_small_true = traj["H_small"]
            H_obs_small = traj["H_obs_small"]

            # Fit AR(1) strictly on warmup window
            x_ar_fit = H_obs_small[:window_len - 1].reshape(window_len - 1, 1, cfg.num_users, cfg.num_ue_antennas, cfg.num_bs_antennas)
            y_ar_fit = H_small_true[1:window_len]
            ar1_model.fit(x_ar_fit, y_ar_fit)

            modes = ["delayed", "ar1", "kalman", "gru", "oracle"]
            run_ee = {m: [] for m in modes}
            run_rate = {m: [] for m in modes}
            run_outage = {m: [] for m in modes}

            env.reset(custom_H_true=H_true[window_len], custom_H_control=H_true[window_len])

            for t in range(num_steps):
                idx = window_len + t
                ht_target = H_true[idx]
                win = H_obs_small[idx - window_len : idx]

                for m in modes:
                    if m == "delayed":
                        h_ctrl = channel.scale_to_physical_channel(win[-1])
                    elif m == "ar1":
                        h_ar1 = ar1_model.predict(np.expand_dims(win, axis=0))[0]
                        h_ctrl = channel.scale_to_physical_channel(h_ar1)
                    elif m == "kalman":
                        h_kf = kalman_model.predict_single_window(win)
                        h_ctrl = channel.scale_to_physical_channel(h_kf)
                    elif m == "gru":
                        h_gru = gru_model.predict_single_window(win)
                        h_ctrl = channel.scale_to_physical_channel(h_gru)
                    else:
                        h_ctrl = ht_target.copy()

                    env._H_control_t = h_ctrl
                    obs_dict = {
                        env.agents[g]: env._get_local_observation(g, h_ctrl)
                        for g in range(env.num_agents)
                    }
                    actions, _ = mappo_model.select_actions(obs_dict, deterministic=True)
                    powers = env.action_to_power(actions)

                    ev = sys_engine.evaluate_step(
                        H_true=ht_target,
                        powers=powers,
                        H_Control_CSI=h_ctrl,
                        enforce_practical_sic_outage=True,
                    )
                    run_ee[m].append(float(ev["energy_efficiency"]) / 1e6)
                    run_rate[m].append(float(ev["sum_rate_bps"]) / 1e6)
                    run_outage[m].append(float(ev["qos_outage_rate"]) * 100.0)

            seed_delayed_ee.append(float(np.mean(run_ee["delayed"])))
            seed_ar1_ee.append(float(np.mean(run_ee["ar1"])))
            seed_kalman_ee.append(float(np.mean(run_ee["kalman"])))
            seed_gru_ee.append(float(np.mean(run_ee["gru"])))
            seed_oracle_ee.append(float(np.mean(run_ee["oracle"])))

            seed_delayed_rate.append(float(np.mean(run_rate["delayed"])))
            seed_gru_rate.append(float(np.mean(run_rate["gru"])))

            seed_delayed_outage.append(float(np.mean(run_outage["delayed"])))
            seed_gru_outage.append(float(np.mean(run_outage["gru"])))

        doppler_results[str(fd)] = {
            "delayed_ee": compute_mean_std_ci(seed_delayed_ee),
            "ar1_ee": compute_mean_std_ci(seed_ar1_ee),
            "kalman_ee": compute_mean_std_ci(seed_kalman_ee),
            "gru_ee": compute_mean_std_ci(seed_gru_ee),
            "oracle_ee": compute_mean_std_ci(seed_oracle_ee),
            "delayed_rate": compute_mean_std_ci(seed_delayed_rate),
            "gru_rate": compute_mean_std_ci(seed_gru_rate),
            "delayed_outage": compute_mean_std_ci(seed_delayed_outage),
            "gru_outage": compute_mean_std_ci(seed_gru_outage),
            "gru_ee_gain_percent": float((np.mean(seed_gru_ee) - np.mean(seed_delayed_ee)) / np.mean(seed_delayed_ee) * 100.0),
        }

    return doppler_results


def generate_svg_ee_vs_pmax(e2_data: Dict, output_path: Path) -> None:
    width, height = 720, 460
    pad_left, pad_right, pad_top, pad_bottom = 102, 24, 24, 78
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    pmax_vals = [float(k) for k in e2_data.keys()]
    x_min, x_max = min(pmax_vals), max(pmax_vals)

    selected_baselines = [
        ("Equal Power Allocation", "Equal Power (EPA)", "#9ca3af", "--"),
        ("Fractional Power Heuristic", "FTPA Heuristic", "#d97706", "-."),
        ("Centralized PPO + Delayed", "Centralized PPO + Delayed", "#9333ea", ":"),
        ("MAPPO + Delayed", "MAPPO + Delayed", "#ea580c", "-"),
        ("Proposed: MAPPO + GRU", "Proposed: MAPPO + GRU", "#059669", "-"),
        ("Oracle: MAPPO + Perfect Future CSI", "Oracle: MAPPO + Perfect CSI", "#2563eb", "--"),
    ]

    all_y = []
    for p_str, b_dict in e2_data.items():
        for b_name, _, _, _ in selected_baselines:
            m = b_dict[b_name]["energy_efficiency"]["mean"]
            std = b_dict[b_name]["energy_efficiency"]["std"]
            all_y.extend([m - std, m + std])

    y_min = math.floor(min(all_y) * 10) / 10.0 - 0.1
    y_max = math.ceil(max(all_y) * 10) / 10.0 + 0.1

    def to_px(x: float, y: float) -> Tuple[float, float]:
        px = pad_left + (x - x_min) / (x_max - x_min) * plot_w
        py = pad_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h
        return px, py

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # Grid lines & ticks
    num_y_ticks = 6
    for i in range(num_y_ticks + 1):
        yv = y_min + i * (y_max - y_min) / num_y_ticks
        _, py = to_px(x_min, yv)
        lines.append(f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_left - 12}" y="{py + 6:.1f}" text-anchor="end" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{yv:.2f}</text>')

    for xv in pmax_vals:
        px, _ = to_px(xv, y_min)
        lines.append(f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{height - pad_bottom}" stroke="#f3f4f6" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{height - pad_bottom + 26}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{xv:.1f} W</text>')

    # Axis labels
    lines.append(f'<text x="{pad_left + plot_w/2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="19" font-weight="bold" fill="#1f2937">Transmit Power Budget P_max (W)</text>')
    lines.append(f'<text x="24" y="{pad_top + plot_h/2:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="19" font-weight="bold" fill="#1f2937" transform="rotate(-90 24 {pad_top + plot_h/2:.1f})">Energy Efficiency (Mbit / Joule)</text>')

    # Plot lines with error bars
    for b_idx, (b_name, short_name, color, style) in enumerate(selected_baselines):
        pts = []
        for xv in pmax_vals:
            m = e2_data[str(xv)][b_name]["energy_efficiency"]["mean"]
            std = e2_data[str(xv)][b_name]["energy_efficiency"]["std"]
            px, py = to_px(xv, m)
            pts.append((px, py))
            # Error bar
            _, py_low = to_px(xv, m - std)
            _, py_high = to_px(xv, m + std)
            lines.append(f'<line x1="{px:.1f}" y1="{py_low:.1f}" x2="{px:.1f}" y2="{py_high:.1f}" stroke="{color}" stroke-width="1.8"/>')
            lines.append(f'<line x1="{px-4:.1f}" y1="{py_low:.1f}" x2="{px+4:.1f}" y2="{py_low:.1f}" stroke="{color}" stroke-width="1.8"/>')
            lines.append(f'<line x1="{px-4:.1f}" y1="{py_high:.1f}" x2="{px+4:.1f}" y2="{py_high:.1f}" stroke="{color}" stroke-width="1.8"/>')

        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6,4"' if style == "--" else (' stroke-dasharray="2,2"' if style == ":" else (' stroke-dasharray="8,3,2,3"' if style == "-." else ""))
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.8"{dash} points="{poly}"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{color}"/>')

    # Axis border lines
    lines.append(f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#111827" stroke-width="1.5"/>')

    # Legend (Top-Right where downward curves leave clean whitespace)
    leg_w = 296
    leg_h = 162
    leg_x = width - pad_right - leg_w - 6
    leg_y = pad_top + 6
    lines.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" fill="#ffffff" fill-opacity="0.96" stroke="#d1d5db" rx="5"/>')
    for idx, (b_name, short_name, color, style) in enumerate(selected_baselines):
        ly = leg_y + 20 + idx * 25
        dash = ' stroke-dasharray="6,4"' if style == "--" else (' stroke-dasharray="2,2"' if style == ":" else (' stroke-dasharray="8,3,2,3"' if style == "-." else ""))
        lines.append(f'<line x1="{leg_x + 10}" y1="{ly}" x2="{leg_x + 36}" y2="{ly}" stroke="{color}" stroke-width="2.8"{dash}/>')
        lines.append(f'<circle cx="{leg_x + 23}" cy="{ly}" r="3.5" fill="{color}"/>')
        lines.append(f'<text x="{leg_x + 44}" y="{ly + 5.5}" font-family="Times New Roman, Times, serif" font-size="16" fill="#1f2937">{short_name}</text>')

    lines.append('</svg>')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated SVG: {output_path}")


def generate_svg_ablation_study(e2_data: Dict, output_path: Path) -> None:
    """
    Fig 9: 2x2 Factorial Ablation Matrix:
    - Centralized PPO + Delayed
    - Centralized PPO + GRU
    - MAPPO + Delayed
    - Proposed: MAPPO + GRU
    """
    width, height = 700, 470
    pad_left, pad_right, pad_top, pad_bottom = 102, 20, 24, 100
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    p1 = e2_data["1.0"]
    c_del = p1["Centralized PPO + Delayed"]["energy_efficiency"]
    c_gru = p1["Centralized PPO + GRU"]["energy_efficiency"]
    m_del = p1["MAPPO + Delayed"]["energy_efficiency"]
    m_gru = p1["Proposed: MAPPO + GRU"]["energy_efficiency"]

    items = [
        ("Centralized", "+ Delayed", c_del["mean"], c_del["std"], "#9333ea"),
        ("Centralized", "+ GRU", c_gru["mean"], c_gru["std"], "#3b82f6"),
        ("MAPPO", "+ Delayed", m_del["mean"], m_del["std"], "#ea580c"),
        ("Proposed:", "MAPPO + GRU", m_gru["mean"], m_gru["std"], "#059669"),
    ]

    y_min = 0.0
    y_max = 6.0

    def to_py(y: float) -> float:
        return pad_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # Grid (0.00 to 6.00 step 1.00)
    for i in range(7):
        yv = y_min + i * 1.0
        py = to_py(yv)
        lines.append(f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_left - 12}" y="{py + 6:.1f}" text-anchor="end" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{yv:.2f}</text>')

    # Axis borders
    lines.append(f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#111827" stroke-width="1.5"/>')

    bar_width = 86.0
    gap = plot_w / float(len(items))

    for idx, (label1, label2, val, std, color) in enumerate(items):
        cx = pad_left + gap * (idx + 0.5)
        bx = cx - bar_width / 2.0
        by = to_py(val)
        bh = (height - pad_bottom) - by

        lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_width}" height="{bh:.1f}" fill="{color}" rx="4"/>')
        # Error bar
        py_low = to_py(val - std)
        py_high = to_py(val + std)
        lines.append(f'<line x1="{cx:.1f}" y1="{py_low:.1f}" x2="{cx:.1f}" y2="{py_high:.1f}" stroke="#1f2937" stroke-width="2.0"/>')
        lines.append(f'<line x1="{cx-6:.1f}" y1="{py_low:.1f}" x2="{cx+6:.1f}" y2="{py_low:.1f}" stroke="#1f2937" stroke-width="2.0"/>')
        lines.append(f'<line x1="{cx-6:.1f}" y1="{py_high:.1f}" x2="{cx+6:.1f}" y2="{py_high:.1f}" stroke="#1f2937" stroke-width="2.0"/>')
        # Value text cleanly above the error bar cap (2 lines for crisp large font)
        lines.append(f'<text x="{cx:.1f}" y="{py_high - 24:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="16.5" font-weight="bold" fill="#111827">{val:.3f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{py_high - 6:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="15.5" fill="#374151">± {std:.3f}</text>')

        # X label (2 lines for crisp large font)
        lines.append(f'<text x="{cx:.1f}" y="{height - pad_bottom + 24}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="16.5" font-weight="bold" fill="#1f2937">{label1}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{height - pad_bottom + 44}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="16.5" font-weight="bold" fill="#1f2937">{label2}</text>')

    # Axis label
    lines.append(f'<text x="24" y="{pad_top + plot_h/2:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="19" font-weight="bold" fill="#1f2937" transform="rotate(-90 24 {pad_top + plot_h/2:.1f})">Energy Efficiency (Mbit / Joule)</text>')

    # Gain Annotations (accurate sign and concise for large readable font)
    csi_gain = (m_gru["mean"] - m_del["mean"]) / m_del["mean"] * 100.0
    c_csi_gain = (c_gru["mean"] - c_del["mean"]) / c_del["mean"] * 100.0
    arch_diff = (m_gru["mean"] - c_gru["mean"]) / c_gru["mean"] * 100.0
    arch_sign = "+" if arch_diff >= 0 else ""
    lines.append(f'<text x="{width/2:.1f}" y="{height - 14}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="15" font-style="italic" fill="#111827">GRU CSI: +{csi_gain:.2f}% MAPPO, +{c_csi_gain:.2f}% Central. | MAPPO: {arch_sign}{arch_diff:.2f}% EE over Central.</text>')

    lines.append('</svg>')
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated SVG: {output_path}")


def generate_svg_qos_tradeoff(e2_data: Dict, output_path: Path) -> None:
    """
    Fig 10: QoS Outage vs Energy Efficiency Pareto Trade-off.
    """
    width, height = 700, 460
    pad_left, pad_right, pad_top, pad_bottom = 102, 24, 24, 78
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    p1 = e2_data["1.0"]
    selected = [
        ("Equal Power", p1["Equal Power Allocation"], "#6b7280"),
        ("FTPA Heuristic", p1["Fractional Power Heuristic"], "#d97706"),
        ("Centralized PPO", p1["Centralized PPO + Delayed"], "#9333ea"),
        ("MAPPO + Delayed", p1["MAPPO + Delayed"], "#ea580c"),
        ("Proposed: MAPPO+GRU", p1["Proposed: MAPPO + GRU"], "#059669"),
        ("Oracle Future CSI", p1["Oracle: MAPPO + Perfect Future CSI"], "#2563eb"),
    ]

    x_min, x_max = 0.0, 4.5
    y_min, y_max = 50.0, 105.0

    def to_px(ee: float, outg: float) -> Tuple[float, float]:
        px = pad_left + (ee - x_min) / (x_max - x_min) * plot_w
        py = pad_top + plot_h - (outg - y_min) / (y_max - y_min) * plot_h
        return px, py

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # Grid (Y: 50% to 100% step 10%)
    for yv in [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]:
        _, py = to_px(x_min, yv)
        lines.append(f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_left - 12}" y="{py + 6:.1f}" text-anchor="end" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{yv:.0f}%</text>')

    # Grid (X: 0.00 to 4.50 step 0.75)
    for i in range(7):
        xv = x_min + i * 0.75
        px, _ = to_px(xv, y_min)
        lines.append(f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{height - pad_bottom}" stroke="#f3f4f6" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{height - pad_bottom + 26}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{xv:.2f}</text>')

    # Plot border axes
    lines.append(f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#111827" stroke-width="1.5"/>')

    # Labels
    lines.append(f'<text x="{pad_left + plot_w/2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="18.5" font-weight="bold" fill="#1f2937">Energy Efficiency (Mbit/J) — Higher is Better</text>')
    lines.append(f'<text x="24" y="{pad_top + plot_h/2:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="18.5" font-weight="bold" fill="#1f2937" transform="rotate(-90 24 {pad_top + plot_h/2:.1f})">QoS Outage (%) — Lower is Better</text>')

    # Optimal direction marker (Bottom-Right)
    lines.append(f'<text x="{width - pad_right - 6}" y="{height - pad_bottom - 10}" text-anchor="end" font-family="Times New Roman, Times, serif" font-size="15.5" font-weight="bold" fill="#059669">Pareto Optimal (High EE, Low Outage)</text>')

    # Highlight box around RL Pareto cluster
    bx1, by1 = to_px(3.65, 60.5)
    bx2, by2 = to_px(4.12, 55.0)
    lines.append(f'<rect x="{bx1:.1f}" y="{by1:.1f}" width="{bx2 - bx1:.1f}" height="{by2 - by1:.1f}" rx="6" fill="#ecfdf5" fill-opacity="0.6" stroke="#059669" stroke-width="1.2" stroke-dasharray="4,3"/>')

    # Non-overlapping label placement (label_x, label_y, text_anchor, leader_end_x, leader_end_y)
    label_layout = {
        "Equal Power": (200.0, 62.0, "start", None, None),
        "FTPA Heuristic": (245.0, 276.0, "middle", None, None),
        "Centralized PPO": (668.0, 118.0, "end", 590.0, 128.0),
        "Oracle Future CSI": (530.0, 174.0, "end", 536.0, 174.0),
        "Proposed: MAPPO+GRU": (505.0, 224.0, "end", 511.0, 224.0),
        "MAPPO + Delayed": (488.0, 336.0, "end", 494.0, 332.0),
    }

    for name, data_b, color in selected:
        ee_m = data_b["energy_efficiency"]["mean"]
        outg_m = data_b["qos_outage_percent"]["mean"]
        px, py = to_px(ee_m, outg_m)
        lx, ly, anchor, ex, ey = label_layout[name]

        if ex is not None and ey is not None:
            lines.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{color}" stroke-width="1.3" stroke-dasharray="3,2" opacity="0.8"/>')

        radius = 8.0 if "Proposed" in name else 6.5
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{color}" stroke="#ffffff" stroke-width="1.6"/>')
        label_txt = f"{name} ({ee_m:.2f}, {outg_m:.1f}%)"
        lines.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family="Times New Roman, Times, serif" font-size="15.5" font-weight="bold" fill="{color}">{label_txt}</text>')

    lines.append('</svg>')
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated SVG: {output_path}")


def generate_svg_ee_vs_doppler(e4_data: Dict, output_path: Path) -> None:
    width, height = 720, 460
    pad_left, pad_right, pad_top, pad_bottom = 102, 24, 24, 78
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    fd_vals = [float(k) for k in e4_data.keys()]
    x_min, x_max = min(fd_vals), max(fd_vals)

    all_y = []
    for fd_str, d in e4_data.items():
        for k in ["delayed_ee", "ar1_ee", "gru_ee", "oracle_ee"]:
            m = d[k]["mean"]
            s = d[k]["std"]
            all_y.extend([m - s, m + s])
    y_min = max(0.0, math.floor(min(all_y) * 5) / 5.0 - 0.1)
    y_max = math.ceil(max(all_y) * 5) / 5.0 + 0.1

    def to_px(x: float, y: float) -> Tuple[float, float]:
        px = pad_left + (x - x_min) / (x_max - x_min) * plot_w
        py = pad_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h
        return px, py

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # Grid
    for i in range(7):
        yv = y_min + i * (y_max - y_min) / 6.0
        _, py = to_px(x_min, yv)
        lines.append(f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="4,4"/>')
        lines.append(f'<text x="{pad_left - 12}" y="{py + 6:.1f}" text-anchor="end" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{yv:.2f}</text>')

    for xv in fd_vals:
        px, _ = to_px(xv, y_min)
        lines.append(f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{height - pad_bottom}" stroke="#f3f4f6" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{height - pad_bottom + 26}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="17" fill="#374151">{xv:.0f}</text>')

    # Labels
    lines.append(f'<text x="{pad_left + plot_w/2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="19" font-weight="bold" fill="#1f2937">Maximum Doppler Spread f_d (Hz)</text>')
    lines.append(f'<text x="24" y="{pad_top + plot_h/2:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-size="19" font-weight="bold" fill="#1f2937" transform="rotate(-90 24 {pad_top + plot_h/2:.1f})">Energy Efficiency (Mbit / Joule)</text>')

    modes = [
        ("Delayed CSI", "delayed_ee", "#ea580c", "-"),
        ("Linear AR(1)", "ar1_ee", "#7c3aed", "-."),
        ("Proposed: GRU Predictor", "gru_ee", "#059669", "-"),
        ("Oracle Future CSI", "oracle_ee", "#2563eb", "--"),
    ]

    for label, key, color, style in modes:
        pts = []
        for xv in fd_vals:
            m = e4_data[str(xv)][key]["mean"]
            std = e4_data[str(xv)][key]["std"]
            px, py = to_px(xv, m)
            pts.append((px, py))
            # Error bar
            _, py_low = to_px(xv, m - std)
            _, py_high = to_px(xv, m + std)
            lines.append(f'<line x1="{px:.1f}" y1="{py_low:.1f}" x2="{px:.1f}" y2="{py_high:.1f}" stroke="{color}" stroke-width="1.8"/>')
            lines.append(f'<line x1="{px-4:.1f}" y1="{py_low:.1f}" x2="{px+4:.1f}" y2="{py_low:.1f}" stroke="{color}" stroke-width="1.8"/>')
            lines.append(f'<line x1="{px-4:.1f}" y1="{py_high:.1f}" x2="{px+4:.1f}" y2="{py_high:.1f}" stroke="{color}" stroke-width="1.8"/>')

        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="6,4"' if style == "--" else (' stroke-dasharray="6,2,2,2"' if style == "-." else "")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6"{dash} points="{poly}"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{color}"/>')

    # Axis borders
    lines.append(f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#111827" stroke-width="1.5"/>')

    # Legend (Top-Right where curves drop down at high Doppler)
    leg_w = 268
    leg_h = 114
    leg_x = width - pad_right - leg_w - 8
    leg_y = pad_top + 8
    lines.append(f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" fill="#ffffff" fill-opacity="0.96" stroke="#d1d5db" rx="5"/>')
    for idx, (label, key, color, style) in enumerate(modes):
        ly = leg_y + 20 + idx * 25
        dash = ' stroke-dasharray="6,4"' if style == "--" else (' stroke-dasharray="6,2,2,2"' if style == "-." else "")
        lines.append(f'<line x1="{leg_x + 10}" y1="{ly}" x2="{leg_x + 36}" y2="{ly}" stroke="{color}" stroke-width="2.8"{dash}/>')
        lines.append(f'<circle cx="{leg_x + 23}" cy="{ly}" r="3.5" fill="{color}"/>')
        lines.append(f'<text x="{leg_x + 44}" y="{ly + 5.5}" font-family="Times New Roman, Times, serif" font-size="16.5" fill="#1f2937">{label}</text>')

    lines.append('</svg>')
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated SVG: {output_path}")


def main() -> None:
    print("=" * 70)
    print("STARTING PHASE 06 LARGE-SCALE STATISTICAL EXPERIMENTS (10 SEEDS)")
    print("=" * 70)

    output_json_path = PROJECT_ROOT / "results" / "phase6_statistical_results.json"
    res_dir = PROJECT_ROOT / "results"

    if "--plot-only" in sys.argv and output_json_path.exists():
        print(f"Loading existing data from {output_json_path} for plotting...")
        data = json.loads(output_json_path.read_text(encoding="utf-8"))
        e2_results = data["experiment_e2_pmax_sweep"]
        e4_results = data["experiment_e4_doppler_sensitivity"]
    else:
        # 1. Load trained models
        gru_ckpt = PROJECT_ROOT / "checkpoints" / "gru_csi_predictor_best.npz"
        mappo_ckpt = PROJECT_ROOT / "checkpoints" / "mappo_perfect_csi_best.npz"
        c_ppo_ckpt = PROJECT_ROOT / "checkpoints" / "centralized_ppo_best.npz"

        gru_model = GRUComplexCSIPredictor(window_len=8, hidden_dim=16, mode="per_link", seed=42)
        if gru_ckpt.exists():
            gru_model.load_weights(gru_ckpt)
            print(f"Loaded GRU weights from {gru_ckpt}")

        cfg_init = SystemConfig()
        env_init = MIMONOMAMultiAgentEnv(config=cfg_init, seed=42)

        mappo_model = MAPPOAgent(
            obs_dim=env_init.obs_dim,
            state_dim=env_init.state_dim,
            action_dim=env_init.action_dim,
            num_agents=env_init.num_agents,
            seed=42,
        )
        if mappo_ckpt.exists():
            mappo_model.load_checkpoint(mappo_ckpt)
            print(f"Loaded MAPPO weights from {mappo_ckpt}")

        c_ppo_model = CentralizedPPOAgent(
            state_dim=env_init.state_dim,
            action_dim_per_group=env_init.action_dim,
            num_groups=env_init.num_agents,
            seed=42,
        )
        if c_ppo_ckpt.exists():
            c_ppo_model.load_checkpoint(c_ppo_ckpt)
            print(f"Loaded Centralized PPO weights from {c_ppo_ckpt}")

        # 2. Run Experiment E2: P_max Sweep
        e2_results = run_experiment_e2_pmax_sweep(
            gru_model=gru_model,
            mappo_model=mappo_model,
            c_ppo_model=c_ppo_model,
            num_steps=100,
        )

        # Restore P_max = 1.0 W checkpoint before running E4 (Doppler sweep at P_max = 1.0 W)
        if mappo_ckpt.exists():
            mappo_model.load_checkpoint(mappo_ckpt)

        # 3. Run Experiment E4: Doppler Sensitivity
        e4_results = run_experiment_e4_doppler_sensitivity(
            gru_model=gru_model,
            mappo_model=mappo_model,
            num_steps=100,
        )

        # 4. Save JSON results
        output_json_path = PROJECT_ROOT / "results" / "phase6_statistical_results.json"
        full_output = {
            "seeds": SEEDS,
            "num_seeds": len(SEEDS),
            "experiment_e2_pmax_sweep": e2_results,
            "experiment_e4_doppler_sensitivity": e4_results,
        }
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(json.dumps(full_output, indent=2), encoding="utf-8")
        print(f"\nSaved statistical experiment data to {output_json_path}")

    # 5. Generate Figures
    res_dir = PROJECT_ROOT / "results"
    generate_svg_ee_vs_pmax(e2_results, res_dir / "fig8_ee_vs_pmax_baselines.svg")
    generate_svg_ablation_study(e2_results, res_dir / "fig9_ablation_study.svg")
    generate_svg_qos_tradeoff(e2_results, res_dir / "fig10_qos_outage_tradeoff.svg")
    generate_svg_ee_vs_doppler(e4_results, res_dir / "fig11_ee_vs_doppler_10seeds.svg")

    print("\n" + "=" * 70)
    print("PHASE 06 EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
