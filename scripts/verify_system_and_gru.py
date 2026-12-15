"""
End-to-End Verification & Benchmarking Script for Phases 1 to 3:
1. Phase 02: Downlink MIMO-NOMA System Model Mathematical & Statistical Verification
2. Phase 03: GRU One-Step-Ahead Complex CSI Prediction Accuracy Verification
   - Experiment E1a: NMSE (dB), RMSE, Cosine Similarity vs. Doppler Frequency (5 to 100 Hz)
   - Experiment E1b: NMSE (dB), RMSE, Cosine Similarity vs. Pilot SNR (5 to 30 dB)
   - Prediction-Control Trade-off: Downlink MIMO-NOMA Energy Efficiency (bit/Joule),
     Sum Rate (Mbps), QoS Outage Rate, and SIC Success Rate under Delayed CSI, AR(1),
     GRU-Predicted CSI, and Perfect Future CSI (Oracle).
3. Exports trained GRU weights (.npz), JSON results, SVG figures, and Markdown report.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.system_model import SystemConfig, JakesMIMOChannel, DownlinkMIMONOMASystem
from src.csi_prediction import (
    generate_independent_splits,
    evaluate_prediction_accuracy,
    theoretical_persistence_nmse,
    theoretical_ar1_lmmse_nmse,
    PersistenceCSIPredictor,
    LinearAR1CSIPredictor,
    GRUComplexCSIPredictor,
)


def generate_svg_line_chart(
    x_values: List[float],
    series_dict: Dict[str, List[float]],
    title: str,
    x_label: str,
    y_label: str,
    output_path: Path,
) -> None:
    """Generate a clean, self-contained IEEE-style SVG line plot."""
    width, height = 720, 440
    pad_left, pad_right, pad_top, pad_bottom = 80, 40, 55, 65
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    all_y = [val for vals in series_dict.values() for val in vals]
    y_min = min(all_y)
    y_max = max(all_y)
    margin = max(0.08 * (y_max - y_min), 0.5)
    y_min -= margin
    y_max += margin

    x_min, x_max = min(x_values), max(x_values)
    if x_max == x_min:
        x_max = x_min + 1.0

    def to_px_x(x: float) -> float:
        return pad_left + (x - x_min) / (x_max - x_min) * plot_w

    def to_px_y(y: float) -> float:
        return pad_top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    colors = ["#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    if title:
        svg_lines.append(f'<text x="{width/2:.1f}" y="30" text-anchor="middle" font-family="Arial, sans-serif" font-size="15" font-weight="bold" fill="#1f2937">{title}</text>')

    # Horizontal grid lines & Y ticks
    num_y_ticks = 6
    for i in range(num_y_ticks + 1):
        yv = y_min + i * (y_max - y_min) / num_y_ticks
        py = to_px_y(yv)
        svg_lines.append(
            f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        svg_lines.append(
            f'<text x="{pad_left - 10}" y="{py + 4:.1f}" text-anchor="end" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">{yv:.2f}</text>'
        )

    # Vertical grid lines & X ticks
    for xv in x_values:
        px = to_px_x(xv)
        svg_lines.append(
            f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{pad_top + plot_h}" stroke="#f3f4f6" stroke-width="1"/>'
        )
        svg_lines.append(
            f'<text x="{px:.1f}" y="{pad_top + plot_h + 20}" text-anchor="middle" font-family="Arial, sans-serif" font-size="11" fill="#4b5563">{xv:g}</text>'
        )

    # Axes border
    svg_lines.append(
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#374151" stroke-width="1.5"/>'
    )

    # Axis labels
    svg_lines.append(
        f'<text x="{pad_left + plot_w/2:.1f}" y="{height - 15}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#1f2937">{x_label}</text>'
    )
    svg_lines.append(
        f'<text x="22" y="{pad_top + plot_h/2:.1f}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" font-weight="bold" fill="#1f2937" transform="rotate(-90 22 {pad_top + plot_h/2:.1f})">{y_label}</text>'
    )

    # Plot curves
    for idx, (label, y_vals) in enumerate(series_dict.items()):
        color = colors[idx % len(colors)]
        pts = " ".join(f"{to_px_x(x):.1f},{to_px_y(y):.1f}" for x, y in zip(x_values, y_vals))
        svg_lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pts}"/>'
        )
        for x, y in zip(x_values, y_vals):
            svg_lines.append(
                f'<circle cx="{to_px_x(x):.1f}" cy="{to_px_y(y):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
            )

    # Legend box
    leg_x = pad_left + 16
    leg_y = pad_top + 14
    leg_h = 22 * len(series_dict) + 10
    svg_lines.append(
        f'<rect x="{leg_x}" y="{leg_y}" width="245" height="{leg_h}" rx="4" fill="#ffffff" fill-opacity="0.92" stroke="#d1d5db" stroke-width="1"/>'
    )
    for idx, label in enumerate(series_dict.keys()):
        color = colors[idx % len(colors)]
        cy = leg_y + 16 + idx * 22
        svg_lines.append(
            f'<line x1="{leg_x + 12}" y1="{cy}" x2="{leg_x + 36}" y2="{cy}" stroke="{color}" stroke-width="2.5"/>'
        )
        svg_lines.append(
            f'<circle cx="{leg_x + 24}" cy="{cy}" r="3.5" fill="{color}"/>'
        )
        svg_lines.append(
            f'<text x="{leg_x + 44}" y="{cy + 4}" font-family="Arial, sans-serif" font-size="11.5" fill="#111827">{label}</text>'
        )

    svg_lines.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg_lines), encoding="utf-8")


def run_verification_suite() -> Dict:
    config = SystemConfig()
    channel = JakesMIMOChannel(config=config, doppler_freq_hz=30.0, seed=42)
    system = DownlinkMIMONOMASystem(config=config)

    # -------------------------------------------------------------------------
    # Part 1: Phase 2 System Model Verification
    # -------------------------------------------------------------------------
    ch_stats = channel.verify_channel_statistics(num_steps=4000, seed=42)
    traj_eval = channel.generate_trajectory(num_steps=300, pilot_snr_db=20.0, seed=101)
    H_full_traj = traj_eval["H_full"]

    policies = {
        "Equal Power Allocation": lambda H: system.allocate_power_equal(1.0),
        "Fixed NOMA Power (0.78 / 0.22)": lambda H: system.allocate_power_fixed_noma(0.78, 1.0),
        "Channel-Aware EE Allocation (Perfect CSI)": lambda H: system.allocate_power_channel_aware_ee(H),
    }

    phase2_policy_results = {}
    for pol_name, pol_fn in policies.items():
        ee_list, rate_list, qos_outage_list, sic_succ_list, tx_p_list = [], [], [], [], []
        for t in range(len(H_full_traj)):
            H_t = H_full_traj[t]
            p_t = pol_fn(H_t)
            res = system.evaluate_step(H_t, p_t, H_Control_CSI=H_t)
            ee_list.append(float(res["energy_efficiency"]) / 1e6)  # Mbit/Joule
            rate_list.append(float(res["sum_rate_bps"]) / 1e6)     # Mbps
            qos_outage_list.append(float(res["qos_outage_rate"]) * 100.0)
            sic_succ_list.append(float(np.mean(res["sic_success_flags"])) * 100.0)
            tx_p_list.append(float(res["total_tx_power_w"]))

        phase2_policy_results[pol_name] = {
            "mean_ee_mbit_per_joule": float(np.mean(ee_list)),
            "mean_sum_rate_mbps": float(np.mean(rate_list)),
            "qos_outage_percent": float(np.mean(qos_outage_list)),
            "sic_success_percent": float(np.mean(sic_succ_list)),
            "mean_tx_power_w": float(np.mean(tx_p_list)),
        }

    # -------------------------------------------------------------------------
    # Part 2: Phase 3 Experiment E1a — Accuracy & System Impact vs. Doppler Shift
    # -------------------------------------------------------------------------
    doppler_grid = [5.0, 15.0, 30.0, 50.0, 80.0, 100.0]
    fixed_snr_db = 15.0
    e1_doppler_results = []

    best_ckpt_path = PROJECT_ROOT / "checkpoints" / "gru_csi_predictor_best.npz"

    for fd in doppler_grid:
        splits = generate_independent_splits(
            config=config,
            doppler_freq_hz=fd,
            pilot_snr_db=fixed_snr_db,
            train_steps=600,
            val_steps=200,
            test_steps=300,
            base_seed=int(4000 + fd),
        )
        X_tr, Y_tr = splits["train"]["X_complex"], splits["train"]["Y_complex"]
        X_va, Y_va = splits["val"]["X_complex"], splits["val"]["Y_complex"]
        X_te, Y_te = splits["test"]["X_complex"], splits["test"]["Y_complex"]

        persist = PersistenceCSIPredictor().fit(X_tr, Y_tr)
        ar1 = LinearAR1CSIPredictor().fit(X_tr, Y_tr)
        gru = GRUComplexCSIPredictor(
            window_len=config.csi_history_len,
            hidden_dim=16,
            mode="per_link",
            learning_rate=0.008,
            seed=42,
        )
        gru.fit(X_tr, Y_tr, X_va, Y_va, epochs=15, batch_size=1024)

        if fd == 30.0:
            gru.save_weights(best_ckpt_path)

        pred_persist = persist.predict(X_te)
        pred_ar1 = ar1.predict(X_te)
        pred_gru = gru.predict(X_te)

        acc_persist = evaluate_prediction_accuracy(pred_persist, Y_te)
        acc_ar1 = evaluate_prediction_accuracy(pred_ar1, Y_te)
        acc_gru = evaluate_prediction_accuracy(pred_gru, Y_te)

        rho_fd = JakesMIMOChannel.compute_jakes_rho(fd, config.slot_duration_s)
        theo_persist = theoretical_persistence_nmse(rho_fd, fixed_snr_db)
        theo_ar1 = theoretical_ar1_lmmse_nmse(rho_fd, fixed_snr_db)

        # Evaluate MIMO-NOMA System Control Performance under each CSI source
        ch_scale = JakesMIMOChannel(config=config, doppler_freq_hz=fd)
        H_true_phys = ch_scale.scale_to_physical_channel(Y_te)
        H_persist_phys = ch_scale.scale_to_physical_channel(pred_persist)
        H_ar1_phys = ch_scale.scale_to_physical_channel(pred_ar1)
        H_gru_phys = ch_scale.scale_to_physical_channel(pred_gru)

        sys_metrics = {
            k: {"ee": [], "rate": [], "qos_outage": [], "sic_ok": []}
            for k in ("delayed", "ar1", "gru", "oracle")
        }

        for i in range(len(Y_te)):
            ht = H_true_phys[i]
            for key, h_csi in (
                ("delayed", H_persist_phys[i]),
                ("ar1", H_ar1_phys[i]),
                ("gru", H_gru_phys[i]),
                ("oracle", ht),
            ):
                p_alloc = system.allocate_power_channel_aware_ee(h_csi)
                ev = system.evaluate_step(ht, p_alloc, H_Control_CSI=h_csi)
                sys_metrics[key]["ee"].append(float(ev["energy_efficiency"]) / 1e6)
                sys_metrics[key]["rate"].append(float(ev["sum_rate_bps"]) / 1e6)
                sys_metrics[key]["qos_outage"].append(float(ev["qos_outage_rate"]) * 100.0)
                sys_metrics[key]["sic_ok"].append(float(np.mean(ev["sic_success_flags"])) * 100.0)

        e1_doppler_results.append(
            {
                "doppler_hz": fd,
                "jakes_rho": rho_fd,
                "persistence": acc_persist,
                "ar1": acc_ar1,
                "gru": acc_gru,
                "theoretical_persistence_nmse_db": theo_persist["nmse_db"],
                "theoretical_ar1_nmse_db": theo_ar1["nmse_db"],
                "gru_gain_over_persistence_db": float(acc_persist["nmse_db"] - acc_gru["nmse_db"]),
                "gru_gain_over_ar1_db": float(acc_ar1["nmse_db"] - acc_gru["nmse_db"]),
                "system_ee_mbit_per_joule": {
                    k: float(np.mean(sys_metrics[k]["ee"])) for k in sys_metrics
                },
                "system_qos_outage_percent": {
                    k: float(np.mean(sys_metrics[k]["qos_outage"])) for k in sys_metrics
                },
                "system_sic_success_percent": {
                    k: float(np.mean(sys_metrics[k]["sic_ok"])) for k in sys_metrics
                },
            }
        )

    # -------------------------------------------------------------------------
    # Part 3: Phase 3 Experiment E1b — Accuracy vs. Pilot SNR (5 to 30 dB)
    # -------------------------------------------------------------------------
    snr_grid = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    fixed_doppler_hz = 35.0
    e1_snr_results = []

    for snr_db in snr_grid:
        splits = generate_independent_splits(
            config=config,
            doppler_freq_hz=fixed_doppler_hz,
            pilot_snr_db=snr_db,
            train_steps=600,
            val_steps=200,
            test_steps=300,
            base_seed=int(5000 + snr_db),
        )
        X_tr, Y_tr = splits["train"]["X_complex"], splits["train"]["Y_complex"]
        X_va, Y_va = splits["val"]["X_complex"], splits["val"]["Y_complex"]
        X_te, Y_te = splits["test"]["X_complex"], splits["test"]["Y_complex"]

        persist = PersistenceCSIPredictor().fit(X_tr, Y_tr)
        ar1 = LinearAR1CSIPredictor().fit(X_tr, Y_tr)
        gru = GRUComplexCSIPredictor(
            window_len=config.csi_history_len,
            hidden_dim=16,
            mode="per_link",
            learning_rate=0.008,
            seed=42,
        )
        gru.fit(X_tr, Y_tr, X_va, Y_va, epochs=15, batch_size=1024)

        acc_persist = evaluate_prediction_accuracy(persist.predict(X_te), Y_te)
        acc_ar1 = evaluate_prediction_accuracy(ar1.predict(X_te), Y_te)
        acc_gru = evaluate_prediction_accuracy(gru.predict(X_te), Y_te)

        e1_snr_results.append(
            {
                "pilot_snr_db": snr_db,
                "persistence": acc_persist,
                "ar1": acc_ar1,
                "gru": acc_gru,
                "gru_gain_over_persistence_db": float(acc_persist["nmse_db"] - acc_gru["nmse_db"]),
                "gru_gain_over_ar1_db": float(acc_ar1["nmse_db"] - acc_gru["nmse_db"]),
            }
        )

    # -------------------------------------------------------------------------
    # Part 4: Generate Publication-Quality Vector SVG Plots & Save JSON Results
    # -------------------------------------------------------------------------
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    generate_svg_line_chart(
        x_values=doppler_grid,
        series_dict={
            "Delayed CSI (Persistence)": [r["persistence"]["nmse_db"] for r in e1_doppler_results],
            "Linear AR(1) Predictor": [r["ar1"]["nmse_db"] for r in e1_doppler_results],
            "Proposed GRU Predictor (L=8)": [r["gru"]["nmse_db"] for r in e1_doppler_results],
        },
        title="E1a: Complex CSI Prediction NMSE vs. Maximum Doppler Shift (SNR = 15 dB)",
        x_label="Maximum Doppler Frequency f_d (Hz)",
        y_label="Normalized MSE (dB) [Lower is Better]",
        output_path=results_dir / "fig1_nmse_vs_doppler.svg",
    )

    generate_svg_line_chart(
        x_values=snr_grid,
        series_dict={
            "Delayed CSI (Persistence)": [r["persistence"]["nmse_db"] for r in e1_snr_results],
            "Linear AR(1) Predictor": [r["ar1"]["nmse_db"] for r in e1_snr_results],
            "Proposed GRU Predictor (L=8)": [r["gru"]["nmse_db"] for r in e1_snr_results],
        },
        title="E1b: Complex CSI Prediction NMSE vs. Pilot Observation SNR (f_d = 35 Hz)",
        x_label="Pilot Observation SNR (dB)",
        y_label="Normalized MSE (dB) [Lower is Better]",
        output_path=results_dir / "fig2_nmse_vs_snr.svg",
    )

    generate_svg_line_chart(
        x_values=doppler_grid,
        series_dict={
            "Delayed CSI": [r["system_ee_mbit_per_joule"]["delayed"] for r in e1_doppler_results],
            "Linear AR(1) CSI": [r["system_ee_mbit_per_joule"]["ar1"] for r in e1_doppler_results],
            "Proposed GRU CSI": [r["system_ee_mbit_per_joule"]["gru"] for r in e1_doppler_results],
            "Perfect Future CSI (Oracle)": [
                r["system_ee_mbit_per_joule"]["oracle"] for r in e1_doppler_results
            ],
        },
        title="Prediction-Control Trade-off: Energy Efficiency vs. Doppler Shift",
        x_label="Maximum Doppler Frequency f_d (Hz)",
        y_label="Energy Efficiency (Mbit/Joule) [Higher is Better]",
        output_path=results_dir / "fig3_ee_vs_doppler.svg",
    )

    full_report = {
        "phase2_channel_statistics": ch_stats,
        "phase2_power_allocation_baselines": phase2_policy_results,
        "phase3_e1_doppler_sweep": e1_doppler_results,
        "phase3_e1_snr_sweep": e1_snr_results,
        "checkpoint_path": str(best_ckpt_path),
    }

    json_path = results_dir / "phase1_to_3_verification_results.json"
    json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report


if __name__ == "__main__":
    report = run_verification_suite()
    print("=== PHASE 2 CHANNEL STATISTICAL VERIFICATION ===")
    for k, v in report["phase2_channel_statistics"].items():
        print(f"  {k:28s}: {v:.6f}")

    print("\n=== PHASE 2 SYSTEM MODEL BASELINE POLICIES (f_d = 30 Hz) ===")
    for pol, metrics in report["phase2_power_allocation_baselines"].items():
        print(
            f"  {pol:42s} | EE: {metrics['mean_ee_mbit_per_joule']:6.2f} Mbit/J "
            f"| Rate: {metrics['mean_sum_rate_mbps']:6.2f} Mbps "
            f"| QoS Outage: {metrics['qos_outage_percent']:5.2f}% "
            f"| SIC OK: {metrics['sic_success_percent']:6.2f}%"
        )

    print("\n=== PHASE 3 EXP E1a: NMSE (dB) & EE (Mbit/J) vs. DOPPLER (SNR = 15 dB) ===")
    print("  f_d (Hz) | rho    | Persist NMSE | AR(1) NMSE | GRU NMSE  | Gain vs Persist | EE(Delayed) | EE(GRU) | EE(Oracle)")
    for row in report["phase3_e1_doppler_sweep"]:
        print(
            f"  {row['doppler_hz']:8.1f} | {row['jakes_rho']:.4f} "
            f"| {row['persistence']['nmse_db']:9.2f} dB "
            f"| {row['ar1']['nmse_db']:7.2f} dB "
            f"| {row['gru']['nmse_db']:6.2f} dB "
            f"| +{row['gru_gain_over_persistence_db']:11.2f} dB "
            f"| {row['system_ee_mbit_per_joule']['delayed']:11.2f} "
            f"| {row['system_ee_mbit_per_joule']['gru']:7.2f} "
            f"| {row['system_ee_mbit_per_joule']['oracle']:10.2f}"
        )

    print("\n=== PHASE 3 EXP E1b: NMSE (dB) vs. PILOT SNR (f_d = 35 Hz) ===")
    print("  SNR (dB) | Persist NMSE | AR(1) NMSE | GRU NMSE  | GRU Gain vs Persist | GRU Gain vs AR(1)")
    for row in report["phase3_e1_snr_sweep"]:
        print(
            f"  {row['pilot_snr_db']:8.1f} "
            f"| {row['persistence']['nmse_db']:9.2f} dB "
            f"| {row['ar1']['nmse_db']:7.2f} dB "
            f"| {row['gru']['nmse_db']:6.2f} dB "
            f"| +{row['gru_gain_over_persistence_db']:15.2f} dB "
            f"| +{row['gru_gain_over_ar1_db']:13.2f} dB"
        )

