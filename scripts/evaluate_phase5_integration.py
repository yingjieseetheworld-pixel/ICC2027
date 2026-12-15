"""
Phase 05 Evaluation Script: Comparative Performance of the Integrated Pipeline.
Compares:
1. Proposed: MAPPO + GRU-Predicted CSI
2. Baseline 1: MAPPO + Delayed CSI
3. Baseline 2: MAPPO + Linear AR(1) CSI
4. Oracle: MAPPO + Perfect Future CSI
Across Doppler frequencies (5 to 100 Hz) and generates Figure 6 (Comparative EE & QoS).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.system_model import SystemConfig
from src.integrated_pipeline import EndToEndGRUMAPPOPipeline
from scripts.verify_system_and_gru import generate_svg_line_chart


def run_phase5_evaluation() -> Dict:
    config = SystemConfig()
    gru_ckpt = PROJECT_ROOT / "checkpoints" / "gru_csi_predictor_best.npz"
    mappo_ckpt = PROJECT_ROOT / "checkpoints" / "mappo_perfect_csi_best.npz"

    doppler_list = [5.0, 15.0, 30.0, 50.0, 80.0, 100.0]
    modes = ["gru_predicted", "delayed_csi", "linear_ar1", "perfect_csi"]

    results_by_doppler = []
    ee_curves = {m: [] for m in modes}
    qos_outage_curves = {m: [] for m in modes}
    sic_succ_curves = {m: [] for m in modes}

    print("=== RUNNING PHASE 05 COMPARATIVE EVALUATION (GRU + MAPPO PIPELINE) ===")

    for fd in doppler_list:
        pipeline = EndToEndGRUMAPPOPipeline(
            config=config,
            gru_checkpoint_path=gru_ckpt,
            mappo_checkpoint_path=mappo_ckpt,
            doppler_freq_hz=fd,
            pilot_snr_db=15.0,
            seed=int(1000 + fd),
        )

        fd_res = {"doppler_hz": fd}
        for mode in modes:
            eval_out = pipeline.run_trajectory_evaluation(
                num_steps=150,
                csi_mode=mode,
                seed=int(2000 + fd),
                deterministic=True,
            )
            fd_res[mode] = {
                "mean_ee_mbit_per_joule": eval_out["mean_ee_mbit_per_joule"],
                "mean_sum_rate_mbps": eval_out["mean_sum_rate_mbps"],
                "mean_qos_outage_percent": eval_out["mean_qos_outage_percent"],
                "mean_sic_success_percent": eval_out["mean_sic_success_percent"],
                "mean_tx_power_w": eval_out["mean_tx_power_w"],
                "mean_nmse_db": eval_out["mean_nmse_db"],
            }
            ee_curves[mode].append(eval_out["mean_ee_mbit_per_joule"])
            qos_outage_curves[mode].append(eval_out["mean_qos_outage_percent"])
            sic_succ_curves[mode].append(eval_out["mean_sic_success_percent"])

        results_by_doppler.append(fd_res)

        # Print summary for current Doppler
        print(
            f"f_d = {fd:5.1f} Hz | "
            f"EE(GRU): {fd_res['gru_predicted']['mean_ee_mbit_per_joule']:5.2f} Mbit/J | "
            f"EE(Delayed): {fd_res['delayed_csi']['mean_ee_mbit_per_joule']:5.2f} Mbit/J | "
            f"QoS Outage(GRU): {fd_res['gru_predicted']['mean_qos_outage_percent']:5.1f}% | "
            f"QoS Outage(Delayed): {fd_res['delayed_csi']['mean_qos_outage_percent']:5.1f}%"
        )

    # Export SVG Plots
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    generate_svg_line_chart(
        x_values=doppler_list,
        series_dict={
            "MAPPO + Delayed CSI": ee_curves["delayed_csi"],
            "MAPPO + Linear AR(1) CSI": ee_curves["linear_ar1"],
            "Proposed: MAPPO + GRU CSI": ee_curves["gru_predicted"],
            "Oracle: MAPPO + Perfect CSI": ee_curves["perfect_csi"],
        },
        title="Phase 05: MAPPO Energy Efficiency vs. Doppler (Integrated Pipeline)",
        x_label="Maximum Doppler Frequency f_d (Hz)",
        y_label="Energy Efficiency (Mbit/Joule) [Higher is Better]",
        output_path=results_dir / "fig6_integrated_ee_vs_doppler.svg",
    )

    generate_svg_line_chart(
        x_values=doppler_list,
        series_dict={
            "MAPPO + Delayed CSI": qos_outage_curves["delayed_csi"],
            "MAPPO + Linear AR(1) CSI": qos_outage_curves["linear_ar1"],
            "Proposed: MAPPO + GRU CSI": qos_outage_curves["gru_predicted"],
            "Oracle: MAPPO + Perfect CSI": qos_outage_curves["perfect_csi"],
        },
        title="Phase 05: QoS Outage Rate vs. Doppler Shift (Lower is Better)",
        x_label="Maximum Doppler Frequency f_d (Hz)",
        y_label="QoS Outage Rate (%) [Lower is Better]",
        output_path=results_dir / "fig7_integrated_qos_outage_vs_doppler.svg",
    )

    # Export JSON report
    report = {
        "results_by_doppler": results_by_doppler,
        "ee_curves": ee_curves,
        "qos_outage_curves": qos_outage_curves,
        "sic_succ_curves": sic_succ_curves,
    }
    json_path = results_dir / "phase5_integrated_evaluation_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    rep = run_phase5_evaluation()
    print("\n=== PHASE 05 INTEGRATED PIPELINE EVALUATION COMPLETED ===")

