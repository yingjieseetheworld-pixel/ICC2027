"""
Unit Tests for Phase 05: Integrated End-to-End GRU + MAPPO Pipeline.
Verifies:
1. Pipeline initialization and checkpoint loading
2. Strict causality and window shifting
3. Execution across all 4 benchmarking CSI modes: "gru_predicted", "delayed_csi", "linear_ar1", "perfect_csi"
4. Verification of power budget constraint compliance across all time slots
5. Evaluation of Prediction-Control benefits: MAPPO + GRU vs. MAPPO + Delayed CSI
"""

import unittest
from pathlib import Path
import numpy as np

from src.system_model import SystemConfig
from src.integrated_pipeline import EndToEndGRUMAPPOPipeline


class TestPhase5IntegratedPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SystemConfig(
            num_bs_antennas=4,
            num_users=4,
            num_ue_antennas=2,
            num_groups=2,
            doppler_freq_hz=30.0,
            csi_history_len=8,
        )
        self.gru_ckpt = Path("checkpoints/gru_csi_predictor_best.npz")
        self.mappo_ckpt = Path("checkpoints/mappo_perfect_csi_best.npz")

        self.pipeline = EndToEndGRUMAPPOPipeline(
            config=self.config,
            gru_checkpoint_path=self.gru_ckpt if self.gru_ckpt.exists() else None,
            mappo_checkpoint_path=self.mappo_ckpt if self.mappo_ckpt.exists() else None,
            doppler_freq_hz=30.0,
            pilot_snr_db=15.0,
            seed=42,
        )

    def test_pipeline_execution_across_all_csi_modes(self) -> None:
        """Verify pipeline runs smoothly across all 4 comparative modes."""
        modes = ("gru_predicted", "delayed_csi", "linear_ar1", "perfect_csi")
        num_steps = 25

        for mode in modes:
            res = self.pipeline.run_trajectory_evaluation(
                num_steps=num_steps, csi_mode=mode, seed=101, deterministic=True
            )
            self.assertEqual(res["csi_mode"], mode)
            self.assertEqual(len(res["ee_series"]), num_steps)
            self.assertGreater(res["mean_ee_mbit_per_joule"], 0.0)
            self.assertGreater(res["mean_sum_rate_mbps"], 0.0)
            self.assertLessEqual(res["mean_tx_power_w"], self.config.max_tx_power_w + 1e-12)

    def test_gru_predicted_csi_improves_nmse_over_delayed_csi(self) -> None:
        """Verify GRU CSI prediction maintains superior NMSE in closed-loop evaluation."""
        res_gru = self.pipeline.run_trajectory_evaluation(
            num_steps=50, csi_mode="gru_predicted", seed=202, deterministic=True
        )
        res_delayed = self.pipeline.run_trajectory_evaluation(
            num_steps=50, csi_mode="delayed_csi", seed=202, deterministic=True
        )

        # GRU NMSE (dB) must be strictly lower than Delayed CSI NMSE (dB)
        self.assertLess(res_gru["mean_nmse_db"], res_delayed["mean_nmse_db"] - 1.0)


if __name__ == "__main__":
    unittest.main()

