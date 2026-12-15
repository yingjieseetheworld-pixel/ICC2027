"""
Comprehensive Unit Tests for Phase 03: GRU Complex CSI Prediction & Accuracy Verification.
Verifies:
1. Lossless Complex <-> Real/Imag bijection
2. Strict causality and anti-data-leakage temporal split
3. Analytical Backpropagation Through Time (BPTT) gradients vs. numerical finite differences
4. Model checkpoint (.npz) save/load fidelity
5. Prediction accuracy (NMSE dB, RMSE, Cosine Similarity): GRU vs. Persistence (Delayed CSI) & AR(1)
6. End-to-end physical impact on Downlink MIMO-NOMA Energy Efficiency and QoS/SIC stability
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.system_model import SystemConfig, JakesMIMOChannel, DownlinkMIMONOMASystem
from src.csi_prediction import (
    complex_to_real_imag,
    real_imag_to_complex,
    build_sliding_window_dataset,
    split_chronological_no_leakage,
    generate_independent_splits,
    evaluate_prediction_accuracy,
    PersistenceCSIPredictor,
    LinearAR1CSIPredictor,
    GRUComplexCSIPredictor,
)


class TestPhase3GRUCSIPrediction(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SystemConfig(
            num_bs_antennas=4,
            num_users=4,
            num_ue_antennas=2,
            num_groups=2,
            csi_history_len=8,
            doppler_freq_hz=35.0,
            pilot_snr_db=15.0,
        )

    def test_complex_to_real_imag_lossless_bijection(self) -> None:
        """Verify exact invertibility of Complex <-> Real/Imag representation."""
        ch = JakesMIMOChannel(config=self.config, seed=10)
        traj = ch.generate_trajectory(num_steps=25)
        H_orig = traj["H_small"]  # (25, 4, 2, 4)

        flat_c = H_orig.reshape(25, -1)
        real_vec = complex_to_real_imag(flat_c)
        self.assertEqual(real_vec.shape, (25, 64))
        self.assertEqual(real_vec.dtype, np.float64)

        H_recovered = real_imag_to_complex(real_vec).reshape(H_orig.shape)
        np.testing.assert_allclose(H_orig, H_recovered, atol=1e-15)

    def test_sliding_window_causality_and_no_data_leakage(self) -> None:
        """Verify sliding windows strictly respect causal time ordering and split guard gaps."""
        ch = JakesMIMOChannel(config=self.config, seed=21)
        traj = ch.generate_trajectory(num_steps=200)
        L = self.config.csi_history_len

        ds = build_sliding_window_dataset(traj["H_obs_small"], traj["H_small"], window_len=L)
        self.assertEqual(ds["X_complex"].shape, (200 - L, L, 4, 2, 4))
        self.assertEqual(ds["Y_complex"].shape, (200 - L, 4, 2, 4))

        # Check sample i=5: input must be steps [5 .. 5+L-1], target must be step 5+L
        np.testing.assert_allclose(ds["X_complex"][5], traj["H_obs_small"][5 : 5 + L], atol=1e-15)
        np.testing.assert_allclose(ds["Y_complex"][5], traj["H_small"][5 + L], atol=1e-15)

        # Verify chronological split with guard gaps has zero overlapping raw time steps
        splits = split_chronological_no_leakage(
            traj["H_obs_small"], traj["H_small"], window_len=L
        )
        max_train_time = int(np.max(splits["train"]["global_time_indices"]))
        min_val_input_time = int(np.min(splits["val"]["global_time_indices"])) - L
        self.assertGreaterEqual(min_val_input_time, max_train_time)

        max_val_time = int(np.max(splits["val"]["global_time_indices"]))
        min_test_input_time = int(np.min(splits["test"]["global_time_indices"])) - L
        self.assertGreaterEqual(min_test_input_time, max_val_time)

    def test_gru_bptt_analytical_gradients_vs_finite_differences(self) -> None:
        """Verify exactness of GRU analytical BPTT gradients via central finite differences."""
        gru = GRUComplexCSIPredictor(
            window_len=4, hidden_dim=5, mode="per_link", weight_decay=1e-3, seed=99
        )
        rng = np.random.default_rng(99)
        X_seq = rng.normal(0.0, 0.8, size=(6, 4, 2))
        Y_seq = rng.normal(0.0, 0.8, size=(6, 2))

        Y_pred, cache = gru.forward_sequence(X_seq)
        _, analytical_grads = gru.backward_sequence(Y_pred, Y_seq, cache)

        eps_fd = 1e-6

        def total_loss() -> float:
            yp, _ = gru.forward_sequence(X_seq)
            mse = float(np.mean(np.sum((yp - Y_seq) ** 2, axis=-1)))
            reg = 0.0
            for k_reg in ("W_ir", "W_hr", "W_iz", "W_hz", "W_in", "W_hn", "W_out", "W_skip"):
                reg += 0.5 * gru.weight_decay * float(np.sum(gru.params[k_reg] ** 2))
            return mse + reg

        for param_name, param_arr in gru.params.items():
            num_grad = np.zeros_like(param_arr)
            it = np.nditer(param_arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig_val = float(param_arr[idx])
                param_arr[idx] = orig_val + eps_fd
                loss_plus = total_loss()
                param_arr[idx] = orig_val - eps_fd
                loss_minus = total_loss()
                param_arr[idx] = orig_val
                num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps_fd)
                it.iternext()

            np.testing.assert_allclose(
                analytical_grads[param_name],
                num_grad,
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"Gradient mismatch in parameter {param_name}",
            )

    def test_gru_accuracy_beats_persistence_and_ar1_and_saves_checkpoint(self) -> None:
        """
        Verify that GRU Complex CSI Predictor achieves strictly lower NMSE (dB) than
        Persistence (Delayed CSI) and 1-step AR(1), and checkpoint save/load is exact.
        """
        splits = generate_independent_splits(
            config=self.config,
            doppler_freq_hz=35.0,
            pilot_snr_db=12.0,
            train_steps=900,
            val_steps=300,
            test_steps=450,
            base_seed=2026,
        )
        X_tr, Y_tr = splits["train"]["X_complex"], splits["train"]["Y_complex"]
        X_va, Y_va = splits["val"]["X_complex"], splits["val"]["Y_complex"]
        X_te, Y_te = splits["test"]["X_complex"], splits["test"]["Y_complex"]

        persist = PersistenceCSIPredictor().fit(X_tr, Y_tr)
        ar1 = LinearAR1CSIPredictor().fit(X_tr, Y_tr)
        gru = GRUComplexCSIPredictor(
            window_len=self.config.csi_history_len,
            hidden_dim=16,
            mode="per_link",
            learning_rate=0.008,
            seed=42,
        )
        gru.fit(X_tr, Y_tr, X_va, Y_va, epochs=25, batch_size=512)

        pred_persist = persist.predict(X_te)
        pred_ar1 = ar1.predict(X_te)
        pred_gru = gru.predict(X_te)

        m_persist = evaluate_prediction_accuracy(pred_persist, Y_te)
        m_ar1 = evaluate_prediction_accuracy(pred_ar1, Y_te)
        m_gru = evaluate_prediction_accuracy(pred_gru, Y_te)

        # GRU must outperform both Persistence (Delayed CSI) and AR(1)
        self.assertLess(m_gru["nmse_db"], m_persist["nmse_db"] - 1.5)
        self.assertLess(m_gru["nmse_db"], m_ar1["nmse_db"] - 0.3)
        self.assertGreater(m_gru["cosine_similarity"], m_persist["cosine_similarity"])

        # Verify weight checkpoint save & load reproduces identical predictions
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "gru_test_weights.npz"
            gru.save_weights(ckpt_path)
            self.assertTrue(ckpt_path.exists())

            gru_loaded = GRUComplexCSIPredictor(
                window_len=self.config.csi_history_len, hidden_dim=16
            )
            gru_loaded.load_weights(ckpt_path)
            pred_loaded = gru_loaded.predict(X_te)
            np.testing.assert_allclose(pred_gru, pred_loaded, atol=1e-14)

    def test_predicted_csi_improves_mimo_noma_ee_and_qos_over_delayed_csi(self) -> None:
        """
        Verify the core research question at the System Model + GRU stage:
        Using GRU-predicted CSI for MIMO-NOMA beamforming & power control yields higher
        Energy Efficiency (bit/Joule) and lower QoS/SIC violations than Delayed CSI.
        """
        splits = generate_independent_splits(
            config=self.config,
            doppler_freq_hz=60.0,
            pilot_snr_db=15.0,
            train_steps=800,
            val_steps=250,
            test_steps=300,
            base_seed=3030,
        )
        X_tr, Y_tr = splits["train"]["X_complex"], splits["train"]["Y_complex"]
        X_va, Y_va = splits["val"]["X_complex"], splits["val"]["Y_complex"]
        X_te, Y_te = splits["test"]["X_complex"], splits["test"]["Y_complex"]

        gru = GRUComplexCSIPredictor(
            window_len=self.config.csi_history_len, hidden_dim=16, seed=77
        )
        gru.fit(X_tr, Y_tr, X_va, Y_va, epochs=20, batch_size=512)

        H_pred_small = gru.predict(X_te)
        H_delayed_small = X_te[:, -1]

        ch = JakesMIMOChannel(config=self.config)
        H_true_phys = ch.scale_to_physical_channel(Y_te)
        H_pred_phys = ch.scale_to_physical_channel(H_pred_small)
        H_delayed_phys = ch.scale_to_physical_channel(H_delayed_small)

        system = DownlinkMIMONOMASystem(config=self.config)

        ee_delayed_list, ee_gru_list = [], []
        reward_delayed_list, reward_gru_list = [], []

        for i in range(len(Y_te)):
            p_delayed = system.allocate_power_channel_aware_ee(H_delayed_phys[i])
            res_delayed = system.evaluate_step(
                H_true_phys[i], p_delayed, H_Control_CSI=H_delayed_phys[i]
            )

            p_gru = system.allocate_power_channel_aware_ee(H_pred_phys[i])
            res_gru = system.evaluate_step(
                H_true_phys[i], p_gru, H_Control_CSI=H_pred_phys[i]
            )

            ee_delayed_list.append(float(res_delayed["energy_efficiency"]))
            ee_gru_list.append(float(res_gru["energy_efficiency"]))
            reward_delayed_list.append(float(res_delayed["reward"]))
            reward_gru_list.append(float(res_gru["reward"]))

        self.assertGreater(float(np.mean(ee_gru_list)), float(np.mean(ee_delayed_list)))
        self.assertGreater(float(np.mean(reward_gru_list)), float(np.mean(reward_delayed_list)))


if __name__ == "__main__":
    unittest.main()

