"""
Comprehensive Unit Tests for Phase 02: Downlink MIMO-NOMA System Model.
Covers Checklist Items 4, 6, and 7 of the Research Roadmap:
- Complex MIMO channel matrix shapes, circular Gaussian distribution, and Jakes' temporal correlation
- Orthonormality of fixed beamforming and unit-norm MRC receive combining
- Analytical vs. simulated received signal power verification
- Exact hand-calculated SINR, SIC decoding, Achievable Rate, and Energy Efficiency (EE)
- Numerical stability (zero power, division-by-zero protection, SIC failure handling)
"""

import unittest
import numpy as np
from scipy.special import j0

from src.system_model import SystemConfig, JakesMIMOChannel, DownlinkMIMONOMASystem


class TestPhase2SystemModel(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SystemConfig(
            num_bs_antennas=4,
            num_users=4,
            num_ue_antennas=2,
            num_groups=2,
            doppler_freq_hz=30.0,
            slot_duration_s=1.0e-3,
        )
        self.channel = JakesMIMOChannel(config=self.config, seed=42)
        self.system = DownlinkMIMONOMASystem(config=self.config)

    def test_channel_shapes_and_complex_gaussian_distribution(self) -> None:
        """Checklist Item 6: Verify shape (K, N_r, N_t) and CN(0, 1) statistical properties."""
        H_full, H_small = self.channel.reset(seed=101)
        expected_shape = (4, 2, 4)
        self.assertEqual(H_full.shape, expected_shape)
        self.assertEqual(H_small.shape, expected_shape)
        self.assertTrue(np.iscomplexobj(H_full))
        self.assertEqual(H_full.dtype, np.complex128)

        stats = self.channel.verify_channel_statistics(num_steps=5000, seed=101)
        # Mean should be close to 0
        self.assertLess(stats["mean_abs"], 0.03)
        # E[|tilde_H|^2] should be close to 1.0
        self.assertAlmostEqual(stats["unit_variance"], 1.0, delta=0.05)
        # Real and Imaginary variances should each be close to 0.5
        self.assertAlmostEqual(stats["real_var"], 0.5, delta=0.03)
        self.assertAlmostEqual(stats["imag_var"], 0.5, delta=0.03)
        # Circularity: Real and Imaginary parts must be uncorrelated
        self.assertLess(stats["real_imag_cov"], 0.02)
        # Path-loss scaling per user must match beta_k
        self.assertLess(stats["max_pathloss_ratio_error"], 0.08)

    def test_jakes_temporal_correlation_across_doppler(self) -> None:
        """Checklist Item 4: Verify Jakes' temporal correlation rho = J_0(2*pi*f_d*T_s)."""
        # At f_d = 0 Hz, rho must be exactly 1.0 and channel must remain static
        ch_static = JakesMIMOChannel(config=self.config, doppler_freq_hz=0.0, seed=7)
        self.assertAlmostEqual(ch_static.rho, 1.0, places=12)
        _, h0 = ch_static.reset(seed=7)
        _, h1 = ch_static.step()
        np.testing.assert_allclose(h0, h1, atol=1e-14)

        # At f_d = 50 Hz, T_s = 1 ms -> rho = J_0(0.1 * pi)
        ch_50 = JakesMIMOChannel(config=self.config, doppler_freq_hz=50.0, seed=99)
        expected_rho = float(j0(2.0 * np.pi * 50.0 * 1.0e-3))
        self.assertAlmostEqual(ch_50.rho, expected_rho, places=12)
        stats_50 = ch_50.verify_channel_statistics(num_steps=4000, seed=99)
        self.assertLess(stats_50["rho_abs_error"], 0.02)

    def test_fixed_beamforming_orthonormality_and_mrc_combiners(self) -> None:
        """Verify W^H W = I_G and ||v_{k,t}||_2 = 1."""
        W = self.system.beamforming_matrix
        self.assertEqual(W.shape, (4, 2))
        gram = W.conj().T @ W
        np.testing.assert_allclose(gram, np.eye(2), atol=1e-14)

        H_full, _ = self.channel.reset(seed=12)
        V = self.system.compute_receive_combiners(H_full)
        self.assertEqual(V.shape, (4, 2))
        norms = np.linalg.norm(V, axis=1)
        np.testing.assert_allclose(norms, np.ones(4), atol=1e-14)

    def test_exact_sinr_sic_rate_and_ee_calculation(self) -> None:
        """
        Checklist Item 7: Verify SINR, SIC, Achievable Rate, and Energy Efficiency
        against closed-form hand calculation on a deterministic synthetic channel.
        """
        W = self.system.beamforming_matrix
        # Construct a synthetic channel H_true where each user aligns cleanly with its group beam
        H_true = np.zeros((4, 2, 4), dtype=np.complex128)
        # Group 0: user 0 (weak, gain=1e-9), user 1 (strong, gain=9e-9)
        # Group 1: user 2 (weak, gain=2e-9), user 3 (strong, gain=16e-9)
        target_amps = [np.sqrt(1e-9), np.sqrt(9e-9), np.sqrt(2e-9), np.sqrt(16e-9)]
        for u_idx, amp in enumerate(target_amps):
            g_idx = 0 if u_idx < 2 else 1
            # Set first receive antenna row to amp * w_g^H so H_k @ w_g = [amp, 0]^T
            # Since w_0 and w_1 are orthogonal, H_k @ w_{g'} = [0, 0]^T for g' != g!
            H_true[u_idx, 0, :] = amp * np.conj(W[:, g_idx])

        powers = np.array([0.35, 0.10, 0.40, 0.15], dtype=np.float64)
        res = self.system.evaluate_step(H_true, powers)

        sigma2 = self.config.noise_power_w  # 1e-13
        # Because w_0 _|_ w_1, inter-group interference is exactly 0
        np.testing.assert_allclose(res["inter_group_interference"], np.zeros(4), atol=1e-22)

        # Analytical SINR for Group 0:
        # User 0 (weak): g_0 * p_0 / (g_0 * p_1 + sigma2)
        sinr_0_expected = (1e-9 * 0.35) / (1e-9 * 0.10 + sigma2)
        # User 1 (strong, after ideal SIC): g_1 * p_1 / sigma2
        sinr_1_expected = (9e-9 * 0.10) / sigma2
        # Analytical SINR for Group 1:
        sinr_2_expected = (2e-9 * 0.40) / (2e-9 * 0.15 + sigma2)
        sinr_3_expected = (16e-9 * 0.15) / sigma2

        np.testing.assert_allclose(
            res["sinr"],
            [sinr_0_expected, sinr_1_expected, sinr_2_expected, sinr_3_expected],
            rtol=1e-10,
        )

        # Analytical Rates and Energy Efficiency
        expected_rates = self.config.bandwidth_hz * np.log2(
            1.0 + np.array([sinr_0_expected, sinr_1_expected, sinr_2_expected, sinr_3_expected])
        )
        np.testing.assert_allclose(res["rates_bps"], expected_rates, rtol=1e-10)

        p_tx = np.sum(powers)  # 1.0 W
        p_tot = p_tx / self.config.pa_efficiency + self.config.circuit_power_w
        expected_ee = np.sum(expected_rates) / p_tot
        self.assertAlmostEqual(float(res["energy_efficiency"]), float(expected_ee), places=4)
        self.assertEqual(float(res["v_qos"]), 0.0)
        self.assertEqual(float(res["v_sic"]), 0.0)
        self.assertTrue(np.all(res["sic_success_flags"]))

    def test_zero_power_and_numerical_edge_cases(self) -> None:
        """Checklist Item 7: Verify zero-division protection and zero-power edge cases."""
        H_full, _ = self.channel.reset(seed=55)
        zero_powers = np.zeros(4, dtype=np.float64)
        res = self.system.evaluate_step(H_full, zero_powers)
        np.testing.assert_allclose(res["sinr"], np.zeros(4), atol=1e-15)
        np.testing.assert_allclose(res["rates_bps"], np.zeros(4), atol=1e-15)
        self.assertEqual(float(res["energy_efficiency"]), 0.0)
        self.assertAlmostEqual(float(res["v_qos"]), 1.0, places=12)

        # Negative power should raise ValueError
        with self.assertRaises(ValueError):
            self.system.evaluate_step(H_full, np.array([-0.1, 0.2, 0.2, 0.2]))

    def test_sic_outage_when_power_order_is_inverted(self) -> None:
        """Verify that inverted power allocation (p_weak < p_strong) triggers SIC violation."""
        H_full, _ = self.channel.reset(seed=77)
        # Identify true weak and strong users in Group 0
        G_eff = self.system.compute_effective_channel_gains(H_full)
        u0, u1 = self.config.user_groups[0]
        u_weak, u_strong = (u0, u1) if G_eff[u0, 0] <= G_eff[u1, 0] else (u1, u0)

        inverted_powers = np.array([0.2, 0.2, 0.35, 0.1], dtype=np.float64)
        inverted_powers[u_weak] = 0.05
        inverted_powers[u_strong] = 0.40  # Strong user gets much higher power than weak user!

        res_practical = self.system.evaluate_step(
            H_full, inverted_powers, enforce_practical_sic_outage=True
        )
        res_ideal = self.system.evaluate_step(
            H_full, inverted_powers, enforce_practical_sic_outage=False
        )
        self.assertFalse(bool(res_practical["sic_success_flags"][0]))
        self.assertGreater(float(res_practical["v_sic"]), 0.0)
        # Under practical SIC outage, strong user suffers uncancelled interference -> lower SINR
        self.assertLess(
            float(res_practical["sinr"][u_strong]),
            float(res_ideal["sinr"][u_strong]),
        )

    def test_simulated_received_signal_power_consistency(self) -> None:
        """Verify Monte-Carlo simulated received signal y_{k,t} matches analytical power."""
        H_full, _ = self.channel.reset(seed=88)
        powers = self.system.allocate_power_fixed_noma()
        V = self.system.compute_receive_combiners(H_full)
        G_eff = self.system.compute_effective_channel_gains(H_full, V)

        rng = np.random.default_rng(1234)
        num_mc = 2500
        accum_power = np.zeros(4, dtype=np.float64)
        for _ in range(num_mc):
            y_rx = self.system.simulate_received_signal(H_full, powers, rng=rng)
            # Project onto combiner v_k^H y_k
            y_comb = np.sum(np.conj(V) * y_rx, axis=1)
            accum_power += np.abs(y_comb) ** 2
        empirical_rx_power = accum_power / float(num_mc)

        # Analytical expected combined power: sum_{g'} G_eff[k, g'] * P_{group, g'} + sigma_n^2
        group_powers = np.array(
            [np.sum(powers[list(g)]) for g in self.config.user_groups], dtype=np.float64
        )
        analytical_rx_power = G_eff @ group_powers + self.config.noise_power_w
        np.testing.assert_allclose(empirical_rx_power, analytical_rx_power, rtol=0.05)


if __name__ == "__main__":
    unittest.main()

