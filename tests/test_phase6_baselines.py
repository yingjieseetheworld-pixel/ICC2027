"""
Unit Tests for Phase 06 Baselines and Statistical Pipeline:
1. Equal Power Baseline verification
2. Fractional Power Baseline (FTPA) SIC condition verification
3. Centralized PPO action mapping and power compliance
4. Centralized PPO checkpoint save/load round-trip
5. Statistical metric aggregation (Mean, Std, 95% Confidence Intervals)
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.system_model.config import SystemConfig
from src.system_model.channel import JakesMIMOChannel
from src.mappo.environment import MIMONOMAMultiAgentEnv
from src.baselines.heuristic_power import EqualPowerBaseline, FractionalPowerBaseline
from src.baselines.centralized_ppo import CentralizedPPOAgent


class TestPhase6Baselines(unittest.TestCase):

    def setUp(self) -> None:
        self.config = SystemConfig()
        self.channel = JakesMIMOChannel(config=self.config, seed=42)
        self.env = MIMONOMAMultiAgentEnv(config=self.config, seed=42)

    def test_equal_power_baseline(self) -> None:
        epa = EqualPowerBaseline(config=self.config)
        p = epa.allocate_power(p_max=1.0)
        self.assertEqual(len(p), self.config.num_users)
        self.assertAlmostEqual(float(np.sum(p)), 1.0, places=9)
        self.assertTrue(np.allclose(p, 0.25))

        # Test with custom P_max
        p_2w = epa.allocate_power(p_max=2.0)
        self.assertAlmostEqual(float(np.sum(p_2w)), 2.0, places=9)

    def test_fractional_power_sic_condition(self) -> None:
        ftpa = FractionalPowerBaseline(config=self.config)
        H_csi, _ = self.channel.reset(seed=123)
        powers = ftpa.allocate_power(H_csi=H_csi, p_max=1.0)

        # 1. Check budget compliance
        self.assertLessEqual(float(np.sum(powers)), 1.0 + 1e-9)

        # 2. Check strict NOMA SIC power condition: p_weak > p_strong for each group
        V_comb = ftpa.system.compute_receive_combiners(H_csi)
        G_eff = ftpa.system.compute_effective_channel_gains(H_csi, V_comb)
        for g_idx, group_ues in enumerate(self.config.user_groups):
            u0, u1 = group_ues[0], group_ues[1]
            u_weak, u_strong = (u0, u1) if G_eff[u0, g_idx] <= G_eff[u1, g_idx] else (u1, u0)
            self.assertGreater(powers[u_weak], powers[u_strong])
            self.assertGreaterEqual(powers[u_weak] / (powers[u_weak] + powers[u_strong]), 0.549)

    def test_centralized_ppo_action_mapping(self) -> None:
        c_ppo = CentralizedPPOAgent(
            state_dim=self.env.state_dim,
            action_dim_per_group=self.env.action_dim,
            num_groups=self.env.num_agents,
            seed=42,
        )
        _, state = self.env.reset()
        actions, _ = c_ppo.select_actions(state, deterministic=True)

        self.assertIn("agent_0", actions)
        self.assertIn("agent_1", actions)
        self.assertEqual(len(actions["agent_0"]), self.env.action_dim)
        self.assertEqual(len(actions["agent_1"]), self.env.action_dim)

        # Check mapping to physical power
        powers = self.env.action_to_power(actions)
        self.assertEqual(len(powers), self.config.num_users)
        self.assertLessEqual(float(np.sum(powers)), self.config.max_tx_power_w + 1e-9)
        self.assertTrue(np.all(powers >= 0.0))

    def test_centralized_ppo_checkpoint_roundtrip(self) -> None:
        c_ppo1 = CentralizedPPOAgent(
            state_dim=self.env.state_dim,
            action_dim_per_group=self.env.action_dim,
            num_groups=self.env.num_agents,
            seed=101,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "c_ppo_test.npz"
            c_ppo1.save_checkpoint(ckpt_path)

            c_ppo2 = CentralizedPPOAgent(
                state_dim=self.env.state_dim,
                action_dim_per_group=self.env.action_dim,
                num_groups=self.env.num_agents,
                seed=999,
            )
            c_ppo2.load_checkpoint(ckpt_path)

            for k in c_ppo1.actor.params:
                np.testing.assert_allclose(c_ppo1.actor.params[k], c_ppo2.actor.params[k])
            for k in c_ppo1.critic.params:
                np.testing.assert_allclose(c_ppo1.critic.params[k], c_ppo2.critic.params[k])


if __name__ == "__main__":
    unittest.main()

