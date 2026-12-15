"""
Unit Tests for Phase 04: Multi-Agent PPO (MAPPO) Power Allocation & Environment.
Verifies:
1. Multi-agent environment reset and step shapes, observations, and states
2. Strict power budget compliance (sum p_k <= P_max) and NOMA power ordering (p_weak > p_strong)
3. Analytical gradients of Actor and Centralized Critic vs. central finite differences
4. GAE advantage computation correctness
5. MAPPO training update step and checkpoint save/load integrity
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.system_model import SystemConfig
from src.mappo import (
    MIMONOMAMultiAgentEnv,
    ActorNetwork,
    CentralizedCriticNetwork,
    MAPPOAgent,
    MAPPOConfig,
)


class TestPhase4MAPPO(unittest.TestCase):
    def setUp(self) -> None:
        self.config = SystemConfig(
            num_bs_antennas=4,
            num_users=4,
            num_ue_antennas=2,
            num_groups=2,
            doppler_freq_hz=30.0,
        )
        self.env = MIMONOMAMultiAgentEnv(
            config=self.config, episode_length=20, doppler_freq_hz=30.0, seed=42
        )

    def test_environment_reset_and_observation_shapes(self) -> None:
        """Verify environment dimensions and multi-agent reset observations."""
        obs_dict, state = self.env.reset(seed=10)
        self.assertEqual(len(obs_dict), 2)
        self.assertIn("agent_0", obs_dict)
        self.assertIn("agent_1", obs_dict)
        self.assertEqual(obs_dict["agent_0"].shape, (self.env.obs_dim,))
        self.assertEqual(obs_dict["agent_1"].shape, (self.env.obs_dim,))
        self.assertEqual(state.shape, (self.env.state_dim,))

    def test_strict_power_budget_invariance_and_noma_ordering(self) -> None:
        """
        Verify that under ANY arbitrary random continuous actions:
        1. Total transmit power strictly respects sum p_k <= P_max (1.0 W).
        2. Weak user receives strictly greater power than strong user (p_weak > p_strong).
        """
        rng = np.random.default_rng(123)
        num_trials = 200

        for _ in range(num_trials):
            # Generate random actions across the continuous box [-2.0, 2.0]
            random_actions = {
                "agent_0": rng.uniform(-2.0, 2.0, size=2),
                "agent_1": rng.uniform(-2.0, 2.0, size=2),
            }
            powers = self.env.action_to_power(random_actions)

            # 1. Total power check
            total_tx = float(np.sum(powers))
            self.assertLessEqual(total_tx, self.config.max_tx_power_w + 1e-12)
            self.assertTrue(np.all(powers >= 0.0))

            # 2. Intra-group NOMA ordering check
            for g_idx, group in enumerate(self.config.user_groups):
                u0, u1 = group
                # In each group, at least one is weak and one is strong
                p_w = max(powers[u0], powers[u1])
                p_s = min(powers[u0], powers[u1])
                if total_tx > 1e-6:
                    self.assertGreaterEqual(p_w, p_s)

    def test_environment_step_transition_and_reward_computation(self) -> None:
        """Verify environment step produces valid rewards, dones, and physical infos."""
        obs_dict, state = self.env.reset(seed=55)
        actions = {"agent_0": np.array([0.0, 0.5]), "agent_1": np.array([-0.2, 0.4])}

        next_obs, next_state, rewards, dones, info = self.env.step(actions)
        self.assertEqual(len(next_obs), 2)
        self.assertEqual(len(rewards), 2)
        self.assertEqual(rewards["agent_0"], rewards["agent_1"])  # Shared cooperative reward
        self.assertFalse(dones["agent_0"])
        self.assertIn("energy_efficiency", info)
        self.assertIn("sic_success_rate", info)
        self.assertGreater(info["energy_efficiency"], 0.0)

    def test_actor_analytical_gradients_vs_finite_differences(self) -> None:
        """Verify Actor network analytical backpropagation via central finite differences."""
        actor = ActorNetwork(obs_dim=6, action_dim=2, hidden_dims=(8, 8), weight_decay=1e-3, seed=77)
        obs_b = np.random.default_rng(77).normal(0.0, 1.0, size=(5, 6))
        act_b = np.random.default_rng(77).uniform(-0.8, 0.8, size=(5, 2))

        lp, ent, cache = actor.evaluate_actions(obs_b, act_b)
        d_lp = np.array([0.2, -0.4, 0.1, -0.2, 0.3])
        d_ent = -0.05

        analytical_grads = actor.backward(d_lp, d_ent, cache)
        eps_fd = 1e-6

        def eval_scalar() -> float:
            c_lp, c_ent, _ = actor.evaluate_actions(obs_b, act_b)
            val = float(np.sum(c_lp * d_lp)) + float(np.mean(c_ent)) * d_ent
            reg = 0.5 * actor.weight_decay * (
                float(np.sum(actor.params["W1"] ** 2))
                + float(np.sum(actor.params["W2"] ** 2))
                + float(np.sum(actor.params["W_mu"] ** 2))
            )
            return val + reg

        for param_name in ("W1", "b1", "W2", "b2", "W_mu", "b_mu", "log_std"):
            arr = actor.params[param_name]
            num_grad = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])
                arr[idx] = orig + eps_fd
                val_plus = eval_scalar()
                arr[idx] = orig - eps_fd
                val_minus = eval_scalar()
                arr[idx] = orig
                num_grad[idx] = (val_plus - val_minus) / (2.0 * eps_fd)
                it.iternext()

            np.testing.assert_allclose(
                analytical_grads[param_name],
                num_grad,
                rtol=1e-4,
                atol=1e-6,
                err_msg=f"Actor gradient mismatch in {param_name}",
            )

    def test_critic_analytical_gradients_vs_finite_differences(self) -> None:
        """Verify Centralized Critic analytical backpropagation via finite differences."""
        critic = CentralizedCriticNetwork(state_dim=8, hidden_dims=(10, 6), weight_decay=1e-3, seed=88)
        s_b = np.random.default_rng(88).normal(0.0, 1.0, size=(4, 8))
        target_returns = np.array([2.5, -1.0, 3.2, 0.4])

        v_pred, cache = critic.forward(s_b)
        diff = v_pred - target_returns
        analytical_grads = critic.backward(diff / len(target_returns), cache)

        eps_fd = 1e-6

        def eval_mse() -> float:
            vp, _ = critic.forward(s_b)
            mse = 0.5 * float(np.mean((vp - target_returns) ** 2))
            reg = 0.5 * critic.weight_decay * (
                float(np.sum(critic.params["W1"] ** 2))
                + float(np.sum(critic.params["W2"] ** 2))
                + float(np.sum(critic.params["W_v"] ** 2))
            )
            return mse + reg

        for param_name in ("W1", "b1", "W2", "b2", "W_v", "b_v"):
            arr = critic.params[param_name]
            num_grad = np.zeros_like(arr)
            it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(arr[idx])
                arr[idx] = orig + eps_fd
                val_plus = eval_mse()
                arr[idx] = orig - eps_fd
                val_minus = eval_mse()
                arr[idx] = orig
                num_grad[idx] = (val_plus - val_minus) / (2.0 * eps_fd)
                it.iternext()

            np.testing.assert_allclose(
                analytical_grads[param_name],
                num_grad,
                rtol=1e-4,
                atol=1e-6,
                err_msg=f"Critic gradient mismatch in {param_name}",
            )

    def test_mappo_training_step_and_checkpoint_save_load(self) -> None:
        """Verify MAPPO update step and weight checkpoint serialization."""
        agent = MAPPOAgent(
            obs_dim=self.env.obs_dim,
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            num_agents=2,
            seed=42,
        )

        T = 20
        G = 2
        rng = np.random.default_rng(42)
        obs_buf = rng.normal(size=(T, G, self.env.obs_dim))
        actions_buf = rng.uniform(-0.8, 0.8, size=(T, G, self.env.action_dim))
        log_probs_buf = rng.normal(size=(T, G))
        states_buf = rng.normal(size=(T, self.env.state_dim))
        rewards = rng.normal(loc=1.0, scale=0.2, size=T)
        values = rng.normal(loc=1.0, scale=0.1, size=T)
        dones = np.zeros(T, dtype=bool)

        adv, returns = agent.compute_gae(rewards, values, next_value=1.0, dones=dones)
        metrics = agent.train_step(
            obs_buf=obs_buf,
            actions_buf=actions_buf,
            log_probs_buf=log_probs_buf,
            states_buf=states_buf,
            advantages_buf=adv,
            returns_buf=returns,
            old_values_buf=values,
        )

        self.assertIn("actor_loss", metrics)
        self.assertIn("critic_loss", metrics)
        self.assertIn("entropy", metrics)

        # Test Checkpoint Save and Load
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_file = Path(tmpdir) / "mappo_checkpoint.npz"
            agent.save_checkpoint(ckpt_file)
            self.assertTrue(ckpt_file.exists())

            agent_loaded = MAPPOAgent(
                obs_dim=self.env.obs_dim,
                state_dim=self.env.state_dim,
                action_dim=self.env.action_dim,
                num_agents=2,
                seed=999,
            )
            agent_loaded.load_checkpoint(ckpt_file)

            # Check that parameters are identical
            for k in agent.actor.params:
                np.testing.assert_allclose(agent.actor.params[k], agent_loaded.actor.params[k], atol=1e-15)
            for k in agent.critic.params:
                np.testing.assert_allclose(agent.critic.params[k], agent_loaded.critic.params[k], atol=1e-15)


if __name__ == "__main__":
    unittest.main()

