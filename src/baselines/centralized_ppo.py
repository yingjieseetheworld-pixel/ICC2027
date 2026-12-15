"""
Centralized PPO Baseline Agent for Downlink MIMO-NOMA Power Allocation.
Implements Baseline 3 & Baseline 6 (Ablation Study E6):
- Single Centralized Actor taking full global state s_t in R^{d_state}
- Outputs coordinated continuous action vector for all groups simultaneously
- Centralized Critic evaluating state value V(s_t)
- Standard PPO clipping and GAE updates
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from ..mappo.models import ActorNetwork, CentralizedCriticNetwork
from ..mappo.mappo_agent import MAPPOConfig


class CentralizedPPOAgent:
    """
    Centralized Single-Agent PPO controller.
    Controls all G groups simultaneously through a single joint actor network.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim_per_group: int = 2,
        num_groups: int = 2,
        config: Optional[MAPPOConfig] = None,
        seed: int = 42,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim_per_group = int(action_dim_per_group)
        self.num_groups = int(num_groups)
        self.total_action_dim = self.num_groups * self.action_dim_per_group
        self.cfg = config if config is not None else MAPPOConfig()
        self.rng = np.random.default_rng(seed)

        # Single Centralized Actor mapping full state to joint actions of all groups
        self.actor = ActorNetwork(
            obs_dim=self.state_dim,
            action_dim=self.total_action_dim,
            learning_rate=self.cfg.actor_lr,
            seed=seed,
        )

        # Single Centralized Critic evaluating full state
        self.critic = CentralizedCriticNetwork(
            state_dim=self.state_dim,
            learning_rate=self.cfg.critic_lr,
            seed=seed + 1,
        )

    def select_actions(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], float]:
        """
        Produce per-agent action dictionary compatible with MIMONOMAMultiAgentEnv.action_to_power.
        """
        raw_act, log_prob = self.actor.sample_action(state, deterministic=deterministic)

        actions_dict: Dict[str, np.ndarray] = {}
        for g in range(self.num_groups):
            idx_start = g * self.action_dim_per_group
            idx_end = idx_start + self.action_dim_per_group
            actions_dict[f"agent_{g}"] = raw_act[idx_start:idx_end]

        return actions_dict, log_prob

    def compute_gae(
        self,
        rewards: np.ndarray,      # shape (T,)
        values: np.ndarray,       # shape (T,)
        next_value: float,
        dones: np.ndarray,        # shape (T,)
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float64)
        last_gae = 0.0

        for t in reversed(range(T)):
            v_next = next_value if t == T - 1 else values[t + 1]
            non_terminal = 1.0 - float(dones[t])
            delta = rewards[t] + self.cfg.gamma * v_next * non_terminal - values[t]
            last_gae = delta + self.cfg.gamma * self.cfg.gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        return advantages, returns

    def train_step(
        self,
        states_buf: np.ndarray,    # shape (T, d_state)
        actions_buf: np.ndarray,   # shape (T, total_action_dim)
        log_probs_buf: np.ndarray, # shape (T,)
        advantages_buf: np.ndarray,# shape (T,)
        returns_buf: np.ndarray,   # shape (T,)
        old_values_buf: np.ndarray,# shape (T,)
    ) -> Dict[str, float]:
        T = len(states_buf)
        adv_mean = np.mean(advantages_buf)
        adv_std = np.std(advantages_buf) + 1e-8
        norm_adv = (advantages_buf - adv_mean) / adv_std

        actor_losses = []
        critic_losses = []
        entropies = []

        batch_size = min(self.cfg.batch_size, T)

        for _ in range(self.cfg.ppo_epochs):
            # 1. Update Centralized Actor
            perm = self.rng.permutation(T)
            for start in range(0, T, batch_size):
                idx = perm[start : start + batch_size]
                b_s = states_buf[idx]
                b_act = actions_buf[idx]
                b_old_lp = log_probs_buf[idx]
                b_adv = norm_adv[idx]

                curr_lp, curr_ent, cache_actor = self.actor.evaluate_actions(b_s, b_act)
                ratio = np.exp(np.clip(curr_lp - b_old_lp, -20.0, 20.0))
                surr1 = ratio * b_adv
                surr2 = np.clip(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * b_adv

                clip_mask = surr1 <= surr2
                actor_loss = -float(np.mean(np.minimum(surr1, surr2)))
                actor_losses.append(actor_loss)
                entropies.append(float(np.mean(curr_ent)))

                d_ratio = np.where(clip_mask, b_adv, 0.0)
                d_curr_lp = -(d_ratio * ratio) / float(len(idx))
                d_ent = -float(self.cfg.entropy_coef) / float(len(idx))

                actor_grads = self.actor.backward(d_curr_lp, d_ent, cache_actor)
                self.actor.apply_gradients(actor_grads, max_grad_norm=self.cfg.max_grad_norm)

            # 2. Update Centralized Critic
            perm_critic = self.rng.permutation(T)
            for start in range(0, T, batch_size):
                idx = perm_critic[start : start + batch_size]
                b_s = states_buf[idx]
                b_ret = returns_buf[idx]
                b_old_val = old_values_buf[idx]

                curr_val, cache_critic = self.critic.forward(b_s)
                val_clipped = b_old_val + np.clip(
                    curr_val - b_old_val,
                    -self.cfg.value_clip_param,
                    self.cfg.value_clip_param,
                )
                vf_loss1 = (curr_val - b_ret) ** 2
                vf_loss2 = (val_clipped - b_ret) ** 2
                critic_loss = 0.5 * float(np.mean(np.maximum(vf_loss1, vf_loss2)))
                critic_losses.append(critic_loss)

                d_val = (
                    np.where(vf_loss1 >= vf_loss2, (curr_val - b_ret), (val_clipped - b_ret))
                    * self.cfg.value_loss_coef
                    / float(len(idx))
                )
                critic_grads = self.critic.backward(d_val, cache_critic)
                self.critic.apply_gradients(critic_grads, max_grad_norm=self.cfg.max_grad_norm)

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
        }

    def save_checkpoint(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        for k, v in self.actor.params.items():
            data[f"actor_{k}"] = v
        for k, v in self.critic.params.items():
            data[f"critic_{k}"] = v
        np.savez_compressed(p, **data)

    def load_checkpoint(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {p}")
        data = np.load(p)
        for k in self.actor.params:
            if f"actor_{k}" in data:
                self.actor.params[k] = data[f"actor_{k}"].copy()
        for k in self.critic.params:
            if f"critic_{k}" in data:
                self.critic.params[k] = data[f"critic_{k}"].copy()
