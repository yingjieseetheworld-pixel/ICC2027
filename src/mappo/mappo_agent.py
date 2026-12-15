"""
Multi-Agent PPO (MAPPO) Trainer with Centralized Training and Decentralized Execution (CTDE).
Following Yu et al. (NeurIPS 2022) guidelines:
- Generalized Advantage Estimation (GAE)
- Normalized Advantages
- Value Function Clipping
- Entropy Regularization
- PPO Clipped Surrogate Objective
- Checkpoint Serialization (.npz)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from .models import ActorNetwork, CentralizedCriticNetwork
from .environment import MIMONOMAMultiAgentEnv


@dataclass
class MAPPOConfig:
    gamma: float = 0.96                   # Discount factor
    gae_lambda: float = 0.95              # GAE lambda
    clip_param: float = 0.2               # PPO clipping epsilon
    value_clip_param: float = 0.2         # Value loss clipping
    ppo_epochs: int = 5                   # PPO optimization epochs per rollout
    batch_size: int = 64                  # Mini-batch size
    entropy_coef: float = 0.01            # Entropy bonus weight
    value_loss_coef: float = 0.5          # Value loss weight
    max_grad_norm: float = 0.5            # Gradient clipping norm
    actor_lr: float = 3e-4                # Actor learning rate
    critic_lr: float = 5e-4               # Critic learning rate
    rollout_length: int = 100             # Time steps per rollout buffer


class MAPPOAgent:
    """
    MAPPO Controller managing G decentralized actors and 1 centralized critic.
    """

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        action_dim: int = 2,
        num_agents: int = 2,
        config: Optional[MAPPOConfig] = None,
        seed: int = 42,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.num_agents = int(num_agents)
        self.cfg = config if config is not None else MAPPOConfig()
        self.rng = np.random.default_rng(seed)

        # Parameter-shared Actor taking local observation + one-hot agent ID
        self.actor = ActorNetwork(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            learning_rate=self.cfg.actor_lr,
            seed=seed,
        )

        # Centralized Critic taking complete global state
        self.critic = CentralizedCriticNetwork(
            state_dim=self.state_dim,
            learning_rate=self.cfg.critic_lr,
            seed=seed + 1,
        )

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        deterministic: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """
        Decentralized action selection for all agents given their local observations.
        """
        actions = {}
        log_probs = {}
        for agent_name, obs in observations.items():
            act, lp = self.actor.sample_action(obs, deterministic=deterministic)
            actions[agent_name] = act
            log_probs[agent_name] = lp
        return actions, log_probs

    def compute_gae(
        self,
        rewards: np.ndarray,      # shape (T,)
        values: np.ndarray,       # shape (T,)
        next_value: float,
        dones: np.ndarray,        # shape (T,)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimator (GAE) and discounted returns R_t.
        """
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
        obs_buf: np.ndarray,       # shape (T, G, d_obs)
        actions_buf: np.ndarray,   # shape (T, G, d_act)
        log_probs_buf: np.ndarray, # shape (T, G)
        states_buf: np.ndarray,    # shape (T, d_state)
        advantages_buf: np.ndarray,# shape (T,)
        returns_buf: np.ndarray,   # shape (T,)
        old_values_buf: np.ndarray,# shape (T,)
    ) -> Dict[str, float]:
        """
        Execute MAPPO training epoch with GAE advantages, PPO clipped objective,
        and centralized critic value updates.
        """
        T, G, _ = obs_buf.shape
        N_samples_actor = T * G

        # Flatten actor transitions across time and agents
        flat_obs = obs_buf.reshape(N_samples_actor, self.obs_dim)
        flat_actions = actions_buf.reshape(N_samples_actor, self.action_dim)
        flat_old_log_probs = log_probs_buf.reshape(N_samples_actor)

        # Broadcast global advantages across all G agents
        adv_expanded = np.repeat(advantages_buf, G)
        # Normalize advantages (crucial for PPO numerical stability)
        adv_mean = np.mean(adv_expanded)
        adv_std = np.std(adv_expanded) + 1e-8
        norm_adv = (adv_expanded - adv_mean) / adv_std

        # Optimization metrics
        actor_losses = []
        critic_losses = []
        entropies = []

        batch_size = min(self.cfg.batch_size, N_samples_actor)

        for _ in range(self.cfg.ppo_epochs):
            # 1. Update Decentralized Actor Network
            perm_actor = self.rng.permutation(N_samples_actor)
            for start in range(0, N_samples_actor, batch_size):
                idx = perm_actor[start : start + batch_size]
                b_obs = flat_obs[idx]
                b_act = flat_actions[idx]
                b_old_lp = flat_old_log_probs[idx]
                b_adv = norm_adv[idx]

                curr_lp, curr_ent, cache_actor = self.actor.evaluate_actions(b_obs, b_act)
                ratio = np.exp(np.clip(curr_lp - b_old_lp, -20.0, 20.0))
                surr1 = ratio * b_adv
                surr2 = np.clip(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * b_adv

                # Clipped surrogate objective: maximize min(surr1, surr2) + entropy
                clip_mask = surr1 <= surr2
                actor_loss = -float(np.mean(np.minimum(surr1, surr2)))
                actor_losses.append(actor_loss)
                entropies.append(float(np.mean(curr_ent)))

                # Gradient of actor loss: d(-E[min(surr1, surr2)]) / d(curr_lp)
                d_ratio = np.where(clip_mask, b_adv, 0.0)
                d_curr_lp = -(d_ratio * ratio) / float(len(idx))
                d_ent = -float(self.cfg.entropy_coef) / float(len(idx))

                actor_grads = self.actor.backward(d_curr_lp, d_ent, cache_actor)
                self.actor.apply_gradients(actor_grads, max_grad_norm=self.cfg.max_grad_norm)

            # 2. Update Centralized Critic Network
            perm_critic = self.rng.permutation(T)
            batch_size_critic = min(self.cfg.batch_size, T)
            for start in range(0, T, batch_size_critic):
                idx_c = perm_critic[start : start + batch_size_critic]
                b_states = states_buf[idx_c]
                b_returns = returns_buf[idx_c]
                b_old_v = old_values_buf[idx_c]

                v_pred, cache_critic = self.critic.forward(b_states)
                v_clipped = b_old_v + np.clip(
                    v_pred - b_old_v, -self.cfg.value_clip_param, self.cfg.value_clip_param
                )
                vf_loss1 = (v_pred - b_returns) ** 2
                vf_loss2 = (v_clipped - b_returns) ** 2
                vf_loss = 0.5 * np.maximum(vf_loss1, vf_loss2)
                critic_losses.append(float(np.mean(vf_loss)))

                # Gradient of value loss
                clip_v_mask = vf_loss1 >= vf_loss2
                d_v = np.where(clip_v_mask, (v_pred - b_returns), 0.0)
                d_v = (d_v * self.cfg.value_loss_coef) / float(len(idx_c))

                critic_grads = self.critic.backward(d_v, cache_critic)
                self.critic.apply_gradients(critic_grads, max_grad_norm=self.cfg.max_grad_norm)

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropies)),
        }

    def save_checkpoint(self, filepath: str | Path) -> Path:
        """Save Actor and Centralized Critic weights to a compressed .npz archive."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_data = {}
        for k, v in self.actor.params.items():
            save_data[f"actor_{k}"] = v
        for k, v in self.critic.params.items():
            save_data[f"critic_{k}"] = v
        save_data["meta_obs_dim"] = np.array(self.obs_dim)
        save_data["meta_state_dim"] = np.array(self.state_dim)
        save_data["meta_action_dim"] = np.array(self.action_dim)
        save_data["meta_num_agents"] = np.array(self.num_agents)
        np.savez(path, **save_data)
        return path

    def load_checkpoint(self, filepath: str | Path) -> "MAPPOAgent":
        """Load Actor and Centralized Critic weights from a .npz checkpoint file."""
        path = Path(filepath)
        with np.load(path, allow_pickle=False) as data:
            for k in list(self.actor.params.keys()):
                key = f"actor_{k}"
                if key in data:
                    self.actor.params[k] = data[key].astype(np.float64)
            for k in list(self.critic.params.keys()):
                key = f"critic_{k}"
                if key in data:
                    self.critic.params[k] = data[key].astype(np.float64)
        return self

