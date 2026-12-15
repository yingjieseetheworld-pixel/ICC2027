"""
Training Centralized PPO Baseline Agent on Downlink MIMO-NOMA.
Trains single centralized actor-critic network and saves checkpoint to:
    checkpoints/centralized_ppo_best.npz
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.system_model import SystemConfig
from src.mappo import MIMONOMAMultiAgentEnv
from src.baselines.centralized_ppo import CentralizedPPOAgent
from src.mappo.mappo_agent import MAPPOConfig


def train_centralized_ppo(
    total_episodes: int = 120,
    episode_length: int = 50,
    rollout_length: int = 100,
    seed: int = 42,
) -> None:
    print(f"--- Training Centralized PPO Baseline ({total_episodes} episodes) ---")
    config = SystemConfig(doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(
        config=config,
        episode_length=episode_length,
        doppler_freq_hz=30.0,
        csi_mode="perfect",
        seed=seed,
    )

    ppo_cfg = MAPPOConfig(
        gamma=0.96,
        gae_lambda=0.95,
        clip_param=0.2,
        value_clip_param=0.2,
        ppo_epochs=5,
        batch_size=64,
        entropy_coef=0.015,
        value_loss_coef=0.5,
        actor_lr=3e-4,
        critic_lr=5e-4,
        rollout_length=rollout_length,
    )

    agent = CentralizedPPOAgent(
        state_dim=env.state_dim,
        action_dim_per_group=env.action_dim,
        num_groups=env.num_agents,
        config=ppo_cfg,
        seed=seed,
    )

    obs_dict, state = env.reset(seed=seed)

    state_buf = np.zeros((rollout_length, env.state_dim), dtype=np.float64)
    act_buf = np.zeros((rollout_length, agent.total_action_dim), dtype=np.float64)
    lp_buf = np.zeros(rollout_length, dtype=np.float64)
    rew_buf = np.zeros(rollout_length, dtype=np.float64)
    val_buf = np.zeros(rollout_length, dtype=np.float64)
    done_buf = np.zeros(rollout_length, dtype=bool)

    buf_step = 0
    best_reward = -float("inf")
    best_ckpt_path = PROJECT_ROOT / "checkpoints" / "centralized_ppo_best.npz"

    total_steps = total_episodes * episode_length

    for step in range(total_steps):
        # 1. Action selection from global state
        raw_act, log_prob = agent.actor.sample_action(state, deterministic=False)
        actions = {
            f"agent_{g}": raw_act[g * env.action_dim : (g + 1) * env.action_dim]
            for g in range(env.num_agents)
        }

        # 2. Critic value estimation
        val, _ = agent.critic.forward(state)

        state_buf[buf_step] = state
        act_buf[buf_step] = raw_act
        lp_buf[buf_step] = log_prob
        val_buf[buf_step] = val[0]

        # 3. Environment step
        next_obs_dict, next_state, rewards, dones, info = env.step(actions)
        shared_reward = rewards[env.agents[0]]

        is_done = dones[env.agents[0]]
        rew_buf[buf_step] = shared_reward
        done_buf[buf_step] = is_done
        buf_step += 1

        state = next_state
        if is_done:
            obs_dict, state = env.reset()

        # 4. Rollout buffer full -> GAE & PPO Update
        if buf_step == rollout_length:
            next_val, _ = agent.critic.forward(state)
            adv, ret = agent.compute_gae(
                rewards=rew_buf,
                values=val_buf,
                next_value=next_val[0],
                dones=done_buf,
            )
            agent.train_step(
                states_buf=state_buf,
                actions_buf=act_buf,
                log_probs_buf=lp_buf,
                advantages_buf=adv,
                returns_buf=ret,
                old_values_buf=val_buf,
            )
            buf_step = 0

            mean_recent_rew = float(np.mean(rew_buf))
            if mean_recent_rew > best_reward:
                best_reward = mean_recent_rew
                agent.save_checkpoint(best_ckpt_path)

    print(f"Training completed. Best checkpoint saved to {best_ckpt_path} (Best reward: {best_reward:.4f})")


if __name__ == "__main__":
    train_centralized_ppo()
