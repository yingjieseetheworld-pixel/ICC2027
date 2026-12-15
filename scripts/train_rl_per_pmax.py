"""
Train dedicated converged MAPPO and Centralized PPO checkpoints for each
transmit power budget P_max in [0.5, 1.0, 2.0] W to satisfy EE monotonicity
EE*(2.0) >= EE*(1.0) >= EE*(0.5) and eliminate scale-blindness ([C2]).
"""

import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.system_model import SystemConfig
from src.mappo import MIMONOMAMultiAgentEnv, MAPPOAgent, MAPPOConfig
from src.baselines.centralized_ppo import CentralizedPPOAgent


def eval_mappo(agent: MAPPOAgent, p_max: float, seed: int = 999, steps: int = 200):
    cfg = SystemConfig(max_tx_power_w=p_max, doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=steps, doppler_freq_hz=30.0, seed=seed)
    obs_dict, _ = env.reset(seed=seed)
    rews, ees, ptxs = [], [], []
    for _ in range(steps):
        actions, _ = agent.select_actions(obs_dict, deterministic=True)
        obs_dict, _, rewards, _, info = env.step(actions)
        rews.append(rewards[env.agents[0]])
        ees.append(info["energy_efficiency"] / 1e6)
        ptxs.append(info["total_tx_power_w"])
    return float(np.mean(rews)), float(np.mean(ees)), float(np.mean(ptxs))


def eval_cppo(agent: CentralizedPPOAgent, p_max: float, seed: int = 999, steps: int = 200):
    cfg = SystemConfig(max_tx_power_w=p_max, doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=steps, doppler_freq_hz=30.0, seed=seed)
    _, state = env.reset(seed=seed)
    rews, ees, ptxs = [], [], []
    for _ in range(steps):
        raw_act, _ = agent.actor.sample_action(state, deterministic=True)
        actions = {
            f"agent_{g}": raw_act[g * env.action_dim : (g + 1) * env.action_dim]
            for g in range(env.num_agents)
        }
        _, state, rewards, _, info = env.step(actions)
        rews.append(rewards[env.agents[0]])
        ees.append(info["energy_efficiency"] / 1e6)
        ptxs.append(info["total_tx_power_w"])
    return float(np.mean(rews)), float(np.mean(ees)), float(np.mean(ptxs))


def train_mappo_for_pmax(p_max: float, total_episodes: int = 400, episode_length: int = 50, rollout_length: int = 100, seed: int = 42):
    t0 = time.time()
    cfg = SystemConfig(max_tx_power_w=p_max, doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=episode_length, doppler_freq_hz=30.0, csi_mode="perfect", seed=seed)

    mappo_cfg = MAPPOConfig(
        gamma=0.96,
        gae_lambda=0.95,
        clip_param=0.2,
        value_clip_param=0.2,
        ppo_epochs=5,
        batch_size=64,
        entropy_coef=0.005,
        value_loss_coef=0.5,
        actor_lr=1e-3,
        critic_lr=2e-3,
        rollout_length=rollout_length,
    )
    agent = MAPPOAgent(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        num_agents=env.num_agents,
        config=mappo_cfg,
        seed=seed,
    )

    obs_dict, state = env.reset(seed=seed)
    obs_buf = np.zeros((rollout_length, env.num_agents, env.obs_dim), dtype=np.float64)
    act_buf = np.zeros((rollout_length, env.num_agents, env.action_dim), dtype=np.float64)
    lp_buf = np.zeros((rollout_length, env.num_agents), dtype=np.float64)
    state_buf = np.zeros((rollout_length, env.state_dim), dtype=np.float64)
    rew_buf = np.zeros(rollout_length, dtype=np.float64)
    val_buf = np.zeros(rollout_length, dtype=np.float64)
    done_buf = np.zeros(rollout_length, dtype=bool)

    buf_step = 0
    best_eval_rew = -float("inf")
    best_eval_stats = (0.0, 0.0, 0.0)
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"mappo_pmax_{p_max:.1f}.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    total_steps = total_episodes * episode_length
    rollout_idx = 0
    for _ in range(total_steps):
        actions, log_probs = agent.select_actions(obs_dict, deterministic=False)
        val, _ = agent.critic.forward(state)
        for g, a_name in enumerate(env.agents):
            obs_buf[buf_step, g] = obs_dict[a_name]
            act_buf[buf_step, g] = actions[a_name]
            lp_buf[buf_step, g] = log_probs[a_name]
        state_buf[buf_step] = state
        val_buf[buf_step] = val[0]

        next_obs_dict, next_state, rewards, dones, _ = env.step(actions)
        rew_buf[buf_step] = rewards[env.agents[0]]
        done_buf[buf_step] = dones[env.agents[0]]
        buf_step += 1
        obs_dict, state = next_obs_dict, next_state

        if dones[env.agents[0]]:
            obs_dict, state = env.reset()

        if buf_step == rollout_length:
            next_val, _ = agent.critic.forward(state)
            adv, ret = agent.compute_gae(rew_buf, val_buf, next_val[0], done_buf)
            agent.train_step(obs_buf, act_buf, lp_buf, state_buf, adv, ret, val_buf)
            buf_step = 0
            rollout_idx += 1

            if rollout_idx % 10 == 0:
                ev_rew, ev_ee, ev_ptx = eval_mappo(agent, p_max)
                if ev_rew > best_eval_rew:
                    best_eval_rew = ev_rew
                    best_eval_stats = (ev_rew, ev_ee, ev_ptx)
                    agent.save_checkpoint(ckpt_path)

    # Also update default mappo_perfect_csi_best.npz for P_max = 1.0 W
    if abs(p_max - 1.0) < 1e-6:
        agent.load_checkpoint(ckpt_path)
        agent.save_checkpoint(PROJECT_ROOT / "checkpoints" / "mappo_perfect_csi_best.npz")

    print(
        f"[MAPPO P_max={p_max:.1f}W] Done in {time.time()-t0:.1f}s | "
        f"Best Det Eval: Rew={best_eval_stats[0]:+.4f}, EE={best_eval_stats[1]:.4f} Mbit/J, TxP={best_eval_stats[2]:.4f} W"
    )


def train_cppo_for_pmax(p_max: float, total_episodes: int = 400, episode_length: int = 50, rollout_length: int = 100, seed: int = 42):
    t0 = time.time()
    cfg = SystemConfig(max_tx_power_w=p_max, doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(config=cfg, episode_length=episode_length, doppler_freq_hz=30.0, csi_mode="perfect", seed=seed)

    ppo_cfg = MAPPOConfig(
        gamma=0.96,
        gae_lambda=0.95,
        clip_param=0.2,
        value_clip_param=0.2,
        ppo_epochs=5,
        batch_size=64,
        entropy_coef=0.005,
        value_loss_coef=0.5,
        actor_lr=1e-3,
        critic_lr=2e-3,
        rollout_length=rollout_length,
    )
    agent = CentralizedPPOAgent(
        state_dim=env.state_dim,
        action_dim_per_group=env.action_dim,
        num_groups=env.num_agents,
        config=ppo_cfg,
        seed=seed,
    )

    _, state = env.reset(seed=seed)
    state_buf = np.zeros((rollout_length, env.state_dim), dtype=np.float64)
    act_buf = np.zeros((rollout_length, agent.total_action_dim), dtype=np.float64)
    lp_buf = np.zeros(rollout_length, dtype=np.float64)
    rew_buf = np.zeros(rollout_length, dtype=np.float64)
    val_buf = np.zeros(rollout_length, dtype=np.float64)
    done_buf = np.zeros(rollout_length, dtype=bool)

    buf_step = 0
    best_eval_rew = -float("inf")
    best_eval_stats = (0.0, 0.0, 0.0)
    ckpt_path = PROJECT_ROOT / "checkpoints" / f"c_ppo_pmax_{p_max:.1f}.npz"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    total_steps = total_episodes * episode_length
    rollout_idx = 0
    for _ in range(total_steps):
        raw_act, log_prob = agent.actor.sample_action(state, deterministic=False)
        actions = {
            f"agent_{g}": raw_act[g * env.action_dim : (g + 1) * env.action_dim]
            for g in range(env.num_agents)
        }
        val, _ = agent.critic.forward(state)
        state_buf[buf_step] = state
        act_buf[buf_step] = raw_act
        lp_buf[buf_step] = log_prob
        val_buf[buf_step] = val[0]

        _, next_state, rewards, dones, _ = env.step(actions)
        rew_buf[buf_step] = rewards[env.agents[0]]
        done_buf[buf_step] = dones[env.agents[0]]
        buf_step += 1
        state = next_state

        if dones[env.agents[0]]:
            _, state = env.reset()

        if buf_step == rollout_length:
            next_val, _ = agent.critic.forward(state)
            adv, ret = agent.compute_gae(rew_buf, val_buf, next_val[0], done_buf)
            agent.train_step(state_buf, act_buf, lp_buf, adv, ret, val_buf)
            buf_step = 0
            rollout_idx += 1

            if rollout_idx % 10 == 0:
                ev_rew, ev_ee, ev_ptx = eval_cppo(agent, p_max)
                if ev_rew > best_eval_rew:
                    best_eval_rew = ev_rew
                    best_eval_stats = (ev_rew, ev_ee, ev_ptx)
                    agent.save_checkpoint(ckpt_path)

    if abs(p_max - 1.0) < 1e-6:
        agent.load_checkpoint(ckpt_path)
        agent.save_checkpoint(PROJECT_ROOT / "checkpoints" / "centralized_ppo_best.npz")

    print(
        f"[C-PPO P_max={p_max:.1f}W] Done in {time.time()-t0:.1f}s | "
        f"Best Det Eval: Rew={best_eval_stats[0]:+.4f}, EE={best_eval_stats[1]:.4f} Mbit/J, TxP={best_eval_stats[2]:.4f} W"
    )


if __name__ == "__main__":
    train_mappo_for_pmax(p_max=1.0, total_episodes=400)
    train_cppo_for_pmax(p_max=1.0, total_episodes=400)
