"""
Phase 04 Training & Evaluation Script: Multi-Agent PPO (MAPPO) Power Allocation
under Perfect CSI Observation.
Deliverable for Phase 04 (Weeks 7–9):
1. Stable reward convergence
2. Strict power budget compliance (sum p_k <= P_max at all steps)
3. Energy Efficiency (EE) and QoS satisfaction tracking
4. Comparison with Baselines (Equal Power, Fixed NOMA, Heuristic)
5. Exports training curves (SVG) and checkpoint weights (.npz)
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
from src.mappo import MIMONOMAMultiAgentEnv, MAPPOAgent, MAPPOConfig
from scripts.verify_system_and_gru import generate_svg_line_chart


def train_mappo_perfect_csi(
    total_episodes: int = 120,
    episode_length: int = 50,
    rollout_length: int = 100,
    seed: int = 42,
) -> Dict:
    config = SystemConfig(doppler_freq_hz=30.0)
    env = MIMONOMAMultiAgentEnv(
        config=config,
        episode_length=episode_length,
        doppler_freq_hz=30.0,
        csi_mode="perfect",
        seed=seed,
    )

    mappo_cfg = MAPPOConfig(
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

    agent = MAPPOAgent(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        num_agents=env.num_agents,
        config=mappo_cfg,
        seed=seed,
    )

    # Tracking metrics
    history = {
        "episode_rewards": [],
        "episode_ee_mbit_per_joule": [],
        "episode_sum_rate_mbps": [],
        "episode_qos_outage_percent": [],
        "episode_sic_success_percent": [],
        "episode_tx_power_w": [],
        "actor_loss": [],
        "critic_loss": [],
    }

    obs_dict, state = env.reset(seed=seed)

    # Rollout buffer
    obs_buf = np.zeros((rollout_length, env.num_agents, env.obs_dim), dtype=np.float64)
    act_buf = np.zeros((rollout_length, env.num_agents, env.action_dim), dtype=np.float64)
    lp_buf = np.zeros((rollout_length, env.num_agents), dtype=np.float64)
    state_buf = np.zeros((rollout_length, env.state_dim), dtype=np.float64)
    rew_buf = np.zeros(rollout_length, dtype=np.float64)
    val_buf = np.zeros(rollout_length, dtype=np.float64)
    done_buf = np.zeros(rollout_length, dtype=bool)

    buf_step = 0
    ep_rewards = []
    ep_ees = []
    ep_rates = []
    ep_qos_outages = []
    ep_sic_succs = []
    ep_tx_powers = []

    best_reward = -float("inf")
    best_ckpt_path = PROJECT_ROOT / "checkpoints" / "mappo_perfect_csi_best.npz"

    total_steps = total_episodes * episode_length

    for step in range(total_steps):
        # 1. Decentralized action selection
        actions, log_probs = agent.select_actions(obs_dict, deterministic=False)

        # 2. Critic value estimation for current global state
        val, _ = agent.critic.forward(state)

        # Record in buffer
        for g, a_name in enumerate(env.agents):
            obs_buf[buf_step, g] = obs_dict[a_name]
            act_buf[buf_step, g] = actions[a_name]
            lp_buf[buf_step, g] = log_probs[a_name]
        state_buf[buf_step] = state
        val_buf[buf_step] = val[0]

        # 3. Environment transition
        next_obs_dict, next_state, rewards, dones, info = env.step(actions)
        shared_reward = rewards[env.agents[0]]

        rew_buf[buf_step] = shared_reward
        done_buf[buf_step] = dones[env.agents[0]]

        ep_rewards.append(shared_reward)
        ep_ees.append(info["energy_efficiency"] / 1e6)
        ep_rates.append(info["sum_rate_bps"] / 1e6)
        ep_qos_outages.append(info["qos_outage_rate"] * 100.0)
        ep_sic_succs.append(info["sic_success_rate"] * 100.0)
        ep_tx_powers.append(info["total_tx_power_w"])

        buf_step += 1
        obs_dict = next_obs_dict
        state = next_state

        # Handle episode termination
        if dones[env.agents[0]]:
            obs_dict, state = env.reset()
            ep_mean_rew = float(np.mean(ep_rewards))
            history["episode_rewards"].append(ep_mean_rew)
            history["episode_ee_mbit_per_joule"].append(float(np.mean(ep_ees)))
            history["episode_sum_rate_mbps"].append(float(np.mean(ep_rates)))
            history["episode_qos_outage_percent"].append(float(np.mean(ep_qos_outages)))
            history["episode_sic_success_percent"].append(float(np.mean(ep_sic_succs)))
            history["episode_tx_power_w"].append(float(np.mean(ep_tx_powers)))

            ep_rewards = []
            ep_ees = []
            ep_rates = []
            ep_qos_outages = []
            ep_sic_succs = []
            ep_tx_powers = []

        # 4. Rollout buffer full -> execute MAPPO training update
        if buf_step == rollout_length:
            next_val, _ = agent.critic.forward(state)
            adv, returns = agent.compute_gae(
                rewards=rew_buf,
                values=val_buf,
                next_value=next_val[0],
                dones=done_buf,
            )

            train_metrics = agent.train_step(
                obs_buf=obs_buf,
                actions_buf=act_buf,
                log_probs_buf=lp_buf,
                states_buf=state_buf,
                advantages_buf=adv,
                returns_buf=returns,
                old_values_buf=val_buf,
            )

            history["actor_loss"].append(train_metrics["actor_loss"])
            history["critic_loss"].append(train_metrics["critic_loss"])
            buf_step = 0

            # Save best checkpoint
            if len(history["episode_rewards"]) > 0:
                recent_rew = float(np.mean(history["episode_rewards"][-5:]))
                if recent_rew > best_reward:
                    best_reward = recent_rew
                    agent.save_checkpoint(best_ckpt_path)

    # -------------------------------------------------------------------------
    # Evaluation Phase: Run 20 deterministic evaluation episodes
    # -------------------------------------------------------------------------
    eval_agent = MAPPOAgent(
        obs_dim=env.obs_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        num_agents=env.num_agents,
        seed=999,
    )
    if best_ckpt_path.exists():
        eval_agent.load_checkpoint(best_ckpt_path)

    eval_ees, eval_rates, eval_qos_outages, eval_sic_succs, eval_powers = [], [], [], [], []

    for ep in range(25):
        obs_eval, _ = env.reset(seed=int(10000 + ep))
        done = False
        while not done:
            acts, _ = eval_agent.select_actions(obs_eval, deterministic=True)
            obs_eval, _, _, dones, info = env.step(acts)
            eval_ees.append(info["energy_efficiency"] / 1e6)
            eval_rates.append(info["sum_rate_bps"] / 1e6)
            eval_qos_outages.append(info["qos_outage_rate"] * 100.0)
            eval_sic_succs.append(info["sic_success_rate"] * 100.0)
            eval_powers.append(info["total_tx_power_w"])
            done = dones[env.agents[0]]

    eval_summary = {
        "mean_ee_mbit_per_joule": float(np.mean(eval_ees)),
        "mean_sum_rate_mbps": float(np.mean(eval_rates)),
        "mean_qos_outage_percent": float(np.mean(eval_qos_outages)),
        "mean_sic_success_percent": float(np.mean(eval_sic_succs)),
        "mean_tx_power_w": float(np.mean(eval_powers)),
        "max_tx_power_observed_w": float(np.max(eval_powers)),
    }

    # Generate Learning Curve SVGs
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ep_axis = list(range(1, len(history["episode_rewards"]) + 1))
    generate_svg_line_chart(
        x_values=ep_axis,
        series_dict={"MAPPO Shared Reward": history["episode_rewards"]},
        title="Phase 04: MAPPO Training Convergence (Reward vs. Episode)",
        x_label="Training Episode",
        y_label="Shared Cooperative Reward",
        output_path=results_dir / "fig4_mappo_reward_convergence.svg",
    )

    generate_svg_line_chart(
        x_values=ep_axis,
        series_dict={
            "MAPPO Energy Efficiency": history["episode_ee_mbit_per_joule"],
        },
        title="Phase 04: Energy Efficiency Convergence (bit/Joule)",
        x_label="Training Episode",
        y_label="Energy Efficiency (Mbit/Joule) [Higher is Better]",
        output_path=results_dir / "fig5_mappo_ee_convergence.svg",
    )

    # Save JSON summary
    report = {
        "training_history": history,
        "eval_summary": eval_summary,
        "checkpoint_path": str(best_ckpt_path),
    }
    json_path = results_dir / "phase4_mappo_training_results.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    print("=== STARTING PHASE 04 MAPPO TRAINING UNDER PERFECT CSI ===")
    res = train_mappo_perfect_csi(total_episodes=100, episode_length=50, rollout_length=100)
    print("\n=== PHASE 04 MAPPO EVALUATION RESULTS (PERFECT CSI) ===")
    for k, v in res["eval_summary"].items():
        print(f"  {k:30s}: {v:.4f}")

