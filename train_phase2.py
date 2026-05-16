import argparse
import csv
import os
import time

import gymnasium as gym
import numpy as np
import torch

from smdpfier import SMDPfier

from hrl.continuing_reacher import ContinuingReacherWrapper
from hrl.learned_intra import LearnedIntraSMDPWrapper, build_intra_options
from hrl.options import ThresholdSwingOption, build_open_loop_options
from hrl.ppo import PPOConfig, ContinuousActorCritic, DiscreteActorCritic, compute_gae, ppo_update
from hrl.stateful_smdp import StatefulSMDPWrapper


def strip_time_limit(env):
    while isinstance(env, gym.wrappers.TimeLimit):
        env = env.env
    return env


def make_env(mode, seed, device, hit_radius, hit_bonus):
    base_env = gym.make("Reacher-v5")
    base_env = strip_time_limit(base_env)
    base_env = ContinuingReacherWrapper(base_env, hit_radius=hit_radius, hit_bonus=hit_bonus)

    if mode == "mdp":
        return base_env

    if mode == "open_loop":
        rng = np.random.default_rng(seed)

        def options_provider(obs, info):
            return build_open_loop_options(obs, info, rng=rng)

        return SMDPfier(
            base_env,
            options_provider=options_provider,
            action_interface="index",
            max_options=4,
        )

    if mode == "stateful":
        options = [
            ThresholdSwingOption("swing_left", torque=[1.0, 0.0], threshold=0.0, obs_index=0),
            ThresholdSwingOption("swing_right", torque=[-1.0, 0.0], threshold=0.0, obs_index=0),
            ThresholdSwingOption("elbow_up", torque=[0.0, 1.0], threshold=0.1, obs_index=1),
            ThresholdSwingOption("elbow_down", torque=[0.0, -1.0], threshold=0.1, obs_index=1),
        ]
        return StatefulSMDPWrapper(base_env, options, max_options=len(options))

    if mode == "learned_intra":
        obs_dim = base_env.observation_space.shape[0]
        act_dim = base_env.action_space.shape[0]
        options = build_intra_options(obs_dim, act_dim, device)
        return LearnedIntraSMDPWrapper(base_env, options, device=device)

    raise ValueError(f"Unknown mode: {mode}")


def get_model(env, device):
    obs_dim = env.observation_space.shape[0]
    if isinstance(env.action_space, gym.spaces.Discrete):
        model = DiscreteActorCritic(obs_dim, env.action_space.n)
    else:
        model = ContinuousActorCritic(obs_dim, env.action_space.shape[0])
    return model.to(device)


def train(
    mode,
    objective,
    total_env_steps=1_000_000,
    seed=1,
    log_dir="runs",
    log_interval=5000,
    hit_radius=0.02,
    hit_bonus=1.0,
    rho_alpha=0.01,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = make_env(mode, seed=seed, device=device, hit_radius=hit_radius, hit_bonus=hit_bonus)
    model = get_model(env, device)
    config = PPOConfig(total_env_steps=total_env_steps, seed=seed)
    if objective == "average":
        config.gamma = 1.0
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    intra_config = PPOConfig(
        rollout_steps=256,
        update_epochs=4,
        minibatch_size=128,
        lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
    )
    intra_optimizers = []
    intra_buffers = []
    if mode == "learned_intra":
        for option in env.options:
            intra_optimizers.append(torch.optim.Adam(option.policy.parameters(), lr=intra_config.lr))
            intra_buffers.append({
                "obs": [],
                "next_obs": [],
                "actions": [],
                "log_probs": [],
                "values": [],
                "rewards": [],
                "dones": [],
            })

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"phase2_{mode}_{objective}_{int(time.time())}.csv")

    obs, info = env.reset(seed=seed)
    total_env_ticks = 0
    rho = 0.0

    window_steps = 0
    window_return = 0.0
    window_hits = 0
    window_durations = 0
    window_options = 0

    with open(log_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "env_steps",
            "avg_reward",
            "hit_rate",
            "avg_option_duration",
            "rho",
        ])

        while total_env_ticks < config.total_env_steps:
            obs_buf = []
            act_buf = []
            logp_buf = []
            rew_buf = []
            val_buf = []
            done_buf = []
            mask_buf = []

            for _ in range(config.rollout_steps):
                obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    if isinstance(env.action_space, gym.spaces.Discrete):
                        action_mask = info.get("smdp", {}).get("action_mask")
                        action, log_prob = model.get_action(obs_tensor, action_mask)
                    else:
                        action, log_prob = model.get_action(obs_tensor)
                    value = model.get_value(obs_tensor)

                if isinstance(env.action_space, gym.spaces.Discrete):
                    act = int(action.item())
                else:
                    act = action.cpu().numpy().squeeze(0)

                next_obs, reward, terminated, truncated, info = env.step(act)
                done = terminated or truncated

                duration = 1
                if "smdp" in info and "duration" in info["smdp"]:
                    duration = int(info["smdp"]["duration"])

                if mode == "learned_intra":
                    intra = info.get("smdp", {}).get("intra")
                    if intra:
                        idx = intra["option_index"]
                        buf = intra_buffers[idx]
                        buf["obs"].extend(intra["obs"])
                        buf["next_obs"].extend(intra["next_obs"])
                        buf["actions"].extend(intra["actions"])
                        buf["log_probs"].extend(intra["log_probs"])
                        buf["values"].extend(intra["values"])
                        buf["rewards"].extend(intra["rewards"])
                        buf["dones"].extend(intra["dones"])

                        if len(buf["obs"]) >= intra_config.rollout_steps:
                            last_done = bool(buf["dones"][-1])
                            if last_done:
                                last_value = 0.0
                            else:
                                last_obs = buf["next_obs"][-1]
                                with torch.no_grad():
                                    last_value = env.options[idx].policy.get_value(
                                        torch.tensor(last_obs, dtype=torch.float32, device=device).unsqueeze(0)
                                    ).item()

                            advantages, returns = compute_gae(
                                np.array(buf["rewards"], dtype=np.float32),
                                np.array(buf["values"], dtype=np.float32),
                                np.array(buf["dones"], dtype=np.float32),
                                float(last_value),
                                intra_config.gamma,
                                intra_config.gae_lambda,
                            )

                            ppo_update(
                                env.options[idx].policy,
                                intra_optimizers[idx],
                                np.array(buf["obs"], dtype=np.float32),
                                np.array(buf["actions"], dtype=np.float32),
                                np.array(buf["log_probs"], dtype=np.float32),
                                returns,
                                advantages,
                                intra_config,
                            )

                            for key in buf:
                                buf[key] = []

                adjusted_reward = float(reward)
                if objective == "average":
                    reward_per_tick = float(reward) / max(duration, 1)
                    rho += rho_alpha * (reward_per_tick - rho)
                    adjusted_reward = float(reward) - rho * float(duration)

                obs_buf.append(obs)
                act_buf.append(act)
                logp_buf.append(float(log_prob.item()))
                rew_buf.append(adjusted_reward)
                val_buf.append(float(value.item()))
                done_buf.append(float(done))
                if isinstance(env.action_space, gym.spaces.Discrete):
                    mask = info.get("smdp", {}).get("action_mask")
                    if mask is None:
                        mask = np.ones(env.action_space.n, dtype=bool)
                    mask_buf.append(mask)

                window_steps += duration
                window_return += float(reward)
                window_hits += int(info.get("hit", False))
                if "smdp" in info and "duration" in info["smdp"]:
                    window_durations += duration
                    window_options += 1

                total_env_ticks += duration
                obs = next_obs

                if done:
                    obs, info = env.reset()

                if window_steps >= log_interval:
                    avg_reward = window_return / max(window_steps, 1)
                    hit_rate = window_hits / max(window_steps, 1)
                    avg_duration = (window_durations / window_options) if window_options else 1.0
                    writer.writerow([
                        total_env_ticks,
                        avg_reward,
                        hit_rate,
                        avg_duration,
                        rho if objective == "average" else "",
                    ])
                    window_steps = 0
                    window_return = 0.0
                    window_hits = 0
                    window_durations = 0
                    window_options = 0

                if total_env_ticks >= config.total_env_steps:
                    break

            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                last_value = model.get_value(obs_tensor).item()

            advantages, returns = compute_gae(
                np.array(rew_buf, dtype=np.float32),
                np.array(val_buf, dtype=np.float32),
                np.array(done_buf, dtype=np.float32),
                float(last_value),
                config.gamma,
                config.gae_lambda,
            )

            update_masks = None
            if isinstance(env.action_space, gym.spaces.Discrete):
                update_masks = np.array(mask_buf, dtype=bool)

            ppo_update(
                model,
                optimizer,
                np.array(obs_buf, dtype=np.float32),
                np.array(act_buf),
                np.array(logp_buf, dtype=np.float32),
                returns,
                advantages,
                config,
                action_masks=update_masks,
            )

    env.close()
    print(f"Training complete. Logs written to {log_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mdp", "open_loop", "stateful", "learned_intra"], required=True)
    parser.add_argument("--objective", choices=["discounted", "average"], required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--log-interval", type=int, default=5000)
    parser.add_argument("--hit-radius", type=float, default=0.02)
    parser.add_argument("--hit-bonus", type=float, default=1.0)
    parser.add_argument("--rho-alpha", type=float, default=0.01)
    args = parser.parse_args()

    train(
        args.mode,
        args.objective,
        total_env_steps=args.steps,
        seed=args.seed,
        log_dir=args.log_dir,
        log_interval=args.log_interval,
        hit_radius=args.hit_radius,
        hit_bonus=args.hit_bonus,
        rho_alpha=args.rho_alpha,
    )


if __name__ == "__main__":
    main()
