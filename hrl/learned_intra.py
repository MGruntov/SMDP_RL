from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from hrl.ppo import ContinuousActorCritic


@dataclass
class IntraOption:
    name: str
    policy: ContinuousActorCritic
    subgoal: np.ndarray
    max_steps: int = 15
    term_eps: float = 0.02
    control_weight: float = 1.0

    def identity(self):
        return (self.__class__.__name__, self.name)


def _radial_subgoals(radii, num_angles):
    subgoals = []
    for radius in radii:
        if radius == 0.0:
            subgoals.append(np.array([0.0, 0.0], dtype=np.float32))
            continue
        for i in range(num_angles):
            theta = 2.0 * np.pi * (i / num_angles)
            subgoals.append(
                np.array([radius * np.cos(theta), radius * np.sin(theta)], dtype=np.float32)
            )
    return subgoals


def build_intra_options(
    obs_dim,
    act_dim,
    device,
    max_steps=15,
    term_eps=0.02,
    control_weight=1.0,
    radii=(0.0, 0.05, 0.1, 0.15),
    num_angles=8,
):
    subgoals = _radial_subgoals(radii, num_angles)
    options = []
    for idx, subgoal in enumerate(subgoals):
        if np.allclose(subgoal, 0.0):
            name = "target"
        else:
            name = f"goal_{idx:02d}"
        policy = ContinuousActorCritic(obs_dim, act_dim).to(device)
        options.append(
            IntraOption(
                name=name,
                policy=policy,
                subgoal=subgoal,
                max_steps=max_steps,
                term_eps=term_eps,
                control_weight=control_weight,
            )
        )
    return options


class LearnedIntraSMDPWrapper(gym.Wrapper):
    """
    Wrapper that executes learned intra-option policies for macro-actions.
    """

    def __init__(self, env, options, device):
        super().__init__(env)
        self.options = list(options)
        self.device = device
        self.action_space = gym.spaces.Discrete(len(self.options))
        self._last_obs = None
        self._last_info = None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        self._last_info = info
        if "smdp" not in info:
            info["smdp"] = {}
        info["smdp"]["action_mask"] = np.ones(self.action_space.n, dtype=bool)
        info["smdp"]["num_dropped"] = 0
        return obs, info

    def step(self, action):
        if not isinstance(action, (int, np.integer)):
            raise ValueError("LearnedIntraSMDPWrapper expects integer action indices")
        if action < 0 or action >= len(self.options):
            raise ValueError("Action index out of range")

        obs = self._last_obs
        info = self._last_info or {}
        if obs is None:
            raise RuntimeError("Call reset() before step().")

        option = self.options[action]

        primitive_rewards = []
        k_exec = 0
        terminated = False
        truncated = False
        final_obs = obs
        final_info = info

        intra_obs = []
        intra_next_obs = []
        intra_actions = []
        intra_logp = []
        intra_values = []
        intra_rewards = []
        intra_dones = []

        for _ in range(option.max_steps):
            obs_tensor = torch.tensor(final_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action_tensor, log_prob = option.policy.get_action(obs_tensor)
                value = option.policy.get_value(obs_tensor)

            primitive_action = action_tensor.cpu().numpy().squeeze(0)

            next_obs, reward, terminated, truncated, next_info = self.env.step(primitive_action)
            primitive_rewards.append(float(reward))
            k_exec += 1

            # Reacher-v5 target delta is last two obs entries: fingertip - target.
            target_delta = next_obs[-2:]
            dist_to_subgoal = float(np.linalg.norm(target_delta - option.subgoal))
            ctrl_cost = option.control_weight * float(np.square(primitive_action).sum())
            intrinsic = -dist_to_subgoal - ctrl_cost
            done = terminated or truncated or (dist_to_subgoal < option.term_eps)

            intra_obs.append(final_obs)
            intra_next_obs.append(next_obs)
            intra_actions.append(primitive_action)
            intra_logp.append(float(log_prob.item()))
            intra_values.append(float(value.item()))
            intra_rewards.append(intrinsic)
            intra_dones.append(float(done))

            final_obs = next_obs
            final_info = next_info

            if done:
                break

        if intra_dones and not intra_dones[-1]:
            intra_dones[-1] = 1.0

        aggregated_reward = float(np.sum(primitive_rewards))
        terminated_early = k_exec < option.max_steps

        smdp_info = {
            "option": {
                "id": str(option.identity()),
                "name": option.name,
                "len": option.max_steps,
                "meta": {"subgoal": option.subgoal.tolist()},
            },
            "k_exec": k_exec,
            "rewards": primitive_rewards,
            "duration": k_exec,
            "terminated_early": terminated_early,
            "action_mask": np.ones(self.action_space.n, dtype=bool),
            "num_dropped": 0,
            "intra": {
                "option_index": action,
                "obs": intra_obs,
                "next_obs": intra_next_obs,
                "actions": intra_actions,
                "log_probs": intra_logp,
                "values": intra_values,
                "rewards": intra_rewards,
                "dones": intra_dones,
            },
        }

        final_info["smdp"] = smdp_info
        self._last_obs = final_obs
        self._last_info = final_info

        return final_obs, aggregated_reward, terminated, truncated, final_info
