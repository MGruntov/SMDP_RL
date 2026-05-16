import gymnasium as gym
import numpy as np


class OptionBase:
    def begin(self, obs, info):
        pass

    def act(self, obs, info):
        raise NotImplementedError

    def preview(self, obs, info):
        return 0

    @property
    def name(self):
        raise NotImplementedError

    def identity(self):
        return (self.__class__.__name__, self.name)


class StatefulSMDPWrapper(gym.Wrapper):
    """
    Wrapper that executes stateful options with per-step termination checks.
    """

    def __init__(self, env, options, reward_agg=None, max_options=None):
        super().__init__(env)
        self.options = list(options)
        self._reward_agg = reward_agg
        self.max_options = max_options or len(self.options)
        self.action_space = gym.spaces.Discrete(self.max_options)
        self._last_obs = None
        self._last_info = None

    def _available_options(self, obs, info):
        available = []
        for opt in self.options[: self.max_options]:
            if opt.preview(obs, info) is not None:
                available.append(opt)
        return available

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._last_obs = obs
        self._last_info = info
        if "smdp" not in info:
            info["smdp"] = {}
        action_mask, _ = self._build_action_mask(obs, info)
        info["smdp"]["action_mask"] = action_mask
        info["smdp"]["num_dropped"] = 0
        return obs, info

    def _build_action_mask(self, obs, info):
        mask = np.full(self.max_options, False, dtype=bool)
        has_available = False
        for idx, opt in enumerate(self.options[: self.max_options]):
            if opt.preview(obs, info) is not None:
                mask[idx] = True
                has_available = True
        if not has_available:
            mask[:] = True
        return mask, has_available

    def step(self, action):
        if not isinstance(action, (int, np.integer)):
            raise ValueError("StatefulSMDPWrapper expects integer action indices")

        obs = self._last_obs
        info = self._last_info or {}
        if obs is None:
            raise RuntimeError("Call reset() before step().")

        if action < 0 or action >= min(self.max_options, len(self.options)):
            raise ValueError("Action index out of range")

        option = self.options[action]
        action_mask, has_available = self._build_action_mask(obs, info)
        if has_available and not action_mask[action]:
            raise ValueError("Selected option is not available in this state")
        option.begin(obs, info)

        primitive_rewards = []
        k_exec = 0
        terminated = False
        truncated = False
        final_obs = obs
        final_info = info

        while True:
            primitive_action, done = option.act(final_obs, final_info)
            final_obs, reward, terminated, truncated, final_info = self.env.step(primitive_action)
            primitive_rewards.append(float(reward))
            k_exec += 1

            if terminated or truncated or done:
                break

        if self._reward_agg is None:
            aggregated_reward = float(np.sum(primitive_rewards))
        else:
            aggregated_reward = float(self._reward_agg(primitive_rewards))

        next_mask, _ = self._build_action_mask(final_obs, final_info)
        smdp_info = {
            "option": {
                "id": str(option.identity()),
                "name": option.name,
                "len": k_exec,
                "meta": None,
            },
            "k_exec": k_exec,
            "rewards": primitive_rewards,
            "duration": k_exec,
            "terminated_early": False,
            "action_mask": next_mask,
            "num_dropped": 0,
        }

        final_info["smdp"] = smdp_info
        self._last_obs = final_obs
        self._last_info = final_info

        return final_obs, aggregated_reward, terminated, truncated, final_info
