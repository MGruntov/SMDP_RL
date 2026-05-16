import gymnasium as gym
import numpy as np


class ContinuingReacherWrapper(gym.Wrapper):
    """
    Continuing-task wrapper for Reacher: respawn target on hit without resetting.
    """

    def __init__(self, env, hit_radius=0.02, hit_bonus=1.0):
        super().__init__(env)
        self.hit_radius = float(hit_radius)
        self.hit_bonus = float(hit_bonus)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        info["hit"] = False
        info["reward_hit"] = 0.0
        info["target_dist"] = float(np.linalg.norm(obs[-2:]))
        return obs, info

    def _sample_goal(self):
        base = self.env.unwrapped
        rng = getattr(base, "np_random", None)
        if rng is None:
            rng = np.random.default_rng()
            while True:
                goal = rng.uniform(low=-0.2, high=0.2, size=2)
                if np.linalg.norm(goal) < 0.2:
                    return goal
        while True:
            goal = rng.uniform(low=-0.2, high=0.2, size=2)
            if np.linalg.norm(goal) < 0.2:
                return goal

    def _set_goal(self, goal):
        base = self.env.unwrapped
        qpos = np.array(base.data.qpos, copy=True)
        qvel = np.array(base.data.qvel, copy=True)
        qpos[-2:] = goal
        qvel[-2:] = 0.0
        base.set_state(qpos, qvel)
        if hasattr(base, "goal"):
            base.goal = goal

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        target_delta = obs[-2:]
        dist = float(np.linalg.norm(target_delta))
        hit = dist < self.hit_radius
        if hit:
            reward += self.hit_bonus
            new_goal = self._sample_goal()
            self._set_goal(new_goal)
            base = self.env.unwrapped
            if hasattr(base, "_get_obs"):
                obs = base._get_obs()

        info = dict(info)
        info["hit"] = bool(hit)
        info["reward_hit"] = float(self.hit_bonus if hit else 0.0)
        info["target_dist"] = float(np.linalg.norm(obs[-2:]))

        # Continue indefinitely; no termination/truncation.
        return obs, reward, False, False, info
