import numpy as np
from smdpfier import Option

from hrl.stateful_smdp import OptionBase


def _sample_duration(obs, min_steps, max_steps, rng):
    # Reacher-v5 obs[0] is cos(shoulder angle).
    shoulder_cos = float(obs[0])
    prob = 0.5 * (1.0 - shoulder_cos)
    mix = 0.3 + 0.7 * prob
    if rng.random() < mix:
        return int(rng.integers(min_steps, max_steps + 1))
    return int(rng.integers(min_steps, min_steps + 6))


def build_open_loop_options(obs, info, *, min_steps=5, max_steps=40, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    durations = [
        _sample_duration(obs, min_steps, max_steps, rng),
        _sample_duration(obs, min_steps, max_steps, rng),
        _sample_duration(obs, min_steps, max_steps, rng),
        _sample_duration(obs, min_steps, max_steps, rng),
    ]

    actions = [
        np.array([1.0, 0.0], dtype=np.float32),
        np.array([-1.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0], dtype=np.float32),
        np.array([0.0, -1.0], dtype=np.float32),
    ]

    names = ["extend_left", "extend_right", "extend_up", "extend_down"]
    options = []
    for name, act, dur in zip(names, actions, durations):
        options.append(Option(actions=[act] * dur, name=name))
    return options


class ThresholdSwingOption(OptionBase):
    """
    Stateful option: apply torque until a joint angle threshold is crossed.
    """

    def __init__(self, name, torque, threshold=0.0, max_steps=120, obs_index=0):
        self._name = name
        self.torque = np.array(torque, dtype=np.float32)
        self.threshold = float(threshold)
        self.max_steps = int(max_steps)
        self.obs_index = int(obs_index)
        self._steps_taken = 0

    def begin(self, obs, info):
        self._steps_taken = 0

    def act(self, obs, info):
        self._steps_taken += 1
        joint_cos = float(obs[self.obs_index])
        done = (joint_cos < self.threshold) or (self._steps_taken >= self.max_steps)
        return self.torque, done

    def preview(self, obs, info):
        # Mask option if already past the threshold.
        if float(obs[self.obs_index]) < self.threshold:
            return None
        return 0

    @property
    def name(self):
        return self._name

    def identity(self):
        return (self.__class__.__name__, self._name)
