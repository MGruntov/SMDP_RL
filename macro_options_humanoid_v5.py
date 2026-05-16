import gymnasium as gym
import numpy as np
from smdpfier.option import OptionBase
from smdpfier import SMDPfier

class SwingUntilThresholdOption(OptionBase):
    """
    An option that applies a specific torque until the first observation 
    feature (e.g., cosine of the shoulder angle) drops below a threshold.
    """
    def __init__(self, name, shoulder_torque, elbow_torque, threshold=0.0):
        self._name = name
        self.action_to_apply = np.array([shoulder_torque, elbow_torque], dtype=np.float32)
        self.threshold = threshold
        
        # A safety mechanism so it doesn't get stuck forever
        self.max_steps = 100 
        self.step_count = 0

    def begin(self, obs, info):
        """Called by SMDPfier when the agent selects this option."""
        self.step_count = 0

    def act(self, obs, info):
        """
        Called every primitive tick while the option is active.
        Returns the primitive action, and a boolean indicating if it should terminate.
        """
        self.step_count += 1
        
        # Reacher-v5 obs[0] is the cosine of the shoulder angle
        shoulder_cos = obs[0] 
        
        # TERMINATION CONDITION (Sutton's Beta)
        # End the option if we cross the threshold, or if we hit the safety timeout
        is_done = (shoulder_cos < self.threshold) or (self.step_count >= self.max_steps)
        
        # Return the primitive torque and whether the option is finished
        return self.action_to_apply, is_done

    def preview(self, obs, info):
        """(Optional) Sutton's Initiation Set (I). Can this option be run right now?"""
        # If we are already past the threshold, mask this option out so the agent can't pick it
        if obs[0] < self.threshold:
            return None 
        return 0 # Dummy return to say "available"

    @property
    def name(self):
        return self._name
    
    def identity(self):
        return (self.__class__.__name__, self._name)


# --- Setting up the Environment ---

# 1. Define your dynamic, stateful options
dynamic_options = [
    SwingUntilThresholdOption("Swing_Left_Until_Angle", shoulder_torque=1.0, elbow_torque=0.0, threshold=0.0),
    SwingUntilThresholdOption("Swing_Right_Until_Angle", shoulder_torque=-1.0, elbow_torque=0.0, threshold=0.0),
    # ... you can add elbow threshold options here as well
]

# 2. Wrap the environment
base_env = gym.make("Reacher-v5")
smdp_env = SMDPfier(
    base_env,
    options_provider=dynamic_options,
    action_interface="index",
    max_options=len(dynamic_options)
)

# 3. Execution
obs, info = smdp_env.reset()

# Trigger the dynamic option
obs, reward, term, trunc, info = smdp_env.step(0)

# The duration will now dynamically change depending on where the arm started!
print(f"Option ran for {info['smdp']['duration']} ticks before hitting the physical threshold.")