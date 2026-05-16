import gymnasium as gym
from smdpfier import SMDPfier, Option

# 1. Create your standard environment
env = gym.make("CartPole-v1") 

# 2. Define your macro-actions (Options)
# Example: An option that pushes left, left, then right
options = [
    Option(actions=[0, 0, 1], name="left-left-right"),
    Option(actions=[1, 1, 0], name="right-right-left")
]

# 3. Wrap the environment
# Using "index" interface allows standard RL algorithms to pick options by their index (0 or 1)
smdp_env = SMDPfier(
    env,
    options_provider=options,           
    action_interface="index",           
    max_options=len(options)
)

# 4. Use it like a normal Gym environment
obs, info = smdp_env.reset()

# By passing "0", the agent executes the entire "left-left-right" sequence in one step
obs, reward, term, trunc, info = smdp_env.step(0) 

# SMDPfier provides rich metadata about what just happened in the info dictionary
print("Duration taken:", info["smdp"]["duration"]) # Will output 3