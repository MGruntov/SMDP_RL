import gymnasium as gym

# Create a MuJoCo environment, e.g., the Ant robot
env = gym.make("Humanoid-v5", render_mode="human")
observation, info = env.reset()

for _ in range(1000000):
    # Take random actions
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        observation, info = env.reset()

env.close()