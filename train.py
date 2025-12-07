# train.py
import os
from stable_baselines3 import TD3
from cstr_env import CstrEnv

# Create folders
if not os.path.exists("models"):
    os.makedirs("models")

env = CstrEnv()

# Initialize Agent (TD3)
model = TD3("MlpPolicy", env, verbose=1, learning_rate=0.001)

print("---------------------------------------")
print("STARTING TRAINING (approx 30-60 mins)")
print("---------------------------------------")

# Train for 50,000 steps
model.learn(total_timesteps=50000)

# Save the brain
model.save("models/cstr_td3")
print("---------------------------------------")
print("TRAINING COMPLETE. Model saved to models/cstr_td3.zip")
print("---------------------------------------")