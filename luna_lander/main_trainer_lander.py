from stable_baselines3 import PPO
from env_lander import MiniLanderEnv

env = MiniLanderEnv()
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=20_000)