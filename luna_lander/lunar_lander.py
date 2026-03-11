import gymnasium as gym

from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy


env = gym.make("LunarLander-v3", render_mode="rgb_array") # human para ver la ventana, rgb_array para obtener imágenes

print("Action space:", env.action_space)
print("Observation space:", env.observation_space)
obs, info = env.reset(seed=42)
print("Obs inicial:", obs)

model = DQN("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=int(5e6), progress_bar=True)
model.save("dqn_lunar")

del model

model = DQN.load("dqn_lunar", env=env)

mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=10)

vec_env = model.get_env()
obs = vec_env.reset()
for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, dones, info = vec_env.step(action)
    vec_env.render("human")