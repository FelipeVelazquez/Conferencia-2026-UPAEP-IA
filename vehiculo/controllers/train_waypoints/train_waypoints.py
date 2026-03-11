from vehicle import Driver
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from waypoints_increment import WebotsWaypointEnv
import json


def main():
    driver = Driver()

    with open("waypoints_xyz.json", "r", encoding="utf-8") as f:
        waypoints = json.load(f)

    env = WebotsWaypointEnv(
        driver=driver,
        gps_name="gps",
        imu_name="inertial unit",
        waypoints=waypoints,
        timestep_ms=50,
        action_repeat=5,
        max_speed_kmh=40.0,
        max_steps_per_episode=1200,
        waypoint_threshold=4.0,
        horizontal_axes=(0, 1),  # usa XY como plano horizontal
        debug=True,
    )

    env = Monitor(env)
    check_env(env.unwrapped, warn=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log="./tb_waypoints/",
    )

    model.learn(total_timesteps=1_000_000)
    model.save("ppo_webots_waypoints")

    print("\nEntrenamiento terminado. Entrando en modo inferencia...\n")

    obs, info = env.reset()
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(f"[MAIN] Episodio terminado. Info: {info}")
            obs, info = env.reset()


if __name__ == "__main__":
    main()