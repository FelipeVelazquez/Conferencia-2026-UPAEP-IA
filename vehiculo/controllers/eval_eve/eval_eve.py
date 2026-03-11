from vehicle import Driver
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from waypoints_increment import WebotsWaypointEnv
import json
import os


MODEL_PATH = "ppo_webots_waypoints.zip"
WAYPOINTS_FILE = "waypoints_xyz.json"


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"No encontré el modelo: {MODEL_PATH}")

    if not os.path.exists(WAYPOINTS_FILE):
        raise FileNotFoundError(f"No encontré el archivo de waypoints: {WAYPOINTS_FILE}")

    driver = Driver()

    with open(WAYPOINTS_FILE, "r", encoding="utf-8") as f:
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
        horizontal_axes=(0, 1),   # usa XY como plano horizontal
        debug=True,
    )

    env = Monitor(env)

    print(f"[INFO] Cargando modelo desde: {MODEL_PATH}")
    model = PPO.load(MODEL_PATH, env=env)

    print("[INFO] Iniciando evaluación...\n")

    obs, info = env.reset()

    episode_idx = 1
    episode_reward = 0.0
    episode_steps = 0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        episode_reward += reward
        episode_steps += 1

        if terminated or truncated:
            reason = info.get("reason", "completed_or_terminated")
            current_wp = info.get("current_waypoint", "N/A")
            route_completed = info.get("route_completed", False)
            segment_completed = info.get("segment_completed", False)

            print(f"\n[EPISODIO {episode_idx}] terminado")
            print(f"  reward acumulado : {episode_reward:.3f}")
            print(f"  steps            : {episode_steps}")
            print(f"  waypoint actual  : {current_wp}")
            print(f"  route_completed  : {route_completed}")
            print(f"  segment_completed: {segment_completed}")
            print(f"  reason           : {reason}")
            print(f"  info final       : {info}\n")

            obs, info = env.reset()
            episode_idx += 1
            episode_reward = 0.0
            episode_steps = 0


if __name__ == "__main__":
    main()