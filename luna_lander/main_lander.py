from env_lander import MiniLanderEnv

if __name__ == "__main__":
    env = MiniLanderEnv(render_mode="human")

    obs, info = env.reset(seed=42)
    print("Observación inicial:", obs)
    print("Action space:", env.action_space)
    print("Observation space:", env.observation_space)

    done = False
    while not done:
        action = env.action_space.sample()  # acción aleatoria
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()

        print(f"accion={action}, reward={reward:.3f}")

        done = terminated or truncated

    env.close()