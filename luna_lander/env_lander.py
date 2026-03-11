import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MiniLanderEnv(gym.Env):
    """
    Mini ejemplo educativo estilo LunarLander.
    Sirve para explicar:
    - __init__
    - reset
    - step
        - observation_space
        - action_space
    - render
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        # -----------------------------
        # 1. ESPACIO DE ACCIONES
        # -----------------------------
        # 0 = no hacer nada
        # 1 = motor principal
        # 2 = motor izquierdo
        # 3 = motor derecho
        self.action_space = spaces.Discrete(4)

        # -----------------------------
        # 2. ESPACIO DE OBSERVACIONES
        # -----------------------------
        # Observación = vector de estado:
        # [x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]
        #
        # Esto es MUY parecido conceptualmente al LunarLander real.
        low = np.array([
            -1.5,   # x
            0.0,    # y
            -2.0,   # vx
            -2.0,   # vy
            -math.pi,  # angle
            -5.0,   # angular_velocity
            0.0,    # left_leg_contact
            0.0,    # right_leg_contact
        ], dtype=np.float32)

        high = np.array([
            1.5,    # x
            2.0,    # y
            2.0,    # vx
            2.0,    # vy
            math.pi,   # angle
            5.0,    # angular_velocity
            1.0,    # left_leg_contact
            1.0,    # right_leg_contact
        ], dtype=np.float32)

        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Parámetros físicos simplificados
        self.dt = 0.1
        self.gravity = -0.08
        self.main_thrust = 0.16
        self.side_thrust = 0.06
        self.torque = 0.08

        # Estado interno
        self.state = None
        self.steps = 0
        self.max_steps = 300

    def _get_obs(self):
        return np.array(self.state, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # -----------------------------
        # 3. RESET
        # -----------------------------
        # Reinicia el episodio a un estado inicial
        # Aquí randomizamos un poco la posición y orientación
        x = self.np_random.uniform(-0.2, 0.2)
        y = self.np_random.uniform(1.0, 1.3)
        vx = 0.0
        vy = 0.0
        angle = self.np_random.uniform(-0.1, 0.1)
        angular_velocity = 0.0
        left_leg_contact = 0.0
        right_leg_contact = 0.0

        self.state = [
            x, y, vx, vy, angle, angular_velocity,
            left_leg_contact, right_leg_contact
        ]
        self.steps = 0

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        # -----------------------------
        # 4. STEP
        # -----------------------------
        # Recibe una acción, actualiza el estado,
        # calcula reward, terminated, truncated e info

        x, y, vx, vy, angle, angular_velocity, left_leg, right_leg = self.state
        self.steps += 1

        # Gravedad siempre actúa
        vy += self.gravity * self.dt

        # Aplicación de acciones
        if action == 1:  # motor principal
            vy += self.main_thrust
        elif action == 2:  # motor izquierdo
            vx -= self.side_thrust
            angular_velocity += self.torque
        elif action == 3:  # motor derecho
            vx += self.side_thrust
            angular_velocity -= self.torque

        # Integración simplificada
        angle += angular_velocity * self.dt
        x += vx * self.dt
        y += vy * self.dt

        # Contacto con suelo
        if y <= 0.0:
            y = 0.0
            left_leg = 1.0
            right_leg = 1.0
            vx *= 0.3
            vy = 0.0
            angular_velocity *= 0.3
        else:
            left_leg = 0.0
            right_leg = 0.0

        self.state = [x, y, vx, vy, angle, angular_velocity, left_leg, right_leg]
        obs = self._get_obs()

        # -----------------------------
        # 5. REWARD
        # -----------------------------
        # Premio por acercarse al centro y aterrizar estable
        # Penalización por moverse rápido o inclinarse
        reward = 0.0
        reward -= abs(x) * 1.0
        reward -= abs(vx) * 0.5
        reward -= abs(vy) * 0.8
        reward -= abs(angle) * 0.6
        reward -= abs(angular_velocity) * 0.2

        # Bonus si tocó suelo bien
        terminated = False
        truncated = False

        if y == 0.0:
            # aterrizaje
            if abs(x) < 0.15 and abs(vx) < 0.2 and abs(angle) < 0.15:
                reward += 100.0
            else:
                reward -= 50.0
            terminated = True

        # Se salió de zona válida
        if abs(x) > 1.5 or y > 2.0:
            reward -= 100.0
            terminated = True

        # Límite de pasos
        if self.steps >= self.max_steps:
            truncated = True

        info = {
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "angle": angle
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        # -----------------------------
        # 6. RENDER
        # -----------------------------
        # En este ejemplo solo imprimimos texto
        # pero podría ser pygame, matplotlib, etc.
        x, y, vx, vy, angle, angular_velocity, left_leg, right_leg = self.state
        print(
            f"step={self.steps:03d} | "
            f"x={x:+.2f} y={y:+.2f} | "
            f"vx={vx:+.2f} vy={vy:+.2f} | "
            f"angle={angle:+.2f} | "
            f"legs=({int(left_leg)}, {int(right_leg)})"
        )

    def close(self):
        pass