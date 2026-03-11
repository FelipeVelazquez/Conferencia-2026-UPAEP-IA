import math
from typing import List, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def wrap_to_pi(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


class WebotsWaypointEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        driver,
        gps_name: str = "gps",
        imu_name: str = "inertial unit",
        waypoints: Sequence[Tuple[float, float, float]] = (),
        timestep_ms: int = 50,
        action_repeat: int = 5,
        max_speed_kmh: float = 50.0,
        max_steps_per_episode: int = 1000,
        waypoint_threshold: float = 0.5,
        route_completion_bonus: float = 100.0,
        waypoint_bonus: float = 20.0,
        progress_gain: float = 3.0,
        heading_gain: float = 0.4,
        time_penalty: float = 0.02,
        steer_penalty: float = 0.02,
        far_away_limit: float = 120.0,
        horizontal_axes: Tuple[int, int] = (0, 1),
        initial_active_waypoint_limit: int = 20,
        curriculum_increment: int = 10,
        successes_to_expand: int = 3,
        debug: bool = True,
    ):
        super().__init__()

        self.driver = driver
        self.timestep_ms = timestep_ms
        self.action_repeat = action_repeat
        self.max_speed_kmh = max_speed_kmh
        self.max_steps_per_episode = max_steps_per_episode
        self.waypoint_threshold = waypoint_threshold
        self.route_completion_bonus = route_completion_bonus
        self.waypoint_bonus = waypoint_bonus
        self.progress_gain = progress_gain
        self.heading_gain = heading_gain
        self.time_penalty = time_penalty
        self.steer_penalty = steer_penalty
        self.far_away_limit = far_away_limit
        self.horizontal_axes = horizontal_axes
        self.debug = debug

        if len(waypoints) == 0:
            raise ValueError("Debes pasar al menos un waypoint en 'waypoints'.")

        self.waypoints: List[Tuple[float, float, float]] = []
        for wp in waypoints:
            if len(wp) != 3:
                raise ValueError(
                    f"Cada waypoint debe tener 3 valores [x, y, z]. Recibido: {wp}"
                )
            self.waypoints.append((float(wp[0]), float(wp[1]), float(wp[2])))

        # Curriculum
        self.initial_active_waypoint_limit = min(
            max(0, initial_active_waypoint_limit),
            len(self.waypoints) - 1,
        )
        self.curriculum_increment = max(1, curriculum_increment)
        self.successes_to_expand = max(1, successes_to_expand)
        self.active_waypoint_limit = self.initial_active_waypoint_limit
        self.success_counter = 0

        # Dispositivos
        self.gps = self.driver.getDevice(gps_name)
        self.imu = self.driver.getDevice(imu_name)

        if self.gps is None:
            raise RuntimeError(
                f'No se encontró el dispositivo GPS con nombre "{gps_name}".'
            )
        if self.imu is None:
            raise RuntimeError(
                f'No se encontró el dispositivo InertialUnit con nombre "{imu_name}".'
            )

        self.gps.enable(self.timestep_ms)
        self.imu.enable(self.timestep_ms)

        # Supervisor handles
        self.robot_node = None
        self.translation_field = None
        self.rotation_field = None
        self.initial_translation = None
        self.initial_rotation = None

        self._init_supervisor_handles()

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # [dx, dy, dz, dist3d, heading_error, speed_norm, waypoint_index_norm, active_limit_norm]
        obs_low = np.array(
            [-500.0, -500.0, -50.0, 0.0, -math.pi, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        obs_high = np.array(
            [500.0, 500.0, 50.0, 1000.0, math.pi, 1.0, 1.0, 1.0],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32,
        )

        self.current_waypoint_idx = 0
        self.episode_step = 0
        self.prev_distance = None

    def _init_supervisor_handles(self):
        try:
            self.robot_node = self.driver.getSelf()
            self.translation_field = self.robot_node.getField("translation")
            self.rotation_field = self.robot_node.getField("rotation")
            self.initial_translation = list(self.translation_field.getSFVec3f())
            self.initial_rotation = list(self.rotation_field.getSFRotation())
        except Exception as e:
            raise RuntimeError(
                "No pude acceder a funciones de Supervisor. "
                "Marca el robot como supervisor=TRUE en Webots. "
                f"Detalle: {e}"
            )

    def _sim_step(self, n: int = 1) -> bool:
        for _ in range(n):
            if self.driver.step() == -1:
                return False
        return True

    def _get_position_xyz(self) -> Tuple[float, float, float]:
        values = self.gps.getValues()
        return float(values[0]), float(values[1]), float(values[2])

    def _get_speed_kmh(self) -> float:
        speed_ms = float(self.gps.getSpeed())
        return speed_ms * 3.6

    def _get_yaw(self) -> float:
        rpy = self.imu.getRollPitchYaw()
        return float(rpy[2])

    def _current_waypoint(self) -> Tuple[float, float, float]:
        return self.waypoints[self.current_waypoint_idx]

    def _distance_and_heading_error(self):
        px, py, pz = self._get_position_xyz()
        wx, wy, wz = self._current_waypoint()

        dx = wx - px
        dy = wy - py
        dz = wz - pz

        dist3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        ax0, ax1 = self.horizontal_axes

        pos = [px, py, pz]
        wp = [wx, wy, wz]

        hdx = wp[ax0] - pos[ax0]
        hdy = wp[ax1] - pos[ax1]

        target_heading = math.atan2(hdy, hdx)
        yaw = self._get_yaw()
        heading_error = wrap_to_pi(target_heading - yaw)

        return dx, dy, dz, dist3d, heading_error

    def _get_obs(self) -> np.ndarray:
        dx, dy, dz, dist3d, heading_error = self._distance_and_heading_error()
        speed_norm = clamp(self._get_speed_kmh() / self.max_speed_kmh, 0.0, 1.0)

        if len(self.waypoints) == 1:
            wp_index_norm = 1.0
            active_limit_norm = 1.0
        else:
            wp_index_norm = self.current_waypoint_idx / (len(self.waypoints) - 1)
            active_limit_norm = self.active_waypoint_limit / (len(self.waypoints) - 1)

        obs = np.array(
            [dx, dy, dz, dist3d, heading_error, speed_norm, wp_index_norm, active_limit_norm],
            dtype=np.float32,
        )
        return obs

    def _apply_action(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)

        steer_cmd = float(clamp(action[0], -1.0, 1.0))
        throttle_cmd = float(clamp(action[1], -1.0, 1.0))

        steering_angle = steer_cmd * 0.5
        self.driver.setSteeringAngle(steering_angle)

        if throttle_cmd >= 0.0:
            target_speed = throttle_cmd * self.max_speed_kmh
            self.driver.setBrakeIntensity(0.0)
            self.driver.setCruisingSpeed(target_speed)
        else:
            brake = abs(throttle_cmd)
            self.driver.setCruisingSpeed(0.0)
            self.driver.setBrakeIntensity(brake)

    def _hard_reset_pose(self):
        self.driver.setCruisingSpeed(0.0)
        self.driver.setBrakeIntensity(1.0)
        self.driver.setSteeringAngle(0.0)

        self._sim_step(5)

        self.translation_field.setSFVec3f(self.initial_translation)
        self.rotation_field.setSFRotation(self.initial_rotation)

        try:
            self.robot_node.resetPhysics()
        except Exception:
            pass

        try:
            self.driver.simulationResetPhysics()
        except Exception:
            pass

        self._sim_step(10)

        self.driver.setBrakeIntensity(0.0)
        self.driver.setCruisingSpeed(0.0)
        self.driver.setSteeringAngle(0.0)

        self._sim_step(5)

    def _maybe_expand_curriculum(self):
        if self.success_counter >= self.successes_to_expand:
            old_limit = self.active_waypoint_limit
            self.active_waypoint_limit = min(
                self.active_waypoint_limit + self.curriculum_increment,
                len(self.waypoints) - 1,
            )
            self.success_counter = 0

            if self.debug and self.active_waypoint_limit != old_limit:
                print(
                    f"[CURRICULUM] expandido: {old_limit} -> {self.active_waypoint_limit}"
                )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_waypoint_idx = 0
        self.episode_step = 0

        self._hard_reset_pose()
        self._sim_step(5)

        _, _, _, dist3d, _ = self._distance_and_heading_error()
        self.prev_distance = dist3d

        obs = self._get_obs()
        info = {
            "current_waypoint": self.current_waypoint_idx,
            "distance_to_waypoint": dist3d,
            "active_waypoint_limit": self.active_waypoint_limit,
            "success_counter": self.success_counter,
        }
        return obs, info

    def step(self, action):
        self.episode_step += 1

        self._apply_action(action)

        alive = self._sim_step(self.action_repeat)
        if not alive:
            obs = self._get_obs()
            return obs, -100.0, True, False, {"reason": "simulation_closed"}

        dx, dy, dz, dist3d, heading_error = self._distance_and_heading_error()
        speed_kmh = self._get_speed_kmh()

        progress = self.prev_distance - dist3d if self.prev_distance is not None else 0.0
        reward = self.progress_gain * progress

        reward += self.heading_gain * (1.0 - abs(heading_error) / math.pi)

        steer = float(np.asarray(action)[0])
        reward -= self.time_penalty
        reward -= self.steer_penalty * abs(steer)

        terminated = False
        truncated = False

        info = {
            "current_waypoint": self.current_waypoint_idx,
            "distance_to_waypoint": dist3d,
            "speed_kmh": speed_kmh,
            "heading_error": heading_error,
            "position_xyz": self._get_position_xyz(),
            "target_waypoint_xyz": self._current_waypoint(),
            "active_waypoint_limit": self.active_waypoint_limit,
            "success_counter": self.success_counter,
        }

        if self.debug and self.episode_step % 20 == 0:
            print(
                f"[STEP {self.episode_step}] "
                f"wp={self.current_waypoint_idx}/{self.active_waypoint_limit} "
                f"dist3d={dist3d:.4f} "
                f"pos={self._get_position_xyz()} "
                f"target={self._current_waypoint()}"
            )

        if dist3d < self.waypoint_threshold:
            reward += self.waypoint_bonus

            if self.debug:
                print(
                    f"[WAYPOINT] alcanzado idx={self.current_waypoint_idx} "
                    f"dist3d={dist3d:.5f} "
                    f"pos={self._get_position_xyz()} "
                    f"target={self._current_waypoint()}"
                )

            # si llegó al último waypoint habilitado del curriculum
            if self.current_waypoint_idx >= self.active_waypoint_limit:
                reward += self.route_completion_bonus
                terminated = True
                info["segment_completed"] = True
                self.success_counter += 1
                info["success_counter"] = self.success_counter

                if self.debug:
                    print(
                        f"[SEGMENT] completado hasta waypoint {self.active_waypoint_limit}. "
                        f"success_counter={self.success_counter}/{self.successes_to_expand}"
                    )

                self._maybe_expand_curriculum()
                info["active_waypoint_limit"] = self.active_waypoint_limit

            elif self.current_waypoint_idx < len(self.waypoints) - 1:
                self.current_waypoint_idx += 1

                dx, dy, dz, dist3d, heading_error = self._distance_and_heading_error()
                self.prev_distance = dist3d

                if self.debug:
                    print(
                        f"[WAYPOINT] siguiente idx={self.current_waypoint_idx} "
                        f"target={self._current_waypoint()} "
                        f"new_dist3d={dist3d:.5f}"
                    )
            else:
                # completó toda la ruta real
                reward += self.route_completion_bonus
                terminated = True
                info["route_completed"] = True
                if self.debug:
                    print("[ENV] Ruta completada.")

        if dist3d > self.far_away_limit:
            reward -= 20.0
            terminated = True
            info["reason"] = "too_far_from_waypoint"
            self.success_counter = 0

        if self.episode_step >= self.max_steps_per_episode:
            truncated = True
            info["reason"] = "max_steps_reached"
            self.success_counter = 0

        self.prev_distance = dist3d
        obs = self._get_obs()

        return obs, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        try:
            self.driver.setCruisingSpeed(0.0)
            self.driver.setBrakeIntensity(1.0)
            self.driver.setSteeringAngle(0.0)
        except Exception:
            pass