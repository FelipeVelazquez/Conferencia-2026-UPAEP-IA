from controller import Supervisor, Keyboard
import json
import os

TIME_STEP = 50
OUTPUT_FILE = "waypoints_xyz.json"


def load_points():
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_points(points):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=2)


robot = Supervisor()
keyboard = robot.getKeyboard()
keyboard.enable(TIME_STEP)

self_node = robot.getSelf()
translation_field = self_node.getField("translation")

points = load_points()
t_was_pressed = False

print("Presiona T para guardar waypoint [x, y, z]")

gps = robot.getDevice("gps")
gps.enable(TIME_STEP)

while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    t_pressed = (key == ord('T'))

    if t_pressed and not t_was_pressed:
        pos = gps.getValues()
        wp = [pos[0], pos[1], pos[2]]
        points.append(wp)
        save_points(points)
        print(f"Waypoint guardado: {wp}")

    t_was_pressed = t_pressed