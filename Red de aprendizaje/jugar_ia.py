import time
import cv2
import numpy as np
from stable_baselines3 import PPO
from gd_env import GeometryDashEnv

# --- CONFIGURACIÓN ESP32 (Activar en Etapa 3) ---
USAR_ESP32 = False       # Cambia a True cuando conectes la placa
PUERTO_COM = "COM3"      # Ajusta según tu Administrador de Dispositivos
BAUDIOS = 115200

ser = None
if USAR_ESP32:
    import serial
    ser = serial.Serial(PUERTO_COM, BAUDIOS, timeout=0.05)
    time.sleep(2.0)  # Espera a que la ESP32 termine de reiniciar tras abrir el puerto

# Cargar entorno y modelo entrenado
env = GeometryDashEnv()
model = PPO.load("gd_sim_ppo")
obs, info = env.reset()

ground_y = 320
scale = 40
player_screen_x = 140
total_reward = 0.0
attempts = 1
ultimo_estado_led = None

print("Ejecutando IA entrenada. Pulsa [Q] o [ESC] para cerrar.")

while True:
    key = cv2.waitKey(33) & 0xFF  # ~30 FPS
    if key == ord("q") or key == 27:
        break

    # La red neuronal decide la acción (0 = no saltar, 1 = saltar)
    action, _ = model.predict(obs, deterministic=True)
    action = int(action)

    # Enviar señal serial a la ESP32 solo cuando cambia el estado del salto
    if ser is not None and action != ultimo_estado_led:
        ser.write(b"1" if action == 1 else b"0")
        ultimo_estado_led = action

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    # --- Renderizado visual ---
    frame = np.full((400, 800, 3), (30, 30, 35), dtype=np.uint8)
    cv2.line(frame, (0, ground_y), (800, ground_y), (200, 200, 200), 2)

    px = float(getattr(env, "x", getattr(env, "player_x", 0.0)))
    py = float(getattr(env, "y", getattr(env, "player_y", 0.0)))
    obstacles = getattr(env, "obstacles", [])

    for ob in obstacles:
        if isinstance(ob, dict):
            ox, ow, oh, okind = ob["x"], ob["width"], ob["height"], ob["kind"]
        elif hasattr(ob, "x"):
            ox, ow, oh, okind = ob.x, ob.width, ob.height, ob.kind
        else:
            ox, ow, oh, okind = ob[0], ob[1], ob[2], ob[3]

        sx = int(player_screen_x + (float(ox) - px) * scale)
        if -100 <= sx <= 850:
            w_px = max(12, int(float(ow) * scale))
            h_px = max(12, int(float(oh) * scale))
            if int(okind) == 0:  # Pincho
                pts = np.array([
                    [sx, ground_y],
                    [sx + w_px, ground_y],
                    [sx + w_px // 2, ground_y - h_px],
                ], np.int32)
                cv2.fillPoly(frame, [pts], (60, 60, 240))
            else:  # Bloque
                cv2.rectangle(frame, (sx, ground_y - h_px), (sx + w_px, ground_y), (230, 160, 40), -1)
                cv2.rectangle(frame, (sx, ground_y - h_px), (sx + w_px, ground_y), (255, 255, 255), 1)

    p_size = int(1.0 * scale)
    sy = int(ground_y - py * scale)
    color_jugador = (80, 240, 120) if action == 1 else (40, 220, 250)
    cv2.rectangle(frame, (player_screen_x, sy - p_size), (player_screen_x + p_size, sy), color_jugador, -1)

    estado_salto = "SALTANDO (LED ON)" if action == 1 else "EN SUELO (LED OFF)"
    cv2.putText(frame, f"IA PPO | Intento: {attempts} | {estado_salto}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Recompensa: {total_reward:.2f} | Distancia X: {px:.1f}", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1)

    cv2.imshow("IA Jugando Geometry Dash", frame)

    if terminated or truncated:
        if ser is not None:
            ser.write(b"0")
            ultimo_estado_led = 0
        cv2.waitKey(350)
        obs, info = env.reset()
        total_reward = 0.0
        attempts += 1

if ser is not None:
    ser.write(b"0")
    ser.close()
cv2.destroyAllWindows()