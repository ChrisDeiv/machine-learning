import cv2
import numpy as np
from gd_env import GeometryDashEnv

env = GeometryDashEnv()
obs, info = env.reset()

manual_mode = True
ground_y = 320
scale = 40
player_screen_x = 140
total_reward = 0.0
attempts = 1

print("Ventana activa:")
print("  [ESPACIO] -> Saltar (en modo Manual)")
print("  [M]       -> Alternar entre modo Manual y Agente Aleatorio")
print("  [Q / ESC] -> Cerrar")

while True:
    key = cv2.waitKey(33) & 0xFF  # ~30 FPS
    if key == ord("q") or key == 27:
        break
    if key == ord("m"):
        manual_mode = not manual_mode

    if manual_mode:
        action = 1 if key == ord(" ") else 0
    else:
        action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    # Fondo del escenario
    frame = np.full((400, 800, 3), (30, 30, 35), dtype=np.uint8)
    cv2.line(frame, (0, ground_y), (800, ground_y), (200, 200, 200), 2)

    # Extraer posición del jugador y obstáculos desde gd_env.py
    px = float(getattr(env, "x", getattr(env, "player_x", 0.0)))
    py = float(getattr(env, "y", getattr(env, "player_y", 0.0)))
    obstacles = getattr(env, "obstacles", [])

    # Dibujar obstáculos (pinchos en rojo, bloques en azul)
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
            if int(okind) == 0:  # Pincho triangular
                pts = np.array(
                    [
                        [sx, ground_y],
                        [sx + w_px, ground_y],
                        [sx + w_px // 2, ground_y - h_px],
                    ],
                    np.int32,
                )
                cv2.fillPoly(frame, [pts], (60, 60, 240))
            else:  # Bloque aterrizable
                cv2.rectangle(
                    frame,
                    (sx, ground_y - h_px),
                    (sx + w_px, ground_y),
                    (230, 160, 40),
                    -1,
                )
                cv2.rectangle(
                    frame,
                    (sx, ground_y - h_px),
                    (sx + w_px, ground_y),
                    (255, 255, 255),
                    1,
                )

    # Dibujar cubo del jugador (amarillo en reposo, verde al saltar)
    p_size = int(1.0 * scale)
    sy = int(ground_y - py * scale)
    color_jugador = (80, 240, 120) if action == 1 else (40, 220, 250)
    cv2.rectangle(
        frame,
        (player_screen_x, sy - p_size),
        (player_screen_x + p_size, sy),
        color_jugador,
        -1,
    )

    # Textos informativos en pantalla
    modo_txt = "MANUAL (Pulsa ESPACIO)" if manual_mode else "ALEATORIO (Sin entrenar)"
    cv2.putText(frame, f"Modo: {modo_txt} | Intento: {attempts}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Recompensa: {total_reward:.2f} | Distancia X: {px:.1f}", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 220, 255), 1)
    cv2.putText(frame, "[ESPACIO] Saltar   [M] Cambiar modo   [Q] Salir", (15, 375),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 170, 170), 1)

    cv2.imshow("Vista Previa - Entorno Geometry Dash", frame)

    if terminated or truncated:
        cv2.waitKey(350)
        obs, info = env.reset()
        total_reward = 0.0
        attempts += 1

cv2.destroyAllWindows()