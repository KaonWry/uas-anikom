import math
from pathlib import Path
import pyray as rl

from modules.modul_a_kamera import SplineCameraController
from modules.modul_c_kain import ClothTowel
from modules.modul_d_partikel_boids import FireSmokeSystem, FirefliesBoids3D

WIDTH, HEIGHT = 1280, 720
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "assets" / "models"
FONT_DIR = BASE_DIR / "assets" / "font" / "font.ttf"


def v3(x, y, z):
    return rl.Vector3(float(x), float(y), float(z))


def draw_ui_text(font, text, x, y, size, color):
    rl.draw_text_ex(
        font, text, rl.Vector2(float(x), float(y)), float(size), 1.0, color
    )


class SceneAssets:
    # """Memuat model 3D .glb jika tersedia, dengan fallback primitif agar selalu bisa dijalankan."""
    def __init__(self):
        self.models = {}
        for name in ("tent", "hanger", "campfire", "pine_tree", "firefly"):
            path = MODEL_DIR / f"{name}.glb"
            self.models[name] = rl.load_model(str(path)) if path.exists() else None

        # Primitifr
        self.cube_mesh = rl.load_model_from_mesh(rl.gen_mesh_cube(1.0, 1.0, 1.0))
        self.cyl_mesh = rl.load_model_from_mesh(rl.gen_mesh_cylinder(1.0, 1.0, 10))

    def unload(self):
        for m in self.models.values():
            if m is not None:
                rl.unload_model(m)
        rl.unload_model(self.cube_mesh)
        rl.unload_model(self.cyl_mesh)

    def draw_environment(self):
        # Tanah & rumput perkemahan
        rl.draw_cube(v3(0.0, -0.20, 0.0), 18.0, 0.40, 18.0, rl.Color(61, 46, 37, 255))
        rl.draw_plane(v3(0.0, 0.012, 0.0), rl.Vector2(18.0, 18.0), rl.Color(48, 84, 52, 255))
        for i in range(24):
            x = ((i * 37) % 169 - 84) / 10.0
            z = ((i * 61) % 169 - 84) / 10.0
            if (abs(x + 2.3) < 2.0 and abs(z + 1.65) < 1.8) or (abs(x) < 1.1 and abs(z - 0.8) < 1.0):
                continue
            rl.draw_cylinder_ex(v3(x, 0.02, z), v3(x + 0.04, 0.13, z + 0.02),
                                0.018, 0.004, 4, rl.Color(92, 128, 64, 255))

        # Bulan & bintang
        rl.draw_sphere_ex(v3(5.0, 8.2, -6.5), 0.75, 8, 12, rl.Color(255, 235, 185, 255))
        for i in range(16):
            ang = i * 2.399
            rl.draw_sphere_ex(
                v3(math.cos(ang) * (3.2 + (i % 5)), 6.2 + (i % 4) * 0.7, -7.2 - (i % 3)),
                0.035 + (i % 3) * 0.008, 3, 4, rl.Color(255, 248, 220, 255)
            )

        # Pohon pinus sekeliling kemah
        trees = [
            (-6.2, -5.6, 1.25), (-5.8, 4.8, 1.10),
            ( 5.9, -5.5, 1.30), ( 6.5, 4.2, 1.15),
            (-7.0,  0.2, 1.00), ( 7.0, -1.0, 1.00),
        ]
        for x, z, sc in trees:
            rl.draw_model(self.models["pine_tree"], v3(x, 0.0, z), sc, rl.Color(210, 225, 245, 255))

        # Tenda (-2.3, 0.0, -1.65)
        rl.draw_model(self.models["tent"], v3(-2.3, 0.0, -1.65), 1.0, rl.Color(255, 232, 205, 255))

        # Tiang jemuran (2.0, 0.0, -1.7)
        rl.draw_model(self.models["hanger"], v3(2.0, 0.0, -1.7), 1.0, rl.Color(255, 230, 200, 255))

        # Api unggun (0.0, 0.0, 0.8)
        rl.draw_model(self.models["campfire"], v3(0.0, 0.0, 0.8), 1.0, rl.WHITE)

def main():
    rl.init_window(WIDTH, HEIGHT, "Cozy Night Camp")
    rl.set_target_fps(60)
    font = rl.load_font_ex(str(FONT_DIR), 32, None, 0)

    assets = SceneAssets()
    cam_ctrl = SplineCameraController(duration=18.0)
    towel = ClothTowel(origin=(2.0, 2.18, -1.7))
    fire_sys = FireSmokeSystem(fire_pos=(0.0, 0.25, 0.8))
    fireflies = FirefliesBoids3D(count=20)

    paused = False
    show_help = False
    elapsed = 0.0
    glb_count = sum(1 for m in assets.models.values() if m is not None)

    try:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 1.0 / 30.0)

            # Kontrol global & per modul
            if rl.is_key_pressed(rl.KEY_SPACE):
                paused = not paused
            if rl.is_key_pressed(rl.KEY_H):
                show_help = not show_help
            if rl.is_key_pressed(rl.KEY_R):
                cam_ctrl.reset()
                towel = ClothTowel(origin=(2.0, 2.18, -1.7))
                fire_sys.reset()
                fireflies.reset()
                elapsed = 0.0

            # Kontrol Kamera Spline
            if rl.is_key_pressed(rl.KEY_C):
                cam_ctrl.active = not cam_ctrl.active
            if rl.is_key_pressed(rl.KEY_M):
                cam_ctrl.use_arc_length = not cam_ctrl.use_arc_length
            if rl.is_key_pressed(rl.KEY_E):
                cam_ctrl.ease_mode = (cam_ctrl.ease_mode + 1) % 3
            if rl.is_key_pressed(rl.KEY_V):
                cam_ctrl.show_path = not cam_ctrl.show_path
            if not cam_ctrl.active:
                if rl.is_key_down(rl.KEY_LEFT): cam_ctrl.orbit_angle -= 1.0
                if rl.is_key_down(rl.KEY_RIGHT): cam_ctrl.orbit_angle += 1.0
                if rl.is_key_down(rl.KEY_UP): cam_ctrl.orbit_dist = max(4.5, cam_ctrl.orbit_dist - 0.08)
                if rl.is_key_down(rl.KEY_DOWN): cam_ctrl.orbit_dist = min(13.0, cam_ctrl.orbit_dist + 0.08)

            # Kontrol Kain
            if rl.is_key_pressed(rl.KEY_P):
                towel.toggle_corner_pin()

            # Kontrol Api/Angin & Boids
            if rl.is_key_pressed(rl.KEY_W):
                fire_sys.wind_enabled = not fire_sys.wind_enabled
            if rl.is_key_pressed(rl.KEY_EQUAL) or rl.is_key_pressed(rl.KEY_KP_ADD):
                fire_sys.intensity = min(2.0, fire_sys.intensity + 0.2)
            if rl.is_key_pressed(rl.KEY_MINUS) or rl.is_key_pressed(rl.KEY_KP_SUBTRACT):
                fire_sys.intensity = max(0.4, fire_sys.intensity - 0.2)
            for key, idx in ((rl.KEY_ONE, 0), (rl.KEY_TWO, 1), (rl.KEY_THREE, 2)):
                if rl.is_key_pressed(key):
                    fireflies.rules_on[idx] = not fireflies.rules_on[idx]

            # Update semua modul memakai dt yang sama
            if not paused and dt > 0.0:
                elapsed += dt
                cam_ctrl.step(dt)
                # Output angin Modul D diteruskan ke Modul C & Boids
                wind = fire_sys.step(dt, elapsed)
                # Posisi kamera Modul A diteruskan ke Modul C & D
                towel.step(dt, wind, camera_pos=cam_ctrl.position, camera_vel=cam_ctrl.velocity)
                fireflies.step(dt, wind, predator_pos=cam_ctrl.position if cam_ctrl.active else None)

            camera = cam_ctrl.get_raylib_camera()

            rl.begin_drawing()
            rl.clear_background(rl.Color(13, 20, 39, 255))
            rl.begin_mode_3d(camera)
            assets.draw_environment()
            cam_ctrl.draw_debug_path()
            towel.draw()
            fire_sys.draw(camera.position)
            fireflies.draw(
                elapsed,
                firefly_model=assets.models["firefly"],
                wing_model=assets.cube_mesh,
            )
            rl.end_mode_3d()

            # Panel Pengukuran
            avg_stretch, _ = towel.measure_stretch()
            ease_lbl = ("OFF", "Sinus", "Parabola")[cam_ctrl.ease_mode]
            rl.draw_rectangle(14, 14, 530, 152, rl.Color(8, 13, 27, 205))
            draw_ui_text(font, f"COZY NIGHT CAMP  |  Aset GLB: {glb_count}/5 aktif", 26, 22, 24, rl.Color(255, 220, 165, 255))
            draw_ui_text(font, f"[Modul A] Cam: {'Spline' if cam_ctrl.active else 'Orbit'} | v={cam_ctrl.speed:.2f} m/s | Ease:{ease_lbl} ({cam_ctrl.last_ms:.2f}ms)",
                         26, 50, 16, rl.SKYBLUE)
            draw_ui_text(font, f"[Modul C] Regangan Kain: {avg_stretch:.2f}% | Angin:{'ON' if fire_sys.wind_enabled else 'OFF'} ({towel.last_ms:.2f}ms)",
                         26, 74, 16, rl.RAYWHITE)
            draw_ui_text(font, f"[Modul D] Partikel:{len(fire_sys.particles)} (Api {fire_sys.intensity:.1f}x) | Polarisasi Boids:{fireflies.polarization():.2f}",
                         26, 98, 16, rl.Color(255, 235, 140, 255))
            draw_ui_text(font, "Tekan [H] untuk daftar lengkap kontrol   |   [SPACE] Jeda   [R] Reset",
                         26, 128, 16, rl.LIGHTGRAY)

            if show_help:
                rl.draw_rectangle(14, 176, 480, 185, rl.Color(8, 13, 27, 225))
                draw_ui_text(font, "DAFTAR KONTROL INTERAKTIF:", 26, 186, 17, rl.GOLD)
                draw_ui_text(font, "- [C] Ganti Kamera Spline / Orbit Manual (Panah+Zoom)", 26, 212, 15, rl.RAYWHITE)
                draw_ui_text(font, "- [M] Mode Arc-Length / t Seragam  |  [E] Ease  |  [V] Jalur Spline", 26, 234, 15, rl.RAYWHITE)
                draw_ui_text(font, "- [P] Lepas/Pasang Sudut Kain Handuk (Modul C)", 26, 256, 15, rl.RAYWHITE)
                draw_ui_text(font, "- [W] Angin ON/OFF  |  [+/-] Intensitas Api & Angin (Modul D->C)", 26, 278, 15, rl.RAYWHITE)
                draw_ui_text(font, "- [1/2/3] Toggle Cohesion / Separation / Alignment Boids", 26, 300, 15, rl.RAYWHITE)
                draw_ui_text(font, "- [SPACE] Pause  |  [R] Reset Simulasi", 26, 322, 15, rl.RAYWHITE)

            if paused:
                draw_ui_text(font, "PAUSED", WIDTH - 140, 22, 24, rl.GOLD)
            draw_ui_text(font, f"FPS: {rl.get_fps()}", WIDTH - 105, HEIGHT - 32, 18, rl.RAYWHITE)
            rl.end_drawing()
    finally:
        assets.unload()
        rl.unload_font(font)
        rl.close_window()


if __name__ == "__main__":
    main()
