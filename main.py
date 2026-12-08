import math
from pathlib import Path
import pyray as rl

from modules.modul_a_kamera import SplineCameraController
from modules.modul_c_kain import ClothTowel
from modules.modul_d_partikel_boids import FireSmokeSystem, FirefliesBoids3D

WIDTH, HEIGHT = 1280, 720
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "assets" / "models"


def v3(x, y, z):
    return rl.Vector3(float(x), float(y), float(z))


class SceneAssets:
    """Memuat model 3D .glb jika tersedia, dengan fallback primitif agar selalu bisa dijalankan."""
    def __init__(self):
        self.models = {}
        for name in ("tent", "hanger", "campfire", "pine_tree", "firefly"):
            path = MODEL_DIR / f"{name}.glb"
            self.models[name] = rl.load_model(str(path)) if path.exists() else None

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
        for i in range(48):
            x = ((i * 37) % 169 - 84) / 10.0
            z = ((i * 61) % 169 - 84) / 10.0
            if (abs(x + 2.3) < 2.0 and abs(z + 1.65) < 1.8) or (abs(x) < 1.1 and abs(z - 0.8) < 1.0):
                continue
            rl.draw_cylinder_ex(v3(x, 0.02, z), v3(x + 0.04, 0.13, z + 0.02),
                                0.018, 0.004, 4, rl.Color(92, 128, 64, 255))

        # Bulan & bintang
        rl.draw_sphere(v3(5.0, 8.2, -6.5), 0.75, rl.Color(255, 235, 185, 255))
        for i in range(28):
            ang = i * 2.399
            rl.draw_sphere(
                v3(math.cos(ang) * (3.2 + (i % 5)), 6.2 + (i % 4) * 0.7, -7.2 - (i % 3)),
                0.035 + (i % 3) * 0.008, rl.Color(255, 248, 220, 255)
            )

        # Pohon pinus sekeliling kemah
        trees = [
            (-6.2, -5.6, 1.25), (-5.8, 4.8, 1.10),
            ( 5.9, -5.5, 1.30), ( 6.5, 4.2, 1.15),
            (-7.0,  0.2, 1.00), ( 7.0, -1.0, 1.00),
        ]
        for x, z, sc in trees:
            if self.models["pine_tree"] is not None:
                rl.draw_model(self.models["pine_tree"], v3(x, 0.0, z), sc, rl.Color(210, 225, 245, 255))
            else:
                rl.draw_cylinder_ex(v3(x, 0.05, z), v3(x, 1.0 * sc, z), 0.13 * sc, 0.10 * sc, 8, rl.Color(104, 68, 43, 255))
                for y, rad in ((0.95, 0.82), (1.55, 0.65), (2.05, 0.47)):
                    rl.draw_cylinder_ex(v3(x, y * sc, z), v3(x, (y + 0.95) * sc, z), rad * sc, 0.0, 8, rl.Color(45, 102, 63, 255))

        # Tenda (-2.3, 0.0, -1.65)
        if self.models["tent"] is not None:
            rl.draw_model(self.models["tent"], v3(-2.3, 0.0, -1.65), 1.0, rl.Color(255, 232, 205, 255))
        else:
            fabric, dark = rl.Color(202, 153, 99, 255), rl.Color(116, 75, 53, 255)
            for x, ang in ((-2.95, 53.0), (-1.65, -53.0)):
                rl.draw_model_ex(self.cube_mesh, v3(x, 1.02, -1.65), v3(0, 0, 1), ang, v3(1.72, 0.10, 2.6), fabric)
            rl.draw_cylinder_ex(v3(-2.3, 1.95, -2.95), v3(-2.3, 1.95, -0.35), 0.045, 0.045, 8, rl.Color(116, 77, 48, 255))
            for z in (-2.95, -0.35):
                rl.draw_cube(v3(-2.3, 0.60, z), 0.78, 1.15, 0.035, dark)

        # Tiang jemuran (2.0, 0.0, -1.7)
        if self.models["hanger"] is not None:
            rl.draw_model(self.models["hanger"], v3(2.0, 0.0, -1.7), 1.0, rl.Color(255, 230, 200, 255))
        else:
            wood = rl.Color(120, 78, 47, 255)
            for x in (1.23, 2.77):
                rl.draw_cylinder_ex(v3(x, 0.04, -1.7), v3(x, 2.30, -1.7), 0.055, 0.055, 8, wood)
            rl.draw_cylinder_ex(v3(1.18, 2.22, -1.7), v3(2.82, 2.22, -1.7), 0.055, 0.055, 10, wood)

        # Api unggun (0.0, 0.0, 0.8)
        if self.models["campfire"] is not None:
            rl.draw_model(self.models["campfire"], v3(0.0, 0.0, 0.8), 1.0, rl.WHITE)
        else:
            for ang in (-38.0, 38.0):
                rl.draw_model_ex(self.cyl_mesh, v3(0.0, 0.17, 0.8), v3(0, 0, 1), 90.0 + ang, v3(0.15, 0.95, 0.15), rl.Color(102, 64, 39, 255))
            for i in range(12):
                a = math.tau * i / 12
                rl.draw_sphere(v3(math.cos(a) * 0.66, 0.12, 0.8 + math.sin(a) * 0.66), 0.15, rl.Color(115, 118, 122, 255))


def cloth_strain(towel):
    """Regangan rata-rata dan maksimum pada constraint; NumPy dipakai untuk reduksi."""
    positions = np.asarray(towel.positions, dtype=np.float64)
    links = towel.link_indices
    strain = (np.linalg.norm(positions[links[:, 0]] - positions[links[:, 1]], axis=1)
              / towel.link_rest_lengths - 1.0)
    return float(np.mean(np.abs(strain))), float(np.max(np.abs(strain)))


def main():
    rl.init_window(WIDTH, HEIGHT, "Cozy Night Camp")
    rl.set_target_fps(60)

    assets = SceneAssets()
    cam_ctrl = SplineCameraController(duration=18.0)
    towel = ClothTowel(origin=(2.0, 2.18, -1.7))
    fire_sys = FireSmokeSystem(fire_pos=(0.0, 0.25, 0.8))
    fireflies = FirefliesBoids3D(count=28)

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

            # Kontrol Modul A (Kamera Spline)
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
            fire_sys.draw()
            fireflies.draw(elapsed, firefly_model=assets.models["firefly"])
            rl.end_mode_3d()

            # Panel Pengukuran 
            avg_stretch, _ = towel.measure_stretch()
            ease_lbl = ("OFF", "Sinus", "Parabola")[cam_ctrl.ease_mode]
            rl.draw_rectangle(14, 14, 470, 152, rl.Color(8, 13, 27, 205))
            rl.draw_text(f"COZY NIGHT CAMP  |  Aset GLB: {glb_count}/5 aktif", 26, 22, 19, rl.Color(255, 220, 165, 255))
            rl.draw_text(f"[Modul A] Cam: {'Spline' if cam_ctrl.active else 'Orbit'} | v={cam_ctrl.speed:.2f} m/s | Ease:{ease_lbl} ({cam_ctrl.last_ms:.2f}ms)",
                         26, 50, 15, rl.SKYBLUE)
            rl.draw_text(f"[Modul C] Regangan Kain: {avg_stretch:.2f}% | Angin:{'ON' if fire_sys.wind_enabled else 'OFF'} ({towel.last_ms:.2f}ms)",
                         26, 74, 15, rl.RAYWHITE)
            rl.draw_text(f"[Modul D] Partikel:{len(fire_sys.particles)} (Api {fire_sys.intensity:.1f}x) | Polarisasi Boids:{fireflies.polarization():.2f}",
                         26, 98, 15, rl.Color(255, 235, 140, 255))
            rl.draw_text("Tekan [H] untuk daftar lengkap kontrol   |   [SPACE] Jeda   [R] Reset",
                         26, 128, 15, rl.LIGHTGRAY)

            if show_help:
                rl.draw_rectangle(14, 176, 520, 185, rl.Color(8, 13, 27, 225))
                rl.draw_text("DAFTAR KONTROL INTERAKTIF:", 26, 186, 17, rl.GOLD)
                rl.draw_text("- [C] Ganti Kamera Spline / Orbit Manual (Panah+Zoom)", 26, 212, 15, rl.RAYWHITE)
                rl.draw_text("- [M] Mode Arc-Length / t Seragam  |  [E] Ease  |  [V] Jalur Spline", 26, 234, 15, rl.RAYWHITE)
                rl.draw_text("- [P] Lepas/Pasang Sudut Kain Handuk (Modul C)", 26, 256, 15, rl.RAYWHITE)
                rl.draw_text("- [W] Angin ON/OFF  |  [+/-] Intensitas Api & Angin (Modul D->C)", 26, 278, 15, rl.RAYWHITE)
                rl.draw_text("- [1/2/3] Toggle Cohesion / Separation / Alignment Boids", 26, 300, 15, rl.RAYWHITE)
                rl.draw_text("- [SPACE] Pause  |  [R] Reset Simulasi", 26, 322, 15, rl.RAYWHITE)

            if paused:
                rl.draw_text("PAUSED", WIDTH - 140, 22, 24, rl.GOLD)
            rl.draw_fps(WIDTH - 95, HEIGHT - 32)
            rl.end_drawing()
    finally:
        assets.unload()
        rl.close_window()


if __name__ == "__main__":
    main()