import time
import numpy as np
import pyray as rl

MCR = 0.5 * np.array([
    [-1.0,  3.0, -3.0,  1.0],
    [ 2.0, -5.0,  4.0, -1.0],
    [-1.0,  0.0,  1.0,  0.0],
    [ 0.0,  2.0,  0.0,  0.0],
], dtype=float)


def catmull_rom(P0, P1, P2, P3, u):
    T = np.array([u**3, u**2, u, 1.0], dtype=float)
    return T @ MCR @ np.array([P0, P1, P2, P3], dtype=float)


def tambah_titik_hantu(K):
    """Menambahkan titik hantu di awal dan akhir agar segmen ujung memiliki tangen C1."""
    K = np.asarray(K, dtype=float)
    return np.vstack([2.0 * K[0] - K[1], K, 2.0 * K[-1] - K[-2]])


def ease_sinus(t):
    return float((np.sin(t * np.pi - np.pi / 2.0) + 1.0) / 2.0)


def ease_parabola(t, t1=0.25, t2=0.75):
    v0 = 2.0 / (1.0 + t2 - t1)
    if t < t1:
        return float(v0 * t * t / (2.0 * t1))
    if t <= t2:
        return float(v0 * t1 / 2.0 + v0 * (t - t1))
    return float(1.0 - v0 * (1.0 - t) ** 2 / (2.0 * (1.0 - t2)))


class SplineCameraController:
    def __init__(self, waypoints=None, duration=16.0):
        if waypoints is None:
            # Jalur kamera mengelilingi api unggun, melewati dekat kunang-kunang & jemuran
            waypoints = [
                [ 0.0, 4.8,  7.5],
                [ 5.5, 3.6,  4.2],
                [ 4.2, 2.4, -1.8],   # Melintas dekat jemuran kain & kunang-kunang
                [ 0.0, 3.2, -5.2],   # Belakang tenda & api unggun
                [-5.2, 2.8, -1.5],   # Samping tenda
                [-4.8, 4.2,  4.8],
                [ 0.0, 4.8,  7.5],   # Kembali ke titik awal (loop mulus)
            ]
        self.waypoints = np.array(waypoints, dtype=float)
        self.Kp = tambah_titik_hantu(self.waypoints)
        self.nseg = len(self.Kp) - 3
        self.duration = duration

        # Kontrol mode
        self.active = True            # True = kamera ikut spline, False = orbit manual
        self.use_arc_length = True    # True = kecepatan konstan, False = t seragam
        self.ease_mode = 1            # 0 = off, 1 = sinus, 2 = parabola
        self.show_path = False        # Tampilkan garis jalur spline di 3D

        # State waktu & pengukuran
        self.tau = 0.0
        self.s_curr = 0.0
        self.ts, self.s_norm, self.total_length = self._build_arc_table(samples_per_seg=80)
        self.position = self.waypoints[0].copy()
        self.prev_position = self.position.copy()
        self.velocity = np.zeros(3, dtype=float)
        self.speed = 0.0
        self.last_ms = 0.0

        # Fallback kamera orbit manual
        self.orbit_angle = 17.0
        self.orbit_dist = 7.5
        self.orbit_height = 4.8
        self.target = np.array([0.0, 1.1, -0.3], dtype=float)

    def eval_curve(self, t):
        i = min(max(int(t), 0), self.nseg - 1)
        return catmull_rom(self.Kp[i], self.Kp[i + 1], self.Kp[i + 2], self.Kp[i + 3], t - i)

    def _build_arc_table(self, samples_per_seg=80):
        ts = np.linspace(0.0, self.nseg, self.nseg * samples_per_seg + 1)
        pts = np.array([self.eval_curve(t) for t in ts])
        seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg_len)])
        return ts, s / s[-1], float(s[-1])

    def reset(self):
        self.tau = 0.0
        self.position = self.waypoints[0].copy()
        self.prev_position = self.position.copy()
        self.velocity[:] = 0.0
        self.speed = 0.0

    def step(self, dt):
        t0 = time.perf_counter()
        self.prev_position = self.position.copy()

        if self.active and dt > 0.0:
            self.tau = (self.tau + dt / self.duration) % 1.0
            if self.ease_mode == 1:
                s = ease_sinus(self.tau)
            elif self.ease_mode == 2:
                s = ease_parabola(self.tau)
            else:
                s = self.tau

            self.s_curr = s
            t = float(np.interp(s, self.s_norm, self.ts)) if self.use_arc_length else s * self.nseg
            self.position = self.eval_curve(t)
        else:
            rad = np.radians(self.orbit_angle)
            self.position = np.array([
                np.sin(rad) * self.orbit_dist,
                self.orbit_height,
                np.cos(rad) * self.orbit_dist
            ], dtype=float)

        if dt > 1e-6:
            self.velocity = (self.position - self.prev_position) / dt
            self.speed = float(np.linalg.norm(self.velocity))

        self.last_ms = (time.perf_counter() - t0) * 1000.0

    def get_raylib_camera(self):
        return rl.Camera3D(
            rl.Vector3(float(self.position[0]), float(self.position[1]), float(self.position[2])),
            rl.Vector3(float(self.target[0]), float(self.target[1]), float(self.target[2])),
            rl.Vector3(0.0, 1.0, 0.0),
            45.0,
            rl.CAMERA_PERSPECTIVE,
        )

    def draw_debug_path(self):
        if not self.show_path:
            return
        samples = [self.eval_curve(t) for t in np.linspace(0.0, self.nseg, 160)]
        for a, b in zip(samples, samples[1:]):
            rl.draw_line_3d(
                rl.Vector3(float(a[0]), float(a[1]), float(a[2])),
                rl.Vector3(float(b[0]), float(b[1]), float(b[2])),
                rl.Color(110, 220, 255, 220),
            )
        for wp in self.waypoints[:-1]:
            rl.draw_sphere(rl.Vector3(float(wp[0]), float(wp[1]), float(wp[2])), 0.12, rl.ORANGE)


# Pengujian Modul A 
if __name__ == "__main__":
    rl.init_window(1280, 720, "Modul A Mandiri - Kamera Catmull-Rom Spline 3D")
    rl.set_target_fps(60)
    cam_ctrl = SplineCameraController(duration=10.0)
    cam_ctrl.show_path = True

    while not rl.window_should_close():
        dt = min(rl.get_frame_time(), 1.0 / 30.0)
        if rl.is_key_pressed(rl.KEY_C):
            cam_ctrl.active = not cam_ctrl.active
        if rl.is_key_pressed(rl.KEY_M):
            cam_ctrl.use_arc_length = not cam_ctrl.use_arc_length
        if rl.is_key_pressed(rl.KEY_E):
            cam_ctrl.ease_mode = (cam_ctrl.ease_mode + 1) % 3
        if rl.is_key_pressed(rl.KEY_V):
            cam_ctrl.show_path = not cam_ctrl.show_path

        cam_ctrl.step(dt)
        cam = cam_ctrl.get_raylib_camera()

        rl.begin_drawing()
        rl.clear_background(rl.Color(13, 20, 39, 255))
        rl.begin_mode_3d(cam)
        rl.draw_grid(16, 1.0)
        rl.draw_cube(rl.Vector3(0.0, 0.5, 0.0), 1.0, 1.0, 1.0, rl.MAROON)
        cam_ctrl.draw_debug_path()
        rl.end_mode_3d()

        ease_names = ("OFF", "Sinus", "Parabolik")
        rl.draw_text("MODUL A: CATMULL-ROM SPLINE CAMERA", 20, 20, 22, rl.GOLD)
        rl.draw_text(f"Mode: {'Arc-Length (Konstan)' if cam_ctrl.use_arc_length else 't Seragam'} | "
                     f"Ease: {ease_names[cam_ctrl.ease_mode]}", 20, 50, 18, rl.RAYWHITE)
        rl.draw_text(f"Kecepatan: {cam_ctrl.speed:.2f} m/s | Panjang Jalur: {cam_ctrl.total_length:.2f} m | "
                     f"Step: {cam_ctrl.last_ms:.3f} ms", 20, 76, 18, rl.SKYBLUE)
        rl.draw_text("Kontrol: [M] Arc-Length/Uniform  [E] Ease  [V] Jalur  [C] Spline/Orbit", 20, 685, 16, rl.LIGHTGRAY)
        rl.draw_fps(1180, 20)
        rl.end_drawing()

    rl.close_window()