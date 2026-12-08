import math
import random
import time

import numpy as np
import pyray as rl


def _rotation_matrix_to_axis_angle(matrix):
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array([
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ])
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(max(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2], 0.0)) * 2.0
        quat = np.array([
            (matrix[2, 1] - matrix[1, 2]) / max(scale, 1e-9),
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / max(scale, 1e-9),
            (matrix[0, 2] + matrix[2, 0]) / max(scale, 1e-9),
        ])
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(max(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2], 0.0)) * 2.0
        quat = np.array([
            (matrix[0, 2] - matrix[2, 0]) / max(scale, 1e-9),
            (matrix[0, 1] + matrix[1, 0]) / max(scale, 1e-9),
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / max(scale, 1e-9),
        ])
    else:
        scale = math.sqrt(max(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1], 0.0)) * 2.0
        quat = np.array([
            (matrix[1, 0] - matrix[0, 1]) / max(scale, 1e-9),
            (matrix[0, 2] + matrix[2, 0]) / max(scale, 1e-9),
            (matrix[1, 2] + matrix[2, 1]) / max(scale, 1e-9),
            0.25 * scale,
        ])

    quat /= max(float(np.linalg.norm(quat)), 1e-9)
    if quat[0] < 0.0:
        quat = -quat
    sin_half = float(np.linalg.norm(quat[1:]))
    if sin_half < 1e-8:
        return np.array([0.0, 1.0, 0.0]), 0.0
    axis = quat[1:] / sin_half
    angle = math.degrees(2.0 * math.atan2(sin_half, float(quat[0])))
    return axis, angle


class FireSmokeSystem:
    """Sistem partikel api unggun dan asap yang menghasilkan vektor angin & konveksi."""
    def __init__(self, fire_pos=(0.0, 0.25, 0.8)):
        self.fire_pos = np.array(fire_pos, dtype=float)
        self.particles = []
        self.fire_carry = 0.0
        self.smoke_carry = 0.0
        self.intensity = 1.0          # Bisa diubah dengan +/-
        self.wind_enabled = True
        self.current_wind = np.zeros(3, dtype=float)
        self.last_ms = 0.0

    def reset(self):
        self.particles.clear()
        self.fire_carry = 0.0
        self.smoke_carry = 0.0

    def step(self, dt, elapsed):
        t0 = time.perf_counter()
        if self.wind_enabled:
            # Hembusan angin + aliran dari intensitas api unggun
            self.current_wind = np.array([
                (0.85 + 0.65 * math.sin(elapsed * 0.85)) * self.intensity,
                0.25 * self.intensity,
                (1.10 + 1.15 * math.sin(elapsed * 1.20)) * self.intensity,
            ], dtype=float)
        else:
            self.current_wind[:] = 0.0

        if dt <= 0.0:
            return self.current_wind

        fire_rate = 85.0 * self.intensity
        smoke_rate = 14.0 * self.intensity
        self.fire_carry += fire_rate * dt
        self.smoke_carry += smoke_rate * dt

        fx, fy, fz = self.fire_pos
        while self.fire_carry >= 1.0:
            self.fire_carry -= 1.0
            self.particles.append({
                "pos": np.array([fx + random.uniform(-0.18, 0.18), fy + random.uniform(0.0, 0.18), fz + random.uniform(-0.18, 0.18)]),
                "vel": np.array([random.uniform(-0.35, 0.35), random.uniform(1.0, 2.0) * math.sqrt(self.intensity), random.uniform(-0.35, 0.35)]),
                "age": 0.0,
                "life": random.uniform(0.45, 0.9),
                "size": random.uniform(0.09, 0.17) * math.sqrt(self.intensity),
                "kind": "fire",
            })

        while self.smoke_carry >= 1.0:
            self.smoke_carry -= 1.0
            self.particles.append({
                "pos": np.array([fx + random.uniform(-0.13, 0.13), fy + 0.30, fz + random.uniform(-0.13, 0.13)]),
                "vel": np.array([random.uniform(-0.12, 0.12), random.uniform(0.4, 0.85), random.uniform(-0.12, 0.12)]),
                "age": 0.0,
                "life": random.uniform(2.0, 3.4),
                "size": random.uniform(0.10, 0.18),
                "kind": "smoke",
            })

        alive = []
        wx, _, wz = self.current_wind
        for p in self.particles:
            p["age"] += dt
            if p["age"] >= p["life"]:
                continue
            is_fire = p["kind"] == "fire"
            buoyancy = 3.2 if is_fire else 0.75
            drag = 0.55 if is_fire else 0.80
            jitter = 0.80 if is_fire else 0.22

            v = p["vel"]
            ax = drag * (wx - v[0]) + random.gauss(0.0, jitter)
            ay = buoyancy - drag * v[1] + random.gauss(0.0, jitter)
            az = drag * (wz - v[2]) + random.gauss(0.0, jitter)
            v[0] += ax * dt
            v[1] += ay * dt
            v[2] += az * dt
            p["pos"] += v * dt
            alive.append(p)

        self.particles = alive
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return self.current_wind

    @staticmethod
    def _draw_particle(p):
        t = p["age"] / p["life"]
        pos = p["pos"]
        center = rl.Vector3(float(pos[0]), float(pos[1]), float(pos[2]))
        if p["kind"] == "fire":
            color = (
                rl.Color(255, int(190 - 105 * t), 35, 235)
                if t < 0.55
                else rl.Color(225, 67, 30, int(220 * (1.0 - t)))
            )
            radius = p["size"] * (1.0 - 0.55 * t)
        else:
            alpha = max(0, int(52 * (1.0 - t)))
            color = rl.Color(155, 160, 169, alpha)
            radius = p["size"] * (0.8 + 2.0 * t)
        rl.draw_sphere_ex(center, radius, 4, 6, color)

    def draw(self, camera_position=None):
        smoke = [p for p in self.particles if p["kind"] == "smoke"]
        fire = [p for p in self.particles if p["kind"] == "fire"]

        if camera_position is not None:
            camera = np.array(
                [camera_position.x, camera_position.y, camera_position.z], dtype=float
            )
            smoke.sort(key=lambda p: float(np.sum((p["pos"] - camera) ** 2)), reverse=True)

        rl.rl_draw_render_batch_active()
        rl.rl_disable_depth_mask()
        rl.begin_blend_mode(rl.BLEND_ALPHA)
        try:
            for p in smoke:
                self._draw_particle(p)
        finally:
            rl.rl_draw_render_batch_active()
            rl.end_blend_mode()
            rl.rl_enable_depth_mask()

        # Keep the hot flame and sparks crisp and visibly above the translucent smoke.
        for p in fire:
            self._draw_particle(p)


class FirefliesBoids3D:
    """Kawanan kunang-kunang 3D menggunakan operasi matriks NumPy."""
    def __init__(self, count=28, seed=42):
        self.rng = np.random.default_rng(seed)
        self.count = count
        self.radius = 1.45
        self.sep_radius = 0.52
        self.max_speed = 1.35
        self.min_speed = 0.40
        self.max_force = 2.80
        self.rules_on = [True, True, True]  # [Cohesion, Separation, Alignment]
        self.last_ms = 0.0

        # Wing geometry is defined in firefly-local coordinates: (side, up, forward).
        self.wing_local_offset = np.array([0.055, 0.018, 0.0], dtype=float)
        self.wing_local_scale = np.array([0.14, 0.018, 0.045], dtype=float)
        self.wing_mount_angle_deg = 8.0
        self.wing_flap_amplitude_deg = 34.0
        self.wing_flap_frequency = 19.0
        self.wing_phase_offset = 1.7
        self.reset()

    def reset(self):
        self.pos = self.rng.uniform([-4.2, 0.7, -3.8], [4.2, 3.0, 3.8], size=(self.count, 3))
        angles = self.rng.uniform(0.0, 2.0 * np.pi, self.count)
        self.vel = np.stack([
            np.cos(angles) * 0.6,
            self.rng.uniform(-0.15, 0.15, self.count),
            np.sin(angles) * 0.6,
        ], axis=1)

    def _limit(self, v, max_val):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return np.where(n > max_val, v * (max_val / np.maximum(n, 1e-9)), v)

    def _steer_to(self, desired, vel):
        n = np.linalg.norm(desired, axis=-1, keepdims=True)
        desired_u = desired / np.maximum(n, 1e-9) * self.max_speed
        return np.where(n > 1e-9, self._limit(desired_u - vel, self.max_force), 0.0)

    def step(self, dt, wind_vec, predator_pos=None, fire_pos=(0.0, 0.3, 0.8)):
        if dt <= 0.0:
            return
        t0 = time.perf_counter()

        # no-fly zone
        no_fly_zone = 2

        # Jarak berpasangan seluruh boids sekaligus
        D = self.pos[None, :, :] - self.pos[:, None, :]
        dist = np.linalg.norm(D, axis=-1)
        see = (dist > 1e-6) & (dist < self.radius)
        cnt = see.sum(axis=1, keepdims=True)
        has = cnt > 0

        acc = np.zeros_like(self.pos)
        if self.rules_on[0]:  # 1. Cohesion
            center = (see @ self.pos) / np.maximum(cnt, 1)
            acc += 0.9 * np.where(has, self._steer_to(center - self.pos, self.vel), 0.0)
        if self.rules_on[1]:  # 2. Separation
            close = see & (dist < self.sep_radius)
            push = -(D / np.maximum(dist, 1e-9)[..., None] ** 2 * close[..., None]).sum(axis=1)
            acc += 1.6 * self._steer_to(push, self.vel)
        if self.rules_on[2]:  # 3. Alignment
            avg_v = (see @ self.vel) / np.maximum(cnt, 1)
            acc += 1.0 * np.where(has, self._steer_to(avg_v, self.vel), 0.0)

        # Pengaruh angin lembut & menghindar dari api unggun panas
        acc += np.array([wind_vec[0], 0.0, wind_vec[2]]) * 0.12
        away_fire = self.pos - np.asarray(fire_pos)
        d_fire = np.linalg.norm(away_fire, axis=1, keepdims=True)
        acc += np.where(d_fire < no_fly_zone, self._steer_to(away_fire, self.vel) * 2.2, 0.0)

        # Interaksi 2: menghindar saat kamera spline mendekat
        if predator_pos is not None:
            away_cam = self.pos - np.asarray(predator_pos)
            d_cam = np.linalg.norm(away_cam, axis=1, keepdims=True)
            acc += np.where(d_cam < 2.4, self._steer_to(away_cam, self.vel) * 3.0, 0.0)

        # Batas kotak area kemah
        low = np.array([-4.8, 0.55, -4.4])
        high = np.array([4.8, 3.40, 4.4])
        inward = (self.pos < low).astype(float) - (self.pos > high).astype(float)
        acc += inward * 2.5

        # Integrasi semi-implisit Euler
        self.vel += acc * dt
        sp = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel = self.vel / np.maximum(sp, 1e-9) * np.clip(sp, self.min_speed, self.max_speed)
        self.pos += self.vel * dt
        self.last_ms = (time.perf_counter() - t0) * 1000.0

    def polarization(self):
        u = self.vel / np.maximum(np.linalg.norm(self.vel, axis=1, keepdims=True), 1e-9)
        return float(np.linalg.norm(u.mean(axis=0)))

    @staticmethod
    def _rotate_local_vector(vector, axis, angle):
        cosine, sine = math.cos(angle), math.sin(angle)
        return (vector * cosine + np.cross(axis, vector) * sine
                + axis * np.dot(axis, vector) * (1.0 - cosine))

    def _draw_wings(self, position, forward, body_axis, body_angle, elapsed, index, wing_model):
        local_right = self._rotate_local_vector(np.array([1.0, 0.0, 0.0]), body_axis, body_angle)
        local_up = self._rotate_local_vector(np.array([0.0, 1.0, 0.0]), body_axis, body_angle)
        flap = math.radians(self.wing_flap_amplitude_deg) * math.sin(
            elapsed * self.wing_flap_frequency + index * self.wing_phase_offset
        )
        wing_angle = math.radians(self.wing_mount_angle_deg) + flap
        cosine, sine = math.cos(wing_angle), math.sin(wing_angle)

        for side in (-1.0, 1.0):
            wing_x = side * local_right * cosine + local_up * sine
            wing_y = np.cross(forward, wing_x)
            rotation = np.column_stack((wing_x, wing_y, forward))
            axis, degrees = _rotation_matrix_to_axis_angle(rotation)
            offset = self.wing_local_offset
            center = (position + side * offset[0] * local_right
                      + offset[1] * local_up + offset[2] * forward)
            rl.draw_model_ex(
                wing_model,
                rl.Vector3(float(center[0]), float(center[1]), float(center[2])),
                rl.Vector3(float(axis[0]), float(axis[1]), float(axis[2])),
                degrees,
                rl.Vector3(*[float(value) for value in self.wing_local_scale]),
                rl.Color(190, 215, 240, 255),
            )

    def draw(self, elapsed, firefly_model=None, wing_model=None):
        z_axis = np.array([0.0, 0.0, 1.0])
        for i in range(self.count):
            p = self.pos[i]
            v = self.vel[i]
            pulse = 0.5 + 0.5 * math.sin(elapsed * 5.5 + i * 1.7)
            speed = float(np.linalg.norm(v))
            forward = v / speed if speed > 1e-6 else z_axis.copy()
            axis = np.cross(z_axis, forward)
            axis_length = float(np.linalg.norm(axis))
            axis = np.array([0.0, 1.0, 0.0]) if axis_length < 1e-6 else axis / axis_length
            body_angle = math.acos(float(np.clip(forward[2], -1.0, 1.0)))
            pos_v3 = rl.Vector3(float(p[0]), float(p[1]), float(p[2]))

            if firefly_model is not None:
                rl.draw_model_ex(
                    firefly_model, pos_v3,
                    rl.Vector3(float(axis[0]), float(axis[1]), float(axis[2])),
                    math.degrees(body_angle), rl.Vector3(1.1, 1.1, 1.1), rl.WHITE
                )
            else:
                rl.draw_sphere_ex(pos_v3, 0.055 + pulse * 0.02, 4, 6, rl.Color(255, 231, 112, 255))

            if wing_model is not None:
                self._draw_wings(p, forward, axis, body_angle, elapsed, i, wing_model)

            # cahaya kunang-kunang
            rl.draw_sphere_ex(pos_v3, 0.11 + pulse * 0.04, 4, 6, rl.Color(255, 225, 95, 50))


# Pengujian Modul D
if __name__ == "__main__":
    rl.init_window(1280, 720, "Modul D Mandiri - Partikel Api & Boids 3D")
    rl.set_target_fps(60)
    fire_sys = FireSmokeSystem(fire_pos=(0.0, 0.25, 0.0))
    boids = FirefliesBoids3D(count=35)
    wing_model = rl.load_model_from_mesh(rl.gen_mesh_cube(1.0, 1.0, 1.0))
    cam = rl.Camera3D(rl.Vector3(0.0, 3.0, 7.0), rl.Vector3(0.0, 1.2, 0.0), rl.Vector3(0.0, 1.0, 0.0), 45.0, rl.CAMERA_PERSPECTIVE)
    elapsed = 0.0

    while not rl.window_should_close():
        dt = min(rl.get_frame_time(), 1.0 / 30.0)
        elapsed += dt
        for key, idx in ((rl.KEY_ONE, 0), (rl.KEY_TWO, 1), (rl.KEY_THREE, 2)):
            if rl.is_key_pressed(key):
                boids.rules_on[idx] = not boids.rules_on[idx]
        if rl.is_key_pressed(rl.KEY_EQUAL) or rl.is_key_pressed(rl.KEY_KP_ADD):
            fire_sys.intensity = min(2.0, fire_sys.intensity + 0.2)
        if rl.is_key_pressed(rl.KEY_MINUS) or rl.is_key_pressed(rl.KEY_KP_SUBTRACT):
            fire_sys.intensity = max(0.4, fire_sys.intensity - 0.2)

        wind = fire_sys.step(dt, elapsed)
        boids.step(dt, wind, fire_pos=(0.0, 0.25, 0.0))

        rl.begin_drawing()
        rl.clear_background(rl.Color(13, 20, 39, 255))
        rl.begin_mode_3d(cam)
        rl.draw_grid(12, 1.0)
        fire_sys.draw()
        boids.draw(elapsed, wing_model=wing_model)
        rl.end_mode_3d()

        rl.draw_text("MODUL D: PARTIKEL API/ASAP & BOIDS KUNANG-KUNANG 3D", 20, 20, 22, rl.GOLD)
        rl.draw_text(f"Partikel: {len(fire_sys.particles)} (Intensitas: {fire_sys.intensity:.1f}x) | "
                     f"Boids: {boids.count} | Polarisasi: {boids.polarization():.2f}", 20, 50, 18, rl.RAYWHITE)
        rl.draw_text(f"Step Partikel: {fire_sys.last_ms:.2f} ms | Step Boids: {boids.last_ms:.2f} ms", 20, 76, 18, rl.SKYBLUE)
        rl.draw_text("Kontrol: [1/2/3] Cohesion/Sep/Align  [+/-] Intensitas Api", 20, 685, 16, rl.LIGHTGRAY)
        rl.draw_fps(1180, 20)
        rl.end_drawing()

    rl.unload_model(wing_model)
    rl.close_window()
