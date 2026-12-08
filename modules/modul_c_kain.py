import time

import numpy as np
import pyray as rl


class ClothTowel:
    def __init__(self, columns=11, rows=13, origin=(2.0, 2.18, -1.7)):
        self.columns = columns
        self.rows = rows
        self.width = 1.25
        self.height = 1.45
        self.origin = np.array(origin, dtype=float)
        self.n_particles = columns * rows
        self.point_mass = 1.0 / self.n_particles

        self.pos = np.zeros((self.n_particles, 3), dtype=float)
        for r in range(rows):
            for c in range(columns):
                idx = r * columns + c
                x = self.origin[0] - self.width / 2.0 + self.width * c / (columns - 1)
                y = self.origin[1] - self.height * r / (rows - 1)
                self.pos[idx] = [x, y, self.origin[2]]

        self.prev = self.pos.copy()
        self.pinned = np.zeros(self.n_particles, dtype=bool)
        for c in range(columns):
            self.pinned[c] = True  # Baris paling atas dijepit pada palang jemuran

        # Pegas struktural, geser, dan lentur dikelompokkan agar bebas konflik
        si, sj, kind, group = [], [], [], []
        def add_link(a, b, kd, g):
            si.append(a); sj.append(b); kind.append(kd); group.append(g)

        for r in range(rows):
            for c in range(columns):
                here = r * columns + c
                if c + 1 < columns:
                    add_link(here, here + 1, "struktural", 0 + c % 2)
                if r + 1 < rows:
                    add_link(here, here + columns, "struktural", 2 + r % 2)
                if c + 1 < columns and r + 1 < rows:
                    add_link(here, here + columns + 1, "geser", 4 + r % 2)
                    add_link(here + 1, here + columns, "geser", 6 + r % 2)
                if c + 2 < columns:
                    add_link(here, here + 2, "lentur", 8 + (c % 4) // 2)
                if r + 2 < rows:
                    add_link(here, here + 2 * columns, "lentur", 10 + (r % 4) // 2)

        self.si = np.array(si, dtype=int)
        self.sj = np.array(sj, dtype=int)
        self.kind = np.array(kind)
        self.group = np.array(group, dtype=int)
        self.rest = np.linalg.norm(self.pos[self.sj] - self.pos[self.si], axis=1)
        self.link_groups = []
        for g in range(12):
            mask = self.group == g
            self.link_groups.append((self.si[mask], self.sj[mask], self.rest[mask]))

        tris = []
        for r in range(rows - 1):
            for c in range(columns - 1):
                a = r * columns + c
                b = (r + 1) * columns + c
                c2 = r * columns + (c + 1)
                d = (r + 1) * columns + (c + 1)
                tris.extend([(a, b, c2), (b, d, c2)])
        self.tris = np.array(tris, dtype=int)

        self.corner_released = False
        self.last_ms = 0.0

    def toggle_corner_pin(self):
        """Kontrol interaktif: lepas atau pasang kembali pin sudut kanan atas."""
        top_right = self.columns - 1
        self.corner_released = not self.corner_released
        self.pinned[top_right] = not self.corner_released

    def step(self, dt, wind_vec, camera_pos=None, camera_vel=None, substeps=3, iters=6):
        if dt <= 0.0:
            return
        t0 = time.perf_counter()
        sub_dt = dt / substeps
        wind = np.asarray(wind_vec, dtype=float)

        for _ in range(substeps):
            vel = (self.pos - self.prev) / sub_dt
            acc = np.tile(np.array([0.0, -9.81, 0.0]), (self.n_particles, 1))

            # Gaya aerodinamis dari angin 
            p0 = self.pos[self.tris[:, 0]]
            p1 = self.pos[self.tris[:, 1]]
            p2 = self.pos[self.tris[:, 2]]
            cr = np.cross(p1 - p0, p2 - p0)
            area = 0.5 * np.linalg.norm(cr, axis=1)
            normal = cr / np.maximum(2.0 * area, 1e-9)[:, None]

            v_avg = (vel[self.tris[:, 0]] + vel[self.tris[:, 1]] + vel[self.tris[:, 2]]) / 3.0
            rel_vel = wind - v_avg
            vn = np.sum(rel_vel * normal, axis=1)
            f_tri = (3.5 * vn * area)[:, None] * normal / 3.0

            F = np.zeros_like(self.pos)
            for k in range(3):
                np.add.at(F, self.tris[:, k], f_tri)
            acc += F / self.point_mass

            # Interaksi 2: turbulensi dorongan jika kamera spline melintas dekat kain
            if camera_pos is not None and camera_vel is not None:
                diff_cam = self.pos - camera_pos
                dist_cam = np.linalg.norm(diff_cam, axis=1, keepdims=True)
                near = dist_cam < 2.2
                if np.any(near):
                    push_dir = diff_cam / np.maximum(dist_cam, 1e-6)
                    cam_speed = float(np.linalg.norm(camera_vel))
                    acc += np.where(near, push_dir * (4.0 * cam_speed * (2.2 - dist_cam)), 0.0)

            new_pos = self.pos + 0.992 * (self.pos - self.prev) + acc * (sub_dt * sub_dt)
            new_pos[self.pinned] = self.pos[self.pinned]
            self.prev = self.pos
            self.pos = new_pos

            # Relaksasi constraint jarak (Jakobsen)
            w = (~self.pinned).astype(float)
            for _ in range(iters):
                for i, j, r_len in self.link_groups:
                    d = self.pos[j] - self.pos[i]
                    L = np.linalg.norm(d, axis=1)
                    ws = np.maximum(w[i] + w[j], 1e-9)
                    corr = ((L - r_len) / np.maximum(L, 1e-9) / ws)[:, None] * d
                    self.pos[i] += corr * w[i, None]
                    self.pos[j] -= corr * w[j, None]

            # Kolisi dengan tanah
            floor_hit = (~self.pinned) & (self.pos[:, 1] < 0.06)
            self.pos[floor_hit, 1] = 0.06

        self.last_ms = (time.perf_counter() - t0) * 1000.0

    def measure_stretch(self):
        """Mengembalikan (regangan_rata_rata_%, regangan_maksimum_%)."""
        s = self.kind == "struktural"
        curr_len = np.linalg.norm(self.pos[self.sj[s]] - self.pos[self.si[s]], axis=1)
        err = np.abs(curr_len / self.rest[s] - 1.0)
        return float(np.mean(err) * 100.0), float(np.max(err) * 100.0)

    def draw(self):
        P = self.pos
        for r in range(self.rows - 1):
            for c in range(self.columns - 1):
                a = P[r * self.columns + c]
                b = P[(r + 1) * self.columns + c]
                c2 = P[r * self.columns + (c + 1)]
                d = P[(r + 1) * self.columns + (c + 1)]
                col = (
                    rl.Color(225, 190, 143, 255)
                    if (r // 3 + c // 3) % 2 == 0
                    else rl.Color(64, 116, 119, 255)
                )
                va = rl.Vector3(float(a[0]), float(a[1]), float(a[2]))
                vb = rl.Vector3(float(b[0]), float(b[1]), float(b[2]))
                vc = rl.Vector3(float(c2[0]), float(c2[1]), float(c2[2]))
                vd = rl.Vector3(float(d[0]), float(d[1]), float(d[2]))
                rl.draw_triangle_3d(va, vb, vc, col)
                rl.draw_triangle_3d(vb, vd, vc, col)
                rl.draw_triangle_3d(vc, vb, va, col)
                rl.draw_triangle_3d(vc, vd, vb, col)


# Pengujian  Modul C 
if __name__ == "__main__":
    rl.init_window(1280, 720, "Modul C Mandiri - Simulasi Kain Verlet")
    rl.set_target_fps(60)
    towel = ClothTowel(origin=(0.0, 2.2, 0.0))
    cam = rl.Camera3D(rl.Vector3(0.0, 1.8, 4.0), rl.Vector3(0.0, 1.4, 0.0), rl.Vector3(0.0, 1.0, 0.0), 45.0, rl.CAMERA_PERSPECTIVE)
    wind_on, t_sim = True, 0.0

    while not rl.window_should_close():
        dt = min(rl.get_frame_time(), 1.0 / 30.0)
        t_sim += dt
        if rl.is_key_pressed(rl.KEY_W):
            wind_on = not wind_on
        if rl.is_key_pressed(rl.KEY_P):
            towel.toggle_corner_pin()
        if rl.is_key_pressed(rl.KEY_R):
            towel = ClothTowel(origin=(0.0, 2.2, 0.0))

        wind = (1.2 + 0.8 * np.sin(t_sim * 1.5), 0.0, 1.8 + 1.2 * np.cos(t_sim)) if wind_on else (0.0, 0.0, 0.0)
        towel.step(dt, wind)
        avg_s, max_s = towel.measure_stretch()

        rl.begin_drawing()
        rl.clear_background(rl.Color(13, 20, 39, 255))
        rl.begin_mode_3d(cam)
        rl.draw_grid(10, 0.5)
        towel.draw()
        rl.end_mode_3d()

        rl.draw_text("MODUL C: SIMULASI KAIN VERLET + DISTANCE CONSTRAINTS", 20, 20, 22, rl.GOLD)
        rl.draw_text(f"Partikel: {towel.n_particles} | Constraint: {len(towel.si)} | Angin: {'ON' if wind_on else 'OFF'}", 20, 50, 18, rl.RAYWHITE)
        rl.draw_text(f"Regangan Rata-rata: {avg_s:.2f}% | Maks: {max_s:.2f}% | Step: {towel.last_ms:.2f} ms", 20, 76, 18, rl.SKYBLUE)
        rl.draw_text("Kontrol: [W] Angin  [P] Lepas/Pasang Sudut  [R] Reset", 20, 685, 16, rl.LIGHTGRAY)
        rl.draw_fps(1180, 20)
        rl.end_drawing()

    rl.close_window()