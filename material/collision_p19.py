"""
Pertemuan 19 - Deteksi Tabrakan (Collision Detection) 2D/3D Dasar
Praktikum: koding deteksi tabrakan lingkaran-lingkaran (bounding sphere) dan kotak (AABB),
           ditambah broad phase (semua pasangan, sort-and-sweep, grid) dan uji sapuan anti-tembus.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 7.4.2;
         Ericson, C. (2005). Real-Time Collision Detection, Bab 4, 5, 7.

Jalankan:  pip install raylib numpy   lalu   python collision_p19.py
Kontrol :  M ganti broad phase (semua pasangan / sweep / grid), atas/bawah jumlah objek,
           V tampilkan AABB, T adegan tembus (tunneling), kiri/kanan kecepatan peluru,
           SPASI tembakkan peluru, R acak ulang, P jeda
Catatan :  P19 hanya MENDETEKSI tabrakan. Objek saling tembus; responnya dibahas di P20.
"""
import math
import time
import numpy as np
import pyray as rl

W, H, SCALE = 960, 640, 100.0          # dunia 9,6 m x 6,4 m
WORLD = np.array([W / SCALE, H / SCALE])
CIRCLE, BOX = 0, 1

# ---------- Uji tabrakan (narrow phase) ----------
def circle_circle(p1, r1, p2, r2):
    """Dua lingkaran/bola tumpang tindih bila jarak pusat <= r1 + r2 (tanpa akar)."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    rr = r1 + r2
    return dx * dx + dy * dy <= rr * rr

def aabb_aabb(c1, h1, c2, h2):
    """Dua kotak sejajar sumbu tumpang tindih bila tumpang tindih di SETIAP sumbu."""
    return abs(c1[0] - c2[0]) <= h1[0] + h2[0] and abs(c1[1] - c2[1]) <= h1[1] + h2[1]

def circle_aabb(pc, r, cb, hb):
    """Titik terdekat pada kotak ke pusat lingkaran = clamp; lalu bandingkan dengan r."""
    qx = min(max(pc[0], cb[0] - hb[0]), cb[0] + hb[0])
    qy = min(max(pc[1], cb[1] - hb[1]), cb[1] + hb[1])
    dx, dy = pc[0] - qx, pc[1] - qy
    return dx * dx + dy * dy <= r * r

def sphere_sphere_3d(p1, r1, p2, r2):            # versi 3D: tambah sumbu z
    d = np.subtract(p2, p1)
    return float(d @ d) <= (r1 + r2) ** 2

def aabb_aabb_3d(c1, h1, c2, h2):
    return bool(np.all(np.abs(np.subtract(c1, c2)) <= np.add(h1, h2)))

# ---------- Kumpulan objek ----------
class World:
    def __init__(self, n, rng):
        self.n = n
        self.kind = rng.integers(0, 2, n)                        # 0 lingkaran, 1 kotak
        self.pos = rng.uniform([0.5, 0.5], WORLD - 0.5, (n, 2))
        ang = rng.uniform(0, 2 * np.pi, n)
        self.vel = np.stack([np.cos(ang), np.sin(ang)], 1) * rng.uniform(0.3, 1.0, (n, 1))
        size = rng.uniform(0.05, 0.15, n) * math.sqrt(200 / max(n, 1))   # makin banyak makin kecil
        self.r = size                                               # jari-jari (lingkaran)
        self.half = np.where(self.kind[:, None] == BOX,             # setengah sisi (kotak)
                             size[:, None] * rng.uniform(0.6, 1.4, (n, 2)), size[:, None])

    def move(self, dt):
        self.pos += self.vel * dt
        lo, hi = self.pos - self.half < 0, self.pos + self.half > WORLD
        self.vel[lo | hi] *= -1                                     # pantul dinding (sederhana)
        self.pos = np.clip(self.pos, self.half, WORLD - self.half)

    def narrow(self, i, j):
        ki, kj = self.kind[i], self.kind[j]
        P, R, Hf = self.pos, self.r, self.half
        if ki == CIRCLE and kj == CIRCLE:
            return circle_circle(P[i], R[i], P[j], R[j])
        if ki == BOX and kj == BOX:
            return aabb_aabb(P[i], Hf[i], P[j], Hf[j])
        if ki == CIRCLE:
            return circle_aabb(P[i], R[i], P[j], Hf[j])
        return circle_aabb(P[j], R[j], P[i], Hf[i])

# ---------- Broad phase: siapa yang PERLU diuji? ----------
def broad_all(w):
    n = w.n
    return [(i, j) for i in range(n) for j in range(i + 1, n)]

def broad_sweep(w):
    """Sort-and-sweep: urutkan menurut tepi kiri; hanya yang tumpang tindih di x yang jadi kandidat."""
    lo = w.pos[:, 0] - w.half[:, 0]
    hi = w.pos[:, 0] + w.half[:, 0]
    order = np.argsort(lo)
    active, pairs = [], []
    for i in order:
        active = [j for j in active if hi[j] >= lo[i]]   # buang yang sudah lewat
        pairs.extend((min(i, j), max(i, j)) for j in active)
        active.append(i)
    return pairs

def broad_grid(w, cell=None):
    """Grid seragam: masukkan objek ke semua sel yang disentuh AABB-nya."""
    if cell is None:
        cell = 2.0 * float(w.half.max())                  # sel >= objek terbesar
    cells = {}
    lo = np.floor((w.pos - w.half) / cell).astype(int)
    hi = np.floor((w.pos + w.half) / cell).astype(int)
    for i in range(w.n):
        for cx in range(lo[i, 0], hi[i, 0] + 1):
            for cy in range(lo[i, 1], hi[i, 1] + 1):
                cells.setdefault((cx, cy), []).append(i)
    pairs = set()
    for members in cells.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = members[a], members[b]
                pairs.add((min(i, j), max(i, j)))
    return list(pairs), cell

def detect(w, mode):
    """Kembalikan (pasangan yang bertabrakan, jumlah kandidat, ukuran sel)."""
    cell = None
    if mode == 0:
        cand = broad_all(w)
    elif mode == 1:
        cand = broad_sweep(w)
    else:
        cand, cell = broad_grid(w)
    hits = []
    P, Hf = w.pos, w.half
    for i, j in cand:
        if aabb_aabb(P[i], Hf[i], P[j], Hf[j]) and w.narrow(i, j):   # AABB dulu: murah
            hits.append((i, j))
    return hits, len(cand), cell

# ---------- Tunneling: uji diskret vs uji sapuan ----------
def segment_aabb(p0, p1, c, h):
    """Slab test: apakah segmen p0->p1 memotong kotak? Kembalikan t masuk (0..1) atau None."""
    t0, t1 = 0.0, 1.0
    for k in range(2):
        d = p1[k] - p0[k]
        lo, hi = c[k] - h[k], c[k] + h[k]
        if abs(d) < 1e-12:
            if p0[k] < lo or p0[k] > hi:
                return None
            continue
        ta, tb = (lo - p0[k]) / d, (hi - p0[k]) / d
        if ta > tb:
            ta, tb = tb, ta
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return None
    return t0

WALL_C, WALL_H = np.array([6.0, 3.2]), np.array([0.05, 1.5])     # dinding tipis 10 cm
BULLET_R = 0.05

def fly_bullet(speed, dt, swept, x0=1.0, steps=600):
    """Tembakkan peluru dari x = x0. Kembalikan True bila tabrakan terdeteksi."""
    p = np.array([x0, 3.2])
    v = np.array([speed, 0.0])
    for _ in range(steps):
        q = p + v * dt
        if swept:   # Minkowski: perbesar kotak sebesar r, uji segmen pusat peluru
            if segment_aabb(p, q, WALL_C, WALL_H + BULLET_R) is not None:
                return True
        elif circle_aabb(q, BULLET_R, WALL_C, WALL_H):
            return True
        p = q
        if p[0] > WORLD[0]:
            return False
    return False

# ---------- Render ----------
def to_screen(x, y):
    return rl.Vector2(x * SCALE, H - y * SCALE)

def draw_world(w, hit_set, show_aabb, cell):
    if cell is not None:
        c = cell * SCALE
        for gx in range(int(W / c) + 1):
            rl.draw_line(int(gx * c), 0, int(gx * c), H, rl.Color(40, 46, 64, 255))
        for gy in range(int(H / c) + 1):
            rl.draw_line(0, int(H - gy * c), W, int(H - gy * c), rl.Color(40, 46, 64, 255))
    for i in range(w.n):
        hit = i in hit_set
        col = rl.Color(230, 70, 80, 255) if hit else rl.Color(110, 170, 255, 255)
        s = to_screen(*w.pos[i])
        if w.kind[i] == CIRCLE:
            rl.draw_circle_v(s, w.r[i] * SCALE, rl.fade(col, 0.55))
            rl.draw_circle_lines(int(s.x), int(s.y), w.r[i] * SCALE, col)
        hx, hy = w.half[i] * SCALE
        rect = rl.Rectangle(s.x - hx, s.y - hy, 2 * hx, 2 * hy)
        if w.kind[i] == BOX:
            rl.draw_rectangle_rec(rect, rl.fade(col, 0.55))
            rl.draw_rectangle_lines_ex(rect, 1.5, col)
        elif show_aabb:
            rl.draw_rectangle_lines_ex(rect, 1.0, rl.Color(242, 140, 40, 200))

def main():
    rng = np.random.default_rng(3)
    n, mode, show_aabb, paused, tunnel = 200, 2, False, False, False
    w = World(n, rng)
    speed, bullets = 20.0, []            # peluru: [pos, vel, kena_diskret, kena_sapuan]
    names = ("semua pasangan", "sort-and-sweep", "grid")
    rl.init_window(W, H, "P19 - Deteksi tabrakan: lingkaran & AABB")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        dt = min(rl.get_frame_time(), 1 / 30)
        if rl.is_key_pressed(rl.KEY_M): mode = (mode + 1) % 3
        if rl.is_key_pressed(rl.KEY_V): show_aabb = not show_aabb
        if rl.is_key_pressed(rl.KEY_P): paused = not paused
        if rl.is_key_pressed(rl.KEY_T): tunnel = not tunnel; bullets = []
        if rl.is_key_pressed(rl.KEY_UP): n = min(n * 2, 1600); w = World(n, rng)
        if rl.is_key_pressed(rl.KEY_DOWN): n = max(n // 2, 25); w = World(n, rng)
        if rl.is_key_pressed(rl.KEY_R): w = World(n, rng)
        if rl.is_key_pressed(rl.KEY_RIGHT): speed = min(speed * 1.25, 200)
        if rl.is_key_pressed(rl.KEY_LEFT): speed = max(speed / 1.25, 1)
        if tunnel and rl.is_key_pressed(rl.KEY_SPACE):
            bullets.append([np.array([1.0, 3.2]), np.array([speed, 0.0]), False, False, []])

        rl.begin_drawing()
        rl.clear_background(rl.Color(20, 24, 36, 255))
        if not tunnel:
            t0 = time.perf_counter()
            if not paused:
                w.move(dt)
            hits, n_cand, cell = detect(w, mode)
            ms = (time.perf_counter() - t0) * 1000
            draw_world(w, {k for pair in hits for k in pair}, show_aabb, cell if mode == 2 else None)
            rl.draw_rectangle(0, 0, W, 68, rl.Color(20, 24, 36, 210))        # latar teks
            rl.draw_text(f"objek: {n}   broad phase: {names[mode]}   deteksi: {ms:.1f} ms", 20, 16, 20, rl.RAYWHITE)
            rl.draw_text(f"kandidat: {n_cand}   tabrakan: {len(hits)}   (semua pasangan = {n * (n - 1) // 2})",
                         20, 42, 18, rl.LIGHTGRAY)
            rl.draw_text("M broad phase | atas/bawah jumlah | V AABB lingkaran | T adegan tembus | R acak | P jeda",
                         20, H - 26, 16, rl.LIGHTGRAY)
        else:
            ws = to_screen(*(WALL_C - WALL_H * [1, -1]))
            rl.draw_rectangle_v(ws, rl.Vector2(2 * WALL_H[0] * SCALE, 2 * WALL_H[1] * SCALE), rl.LIGHTGRAY)
            for b in bullets:
                if not paused and b[0][0] < WORLD[0] + 1:
                    q = b[0] + b[1] * dt
                    if circle_aabb(q, BULLET_R, WALL_C, WALL_H): b[2] = True
                    if segment_aabb(b[0], q, WALL_C, WALL_H + BULLET_R) is not None: b[3] = True
                    b[4].append(q.copy())
                    b[0] = q
                trail = b[4][-40:]
                for p0, p1 in zip(trail, trail[1:]):         # sapuan antar frame
                    rl.draw_line_ex(to_screen(*p0), to_screen(*p1), 2, rl.Color(242, 140, 40, 70))
                for p in trail:                              # posisi diskret per frame
                    rl.draw_circle_v(to_screen(*p), BULLET_R * SCALE, rl.Color(242, 140, 40, 255))
            last = bullets[-1] if bullets else None
            step_cm = speed / 60 * 100
            rl.draw_text(f"kecepatan peluru: {speed:.1f} m/s   langkah per frame: {step_cm:.0f} cm   dinding: 10 cm",
                         20, 16, 20, rl.RAYWHITE)
            if last:
                rl.draw_text(f"uji diskret: {'KENA' if last[2] else 'tembus'}   uji sapuan: {'KENA' if last[3] else 'tembus'}",
                             20, 42, 18, rl.LIGHTGRAY)
            rl.draw_text("SPASI tembak | kiri/kanan kecepatan | T kembali", 20, H - 26, 16, rl.LIGHTGRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
