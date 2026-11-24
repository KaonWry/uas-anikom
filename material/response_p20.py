"""
Pertemuan 20 - Respon Tabrakan (Collision Response) & Transfer Momentum
Praktikum: pantulan elastis dan tidak elastis antar objek pasca tabrakan.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 7.4.2
         (impulse-based response dan penalty method).

Jalankan:  pip install raylib numpy   lalu   python response_p20.py
Kontrol :  1 tumbukan 1D, 2 biliar, 3 kotak berisi bola, E ganti koefisien restitusi,
           M metode impuls / penalti, G gravitasi on/off, F gesekan on/off, SPASI ulangi / pukul bola,
           V panah kecepatan, R ulang, P jeda
"""
import math
import time
import numpy as np
import pyray as rl

W, H, SCALE = 960, 640, 100.0          # dunia 9,6 m x 6,4 m
WORLD = np.array([W / SCALE, H / SCALE])
GRAVITY = np.array([0.0, -9.81])
RESTITUTIONS = (1.0, 0.8, 0.5, 0.0)
REST_SPEED = 0.3        # di bawah ini kontak dianggap diam: tidak dipantulkan (e = 0)
FRICTION = 0.3          # koefisien gesek Coulomb antar bola dan dengan dinding

class Balls:
    def __init__(self, pos, vel, r, m):
        self.pos = np.array(pos, float)
        self.vel = np.array(vel, float)
        self.r = np.array(r, float)
        self.m = np.array(m, float)
        self.inv_m = 1.0 / self.m
        self.n = len(self.r)

    def momentum(self):
        return (self.m[:, None] * self.vel).sum(0)

    def kinetic(self):
        return float(0.5 * (self.m * (self.vel ** 2).sum(1)).sum())

# ---------- Broad phase: grid seragam (P19) ----------
def candidate_pairs(b):
    cell = 2.0 * float(b.r.max())
    keys = np.floor(b.pos / cell).astype(int)
    grid = {}
    for i, (cx, cy) in enumerate(keys):
        grid.setdefault((cx, cy), []).append(i)
    pairs = []
    for (cx, cy), members in grid.items():
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1), (-1, 1)):   # setengah tetangga: tiap pasangan sekali
            other = grid.get((cx + dx, cy + dy))
            if other is None:
                continue
            for a in members:
                for c in other:
                    if (dx, dy) != (0, 0) or a < c:
                        pairs.append((a, c))
    return pairs

# ---------- Metode impuls ----------
def resolve_pair(b, i, j, e, rest_speed=REST_SPEED, mu=FRICTION, percent=0.8, slop=0.001):
    """Impuls sepanjang normal + koreksi posisi. Kembalikan besar impuls (0 bila tidak ada)."""
    d = b.pos[j] - b.pos[i]
    dist = math.hypot(d[0], d[1])
    pen = b.r[i] + b.r[j] - dist
    if pen <= 0 or dist == 0:
        return 0.0
    n = d / dist                                       # normal: i -> j
    w = b.inv_m[i] + b.inv_m[j]
    # 1) koreksi posisi: pisahkan sebanding massa terbalik (benda ringan bergeser lebih jauh)
    corr = max(pen - slop, 0.0) * percent / w * n
    b.pos[i] -= b.inv_m[i] * corr
    b.pos[j] += b.inv_m[j] * corr
    # 2) impuls: hanya bila saling mendekat
    v_rel = float((b.vel[j] - b.vel[i]) @ n)
    if v_rel >= 0:
        return 0.0
    if -v_rel < rest_speed:                             # kontak diam: jangan memantul
        e = 0.0
    jmag = -(1.0 + e) * v_rel / w
    b.vel[i] -= jmag * b.inv_m[i] * n
    b.vel[j] += jmag * b.inv_m[j] * n
    # 3) gesekan Coulomb: impuls tangensial, paling besar mu * impuls normal
    vt = (b.vel[j] - b.vel[i]) - float((b.vel[j] - b.vel[i]) @ n) * n
    vt_len = math.hypot(vt[0], vt[1])
    if mu > 0 and vt_len > 1e-9:
        jt = min(vt_len / w, mu * jmag)
        t = vt / vt_len
        b.vel[i] += jt * b.inv_m[i] * t
        b.vel[j] -= jt * b.inv_m[j] * t
    return jmag

def collide_impulse(b, e, iters, rest_speed=REST_SPEED, mu=FRICTION):
    pairs = candidate_pairs(b)
    total = 0.0
    for _ in range(iters):                              # beberapa putaran untuk tumpukan
        for i, j in pairs:
            total += resolve_pair(b, i, j, e, rest_speed, mu)
    return total

def walls(b, e, rest_speed=REST_SPEED, mu=FRICTION):
    lo = b.pos - b.r[:, None] < 0
    hi = b.pos + b.r[:, None] > WORLD
    for axis in (0, 1):
        v = b.vel[:, axis]
        hit = (lo[:, axis] & (v < 0)) | (hi[:, axis] & (v > 0))
        if not hit.any():
            continue
        vn = np.abs(v[hit])
        dv = np.where(vn < rest_speed, vn, (1 + e) * vn)    # kontak diam: e = 0
        b.vel[hit, axis] = np.where(vn < rest_speed, 0.0, -e * v[hit])
        tang = b.vel[hit, 1 - axis]                      # gesekan pada arah sejajar dinding
        b.vel[hit, 1 - axis] = np.sign(tang) * np.maximum(np.abs(tang) - mu * dv, 0.0)
    b.pos = np.clip(b.pos, b.r[:, None], WORLD - b.r[:, None])

# ---------- Metode penalti: pegas sementara saat tumpang tindih (P15) ----------
def penalty_acc(b, k, c):
    acc = np.zeros_like(b.pos)
    for i, j in candidate_pairs(b):
        d = b.pos[j] - b.pos[i]
        dist = math.hypot(d[0], d[1])
        pen = b.r[i] + b.r[j] - dist
        if pen <= 0 or dist == 0:
            continue
        n = d / dist
        v_rel = float((b.vel[j] - b.vel[i]) @ n)
        f = max(k * pen - c * v_rel, 0.0) * n           # Hooke + redaman, tidak menarik
        acc[i] -= f * b.inv_m[i]
        acc[j] += f * b.inv_m[j]
    return acc

# ---------- Langkah simulasi ----------
def step(b, dt, method="impuls", e=1.0, gravity=False, iters=3, k=2e4, c=0.0, rest_speed=None, mu=0.0):
    if rest_speed is None:                              # kontak diam hanya ada bila ada gaya penekan
        rest_speed = REST_SPEED if gravity else 0.0
    acc = np.tile(GRAVITY, (b.n, 1)) if gravity else np.zeros_like(b.pos)
    if method == "penalti":
        acc += penalty_acc(b, k, c)
    b.vel += acc * dt                                   # semi-implisit Euler (P14)
    b.pos += b.vel * dt
    if method == "impuls":
        collide_impulse(b, e, iters, rest_speed, mu)
    walls(b, e, rest_speed, mu)

# ---------- Adegan ----------
def scene_1d(m2=3.0, v1=2.0):
    """Bola 1 (m = 1 kg) menabrak bola 2 yang diam."""
    r2 = 0.3 * (m2 ** (1 / 3))
    return Balls([[2.0, 3.2], [5.0, 3.2]], [[v1, 0], [0, 0]], [0.3, r2], [1.0, m2])

def scene_billiard():
    r, pos = 0.12, [[2.0, 3.2]]
    for row in range(5):                                 # segitiga 15 bola
        for k in range(row + 1):
            pos.append([6.0 + row * 2 * r * 0.87, 3.2 + (k - row / 2) * 2 * r * 1.001])
    n = len(pos)
    return Balls(pos, np.zeros((n, 2)), [r] * n, [0.17] * n)

def scene_box(n=100, seed=4):
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.12, 0.25, n)
    pos = rng.uniform([0.5, 0.5], WORLD - 0.5, (n, 2))
    vel = rng.normal(0, 1.5, (n, 2))
    return Balls(pos, vel, r, 30.0 * np.pi * r ** 2)     # massa sebanding luas (1,4 - 5,9 kg)

# ---------- Render ----------
def to_screen(x, y):
    return rl.Vector2(x * SCALE, H - y * SCALE)

def draw(b, show_vel, scene):
    for i in range(b.n):
        s = to_screen(*b.pos[i])
        if scene == 2:
            col = rl.RAYWHITE if i == 0 else rl.color_from_hsv((i * 47) % 360, 0.6, 0.95)
        else:
            col = rl.color_from_hsv(210 - 170 * min(b.m[i] / max(b.m.max(), 1e-9), 1), 0.55, 0.95)
        rl.draw_circle_v(s, b.r[i] * SCALE, col)
        rl.draw_circle_lines(int(s.x), int(s.y), b.r[i] * SCALE, rl.Color(20, 24, 36, 255))
        if show_vel:
            e = to_screen(*(b.pos[i] + b.vel[i] * 0.3))
            rl.draw_line_ex(s, e, 2, rl.ORANGE)
        if scene == 1:
            rl.draw_text(f"{b.m[i]:.0f} kg", int(s.x) - 18, int(s.y) - 8, 18, rl.Color(20, 24, 36, 255))

def make(scene, m2):
    return {1: lambda: scene_1d(m2), 2: scene_billiard, 3: scene_box}[scene]()

def main():
    scene, ei, method, gravity, show_vel, paused = 1, 0, "impuls", False, True, False
    friction = False
    m2 = 3.0
    b = make(scene, m2)
    p0, k0 = b.momentum(), b.kinetic()
    rl.init_window(W, H, "P20 - Respon tabrakan: impuls & restitusi")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        dt = 1 / 60
        for key, sc in ((rl.KEY_ONE, 1), (rl.KEY_TWO, 2), (rl.KEY_THREE, 3)):
            if rl.is_key_pressed(key):
                scene, gravity = sc, sc == 3 and gravity
                b = make(scene, m2); p0, k0 = b.momentum(), b.kinetic()
        if rl.is_key_pressed(rl.KEY_E): ei = (ei + 1) % len(RESTITUTIONS)
        if rl.is_key_pressed(rl.KEY_M): method = "penalti" if method == "impuls" else "impuls"
        if rl.is_key_pressed(rl.KEY_G): gravity = not gravity
        if rl.is_key_pressed(rl.KEY_F): friction = not friction
        if rl.is_key_pressed(rl.KEY_V): show_vel = not show_vel
        if rl.is_key_pressed(rl.KEY_P): paused = not paused
        if rl.is_key_pressed(rl.KEY_UP) and scene == 1: m2 = min(m2 * 2, 16); b = make(1, m2); p0, k0 = b.momentum(), b.kinetic()
        if rl.is_key_pressed(rl.KEY_DOWN) and scene == 1: m2 = max(m2 / 2, 0.25); b = make(1, m2); p0, k0 = b.momentum(), b.kinetic()
        if rl.is_key_pressed(rl.KEY_R) or (rl.is_key_pressed(rl.KEY_SPACE) and scene != 2):
            b = make(scene, m2); p0, k0 = b.momentum(), b.kinetic()
        if rl.is_key_pressed(rl.KEY_SPACE) and scene == 2:
            b.vel[0] = [6.0, 0.03]; p0, k0 = b.momentum(), b.kinetic()
        e = RESTITUTIONS[ei]

        t0 = time.perf_counter()
        if not paused:
            sub = 2                                      # sub-langkah: kontak lebih stabil
            for _ in range(sub):
                step(b, dt / sub, method, e, gravity, mu=FRICTION if friction else 0.0)
        ms = (time.perf_counter() - t0) * 1000

        rl.begin_drawing()
        rl.clear_background(rl.Color(20, 24, 36, 255))
        if scene == 2:
            rl.draw_rectangle(0, 0, W, H, rl.Color(18, 70, 48, 255))
        draw(b, show_vel, scene)
        rl.draw_rectangle(0, 0, W, 90 if scene == 1 else 66, rl.Color(20, 24, 36, 200))   # latar teks
        p = b.momentum()
        names = {1: "tumbukan 1D", 2: "biliar", 3: "kotak berisi bola"}
        rl.draw_text(f"{names[scene]}   metode: {method}   e = {e:.1f}   gravitasi: {'on' if gravity else 'off'}   gesek: {'on' if friction else 'off'}   {ms:.1f} ms",
                     20, 16, 20, rl.RAYWHITE)
        rl.draw_text(f"momentum: ({p[0]:+.2f}, {p[1]:+.2f})  awal ({p0[0]:+.2f}, {p0[1]:+.2f})   "
                     f"energi kinetik: {b.kinetic():.2f} J  awal {k0:.2f} J", 20, 42, 18, rl.LIGHTGRAY)
        if scene == 1:
            rl.draw_text(f"v1 = {b.vel[0, 0]:+.2f} m/s   v2 = {b.vel[1, 0]:+.2f} m/s   (atas/bawah: massa bola 2)",
                         20, 66, 18, rl.LIGHTGRAY)
        rl.draw_text("1/2/3 adegan | E restitusi | M impuls/penalti | G gravitasi | F gesek | SPASI ulang/pukul | V | R | P",
                     20, H - 26, 16, rl.LIGHTGRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
