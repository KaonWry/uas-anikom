"""
Pertemuan 18 - Perilaku Kelompok (Flocking Systems / Boids Algorithm)
Praktikum: koding 3 aturan Boids (Cohesion, Separation, Alignment) pada sekawanan objek.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 7.4;
         Reynolds, C. (1987) "Flocks, Herds, and Schools: A Distributed Behavioral Model".

Jalankan:  pip install raylib numpy   lalu   python boids_p18.py
Kontrol :  1 cohesion, 2 separation, 3 alignment (on/off), N mode NumPy / loop Python,
           tahan klik kiri = pemangsa (boid kabur), atas/bawah = jumlah boid,
           V tampilkan area pandang boid 0, R acak ulang, P jeda
"""
import math
import time
import numpy as np
import pyray as rl

# ---------- Parameter ----------
W, H, SCALE = 960, 640, 100.0          # layar 9,6 m x 6,4 m
WORLD = np.array([W / SCALE, H / SCALE])
PARAMS = dict(
    radius=0.9,         # jari-jari pandang (m)
    sep_radius=0.35,    # jarak minimum yang dijaga (m)
    fov=math.radians(270),   # sudut pandang total; belakang tidak terlihat
    max_speed=2.0, min_speed=0.8, max_force=4.0,
    w_coh=1.0, w_sep=2.5, w_ali=1.0,
    margin=1.0, wall=2.0,               # tepi dunia: belok bila terlalu dekat
    flee_radius=1.6, w_flee=3.0,
)

def limit(v, m):
    """Batasi panjang vektor (baris) ke m."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > m, v * (m / np.maximum(n, 1e-9)), v)

def steer_to(desired, vel, p):
    """Reynolds: steering = kecepatan yang diinginkan - kecepatan sekarang."""
    n = np.linalg.norm(desired, axis=-1, keepdims=True)
    desired = desired / np.maximum(n, 1e-9) * p["max_speed"]
    return np.where(n > 1e-9, limit(desired - vel, p["max_force"]), 0.0)

def wall_force(P, V, p):
    """Dekat tepi: kecepatan yang diinginkan diarahkan kembali ke dalam."""
    inward = (P < p["margin"]).astype(float) - (P > WORLD - p["margin"])
    near = np.any(inward != 0, axis=1, keepdims=True)
    desired = np.where(near, V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
                       + 2.0 * inward, 0.0)
    return p["wall"] * steer_to(desired, V, p)

# ---------- Versi NumPy: semua pasangan sekaligus ----------
def neighbors(P, V, p):
    D = P[None, :, :] - P[:, None, :]              # D[i, j] = posisi j - posisi i
    dist = np.linalg.norm(D, axis=-1)
    heading = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
    cos_ang = np.einsum("ijk,ik->ij", D, heading) / np.maximum(dist, 1e-9)
    see = (dist > 0) & (dist < p["radius"]) & (cos_ang > math.cos(p["fov"] / 2))
    return D, dist, see

def rules_numpy(P, V, p, on=(True, True, True)):
    D, dist, see = neighbors(P, V, p)
    cnt = see.sum(1, keepdims=True)
    has = cnt > 0
    acc = np.zeros_like(P)
    if on[0]:   # cohesion: menuju pusat massa tetangga
        center = (see @ P) / np.maximum(cnt, 1)
        acc += p["w_coh"] * np.where(has, steer_to(center - P, V, p), 0.0)
    if on[1]:   # separation: menjauh, makin dekat makin kuat (1/d)
        close = see & (dist < p["sep_radius"])
        push = -(D / np.maximum(dist, 1e-9)[..., None] ** 2 * close[..., None]).sum(1)
        acc += p["w_sep"] * steer_to(push, V, p)
    if on[2]:   # alignment: samakan arah dengan rata-rata kecepatan tetangga
        avg_v = (see @ V) / np.maximum(cnt, 1)
        acc += p["w_ali"] * np.where(has, steer_to(avg_v, V, p), 0.0)
    return acc

# ---------- Versi loop Python: satu boid satu boid (mudah dibaca, lambat) ----------
def rules_loop(P, V, p, on=(True, True, True)):
    n = len(P)
    acc = np.zeros_like(P)
    cos_half = math.cos(p["fov"] / 2)
    for i in range(n):
        px, py, vx, vy = P[i, 0], P[i, 1], V[i, 0], V[i, 1]
        sp = math.hypot(vx, vy) or 1e-9
        cx = cy = ax = ay = sx = sy = 0.0
        k = 0
        for j in range(n):
            if j == i:
                continue
            dx, dy = P[j, 0] - px, P[j, 1] - py
            d = math.hypot(dx, dy)
            if d >= p["radius"] or d == 0 or (dx * vx + dy * vy) / (d * sp) <= cos_half:
                continue
            k += 1
            cx += P[j, 0]; cy += P[j, 1]
            ax += V[j, 0]; ay += V[j, 1]
            if d < p["sep_radius"]:
                sx -= dx / (d * d); sy -= dy / (d * d)
        vi = V[i:i + 1]
        if on[1]:
            acc[i] += p["w_sep"] * steer_to(np.array([[sx, sy]]), vi, p)[0]
        if k == 0:
            continue
        if on[0]:
            acc[i] += p["w_coh"] * steer_to(np.array([[cx / k - px, cy / k - py]]), vi, p)[0]
        if on[2]:
            acc[i] += p["w_ali"] * steer_to(np.array([[ax / k, ay / k]]), vi, p)[0]
    return acc

# ---------- Langkah simulasi ----------
def step(P, V, dt, p, on=(True, True, True), use_numpy=True, predator=None):
    acc = (rules_numpy if use_numpy else rules_loop)(P, V, p, on)
    acc += wall_force(P, V, p)
    if predator is not None:                         # kabur dari pemangsa
        away = P - predator
        d = np.linalg.norm(away, axis=1, keepdims=True)
        acc += p["w_flee"] * np.where(d < p["flee_radius"], steer_to(away, V, p), 0.0)
    V += acc * dt                                    # semi-implisit Euler (P14)
    sp = np.linalg.norm(V, axis=1, keepdims=True)
    V[:] = V / np.maximum(sp, 1e-9) * np.clip(sp, p["min_speed"], p["max_speed"])
    P += V * dt
    np.clip(P, 0, WORLD, out=P)

def spawn(n, rng):
    P = rng.uniform([0.5, 0.5], WORLD - 0.5, size=(n, 2))
    ang = rng.uniform(0, 2 * np.pi, n)
    V = np.stack([np.cos(ang), np.sin(ang)], 1) * 1.2
    return P, V

# ---------- Ukuran perilaku kelompok ----------
def polarization(V):
    """1 = semua searah, ~0 = arah acak."""
    u = V / np.linalg.norm(V, axis=1, keepdims=True)
    return float(np.linalg.norm(u.mean(0)))

def nearest_dist(P):
    d = np.linalg.norm(P[None] - P[:, None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min(1).mean())

# ---------- Render ----------
def to_screen(x, y):
    return rl.Vector2(x * SCALE, H - y * SCALE)

def draw_boid(pos, vel, color):
    u = vel / (np.linalg.norm(vel) or 1.0)
    nx, ny = -u[1], u[0]
    tip = pos + u * 0.14
    l, r = pos - u * 0.08 + np.array([nx, ny]) * 0.06, pos - u * 0.08 - np.array([nx, ny]) * 0.06
    rl.draw_triangle(to_screen(*tip), to_screen(*l), to_screen(*r), color)   # urutan CCW di layar

def heading_color(v):
    hue = (math.degrees(math.atan2(v[1], v[0])) + 360) % 360
    return rl.color_from_hsv(hue, 0.55, 0.95)

def main():
    rng = np.random.default_rng(1)
    n = 200
    P, V = spawn(n, rng)
    on, use_numpy, show_view, paused = [True, True, True], True, False, False
    rl.init_window(W, H, "P18 - Boids: cohesion, separation, alignment")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        dt = min(rl.get_frame_time(), 1 / 30)
        for key, idx in ((rl.KEY_ONE, 0), (rl.KEY_TWO, 1), (rl.KEY_THREE, 2)):
            if rl.is_key_pressed(key): on[idx] = not on[idx]
        if rl.is_key_pressed(rl.KEY_N): use_numpy = not use_numpy
        if rl.is_key_pressed(rl.KEY_V): show_view = not show_view
        if rl.is_key_pressed(rl.KEY_P): paused = not paused
        if rl.is_key_pressed(rl.KEY_UP): n = min(n * 2, 800); P, V = spawn(n, rng)
        if rl.is_key_pressed(rl.KEY_DOWN): n = max(n // 2, 25); P, V = spawn(n, rng)
        if rl.is_key_pressed(rl.KEY_R): P, V = spawn(n, rng)
        predator = None
        if rl.is_mouse_button_down(rl.MOUSE_BUTTON_LEFT):
            predator = np.array([rl.get_mouse_x() / SCALE, (H - rl.get_mouse_y()) / SCALE])

        t0 = time.perf_counter()
        if not paused:
            step(P, V, dt, PARAMS, tuple(on), use_numpy, predator)
        ms = (time.perf_counter() - t0) * 1000

        rl.begin_drawing()
        rl.clear_background(rl.Color(20, 24, 36, 255))
        if show_view:   # area pandang boid 0: kipas sudut fov, sektor belakang buta
            h, half, R = math.atan2(V[0, 1], V[0, 0]), PARAMS["fov"] / 2, PARAMS["radius"]
            angs = np.linspace(h - half, h + half, 41)
            pts = [P[0] + R * np.array([math.cos(a), math.sin(a)]) for a in angs]
            for a1, a2 in zip(pts, pts[1:]):
                rl.draw_triangle(to_screen(*P[0]), to_screen(*a1), to_screen(*a2), rl.Color(80, 120, 200, 60))
            c = to_screen(*P[0])
            rl.draw_circle_lines(int(c.x), int(c.y), PARAMS["sep_radius"] * SCALE, rl.Color(242, 140, 40, 200))
        if predator is not None:
            ps = to_screen(*predator)
            rl.draw_circle_lines(int(ps.x), int(ps.y), PARAMS["flee_radius"] * SCALE, rl.Color(190, 33, 55, 160))
            rl.draw_circle_v(ps, 8, rl.Color(190, 33, 55, 255))
        for i in range(n):
            draw_boid(P[i], V[i], rl.ORANGE if (show_view and i == 0) else heading_color(V[i]))
        names = ("cohesion", "separation", "alignment")
        rules = "  ".join(f"{k + 1}:{nm} {'on' if on[k] else 'off'}" for k, nm in enumerate(names))
        rl.draw_text(f"boid: {n}   mode: {'NumPy' if use_numpy else 'loop Python'}   update: {ms:.1f} ms",
                     20, 16, 20, rl.RAYWHITE)
        rl.draw_text(f"{rules}   polarisasi: {polarization(V):.2f}", 20, 42, 18, rl.LIGHTGRAY)
        rl.draw_text("klik kiri pemangsa | atas/bawah jumlah | N mode | V area pandang | R acak | P jeda",
                     20, H - 26, 16, rl.LIGHTGRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
