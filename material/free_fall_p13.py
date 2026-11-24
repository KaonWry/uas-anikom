"""
Pertemuan 13 - Pengantar Physically-Based Animation & Hukum Newton
Praktikum: simulasi jatuh bebas dengan gaya gravitasi dan hambatan udara.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 7.1 & 7.4.1.

Tiga bola dijatuhkan bersamaan dari ketinggian yang sama:
  A = hanya gravitasi, B = + hambatan udara linear (-k v), C = + drag kuadratik (-c |v| v).
Bayangan abu-abu di jalur A adalah solusi analitis y(t) = y0 - 1/2 g t^2 (pembanding Euler).

Jalankan:  pip install raylib numpy   lalu   python free_fall_p13.py
Kontrol :  SPASI jatuhkan / ulang, P jeda, M ganti massa (1 / 5 kg),
           atas/bawah ubah k, kiri/kanan ubah c, E ganti integrator (Euler / semi-implisit)
"""
import math
import numpy as np
import pyray as rl

G = np.array([0.0, -9.81])   # percepatan gravitasi (m/s^2), y dunia ke atas
DT = 1.0 / 120.0             # langkah waktu fisika tetap (detik)
H0 = 80.0                    # ketinggian awal (m)

# ---------- Benda titik (particle) ----------
class Body:
    def __init__(self, pos, mass, drag="none", color=rl.MAROON, label=""):
        self.pos0 = np.array(pos, dtype=float)
        self.mass = mass
        self.drag = drag           # "none" | "linear" | "quadratic"
        self.color, self.label = color, label
        self.reset()

    def reset(self):
        self.pos = self.pos0.copy()
        self.vel = np.zeros(2)
        self.t = 0.0
        self.landed = False
        self.trace = []            # riwayat (t, |v|) untuk grafik

# ---------- Gaya (Hukum Newton II: a = F / m) ----------
def gravity_force(body):
    return body.mass * G                                   # F = m g

def drag_force(body, k, c):
    v = body.vel
    if body.drag == "linear":
        return -k * v                                      # viskos: F = -k v
    if body.drag == "quadratic":
        return -c * np.linalg.norm(v) * v                  # F = -c |v| v
    return np.zeros(2)

def net_force(body, k, c):
    return gravity_force(body) + drag_force(body, k, c)    # superposisi gaya

# ---------- Satu langkah integrasi ----------
def step(body, dt, k, c, method="semi"):
    if body.landed:
        return
    a = net_force(body, k, c) / body.mass
    if method == "euler":            # Euler eksplisit: posisi pakai v lama
        body.pos += body.vel * dt
        body.vel += a * dt
    else:                            # semi-implisit (symplectic) Euler: v dulu
        body.vel += a * dt
        body.pos += body.vel * dt
    body.t += dt
    if body.pos[1] <= 0.0:           # lantai: berhenti (tabrakan dibahas P19-20)
        body.pos[1], body.vel[:] = 0.0, 0.0
        body.landed = True
    body.trace.append((body.t, float(np.linalg.norm(body.vel))))

def terminal_velocity(body, k, c):
    g = abs(G[1])
    if body.drag == "linear":
        return body.mass * g / k                           # v_t = m g / k
    if body.drag == "quadratic":
        return math.sqrt(body.mass * g / c)                # v_t = sqrt(m g / c)
    return math.inf

def analytic_height(t, y0=H0):
    return max(0.0, y0 + 0.5 * G[1] * t * t)               # y = y0 - 1/2 g t^2

# ---------- Tampilan: meter -> piksel ----------
W, HGT = 960, 660
GROUND_Y, SCALE = 600, 6.5   # piksel lantai & piksel per meter

def to_screen(p):
    return int(p[0] * SCALE), int(GROUND_Y - p[1] * SCALE)

def draw_graph(bodies, x0, y0, w, h, vmax=45.0, tmax=7.0):
    rl.draw_rectangle_lines(x0, y0, w, h, rl.LIGHTGRAY)
    rl.draw_text("|v| (m/s) terhadap t (s)", x0 + 6, y0 + 6, 14, rl.GRAY)
    for b in bodies:
        pts = [(x0 + tt / tmax * w, y0 + h - min(v, vmax) / vmax * h)
               for tt, v in b.trace[::4] if tt <= tmax]
        for p, q in zip(pts, pts[1:]):
            rl.draw_line_ex(p, q, 2, b.color)

def main():
    mass, k, c = 1.0, 0.5, 0.05
    method, running, paused = "semi", False, False
    bodies = [Body((20, H0), mass, "none", rl.MAROON, "A: gravitasi"),
              Body((40, H0), mass, "linear", rl.DARKBLUE, "B: + linear"),
              Body((60, H0), mass, "quadratic", rl.DARKGREEN, "C: + kuadratik")]
    acc = 0.0                                  # akumulator waktu (fixed timestep)

    rl.init_window(W, HGT, "P13 - Jatuh bebas & hambatan udara")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        frame_dt = min(rl.get_frame_time(), 0.1)
        if rl.is_key_pressed(rl.KEY_SPACE):
            for b in bodies:
                b.reset()
            running, paused, acc = True, False, 0.0
        if rl.is_key_pressed(rl.KEY_P):
            paused = not paused
        if rl.is_key_pressed(rl.KEY_M):
            mass = 5.0 if mass == 1.0 else 1.0
            for b in bodies:
                b.mass = mass
        if rl.is_key_pressed(rl.KEY_E):
            method = "euler" if method == "semi" else "semi"
        if rl.is_key_down(rl.KEY_UP):
            k = min(k + 0.5 * frame_dt, 5.0)
        if rl.is_key_down(rl.KEY_DOWN):
            k = max(k - 0.5 * frame_dt, 0.05)
        if rl.is_key_down(rl.KEY_RIGHT):
            c = min(c + 0.05 * frame_dt, 0.5)
        if rl.is_key_down(rl.KEY_LEFT):
            c = max(c - 0.05 * frame_dt, 0.005)

        # fisika berjalan dengan dt tetap, terlepas dari FPS layar
        if running and not paused:
            acc += frame_dt
            while acc >= DT:
                for b in bodies:
                    step(b, DT, k, c, method)
                acc -= DT

        rl.begin_drawing()
        rl.clear_background(rl.RAYWHITE)
        rl.draw_line(0, GROUND_Y, W, GROUND_Y, rl.DARKGRAY)
        for y in range(0, int(H0) + 1, 10):             # penggaris ketinggian
            sy = to_screen((0, y))[1]
            rl.draw_text(f"{y} m", 4, sy - 6, 12, rl.LIGHTGRAY)
        ghost = to_screen((bodies[0].pos0[0], analytic_height(bodies[0].t)))
        rl.draw_circle_lines(ghost[0], ghost[1], 12, rl.GRAY)
        for i, b in enumerate(bodies):
            sx, sy = to_screen(b.pos)
            rl.draw_circle(sx, sy, 10, b.color)
            rl.draw_text(b.label, sx - 40, GROUND_Y + 6, 16, b.color)
            vt = terminal_velocity(b, k, c)
            vt_txt = "tak hingga" if math.isinf(vt) else f"{vt:.1f}"
            rl.draw_text(f"{b.label}  t={b.t:.2f}s  y={b.pos[1]:.1f}m  "
                         f"|v|={np.linalg.norm(b.vel):.1f}  v_t={vt_txt} m/s",
                         470, 20 + 22 * i, 14, b.color)
        rl.draw_text(f"m = {mass:.0f} kg   k = {k:.2f}   c = {c:.3f}   "
                     f"integrator = {'Euler eksplisit' if method == 'euler' else 'semi-implisit'}",
                     470, 92, 14, rl.DARKGRAY)
        err = bodies[0].pos[1] - analytic_height(bodies[0].t)
        rl.draw_text(f"galat A vs analitis: {err:+.3f} m", 470, 112, 14, rl.GRAY)
        draw_graph(bodies, 470, 140, 470, 220)
        rl.draw_text("SPASI jatuhkan | P jeda | M massa | atas/bawah k | kiri/kanan c | E integrator",
                     20, HGT - 24, 16, rl.GRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
