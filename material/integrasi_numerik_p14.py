"""
Pertemuan 14 - Numerical Integration: Euler vs Verlet vs Runge-Kutta
Praktikum: membandingkan stabilitas dan akurasi Explicit Euler, Semi-implicit Euler,
Velocity Verlet, dan RK4 pada osilator pegas tanpa redaman (energi seharusnya konstan).
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Lampiran B.8 & Bab 7.1;
         Verlet (1967); Jakobsen (2001) "Advanced Character Physics".

Jalankan:  pip install raylib numpy   lalu   python integrasi_numerik_p14.py
Kontrol :  SPASI jeda, R ulang, atas/bawah ubah dt, 1-4 tampil/sembunyikan metode
"""
import math
import numpy as np
import pyray as rl

K, M = 4 * math.pi ** 2, 1.0      # konstanta pegas & massa -> omega = 2*pi (periode 1 s)
OMEGA = math.sqrt(K / M)
X0, V0 = 1.0, 0.0                  # simpangan awal (m) & kecepatan awal (m/s)

def accel(x, v):
    """Hukum Hooke + Newton II: a = F/m = -(k/m) x. (v dipakai bila ada redaman.)"""
    return -K / M * x

def energy(x, v):
    return 0.5 * M * v * v + 0.5 * K * x * x      # kinetik + potensial pegas

def exact(t):
    return X0 * math.cos(OMEGA * t), -X0 * OMEGA * math.sin(OMEGA * t)

# ---------- Integrator: state (x, v) -> state berikutnya ----------
def euler(x, v, dt):                  # eksplisit, orde 1
    a = accel(x, v)
    return x + v * dt, v + a * dt

def semi_euler(x, v, dt):             # semi-implisit / symplectic, orde 1
    v = v + accel(x, v) * dt
    return x + v * dt, v

def velocity_verlet(x, v, dt):        # orde 2, satu evaluasi gaya baru per langkah
    a = accel(x, v)
    x_new = x + v * dt + 0.5 * a * dt * dt
    a_new = accel(x_new, v)
    return x_new, v + 0.5 * (a + a_new) * dt

def rk4(x, v, dt):                    # Runge-Kutta orde 4, empat evaluasi gaya
    def f(x, v):
        return v, accel(x, v)         # dS/dt untuk S = (x, v)
    k1x, k1v = f(x, v)
    k2x, k2v = f(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
    k3x, k3v = f(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
    k4x, k4v = f(x + dt * k3x, v + dt * k3v)
    return (x + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x),
            v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))

class PositionVerlet:
    """Verlet klasik: x_{n+1} = 2 x_n - x_{n-1} + a dt^2. Kecepatan tidak disimpan."""
    def __init__(self, x, v, dt):
        self.x, self.x_prev = x, x - v * dt + 0.5 * accel(x, v) * dt * dt
    def step(self, dt):
        v_est = (self.x - self.x_prev) / dt
        x_new = 2 * self.x - self.x_prev + accel(self.x, v_est) * dt * dt
        self.x_prev, self.x = self.x, x_new
        return self.x, (self.x - self.x_prev) / dt   # v perkiraan (beda mundur)

METHODS = [("Euler eksplisit", euler, rl.MAROON),
           ("Euler semi-implisit", semi_euler, rl.ORANGE),
           ("Velocity Verlet", velocity_verlet, rl.DARKBLUE),
           ("RK4", rk4, rl.DARKGREEN)]

def run(step, dt, t_end):
    """Jalankan satu integrator; kembalikan list (t, x, v)."""
    x, v, out = X0, V0, [(0.0, X0, V0)]
    for n in range(1, int(round(t_end / dt)) + 1):
        x, v = step(x, v, dt)
        out.append((n * dt, x, v))
    return out

# ---------- Tampilan ----------
W, H = 1000, 640

class Sim:
    def __init__(self, dt):
        self.dt, self.t, self.acc = dt, 0.0, 0.0
        self.states = [(X0, V0) for _ in METHODS]
        self.hist = [[] for _ in METHODS]     # riwayat (t, E/E0, x, v)

    def advance(self, real_dt):
        self.acc += real_dt
        while self.acc >= self.dt:
            self.t += self.dt
            for i, (_, step, _) in enumerate(METHODS):
                x, v = step(*self.states[i], self.dt)
                if abs(x) > 1e6:                  # sudah meledak: bekukan
                    x, v = self.states[i]
                self.states[i] = (x, v)
                self.hist[i].append((self.t, energy(x, v) / energy(X0, V0), x, v))
            self.acc -= self.dt

def draw_spring(x0, y, x1, color):
    n, pts = 12, []
    for i in range(n + 1):
        px = x0 + (x1 - x0) * i / n
        py = y + (0 if i in (0, n) else (10 if i % 2 else -10))
        pts.append((px, py))
    for a, b in zip(pts, pts[1:]):
        rl.draw_line_ex(a, b, 2, color)

def main():
    dt = 0.02
    sim, paused = Sim(dt), False
    show = [True] * len(METHODS)
    rl.init_window(W, H, "P14 - Euler vs Verlet vs RK4")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        if rl.is_key_pressed(rl.KEY_SPACE):
            paused = not paused
        if rl.is_key_pressed(rl.KEY_UP):
            dt = min(dt * 1.25, 0.4); sim = Sim(dt)
        if rl.is_key_pressed(rl.KEY_DOWN):
            dt = max(dt / 1.25, 0.002); sim = Sim(dt)
        if rl.is_key_pressed(rl.KEY_R):
            sim = Sim(dt)
        for i, key in enumerate((rl.KEY_ONE, rl.KEY_TWO, rl.KEY_THREE, rl.KEY_FOUR)):
            if rl.is_key_pressed(key):
                show[i] = not show[i]
        if not paused:
            sim.advance(min(rl.get_frame_time(), 0.1))

        rl.begin_drawing()
        rl.clear_background(rl.RAYWHITE)
        rl.draw_text(f"dt = {dt:.4f} s   omega*dt = {OMEGA * dt:.3f}   t = {sim.t:.2f} s",
                     20, 16, 20, rl.DARKGRAY)
        # 1) pegas: satu baris per metode, dinding di x = 60, rest di x = 260
        for i, (name, _, col) in enumerate(METHODS):
            y = 80 + i * 60
            x, v = sim.states[i]
            px = 260 + max(-3.0, min(3.0, x)) * 60
            rl.draw_rectangle(50, y - 20, 10, 40, rl.GRAY)
            draw_spring(60, y, px - 14, col if show[i] else rl.LIGHTGRAY)
            rl.draw_rectangle(int(px - 14), y - 14, 28, 28, col if show[i] else rl.LIGHTGRAY)
            e = energy(x, v) / energy(X0, V0)
            rl.draw_text(f"{i + 1}. {name}   E/E0 = {e:.3f}", 470, y - 8, 18, col)
        ex, _ = exact(sim.t)
        rl.draw_circle_lines(int(260 + ex * 60), 20 + 4 * 60 + 20, 6, rl.GRAY)
        rl.draw_text("o = solusi eksak", 300, 305, 14, rl.GRAY)
        # 2) energi relatif terhadap waktu
        gx, gy, gw, gh = 20, 340, 560, 260
        rl.draw_rectangle_lines(gx, gy, gw, gh, rl.LIGHTGRAY)
        rl.draw_text("E / E0 terhadap t (0..10 s, sumbu 0..3)", gx + 6, gy + 6, 14, rl.GRAY)
        y1 = gy + gh - gh / 3
        rl.draw_line(gx, int(y1), gx + gw, int(y1), rl.LIGHTGRAY)
        for i, (_, _, col) in enumerate(METHODS):
            if not show[i]:
                continue
            pts = [(gx + t / 10 * gw, gy + gh - min(e, 3) / 3 * gh)
                   for t, e, _, _ in sim.hist[i][::2] if t <= 10]
            for p, q in zip(pts, pts[1:]):
                rl.draw_line_ex(p, q, 2, col)
        # 3) ruang fase (x, v / omega): lingkaran = energi kekal
        cx, cy, r = 790, 470, 70
        rl.draw_text("Ruang fase (x, v/omega)", cx - 95, gy + 6, 14, rl.GRAY)
        rl.draw_circle_lines(cx, cy, r, rl.LIGHTGRAY)
        for i, (_, _, col) in enumerate(METHODS):
            if not show[i]:
                continue
            pts = [(cx + x * r, cy - v / OMEGA * r) for _, _, x, v in sim.hist[i][-300:]]
            for p, q in zip(pts, pts[1:]):
                if max(abs(p[0] - cx), abs(q[0] - cx)) < 190 and \
                        max(abs(p[1] - cy), abs(q[1] - cy)) < 125:
                    rl.draw_line_ex(p, q, 1.5, col)
        rl.draw_text("SPASI jeda | R ulang | atas/bawah dt | 1-4 tampil metode",
                     20, H - 26, 16, rl.GRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    # uji angka (sama dengan tabel di slide): galat posisi maksimum pada 0 <= t <= 1 s
    for dt in (0.04, 0.02, 0.01):
        row = []
        for name, step, _ in METHODS:
            err = max(abs(x - exact(t)[0]) for t, x, v in run(step, dt, 1.0))
            row.append(f"{name}: {err:.2e}")
        print(f"dt={dt}:", " | ".join(row))
    main()
