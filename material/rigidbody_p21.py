"""
Pertemuan 21 - Dinamika Benda Tegar (Rigid Body Dynamics) & Rotasi
Praktikum: simulasi kotak yang memantul sekaligus berputar saat mengenai lantai.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 7.4
         (7.4.1 benda jatuh bebas, 7.4.2 benda bertabrakan: impuls dengan rotasi).

Jalankan:  pip install raylib numpy   lalu   python rigidbody_p21.py
Kontrol :  1 satu kotak, 2 tongkat, 3 banyak kotak, 4 titik vs benda tegar,
           E ganti restitusi, F gesekan on/off, kiri/kanan sudut awal,
           SPASI jatuhkan ulang, klik kiri lempar kotak baru (adegan 3), R ulang, P jeda
"""
import math
import numpy as np
import pyray as rl

W, H, SCALE = 960, 640, 100.0          # dunia 9,6 m x 6,4 m
WORLD_W = W / SCALE
GROUND = 0.4                            # tinggi lantai (m)
G = 9.81
RESTITUTIONS = (0.5, 0.8, 1.0, 0.0)
MU = 0.4                                # koefisien gesek lantai
REST_SPEED = 0.2                        # di bawah ini kontak dianggap diam (e = 0)

def cross(a, b):
    """Cross product 2D: a x b = ax*by - ay*bx (skalar, arah sumbu z)."""
    return a[0] * b[1] - a[1] * b[0]

def cross_w(w, r):
    """omega x r untuk omega skalar (sumbu z): (-w*ry, w*rx)."""
    return np.array([-w * r[1], w * r[0]])

class Box:
    def __init__(self, x, y, w, h, m, angle=0.0, vel=(0.0, 0.0), omega=0.0, color=None):
        self.pos = np.array([x, y], float)          # pusat massa
        self.angle = angle                          # orientasi (rad)
        self.vel = np.array(vel, float)             # kecepatan linear
        self.omega = omega                          # kecepatan sudut (rad/s), + = berlawanan jarum jam
        self.w, self.h, self.m = w, h, m
        self.I = m * (w * w + h * h) / 12.0         # momen inersia kotak terhadap pusat
        self.color = color or rl.Color(110, 170, 255, 255)
        self.rigid = True                           # False = diperlakukan sebagai titik (tanpa rotasi)

    def R(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def corners_local(self):
        hw, hh = self.w / 2, self.h / 2
        return np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])

    def corners(self):
        return self.pos + self.corners_local() @ self.R().T

    def energy(self):
        lin = 0.5 * self.m * float(self.vel @ self.vel)
        rot = 0.5 * self.I * self.omega ** 2
        pot = self.m * G * (self.pos[1] - GROUND)
        return lin, rot, pot

# ---------- Integrasi: gerak linear dan rotasi terpisah ----------
def integrate(b, dt):
    b.vel[1] -= G * dt                              # gravitasi: tidak memberi torsi
    b.pos += b.vel * dt                             # semi-implisit Euler (P14)
    b.angle += b.omega * dt                         # tanpa torsi: omega tetap

# ---------- Respon kontak dengan rotasi ----------
def point_velocity(b, r):
    """Kecepatan sebuah titik pada benda: v + omega x r."""
    return b.vel + (cross_w(b.omega, r) if b.rigid else 0.0)

def inv_eff_mass(b, r, d):
    """1/m + (r x d)^2 / I : seberapa mudah titik r bergerak ke arah d bila diberi impuls."""
    rd = cross(r, d) if b.rigid else 0.0
    return 1.0 / b.m + rd * rd / b.I

def apply_impulse(b, J, r):
    b.vel += J / b.m                                # mengubah momentum linear
    if b.rigid:
        b.omega += cross(r, J) / b.I                # dan momentum sudut: r x J

def contact_impulse(b, p, n, e):
    """Satu titik kontak dengan benda statis: rumus impuls Parent 7.4.2 versi 2D."""
    r = p - b.pos                                   # lengan dari pusat massa ke titik kontak
    vn = float(point_velocity(b, r) @ n)
    if vn >= 0:
        return 0.0
    j = -(1.0 + e) * vn / inv_eff_mass(b, r, n)
    apply_impulse(b, j * n, r)
    return j

def solve_contacts(b, points, n, e, mu, iters=10):
    """Beberapa titik kontak sekaligus: impuls berurutan yang diakumulasi (dijepit >= 0)."""
    t = np.array([-n[1], n[0]])
    cs = []
    for p in points:
        r = p - b.pos
        vn0 = float(point_velocity(b, r) @ n)
        target = -e * vn0 if vn0 < -REST_SPEED else 0.0     # kecepatan normal yang diinginkan
        cs.append([r, target, 0.0, 0.0, inv_eff_mass(b, r, n), inv_eff_mass(b, r, t)])
    for _ in range(iters):
        for c in cs:
            r, target, jn, jt, kn, kt = c
            vn = float(point_velocity(b, r) @ n)
            new = max(jn + (target - vn) / kn, 0.0)    # total impuls tidak boleh menarik
            apply_impulse(b, (new - jn) * n, r)
            c[2] = new
            vt = float(point_velocity(b, r) @ t)       # gesekan Coulomb: |jt| <= mu * jn
            new_t = max(-mu * new, min(mu * new, jt - vt / kt))
            apply_impulse(b, (new_t - jt) * t, r)
            c[3] = new_t

PLANES = [(np.array([0.0, 1.0]), GROUND),              # lantai: n . p >= d
          (np.array([1.0, 0.0]), 0.0),                  # dinding kiri
          (np.array([-1.0, 0.0]), -WORLD_W)]            # dinding kanan

def collide(b, e, mu, iters=10):
    for n, d in PLANES:
        pts = list(b.corners())                         # titik kontak = sudut di bawah bidang
        depth = [d - float(p @ n) for p in pts]
        if max(depth) <= 0:
            continue
        b.pos += n * max(depth)                         # koreksi posisi: angkat keluar
        touching = [p + n * max(depth) for p, dep in zip(pts, depth) if dep > -0.005]
        solve_contacts(b, touching, n, e, mu, iters)

def step(b, dt, e, mu, iters=10):
    integrate(b, dt)
    collide(b, e, mu, iters)

# ---------- Adegan ----------
def scene(k, angle_deg):
    a = math.radians(angle_deg)
    if k == 1:
        return [Box(4.8, 4.5, 1.0, 0.6, 2.0, a)]
    if k == 2:
        return [Box(4.8, 4.0, 2.4, 0.15, 1.0, a, color=rl.Color(242, 140, 40, 255))]
    if k == 3:
        rng = np.random.default_rng(2)
        out = []
        for i in range(6):
            w, h = rng.uniform(0.3, 1.0, 2)
            out.append(Box(1.0 + i * 1.5, rng.uniform(3, 5.5), w, h, w * h * 4, rng.uniform(0, 3),
                           (rng.uniform(-1, 1), 0), rng.uniform(-4, 4),
                           rl.color_from_hsv(i * 55 % 360, 0.55, 0.95)))
        return out
    left = Box(3.0, 4.5, 1.0, 0.6, 2.0, a, color=rl.Color(170, 175, 190, 255))
    left.rigid = False
    return [left, Box(6.6, 4.5, 1.0, 0.6, 2.0, a)]

# ---------- Render ----------
def to_screen(p):
    return rl.Vector2(p[0] * SCALE, H - p[1] * SCALE)

def draw_box(b):
    c = b.corners()
    s = [to_screen(p) for p in c]
    rl.draw_triangle(s[0], s[1], s[2], b.color)        # urutan berlawanan jarum jam di layar
    rl.draw_triangle(s[0], s[2], s[3], b.color)
    for i in range(4):
        rl.draw_line_ex(s[i], s[(i + 1) % 4], 2, rl.Color(20, 24, 36, 255))
    rl.draw_circle_v(to_screen(b.pos), 4, rl.Color(20, 24, 36, 255))          # pusat massa
    rl.draw_line_ex(to_screen(b.pos), to_screen(c[1] * 0.5 + c[2] * 0.5), 2, rl.Color(20, 24, 36, 255))

def main():
    k, ei, friction, angle_deg, paused = 1, 0, True, 25.0, False
    boxes = scene(k, angle_deg)
    trail = []
    rl.init_window(W, H, "P21 - Benda tegar: kotak memantul dan berputar")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        dt, sub = 1 / 60, 4
        for key, sc in ((rl.KEY_ONE, 1), (rl.KEY_TWO, 2), (rl.KEY_THREE, 3), (rl.KEY_FOUR, 4)):
            if rl.is_key_pressed(key): k = sc; boxes = scene(k, angle_deg); trail = []
        if rl.is_key_pressed(rl.KEY_E): ei = (ei + 1) % len(RESTITUTIONS)
        if rl.is_key_pressed(rl.KEY_F): friction = not friction
        if rl.is_key_pressed(rl.KEY_P): paused = not paused
        if rl.is_key_pressed(rl.KEY_RIGHT): angle_deg = min(angle_deg + 5, 90)
        if rl.is_key_pressed(rl.KEY_LEFT): angle_deg = max(angle_deg - 5, 0)
        if rl.is_key_pressed(rl.KEY_SPACE) or rl.is_key_pressed(rl.KEY_R): boxes = scene(k, angle_deg); trail = []
        if k == 3 and rl.is_mouse_button_pressed(rl.MOUSE_BUTTON_LEFT):
            mx, my = rl.get_mouse_x() / SCALE, (H - rl.get_mouse_y()) / SCALE
            boxes.append(Box(mx, my, 0.6, 0.4, 1.0, 0.3, (2.0, 2.0), 6.0, rl.Color(240, 240, 240, 255)))
        e, mu = RESTITUTIONS[ei], MU if friction else 0.0
        if not paused:
            for _ in range(sub):
                for b in boxes:
                    step(b, dt / sub, e, mu)
            if k in (1, 2):
                trail.append(boxes[0].corners()[1].copy())
                trail = trail[-120:]

        rl.begin_drawing()
        rl.clear_background(rl.Color(20, 24, 36, 255))
        rl.draw_rectangle(0, int(H - GROUND * SCALE), W, int(GROUND * SCALE), rl.Color(60, 66, 84, 255))
        for p0, p1 in zip(trail, trail[1:]):
            rl.draw_line_ex(to_screen(p0), to_screen(p1), 2, rl.Color(242, 140, 40, 120))
        for b in boxes:
            draw_box(b)
        b0 = boxes[0] if k != 4 else boxes[1]
        lin, rot, pot = b0.energy()
        names = {1: "satu kotak", 2: "tongkat", 3: "banyak kotak", 4: "titik (kiri) vs benda tegar (kanan)"}
        rl.draw_text(f"{names[k]}   e = {e:.1f}   gesek: {'on' if friction else 'off'}   sudut awal: {angle_deg:.0f} deg",
                     20, 16, 20, rl.RAYWHITE)
        rl.draw_text(f"omega = {b0.omega:+.2f} rad/s   Ek linear {lin:.2f} J   Ek rotasi {rot:.2f} J   "
                     f"Ep {pot:.2f} J   total {lin + rot + pot:.2f} J", 20, 42, 18, rl.LIGHTGRAY)
        rl.draw_text("1/2/3/4 adegan | E restitusi | F gesek | kiri/kanan sudut | SPASI ulang | klik lempar (3) | P jeda",
                     20, H - 26, 16, rl.LIGHTGRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
