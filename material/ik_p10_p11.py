"""
Pertemuan 10-11 - Inverse Kinematics (IK)
  P10: solusi analitis untuk lengan 2 segmen (2-Joint IK, hukum cosinus)
  P11: Cyclic Coordinate Descent (CCD) untuk rantai n segmen
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 5.3.

Jalankan:  pip install raylib   lalu   python ik_p10_p11.py
Kontrol :  gerakkan mouse = posisi target, TAB = ganti mode (Analitis / CCD),
           E = tukar konfigurasi siku (mode analitis), +/- = tambah/kurangi segmen (mode CCD)
"""
import math

# ---------- Forward kinematics (dari P9, versi bentuk tertutup) ----------
def fk(base, lengths, angles):
    """Kembalikan posisi semua sendi; elemen terakhir = end effector."""
    x, y, phi = base[0], base[1], 0.0
    pts = [(x, y)]
    for L, th in zip(lengths, angles):
        phi += th
        x += L * math.cos(phi)
        y += L * math.sin(phi)
        pts.append((x, y))
    return pts

# ---------- P10: IK analitis 2 segmen ----------
def ik_two_link(L1, L2, tx, ty, elbow_up=False):
    """Cari (theta1, theta2) agar ujung lengan 2 segmen (dasar di origin)
    mencapai (tx, ty). Target di luar jangkauan dijepit ke batas workspace.
    Kembalikan (theta1, theta2, reachable)."""
    d = math.hypot(tx, ty)
    d_min, d_max = abs(L1 - L2), L1 + L2
    reachable = d_min <= d <= d_max
    if d < 1e-9:                      # target tepat di dasar: arah bebas
        tx, ty, d = 1e-9, 0.0, 1e-9
    if not reachable:                 # jepit jarak, arah tetap ke target
        d_c = min(max(d, d_min + 1e-9), d_max - 1e-9)
        tx, ty, d = tx * d_c / d, ty * d_c / d, d_c
    # hukum cosinus untuk sudut siku
    c2 = (tx * tx + ty * ty - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c2 = max(-1.0, min(1.0, c2))
    theta2 = math.acos(c2)
    if elbow_up:
        theta2 = -theta2              # solusi kedua (cermin)
    # sudut bahu = arah ke target - sudut koreksi akibat link 2
    theta1 = math.atan2(ty, tx) - math.atan2(L2 * math.sin(theta2),
                                             L1 + L2 * math.cos(theta2))
    return theta1, theta2, reachable

# ---------- P11: Cyclic Coordinate Descent ----------
def ccd(base, lengths, angles, target, max_iter=20, tol=1e-3, limits=None):
    """Perbaiki angles (list, diubah di tempat) dengan CCD.
    Tiap iterasi menelusuri sendi dari terluar ke dalam.
    Kembalikan (jumlah_iterasi, jarak_akhir)."""
    tx, ty = target
    n = len(angles)
    for it in range(1, max_iter + 1):
        for i in range(n - 1, -1, -1):
            pts = fk(base, lengths, angles)
            px, py = pts[i]                       # pivot sendi i
            ex, ey = pts[-1]                      # end effector
            ax, ay = ex - px, ey - py             # pivot -> end effector
            bx, by = tx - px, ty - py             # pivot -> target
            dot = ax * bx + ay * by
            cross = ax * by - ay * bx
            angles[i] += math.atan2(cross, dot)   # putar agar sejajar
            angles[i] = math.atan2(math.sin(angles[i]), math.cos(angles[i]))  # wrap ke (-pi, pi]
            if limits and limits[i]:
                lo, hi = limits[i]
                angles[i] = max(lo, min(hi, angles[i]))
        ex, ey = fk(base, lengths, angles)[-1]
        dist = math.hypot(tx - ex, ty - ey)
        if dist < tol:
            return it, dist
    return max_iter, dist

# ---------- Aplikasi interaktif (raylib) ----------
ORIGIN, SCALE = (400, 330), 55

def to_screen(p):
    return (ORIGIN[0] + p[0] * SCALE, ORIGIN[1] - p[1] * SCALE)

def to_world(sx, sy):
    return ((sx - ORIGIN[0]) / SCALE, (ORIGIN[1] - sy) / SCALE)

def draw_chain(rl, pts, color):
    sp = [to_screen(p) for p in pts]
    for a, b in zip(sp, sp[1:]):
        rl.draw_line_ex(a, b, 10, color)
    for p in sp[:-1]:
        rl.draw_circle(int(p[0]), int(p[1]), 8, rl.MAROON)
    rl.draw_circle(int(sp[-1][0]), int(sp[-1][1]), 6, rl.SKYBLUE)

def main():
    import pyray as rl
    L1, L2 = 2.5, 2.0
    mode, elbow_up = "ANALITIS", False
    n_seg = 4
    angles = [0.3] * n_seg

    rl.init_window(800, 640, "P10-P11 - Inverse Kinematics")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        m = rl.get_mouse_position()
        target = to_world(m.x, m.y)
        if rl.is_key_pressed(rl.KEY_TAB):
            mode = "CCD" if mode == "ANALITIS" else "ANALITIS"
        if rl.is_key_pressed(rl.KEY_E):
            elbow_up = not elbow_up
        if rl.is_key_pressed(rl.KEY_EQUAL) and n_seg < 10:
            n_seg += 1; angles.append(0.0)
        if rl.is_key_pressed(rl.KEY_MINUS) and n_seg > 2:
            n_seg -= 1; angles.pop()

        rl.begin_drawing()
        rl.clear_background(rl.RAYWHITE)
        if mode == "ANALITIS":
            o = to_screen((0, 0))
            rl.draw_circle_lines(int(o[0]), int(o[1]), (L1 + L2) * SCALE, rl.LIGHTGRAY)
            rl.draw_circle_lines(int(o[0]), int(o[1]), abs(L1 - L2) * SCALE, rl.LIGHTGRAY)
            t1, t2, ok = ik_two_link(L1, L2, *target, elbow_up=elbow_up)
            draw_chain(rl, fk((0, 0), [L1, L2], [t1, t2]), rl.DARKGRAY)
            info = (f"theta1={math.degrees(t1):.1f}  theta2={math.degrees(t2):.1f}"
                    f"  {'' if ok else '(di luar jangkauan)'}")
            help_ = "TAB: ganti ke CCD | E: tukar siku"
        else:
            lengths = [4.5 / n_seg] * n_seg
            it, dist = ccd((0, 0), lengths, angles, target, max_iter=10)
            draw_chain(rl, fk((0, 0), lengths, angles), rl.DARKGREEN)
            info = f"{n_seg} segmen  iterasi={it}  jarak={dist:.3f}"
            help_ = "TAB: ganti ke analitis | +/-: jumlah segmen"
        tx, ty = to_screen(target)
        rl.draw_circle_lines(int(tx), int(ty), 10, rl.RED)
        rl.draw_text(f"Mode: {mode}", 20, 20, 22, rl.DARKGRAY)
        rl.draw_text(info, 20, 50, 18, rl.DARKGRAY)
        rl.draw_text(help_, 20, 610, 16, rl.GRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
