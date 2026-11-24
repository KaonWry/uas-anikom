"""
Pertemuan 9 - Forward Kinematics (FK) & Akumulasi Matriks
Praktikum: lengan robot multi-sendi digerakkan oleh sudut lokal (pose vector).
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 5.2.

Jalankan:  pip install raylib   lalu   python fk_robot_arm_p9.py
Kontrol :  1/2/3 pilih sendi, panah kiri/kanan putar sendi,
           K simpan key pose, SPASI putar animasi antar key pose, C hapus key.
"""
import math
import pyray as rl

# ---------- Matriks homogen 3x3 (dari P8) ----------
def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)]

def translate(tx, ty):
    return [[1, 0, tx], [0, 1, ty], [0, 0, 1]]

def rotate(theta):
    c, s = math.cos(theta), math.sin(theta)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]

def apply(M, x, y):
    return (M[0][0] * x + M[0][1] * y + M[0][2],
            M[1][0] * x + M[1][1] * y + M[1][2])

# ---------- Lengan robot ----------
class RobotArm:
    def __init__(self, base, lengths):
        self.base = base                       # T0: posisi dasar (koordinat dunia)
        self.lengths = list(lengths)           # panjang tiap link
        self.angles = [0.0] * len(lengths)     # pose vector: sudut lokal tiap sendi

    def forward_kinematics(self):
        """Akumulasi matriks: M_i = M_(i-1) * R(theta_i) * T(L_i)."""
        M = translate(*self.base)
        joints = [apply(M, 0, 0)]
        for L, th in zip(self.lengths, self.angles):
            M = mat_mul(M, rotate(th))         # artikulasi sendi (variabel)
            M = mat_mul(M, translate(L, 0))    # geser ke ujung link (konstan)
            joints.append(apply(M, 0, 0))
        return joints, M                       # joints[-1] = end effector

def fk_closed_form(base, lengths, angles):
    """Pemeriksa: sudut global = jumlah sudut lokal."""
    x, y, phi = base[0], base[1], 0.0
    for L, th in zip(lengths, angles):
        phi += th
        x += L * math.cos(phi)
        y += L * math.sin(phi)
    return x, y

# ---------- Interpolasi pose (keyframe) ----------
def smoothstep(t):
    return t * t * (3 - 2 * t)

def lerp_pose(p0, p1, t):
    return [a + (b - a) * t for a, b in zip(p0, p1)]

# ---------- Tampilan (y matematika ke atas, y layar ke bawah) ----------
ORIGIN = (400, 470)
SCALE = 60  # piksel per satuan

def to_screen(p):
    return (ORIGIN[0] + p[0] * SCALE, ORIGIN[1] - p[1] * SCALE)

def draw_arm(joints, selected):
    pts = [to_screen(p) for p in joints]
    for a, b in zip(pts, pts[1:]):
        rl.draw_line_ex(a, b, 12, rl.DARKGRAY)
    for i, p in enumerate(pts[:-1]):
        col = rl.ORANGE if i == selected else rl.MAROON
        rl.draw_circle(int(p[0]), int(p[1]), 9, col)
    ex, ey = pts[-1]
    rl.draw_circle(int(ex), int(ey), 7, rl.SKYBLUE)

def main():
    arm = RobotArm(base=(0, 0), lengths=[2.0, 1.5, 1.0])
    arm.angles = [math.radians(60), math.radians(-30), math.radians(-20)]
    selected, keys = 0, []
    playing, t_anim = False, 0.0
    SEG = 1.5  # detik per segmen antar key pose

    rl.init_window(800, 600, "P9 - Forward Kinematics")
    rl.set_target_fps(60)
    while not rl.window_should_close():
        dt = rl.get_frame_time()
        for k, idx in ((rl.KEY_ONE, 0), (rl.KEY_TWO, 1), (rl.KEY_THREE, 2)):
            if rl.is_key_pressed(k):
                selected = idx
        if rl.is_key_down(rl.KEY_LEFT):
            arm.angles[selected] += 1.5 * dt
        if rl.is_key_down(rl.KEY_RIGHT):
            arm.angles[selected] -= 1.5 * dt
        if rl.is_key_pressed(rl.KEY_K):
            keys.append(list(arm.angles))
        if rl.is_key_pressed(rl.KEY_C):
            keys, playing = [], False
        if rl.is_key_pressed(rl.KEY_SPACE) and len(keys) >= 2:
            playing, t_anim = not playing, 0.0

        if playing:
            t_anim += dt
            seg = int(t_anim // SEG) % (len(keys) - 1)
            u = smoothstep((t_anim % SEG) / SEG)
            arm.angles = lerp_pose(keys[seg], keys[seg + 1], u)

        joints, _ = arm.forward_kinematics()
        ex, ey = joints[-1]

        rl.begin_drawing()
        rl.clear_background(rl.RAYWHITE)
        rl.draw_line(0, ORIGIN[1], 800, ORIGIN[1], rl.LIGHTGRAY)
        draw_arm(joints, selected)
        pose = ", ".join(f"{math.degrees(a):.0f}" for a in arm.angles)
        rl.draw_text(f"Pose vector (deg): [{pose}]", 20, 20, 20, rl.DARKGRAY)
        rl.draw_text(f"End effector: ({ex:.2f}, {ey:.2f})", 20, 48, 20, rl.DARKGRAY)
        rl.draw_text(f"Sendi aktif: {selected + 1}   Key pose: {len(keys)}"
                     f"   {'PLAY' if playing else ''}", 20, 76, 18, rl.GRAY)
        rl.draw_text("1/2/3 pilih sendi | panah putar | K simpan key | SPASI play | C hapus",
                     20, 570, 16, rl.GRAY)
        rl.end_drawing()
    rl.close_window()

if __name__ == "__main__":
    main()
