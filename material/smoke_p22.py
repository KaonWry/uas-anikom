"""
Pertemuan 22 - Pengantar Simulasi Fluida: Pendekatan Grid-based (Eulerian)
Praktikum: grid 2D untuk menghitung pergerakan kerapatan asap sederhana.
Rujukan: Parent, R. (2012). Computer Animation: Algorithms and Techniques, Bab 8.2
         (8.2.2 persamaan CFD, 8.2.3 metode berbasis grid);
         Stam, J. (1999) "Stable Fluids", SIGGRAPH 99.

Jalankan:  pip install raylib numpy   lalu   python smoke_p22.py
Kontrol :  1 asap naik, 2 dua semburan, 3 kanvas bebas (seret mouse),
           seret kiri = tambah asap + dorong, J proyeksi on/off, V panah kecepatan,
           C pusaran (vorticity confinement) on/off, atas/bawah iterasi Jacobi,
           W tekanan awal (lama/nol), SPASI jeda, R ulang
"""
import time
import numpy as np
import pyray as rl

N = 128                     # sel interior per sisi; array berukuran (N+2) x (N+2) dengan sel batas
CELL = 5                    # piksel per sel di layar
W = H = N * CELL
DT = 0.1                    # langkah waktu (satuan grid; sel berukuran h = 1/N)
VISC = 0.0                  # viskositas (difusi kecepatan)
DIFF = 0.0                  # difusi kerapatan asap
BUOY = 0.1                  # gaya apung: asap pekat naik
FADE = 0.998               # asap memudar sedikit tiap langkah

# Indeks: d[i, j], i = kolom (x), j = baris (y, ke atas). Sel 0 dan N+1 adalah batas.
I = (slice(1, N + 1), slice(1, N + 1))

def field():
    return np.zeros((N + 2, N + 2))

# ---------- Kondisi batas ----------
def set_bnd(b, x):
    """b = 0 skalar (salin), b = 1 kecepatan-x (dibalik di dinding kiri/kanan), b = 2 kecepatan-y."""
    x[0, 1:-1] = -x[1, 1:-1] if b == 1 else x[1, 1:-1]
    x[-1, 1:-1] = -x[-2, 1:-1] if b == 1 else x[-2, 1:-1]
    x[1:-1, 0] = -x[1:-1, 1] if b == 2 else x[1:-1, 1]
    x[1:-1, -1] = -x[1:-1, -2] if b == 2 else x[1:-1, -2]
    x[0, 0] = 0.5 * (x[1, 0] + x[0, 1]);    x[0, -1] = 0.5 * (x[1, -1] + x[0, -2])
    x[-1, 0] = 0.5 * (x[-2, 0] + x[-1, 1]); x[-1, -1] = 0.5 * (x[-2, -1] + x[-1, -2])

# ---------- Pemecah linear: Jacobi ----------
def lin_solve(b, x, x0, a, c, iters):
    """Selesaikan c*x[i,j] - a*(tetangga) = x0[i,j] dengan iterasi Jacobi."""
    for _ in range(iters):
        x[I] = (x0[I] + a * (x[:-2, 1:-1] + x[2:, 1:-1] + x[1:-1, :-2] + x[1:-1, 2:])) / c
        set_bnd(b, x)

def diffuse(b, x, x0, k, dt, iters):
    a = dt * k * N * N
    lin_solve(b, x, x0, a, 1 + 4 * a, iters)      # implisit: stabil untuk k dan dt berapa pun

# ---------- Adveksi semi-Lagrangian ----------
_ii, _jj = np.meshgrid(np.arange(1, N + 1), np.arange(1, N + 1), indexing="ij")

def advect(b, d, d0, u, v, dt):
    """Untuk setiap pusat sel: telusuri mundur sepanjang kecepatan, ambil nilai lama di sana."""
    x = np.clip(_ii - dt * N * u[I], 0.5, N + 0.5)
    y = np.clip(_jj - dt * N * v[I], 0.5, N + 0.5)
    i0 = x.astype(int); j0 = y.astype(int)
    s1 = x - i0; t1 = y - j0; s0 = 1 - s1; t0 = 1 - t1
    d[I] = (s0 * (t0 * d0[i0, j0] + t1 * d0[i0, j0 + 1]) +       # interpolasi bilinear
            s1 * (t0 * d0[i0 + 1, j0] + t1 * d0[i0 + 1, j0 + 1]))
    set_bnd(b, d)

# ---------- Proyeksi: buang divergensi agar fluida tak termampatkan ----------
def project(u, v, iters, p=None):
    """p = tekanan dari langkah sebelumnya (tebakan awal); None = mulai dari nol."""
    h = 1.0 / N
    div = field()
    p = field() if p is None else p
    div[I] = -0.5 * h * (u[2:, 1:-1] - u[:-2, 1:-1] + v[1:-1, 2:] - v[1:-1, :-2])
    set_bnd(0, div)
    lin_solve(0, p, div, 1, 4, iters)              # persamaan Poisson: lap(p) = div
    u[I] -= 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1]) / h  # kurangi gradien tekanan
    v[I] -= 0.5 * (p[1:-1, 2:] - p[1:-1, :-2]) / h
    set_bnd(1, u); set_bnd(2, v)

# ---------- Pusaran (vorticity confinement, Fedkiw 2001) ----------
def confine(u, v, dt, eps=2.0):
    w = field()
    w[I] = 0.5 * N * (v[2:, 1:-1] - v[:-2, 1:-1] - u[1:-1, 2:] + u[1:-1, :-2])   # curl
    aw = np.abs(w)
    gx = 0.5 * N * (aw[2:, 1:-1] - aw[:-2, 1:-1])
    gy = 0.5 * N * (aw[1:-1, 2:] - aw[1:-1, :-2])
    mag = np.sqrt(gx * gx + gy * gy) + 1e-6
    gx /= mag; gy /= mag
    u[I] += dt * eps / N * gy * w[I]                 # dorong ke arah yang memperkuat pusaran
    v[I] -= dt * eps / N * gx * w[I]

# ---------- Satu langkah simulasi (urutan Stam) ----------
class Fluid:
    def __init__(self):
        self.u, self.v, self.d = field(), field(), field()
        self.p1, self.p2 = field(), field()           # tekanan disimpan antar langkah
        self.iters, self.projection, self.vorticity, self.warm = 40, True, False, True

    def step(self, dt=DT):
        u, v, d, it = self.u, self.v, self.d, self.iters
        v[I] += dt * BUOY * d[I]                       # 1. gaya luar: apung
        if self.vorticity:
            confine(u, v, dt)
        u0, v0 = u.copy(), v.copy()                    # 2. difusi kecepatan
        if VISC > 0:
            diffuse(1, u, u0, VISC, dt, it); diffuse(2, v, v0, VISC, dt, it)
            u0, v0 = u.copy(), v.copy()
        if self.projection:                            # 3. proyeksi (sebelum adveksi)
            project(u0, v0, it, self.p1 if self.warm else None)
        advect(1, u, u0, u0, v0, dt)                   # 4. adveksi diri kecepatan
        advect(2, v, v0, u0, v0, dt)
        if self.projection:                            # 5. proyeksi lagi
            project(u, v, it, self.p2 if self.warm else None)
        d0 = d.copy()                                  # 6. kerapatan: difusi lalu adveksi
        if DIFF > 0:
            diffuse(0, d, d0, DIFF, dt, it); d0 = d.copy()
        advect(0, d, d0, u, v, dt)
        d *= FADE

    def splat(self, cx, cy, r, amount, fu, fv):
        """Tambah asap dan dorongan di lingkaran berpusat (cx, cy) dalam satuan sel."""
        mask = (_ii - cx) ** 2 + (_jj - cy) ** 2 < r * r
        self.d[I][mask] += amount
        self.u[I][mask] += fu
        self.v[I][mask] += fv

    def inject(self, cx, cy, r, fu=None, fv=None):
        """Sumber tetap: kerapatan dijaga 1 (bisa juga kecepatan dipaksa) di dalam lingkaran."""
        mask = (_ii - cx) ** 2 + (_jj - cy) ** 2 < r * r
        self.d[I][mask] = np.maximum(self.d[I][mask], 1.0)
        if fu is not None:
            self.u[I][mask] = fu
            self.v[I][mask] = fv

def sources(f, k):
    if k == 1:
        f.inject(N / 2, 12, 8)                       # asap panas: naik karena gaya apung saja
    elif k == 2:
        f.inject(16, N / 2 + 6, 5, 0.3, 0.0)         # dua semburan berlawanan
        f.inject(N - 16, N / 2 - 6, 5, -0.3, 0.0)

# ---------- Render ----------
def density_pixels(d):
    """Kerapatan -> RGBA (abu-abu hangat), dibalik agar y ke atas di layar."""
    c = np.clip(d[I], 0, 1).T[::-1]
    img = np.empty((N, N, 4), np.uint8)
    img[..., 0] = 20 + 220 * c
    img[..., 1] = 24 + 205 * c
    img[..., 2] = 36 + 180 * c
    img[..., 3] = 255
    return np.ascontiguousarray(img)

def draw_velocity(f):
    step = 8
    for i in range(step // 2, N, step):
        for j in range(step // 2, N, step):
            u, v = f.u[i + 1, j + 1], f.v[i + 1, j + 1]
            x, y = i * CELL + CELL / 2, H - (j * CELL + CELL / 2)
            rl.draw_line_ex(rl.Vector2(x, y), rl.Vector2(x + u * 150, y - v * 150), 1.5,
                            rl.Color(242, 140, 40, 220))

def main():
    k, paused, show_v = 1, False, False
    f = Fluid()
    rl.init_window(W, H + 70, "P22 - Fluida Eulerian: asap di grid 2D")
    rl.set_target_fps(60)
    img = rl.gen_image_color(N, N, rl.BLACK)
    rl.image_format(img, rl.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8)
    tex = rl.load_texture_from_image(img)
    rl.unload_image(img)
    prev, ms = None, 0.0
    while not rl.window_should_close():
        for key, sc in ((rl.KEY_ONE, 1), (rl.KEY_TWO, 2), (rl.KEY_THREE, 3)):
            if rl.is_key_pressed(key): k = sc; f = Fluid()
        if rl.is_key_pressed(rl.KEY_R): f = Fluid()
        if rl.is_key_pressed(rl.KEY_SPACE): paused = not paused
        if rl.is_key_pressed(rl.KEY_J): f.projection = not f.projection
        if rl.is_key_pressed(rl.KEY_V): show_v = not show_v
        if rl.is_key_pressed(rl.KEY_C): f.vorticity = not f.vorticity
        if rl.is_key_pressed(rl.KEY_W): f.warm = not f.warm
        if rl.is_key_pressed(rl.KEY_UP): f.iters = min(f.iters * 2, 160)
        if rl.is_key_pressed(rl.KEY_DOWN): f.iters = max(f.iters // 2, 5)

        mx, my = rl.get_mouse_x() / CELL, (H - rl.get_mouse_y()) / CELL
        if rl.is_mouse_button_down(rl.MOUSE_BUTTON_LEFT) and 0 < mx < N and 0 < my < N:
            du, dv = (mx - prev[0], my - prev[1]) if prev else (0.0, 0.0)
            f.splat(mx, my, 4, 0.5, du * 0.05, dv * 0.05)
            prev = (mx, my)
        else:
            prev = None

        if not paused:
            t0 = time.perf_counter()
            sources(f, k)
            f.step()
            ms = 1000 * (time.perf_counter() - t0)
        pix = density_pixels(f.d)                        # numpy -> tekstur GPU
        rl.update_texture(tex, rl.ffi.cast("void *", rl.ffi.from_buffer(pix)))

        rl.begin_drawing()
        rl.clear_background(rl.Color(20, 24, 36, 255))
        rl.draw_texture_ex(tex, rl.Vector2(0, 0), 0, CELL, rl.WHITE)
        if show_v:
            draw_velocity(f)
        names = {1: "asap naik", 2: "dua semburan", 3: "kanvas bebas"}
        cfl = DT * N * max(np.abs(f.u).max(), np.abs(f.v).max())     # sel ditempuh per langkah
        rl.draw_text(f"{names[k]}   grid {N}x{N}   proyeksi: {'on' if f.projection else 'off'}   "
                     f"Jacobi: {f.iters}   pusaran: {'on' if f.vorticity else 'off'}", 12, H + 8, 16, rl.RAYWHITE)
        rl.draw_text(f"total asap {f.d[I].sum():.0f}   CFL {cfl:.1f} sel/langkah   {ms:.1f} ms   "
                     f"tekanan awal: {'lama' if f.warm else 'nol'}", 12, H + 30, 14, rl.LIGHTGRAY)
        rl.draw_text("1/2/3 adegan | seret | J proyeksi | V panah | C pusaran | atas/bawah Jacobi | W | SPASI | R",
                     12, H + 50, 12, rl.GRAY)
        rl.end_drawing()
    rl.unload_texture(tex)
    rl.close_window()

if __name__ == "__main__":
    main()
