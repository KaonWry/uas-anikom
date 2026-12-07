# Diorama Perkemahan Interaktif

Diorama 3D berbasis Python, pyray/raylib, dan NumPy.

## Menjalankan

```bash
python -m venv env
env\Scripts\activate # Linux: source env/bin/activate
pip install -r requirements.txt
python main.py
```

## Modul dan interaksi

- **A — Kain/tirai:** integrasi Verlet dan proyeksi constraint jarak. Pengukuran: regangan rata-rata/maksimum dan waktu update.
- **B — Partikel api/asap:** emitter berbasis lifetime, gaya apung, hambatan udara, dan turbulensi. Pengukuran: jumlah partikel hidup dan waktu update.
- **C — Kunang-kunang:** aturan cohesion, separation, alignment, batas dunia, dan penghindaran. Pengukuran: jumlah, kecepatan rata-rata, dan waktu update.
- **Interaksi 1:** kecepatan asap dari sistem partikel menjadi tambahan aliran udara pada kain.
- **Interaksi 2:** kunang-kunang menghindari zona berbahaya melingkar di sekitar api unggun.
- Angin lingkungan menggerakkan partikel dan kawanan; `W` mengubah keadaan angin, sedangkan `C` menghubungkan/melepas angin pada kain.

## Kontrol

| Input | Aksi |
|---|---|
| `W` | Angin lingkungan on/off |
| `C` | Kopling angin ke kain on/off |
| `E` | Emisi api/asap on/off |
| `B` | Pancarkan percikan api |
| `G` | Gerakkan/jeda simulasi kawanan |
| `Space` | Jeda/lanjutkan simulasi |
| `R` | Reset simulasi |
| Panah kiri/kanan | Orbit kamera |
| Panah atas/bawah | Zoom kamera |
| `Esc` | Keluar |

## Rujukan praktikum

- `material/cloth_p16.py`: kain berbasis grid, Verlet, dan constraint jarak (P16).
- `material/particles_p17.py`: emitter, lifetime, gaya apung, hambatan, dan turbulensi (P17).
- `material/boids_p18.py`: cohesion, separation, alignment, serta steering penghindaran (P18).
