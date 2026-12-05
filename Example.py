import math
import os
import random
import struct

import pyray as rl

# ============================================================
# COZY NIGHT CAMPSITE
# Textured 3D diorama made with Python + Raylib (pyray)
# Textures are generated automatically in ./assets on startup.
# ============================================================

WIDTH = 1280
HEIGHT = 800

# Colors
NIGHT = rl.Color(12, 18, 38, 255)
PLATFORM = rl.Color(48, 37, 31, 255)

TENT_DARK = rl.Color(57, 39, 30, 255)
WOOD = rl.Color(126, 82, 49, 255)
BARK = rl.Color(92, 59, 37, 255)

LEAF_DARK = rl.Color(30, 73, 48, 255)
LEAF_LIGHT = rl.Color(52, 105, 67, 255)

STONE_COLOR = rl.Color(114, 117, 118, 255)

FIRE_ORANGE = rl.Color(255, 104, 24, 255)
FIRE_YELLOW = rl.Color(255, 190, 54, 255)
FIRE_CORE = rl.Color(255, 232, 164, 255)

MOON_COLOR = rl.Color(255, 238, 190, 255)
STAR_COLOR = rl.Color(255, 250, 224, 255)

WHITE = rl.RAYWHITE

# Newer Raylib names this map ALBEDO; older versions also expose DIFFUSE.
ALBEDO_MAP = getattr(rl, "MATERIAL_MAP_ALBEDO", 0)


def vec(x, y, z):
    """Create a Vector3. Keep all world positions 3-dimensional."""
    return rl.Vector3(float(x), float(y), float(z))


# 1. PROCEDURAL TEXTURE GENERATION (BMP, no extra libraries)

def save_bmp(path, width, height, pixel_function):
    """Save a 24-bit BMP image from an RGB pixel callback."""
    row_padding = (4 - (width * 3) % 4) % 4
    pixel_data = bytearray()

    for y in range(height - 1, -1, -1):
        row = bytearray()
        for x in range(width):
            r, g, b = pixel_function(x, y)
            row.extend((b, g, r))  # BMP stores pixels as BGR
        row.extend(b"\x00" * row_padding)
        pixel_data.extend(row)

    file_size = 54 + len(pixel_data)
    file_header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
    dib_header = struct.pack(
        "<IIIHHIIIIII",
        40, width, height, 1, 24, 0, len(pixel_data),
        2835, 2835, 0, 0
    )

    with open(path, "wb") as file:
        file.write(file_header)
        file.write(dib_header)
        file.write(pixel_data)


def generate_textures():
    """Generate small seamless-looking stylized textures in ./assets."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    asset_dir = os.path.join(base_dir, "assets")
    os.makedirs(asset_dir, exist_ok=True)

    size = 256

    # Grass: mottled dark green with occasional lighter blades.
    rng = random.Random(10)

    def grass_pixel(x, y):
        noise = rng.randint(-17, 17)
        blade = 18 if ((x * 13 + y * 29) % 97) < 5 else 0
        moss = 9 if ((x // 12 + y // 9) % 7 == 0) else 0
        r = 34 + noise // 3 + moss // 2
        g = 76 + noise + blade + moss
        b = 39 + noise // 4
        return tuple(max(0, min(255, c)) for c in (r, g, b))

    save_bmp(os.path.join(asset_dir, "grass.bmp"), size, size, grass_pixel)

    # Canvas: warm tan fabric with subtle woven crosshatch.
    rng = random.Random(20)

    def canvas_pixel(x, y):
        noise = rng.randint(-7, 7)
        weave = 9 if x % 8 == 0 else 0
        weave += 7 if y % 8 == 0 else 0
        shade = noise + weave
        return (
            max(0, min(255, 184 + shade)),
            max(0, min(255, 145 + shade)),
            max(0, min(255, 99 + shade)),
        )

    save_bmp(os.path.join(asset_dir, "canvas.bmp"), size, size, canvas_pixel)

    # Wood: long wavy grain lines.
    rng = random.Random(30)

    def wood_pixel(x, y):
        noise = rng.randint(-9, 9)
        grain = int(13 * math.sin(y * 0.16 + math.sin(x * 0.035) * 2.2))
        knots = -17 if ((x - 128) ** 2 / 150 + (y - 83) ** 2 / 18) < 1 else 0
        shade = noise + grain + knots
        return (
            max(0, min(255, 126 + shade)),
            max(0, min(255, 83 + shade)),
            max(0, min(255, 48 + shade)),
        )

    save_bmp(os.path.join(asset_dir, "wood.bmp"), size, size, wood_pixel)

    # Stone: irregular gray speckles.
    rng = random.Random(40)

    def stone_pixel(x, y):
        noise = rng.randint(-25, 25)
        crack = -22 if (x + 2 * y) % 83 < 2 else 0
        shade = 117 + noise + crack
        return (
            max(0, min(255, shade - 5)),
            max(0, min(255, shade)),
            max(0, min(255, shade + 4)),
        )

    save_bmp(os.path.join(asset_dir, "stone.bmp"), size, size, stone_pixel)

    # Pine needles: mottled forest green.
    rng = random.Random(50)

    def leaves_pixel(x, y):
        noise = rng.randint(-21, 21)
        fleck = 12 if ((x * 7 + y * 11) % 59) < 4 else 0
        return (
            max(0, min(255, 28 + noise // 3)),
            max(0, min(255, 79 + noise + fleck)),
            max(0, min(255, 43 + noise // 2)),
        )

    save_bmp(os.path.join(asset_dir, "leaves.bmp"), size, size, leaves_pixel)

    return asset_dir


# 2. LOAD TEXTURES AND CREATE TEXTURED MODELS

def load_textures(asset_dir):
    textures = {}
    for name in ("grass", "canvas", "wood", "stone", "leaves"):
        path = os.path.join(asset_dir, name + ".bmp")
        texture = rl.load_texture(path)
        if texture.id == 0:
            raise RuntimeError("Texture gagal dimuat: " + path)
        textures[name] = texture
    return textures


def make_textured_model(mesh, texture):
    model = rl.load_model_from_mesh(mesh)
    rl.set_material_texture(model.materials[0], ALBEDO_MAP, texture)
    return model


def create_models(textures):
    """Build reusable meshes once instead of recreating them every frame."""
    return {
        "ground": make_textured_model(
            rl.gen_mesh_plane(18.0, 18.0, 16, 16), textures["grass"]
        ),
        "canvas_cube": make_textured_model(
            rl.gen_mesh_cube(1.0, 1.0, 1.0), textures["canvas"]
        ),
        "wood_cube": make_textured_model(
            rl.gen_mesh_cube(1.0, 1.0, 1.0), textures["wood"]
        ),
        "wood_cylinder": make_textured_model(
            rl.gen_mesh_cylinder(1.0, 1.0, 12), textures["wood"]
        ),
        "bark_cylinder": make_textured_model(
            rl.gen_mesh_cylinder(1.0, 1.0, 10), textures["wood"]
        ),
        "leaf_cone": make_textured_model(
            rl.gen_mesh_cone(1.0, 1.5, 8), textures["leaves"]
        ),
        "stone_sphere": make_textured_model(
            rl.gen_mesh_sphere(1.0, 10, 10), textures["stone"]
        ),
    }


# 3. SCENE OBJECTS

def draw_tree(models, x, z, scale=1.0):
    # Textured trunk.
    rl.draw_model_ex(
        models["bark_cylinder"],
        vec(x, 0.55 * scale, z),
        vec(0, 1, 0), 0,
        vec(0.14 * scale, 1.1 * scale, 0.14 * scale),
        WHITE,
    )

    # Three overlapping cone layers create a stylized pine tree.
    tiers = [
        (1.15, 0.92, 0.95),
        (1.85, 0.72, 0.85),
        (2.45, 0.52, 0.72),
    ]

    for center_y, radius, vertical_scale in tiers:
        rl.draw_model_ex(
            models["leaf_cone"],
            vec(x, center_y * scale, z),
            vec(0, 1, 0), 0,
            vec(radius * scale, vertical_scale * scale, radius * scale),
            WHITE,
        )


def draw_tent(models):
    fabric = models["canvas_cube"]

    # A-frame roof panels: two textured sloping surfaces.
    # The panels meet at the ridge around (-1, 2, -0.25).
    rl.draw_model_ex(
        fabric,
        vec(-1.5, 1.025, -0.25),
        vec(0, 0, 1), 63.0,
        vec(2.24, 0.10, 2.5),
        WHITE,
    )

    rl.draw_model_ex(
        fabric,
        vec(-0.5, 1.025, -0.25),
        vec(0, 0, 1), -63.0,
        vec(2.24, 0.10, 2.5),
        WHITE,
    )

    # Front and rear gable panels, built from short horizontal fabric strips.
    # This avoids using a 3D triangle function that pyray does not expose.
    for front_z in (-1.51, 1.01):
        for row in range(8):
            y = 0.14 + row * 0.235
            half_width = max(0.10, 0.98 * (1.0 - y / 2.0))
            rl.draw_model_ex(
                fabric,
                vec(-1.0, y, front_z),
                vec(0, 1, 0), 0,
                vec(half_width * 2.0, 0.24, 0.055),
                WHITE,
            )

    # Dark entrance flap over the front gable.
    rl.draw_cube(
        vec(-1.0, 0.49, 1.065),
        0.72, 0.82, 0.025,
        TENT_DARK,
    )

    # Front A-frame supports.
    rl.draw_cylinder_ex(
        vec(-2.0, 0.05, 1.02), vec(-1.0, 2.0, 1.02),
        0.035, 0.035, 7, WOOD,
    )
    rl.draw_cylinder_ex(
        vec(0.0, 0.05, 1.02), vec(-1.0, 2.0, 1.02),
        0.035, 0.035, 7, WOOD,
    )

    # Rear supports and ridge pole.
    rl.draw_cylinder_ex(
        vec(-2.0, 0.05, -1.52), vec(-1.0, 2.0, -1.52),
        0.035, 0.035, 7, WOOD,
    )
    rl.draw_cylinder_ex(
        vec(0.0, 0.05, -1.52), vec(-1.0, 2.0, -1.52),
        0.035, 0.035, 7, WOOD,
    )
    rl.draw_cylinder_ex(
        vec(-1.0, 2.0, -1.5), vec(-1.0, 2.0, 1.0),
        0.045, 0.045, 8, WOOD,
    )

    # A small sleeping mat visible near the entrance.
    rl.draw_cube(
        vec(-1.0, 0.12, -0.55),
        0.85, 0.12, 1.0,
        rl.Color(78, 112, 112, 255),
    )


def draw_log(models, x, z, rotation=90.0):
    # A textured cylinder laid horizontally.
    rl.draw_model_ex(
        models["wood_cylinder"],
        vec(x, 0.28, z),
        vec(0, 0, 1), rotation,
        vec(0.18, 1.15, 0.18),
        WHITE,
    )


def draw_stone(models, x, y, z, sx=0.17, sy=0.13, sz=0.16):
    rl.draw_model_ex(
        models["stone_sphere"],
        vec(x, y, z),
        vec(0, 1, 0), 0,
        vec(sx, sy, sz),
        WHITE,
    )


def draw_campfire(models):
    t = rl.get_time()
    flicker = 1.0 + 0.12 * math.sin(t * 8.0) + 0.05 * math.sin(t * 13.0)

    # Two crossed firewood pieces.
    rl.draw_model_ex(
        models["wood_cylinder"],
        vec(1.0, 0.17, 0.0),
        vec(0, 0, 1), 90.0,
        vec(0.12, 0.95, 0.12),
        WHITE,
    )
    rl.draw_model_ex(
        models["wood_cylinder"],
        vec(1.0, 0.19, 0.0),
        vec(1, 0, 0), 90.0,
        vec(0.12, 0.95, 0.12),
        WHITE,
    )

    # Circular ring of textured stones.
    for i in range(10):
        angle = i * (2.0 * math.pi / 10.0)
        x = 1.0 + math.cos(angle) * 0.83
        z = math.sin(angle) * 0.83
        draw_stone(models, x, 0.14, z, 0.17, 0.12, 0.17)

    # Layered animated flame.
    rl.draw_sphere(vec(1.0, 0.60, 0.0), 0.42 * flicker, FIRE_ORANGE)
    rl.draw_sphere(vec(1.0, 0.80, 0.0), 0.27 * flicker, FIRE_YELLOW)
    rl.draw_sphere(vec(1.0, 0.55, 0.0), 0.14, FIRE_CORE)

    # Tiny floating embers.
    for i in range(4):
        phase = t * 1.7 + i * 1.55
        rise = (phase % 2.0) * 0.42
        ember_x = 1.0 + math.sin(phase * 1.4) * 0.20
        ember_z = math.cos(phase * 1.2) * 0.16
        rl.draw_sphere(
            vec(ember_x, 1.0 + rise, ember_z),
            0.035,
            FIRE_YELLOW,
        )

    # Soft-looking smoke puffs; alpha makes them translucent where supported.
    for i in range(3):
        phase = (t * 0.55 + i * 0.7) % 1.8
        smoke_x = 1.0 + math.sin(t + i) * 0.10
        smoke_y = 1.15 + phase
        smoke_z = math.cos(t * 0.8 + i) * 0.08
        alpha = max(25, 105 - int(phase * 35))
        rl.draw_sphere(
            vec(smoke_x, smoke_y, smoke_z),
            0.07 + phase * 0.035,
            rl.Color(155, 160, 169, alpha),
        )


def draw_lantern(x, z):
    """Small warm lantern beside the tent."""
    bronze = rl.Color(92, 73, 48, 255)
    glass = rl.Color(255, 195, 89, 255)

    rl.draw_cube(vec(x, 0.12, z), 0.34, 0.12, 0.30, bronze)
    rl.draw_cube(vec(x, 0.48, z), 0.24, 0.55, 0.22, glass)
    rl.draw_cube(vec(x, 0.79, z), 0.34, 0.10, 0.30, bronze)
    rl.draw_cylinder_ex(
        vec(x, 0.82, z), vec(x, 1.03, z),
        0.025, 0.025, 8, bronze,
    )
    rl.draw_sphere(vec(x, 0.49, z), 0.10, FIRE_YELLOW)


def draw_moon_and_stars():
    # Moon.
    rl.draw_sphere(vec(5.2, 8.0, -6.0), 0.82, MOON_COLOR)

    # A few subtle crater marks on the visible side.
    crater = rl.Color(224, 207, 166, 255)
    rl.draw_sphere(vec(4.92, 8.20, -5.30), 0.12, crater)
    rl.draw_sphere(vec(5.43, 7.83, -5.31), 0.09, crater)
    rl.draw_sphere(vec(5.35, 8.30, -5.33), 0.06, crater)

    stars = [
        (-8, 7, -5), (-6, 9, -7), (-4, 8, -6), (-2, 10, -8),
        (0, 8, -7), (2, 10, -8), (4, 9, -7), (7, 8, -6),
        (8, 10, -8), (-7, 11, -8), (1, 6, -9), (-3, 6, -8),
        (6, 11, -9), (9, 7, -9), (-9, 9, -8), (3, 6, -5),
    ]

    for i, (x, y, z) in enumerate(stars):
        pulse = 0.055 + 0.018 * (0.5 + 0.5 * math.sin(rl.get_time() * 2.0 + i))
        rl.draw_sphere(vec(x, y, z), pulse, STAR_COLOR)


def create_grass_tufts():
    """Return fixed random positions for small grass details."""
    rng = random.Random(1234)
    tufts = []
    attempts = 0

    while len(tufts) < 105 and attempts < 500:
        attempts += 1
        x = rng.uniform(-8.0, 8.0)
        z = rng.uniform(-8.0, 8.0)

        # Leave the tent, fire and seating areas reasonably clear.
        near_tent = -2.4 < x < 0.4 and -2.0 < z < 1.5
        near_fire = (x - 1.0) ** 2 + z ** 2 < 2.0
        if near_tent or near_fire:
            continue

        tufts.append((x, z, rng.uniform(0.7, 1.25)))

    return tufts


def draw_grass_tufts(tufts):
    colors = [
        rl.Color(68, 111, 68, 255),
        rl.Color(79, 123, 73, 255),
        rl.Color(48, 91, 58, 255),
    ]

    for i, (x, z, scale) in enumerate(tufts):
        color = colors[i % len(colors)]
        for j in range(3):
            dx = (j - 1) * 0.055 * scale
            top = 0.20 * scale + (0.035 * j)
            rl.draw_cylinder_ex(
                vec(x + dx, 0.035, z),
                vec(x + dx + 0.025 * (j - 1), top, z + 0.015 * j),
                0.018, 0.004, 5, color,
            )


def draw_path_stones(models):
    """A short stepping-stone path leading toward the campsite."""
    path = [
        (1.8, 2.4), (1.55, 3.05), (1.9, 3.75),
        (1.45, 4.45), (1.7, 5.15),
    ]
    for i, (x, z) in enumerate(path):
        draw_stone(
            models, x, 0.055, z,
            0.25 if i % 2 == 0 else 0.20,
            0.055,
            0.19,
        )


# 4. MAIN PROGRAM

def main():
    rl.init_window(WIDTH, HEIGHT, "Cozy Night Campsite")
    rl.set_target_fps(60)

    textures = {}
    models = {}

    try:
        print("Generating campsite textures...")
        asset_dir = generate_textures()

        print("Loading textures and creating 3D models...")
        textures = load_textures(asset_dir)
        models = create_models(textures)
        grass_tufts = create_grass_tufts()

        # Camera controls use arrow keys for orbit/zoom and W/S for height.
        angle = 0.78
        camera_height = 7.0
        camera_distance = 16.0
        camera_target = vec(0.0, 0.75, 0.0)

        camera = rl.Camera3D(
            vec(10.0, camera_height, 12.0),
            camera_target,
            vec(0.0, 1.0, 0.0),
            45.0,
            rl.CAMERA_PERSPECTIVE,
        )

        while not rl.window_should_close():
            # CAMERA 
            if rl.is_key_down(rl.KEY_LEFT):
                angle -= 0.022
            if rl.is_key_down(rl.KEY_RIGHT):
                angle += 0.022
            if rl.is_key_down(rl.KEY_UP):
                camera_distance = max(8.5, camera_distance - 0.12)
            if rl.is_key_down(rl.KEY_DOWN):
                camera_distance = min(25.0, camera_distance + 0.12)
            if rl.is_key_down(rl.KEY_W):
                camera_height = min(13.0, camera_height + 0.08)
            if rl.is_key_down(rl.KEY_S):
                camera_height = max(3.0, camera_height - 0.08)

            camera.position = vec(
                math.sin(angle) * camera_distance,
                camera_height,
                math.cos(angle) * camera_distance,
            )

            # DRAW 
            rl.begin_drawing()
            rl.clear_background(NIGHT)
            rl.begin_mode_3d(camera)

            # Wooden-looking diorama base (dark color) and textured grass top.
            rl.draw_cube(
                vec(0.0, -0.22, 0.0),
                18.0, 0.45, 18.0,
                PLATFORM,
            )
            rl.draw_model(
                models["ground"],
                vec(0.0, 0.012, 0.0),
                1.0,
                WHITE,
            )

            # Trees around the campsite.
            draw_tree(models, -6.2, -5.6, 1.35)
            draw_tree(models, -5.5, 4.8, 1.18)
            draw_tree(models, 5.8, -5.5, 1.40)
            draw_tree(models, 6.4, 4.2, 1.22)
            draw_tree(models, -7.2, 0.1, 1.05)
            draw_tree(models, 7.1, -1.0, 1.10)
            draw_tree(models, -3.8, -7.0, 0.95)
            draw_tree(models, 3.8, 6.8, 1.00)

            # Ground details and stepping-stone path.
            draw_grass_tufts(grass_tufts)
            draw_path_stones(models)

            # Main campsite objects.
            draw_tent(models)
            draw_campfire(models)

            # Wooden log seats around the fire.
            draw_log(models, 2.65, 1.25, 90.0)
            draw_log(models, -0.45, 2.45, 90.0)
            draw_log(models, 2.65, -1.15, 90.0)

            # Lantern and night sky.
            draw_lantern(-2.65, 1.45)
            draw_moon_and_stars()

            rl.end_mode_3d()

            # 2D UI 
            rl.draw_text(
                "COZY NIGHT CAMPSITE",
                30, 24, 30,
                rl.Color(255, 220, 170, 255),
            )
            rl.draw_text("LEFT / RIGHT : Rotate camera", 30, 68, 18, WHITE)
            rl.draw_text("UP / DOWN : Zoom in / out", 30, 94, 18, WHITE)
            rl.draw_text("W / S : Camera height", 30, 120, 18, WHITE)
            rl.draw_text("ESC : Exit", 30, 146, 18, WHITE)
            rl.draw_fps(WIDTH - 100, 24)

            rl.end_drawing()

    finally:
        # Release textures/models before closing the window/context.
        for texture in textures.values():
            rl.unload_texture(texture)
        for model in models.values():
            rl.unload_model(model)
        rl.close_window()


if __name__ == "__main__":
    main()
