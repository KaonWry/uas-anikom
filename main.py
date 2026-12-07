import math
import random
import time

import numpy as np
import pyray as rl

WIDTH, HEIGHT = 1280, 720
GROUND_Y = 0.0
CAMPFIRE_XZ = (0.0, 0.8)
CAMPFIRE_AVOID_RADIUS = 2.0
CLOTH_COLUMNS, CLOTH_ROWS = 10, 12
CONSTRAINT_ITERATIONS = 5
WHITE = rl.RAYWHITE

def v3(x, y, z):
    return rl.Vector3(float(x), float(y), float(z))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def length(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def normalized(a):
    n = length(a)
    return mul(a, 1.0 / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


# ---------- Cloth sim ----------
class Towel:
    def __init__(self, columns=CLOTH_COLUMNS, rows=CLOTH_ROWS):
        self.columns, self.rows = columns, rows
        self.width, self.height = 1.25, 1.45
        self.point_mass = 1.0 / (columns * rows)
        self.origin = (2.0, 2.18, -1.7)
        self.positions = []
        self.previous = []
        for row in range(rows):
            for col in range(columns):
                x = self.origin[0] - self.width / 2 + self.width * col / (columns - 1)
                y = self.origin[1] - self.height * row / (rows - 1)
                p = (x, y, self.origin[2])
                self.positions.append(p)
                self.previous.append(p)

        self.pinned = {self.index(0, col) for col in range(columns)}
        self.links = []
        for row in range(rows):
            for col in range(columns):
                here = self.index(row, col)
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)):
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < rows and 0 <= nc < columns:
                        there = self.index(nr, nc)
                        rest = length(sub(self.positions[there], self.positions[here]))
                        self.links.append((here, there, rest))
        self.link_indices = np.asarray([(a, b) for a, b, _ in self.links], dtype=np.int32)
        self.link_rest_lengths = np.asarray([rest for _, _, rest in self.links], dtype=np.float64)
        self.triangles = []
        for row in range(rows - 1):
            for col in range(columns - 1):
                a, b = self.index(row, col), self.index(row + 1, col)
                c, d = self.index(row, col + 1), self.index(row + 1, col + 1)
                self.triangles.extend(((a, b, c), (b, d, c)))

    def index(self, row, col):
        return row * self.columns + col

    def step(self, dt, wind):
        if dt <= 0.0:
            return
        old = self.positions[:]
        accelerations = [(0.0, -9.81, 0.0) for _ in self.positions]

        for ia, ib, ic in self.triangles:
            a, b, c = self.positions[ia], self.positions[ib], self.positions[ic]
            normal_raw = cross(sub(b, a), sub(c, a))
            twice_area = length(normal_raw)
            if twice_area < 1e-9:
                continue
            normal = mul(normal_raw, 1.0 / twice_area)
            area = twice_area * 0.5
            avg_velocity = mul(add(add(sub(a, self.previous[ia]),
                                       sub(b, self.previous[ib])),
                                   sub(c, self.previous[ic])), 1.0 / (3.0 * dt))
            relative = sub(wind, avg_velocity)
            normal_speed = sum(relative[k] * normal[k] for k in range(3))
            pressure = 12.0 * normal_speed * area / 3.0
            tangent_velocity = sub(relative, mul(normal, normal_speed))
            shear = mul(tangent_velocity, 3.75 * area / 3.0)
            force = mul(add(mul(normal, pressure), shear), 1.0 / self.point_mass)
            for index in (ia, ib, ic):
                accelerations[index] = add(accelerations[index], force)

        for i, position in enumerate(self.positions):
            if i in self.pinned:
                continue
            velocity = mul(sub(position, self.previous[i]), 0.992)
            self.positions[i] = add(add(position, velocity), mul(accelerations[i], dt * dt))

        for i, p in enumerate(self.positions):
            if i not in self.pinned and p[1] < 0.08:
                self.positions[i] = (p[0], 0.08, p[2])

        for _ in range(CONSTRAINT_ITERATIONS):
            for ia, ib, rest in self.links:
                a, b = self.positions[ia], self.positions[ib]
                delta = sub(b, a)
                dist = length(delta)
                if dist < 1e-9:
                    continue
                correction = mul(delta, (dist - rest) / dist)
                pin_a, pin_b = ia in self.pinned, ib in self.pinned
                if pin_a and pin_b:
                    continue
                if pin_a:
                    self.positions[ib] = sub(b, correction)
                elif pin_b:
                    self.positions[ia] = add(a, correction)
                else:
                    half = mul(correction, 0.5)
                    self.positions[ia] = add(a, half)
                    self.positions[ib] = sub(b, half)

        for i in self.pinned:
            self.positions[i] = old[i]
        self.previous = old

    def draw(self):
        for row in range(self.rows - 1):
            for col in range(self.columns - 1):
                a = self.positions[self.index(row, col)]
                b = self.positions[self.index(row + 1, col)]
                c = self.positions[self.index(row, col + 1)]
                d = self.positions[self.index(row + 1, col + 1)]
                color = (rl.Color(225, 190, 143, 255)
                         if (row // 3 + col // 3) % 2 == 0
                         else rl.Color(64, 116, 119, 255))
                rl.draw_triangle_3d(v3(*a), v3(*b), v3(*c), color)
                rl.draw_triangle_3d(v3(*b), v3(*d), v3(*c), color)


# ---------- Particle dan smoke sim ----------
class Particle:
    __slots__ = ("age", "kind", "lifetime", "position", "size", "velocity")

    def __init__(self, position, velocity, lifetime, size, kind):
        self.position = position
        self.velocity = velocity
        self.age = 0.0
        self.lifetime = lifetime
        self.size = size
        self.kind = kind


def emit_fire(particles, dt, emission_state):
    fire_rate, smoke_rate = 85.0, 13.0
    emission_state["fire"] += fire_rate * dt
    emission_state["smoke"] += smoke_rate * dt
    while emission_state["fire"] >= 1.0:
        emission_state["fire"] -= 1.0
        particles.append(Particle(
            (random.uniform(-0.18, 0.18), random.uniform(0.18, 0.42),
             0.8 + random.uniform(-0.16, 0.16)),
            (random.uniform(-0.35, 0.35), random.uniform(1.0, 2.0),
             random.uniform(-0.35, 0.35)), random.uniform(0.45, 0.9),
            random.uniform(0.09, 0.18), "fire"))
    while emission_state["smoke"] >= 1.0:
        emission_state["smoke"] -= 1.0
        particles.append(Particle(
            (random.uniform(-0.13, 0.13), 0.55, 0.8 + random.uniform(-0.12, 0.12)),
            (random.uniform(-0.12, 0.12), random.uniform(0.35, 0.8),
             random.uniform(-0.12, 0.12)), random.uniform(2.0, 3.4),
            random.uniform(0.10, 0.18), "smoke"))


def update_particles(particles, dt, wind):
    alive = []
    for p in particles:
        p.age += dt
        if p.age >= p.lifetime:
            continue
        buoyancy = 3.2 if p.kind == "fire" else 0.75
        drag = 0.55 if p.kind == "fire" else 0.8
        jitter = 0.8 if p.kind == "fire" else 0.22
        ax = drag * (wind[0] - p.velocity[0]) + random.gauss(0.0, jitter)
        ay = buoyancy - drag * p.velocity[1] + random.gauss(0.0, jitter)
        az = drag * (wind[2] - p.velocity[2]) + random.gauss(0.0, jitter)
        p.velocity = (p.velocity[0] + ax * dt,
                      p.velocity[1] + ay * dt,
                      p.velocity[2] + az * dt)
        p.position = add(p.position, mul(p.velocity, dt))
        alive.append(p)
    particles[:] = alive


def draw_particle(p):
    t = p.age / p.lifetime
    if p.kind == "fire":
        color = (rl.Color(255, int(190 - 105 * t), 35, 235)
                 if t < 0.55 else rl.Color(225, 67, 30, int(220 * (1 - t))))
        radius = p.size * (1.0 - 0.55 * t)
    else:
        alpha = max(0, int(60 * (1.0 - t)))
        color = rl.Color(155, 160, 169, alpha)
        radius = p.size * (0.8 + 2.0 * t)
    rl.draw_sphere_ex(v3(*p.position), radius, 4, 6, color)


def draw_particles(particles):
    # Flush opaque geometry before changing depth state; pyray otherwise batches it.
    rl.rl_draw_render_batch_active()
    rl.rl_disable_depth_mask()
    rl.begin_blend_mode(rl.BLEND_ALPHA)
    try:
        for p in particles:
            if p.kind == "smoke":
                draw_particle(p)
    finally:
        # Flush smoke while depth writes are still disabled, then restore both states.
        rl.rl_draw_render_batch_active()
        rl.end_blend_mode()
        rl.rl_draw_render_batch_active()
        rl.rl_enable_depth_mask()

    for p in particles:
        if p.kind == "fire":
            draw_particle(p)



# ---------- Kunang-kunang boids ----------
class Fireflies:
    def __init__(self, count=24):
        self.positions = []
        self.velocities = []
        for _ in range(count):
            self.positions.append((random.uniform(-4.0, 4.0), random.uniform(0.7, 2.8),
                                   random.uniform(-3.5, 3.5)))
            angle = random.uniform(0.0, math.tau)
            self.velocities.append((math.cos(angle) * 0.55, random.uniform(-0.15, 0.15),
                                    math.sin(angle) * 0.55))

    def step(self, dt, wind, campfire_xz=CAMPFIRE_XZ):
        old_positions = self.positions[:]
        old_velocities = self.velocities[:]
        radius, separation_radius = 1.35, 0.48
        for i, position in enumerate(old_positions):
            neighbors = []
            separation = (0.0, 0.0, 0.0)
            for j, other in enumerate(old_positions):
                if i == j:
                    continue
                delta = sub(other, position)
                distance = length(delta)
                if 1e-6 < distance < radius:
                    neighbors.append(j)
                    if distance < separation_radius:
                        separation = sub(separation, mul(delta, 1.0 / (distance * distance)))

            acceleration = (0.0, 0.0, 0.0)
            if neighbors:
                center = tuple(sum(old_positions[j][axis] for j in neighbors) / len(neighbors)
                               for axis in range(3))
                average_velocity = tuple(sum(old_velocities[j][axis] for j in neighbors) / len(neighbors)
                                         for axis in range(3))
                acceleration = add(acceleration, mul(sub(center, position), 0.30))
                acceleration = add(acceleration, mul(sub(average_velocity, old_velocities[i]), 0.75))
                acceleration = add(acceleration, mul(separation, 0.035))

            acceleration = add(acceleration, mul((wind[0], 0.0, wind[2]), 0.10))
            # Keep a horizontal exclusion zone around the campfire, regardless of flight height.
            away = (position[0] - campfire_xz[0], 0.0, position[2] - campfire_xz[1])
            distance = length(away)
            if 1e-6 < distance < CAMPFIRE_AVOID_RADIUS:
                strength = 3.0 * (1.0 - distance / CAMPFIRE_AVOID_RADIUS)
                acceleration = add(acceleration, mul(normalized(away), strength))
            for axis, bounds in ((0, (-5.0, 5.0)), (1, (0.45, 3.4)), (2, (-4.5, 4.5))):
                if position[axis] < bounds[0] + 0.7:
                    direction = [0.0, 0.0, 0.0]
                    direction[axis] = 1.0
                    acceleration = add(acceleration, mul(tuple(direction), 1.5))
                elif position[axis] > bounds[1] - 0.7:
                    direction = [0.0, 0.0, 0.0]
                    direction[axis] = -1.0
                    acceleration = add(acceleration, mul(tuple(direction), 1.5))

            velocity = add(old_velocities[i], mul(acceleration, dt))
            speed = length(velocity)
            if speed > 1.2:
                velocity = mul(velocity, 1.2 / speed)
            elif speed < 0.35:
                velocity = mul(normalized(velocity), 0.35)
            self.velocities[i] = velocity
            self.positions[i] = add(position, mul(velocity, dt))

    def draw(self, time_value):
        for i, p in enumerate(self.positions):
            pulse = 0.5 + 0.5 * math.sin(time_value * 5.0 + i * 1.7)
            rl.draw_sphere_ex(v3(*p), 0.055 + pulse * 0.025, 4, 6, rl.Color(255, 231, 112, 255))
            rl.draw_sphere_ex(v3(*p), 0.10 + pulse * 0.035, 4, 6, rl.Color(255, 220, 90, 55))



# ---------- Model 3D ----------
def draw_tree(cube_model, x, z, scale=1.0):
    rl.draw_cylinder_ex(v3(x, 0.05, z), v3(x, 1.0 * scale, z),
                        0.13 * scale, 0.10 * scale, 8, rl.Color(104, 68, 43, 255))
    for y, radius in ((0.95, 0.82), (1.55, 0.65), (2.05, 0.47)):
        rl.draw_cylinder_ex(v3(x, y * scale, z), v3(x, (y + 0.95) * scale, z),
                            radius * scale, 0.0, 8, rl.Color(45, 102, 63, 255))


def draw_tent(cube_model):
    fabric = rl.Color(202, 153, 99, 255)
    dark_fabric = rl.Color(116, 75, 53, 255)
    for x, angle in ((-2.95, 53.0), (-1.65, -53.0)):
        rl.draw_model_ex(cube_model, v3(x, 1.02, -1.65), v3(0, 0, 1), angle,
                         v3(1.72, 0.10, 2.6), fabric)
    rl.draw_cylinder_ex(v3(-2.3, 1.95, -2.95), v3(-2.3, 1.95, -0.35),
                        0.045, 0.045, 8, rl.Color(116, 77, 48, 255))
    for z in (-2.95, -0.35):
        for x in (-3.6, -1.0):
            rl.draw_cylinder_ex(v3(x, 0.04, z), v3(-2.3, 1.96, z),
                                0.035, 0.035, 7, rl.Color(130, 91, 56, 255))
    rl.draw_cube(v3(-2.3, 0.10, -1.65), 0.95, 0.16, 1.15,
                 rl.Color(78, 112, 112, 255))


def draw_hanger():
    wood = rl.Color(120, 78, 47, 255)
    for x in (1.23, 2.77):
        rl.draw_cylinder_ex(v3(x, 0.04, -1.7), v3(x, 2.30, -1.7),
                            0.055, 0.055, 8, wood)
        rl.draw_cylinder_ex(v3(x - 0.35, 0.05, -1.7), v3(x + 0.35, 0.05, -1.7),
                            0.045, 0.045, 8, wood)
    rl.draw_cylinder_ex(v3(1.18, 2.22, -1.7), v3(2.82, 2.22, -1.7),
                        0.055, 0.055, 10, wood)


def draw_campfire(cylinder_model):
    firewood = rl.Color(102, 64, 39, 255)
    for angle in (-38.0, 38.0):
        rl.draw_model_ex(cylinder_model, v3(0.0, 0.17, 0.8),
                         v3(0, 0, 1), 90.0 + angle,
                         v3(0.15, 0.95, 0.15), firewood)
    for i in range(12):
        angle = math.tau * i / 12
        x, z = math.cos(angle) * 0.66, 0.8 + math.sin(angle) * 0.66
        rl.draw_sphere_ex(v3(x, 0.12, z), 0.15, 4, 6,
                          rl.Color(112 + (i % 3) * 10, 116, 120, 255))


def draw_campfire_flame(time_value):
    flicker = 0.5 + 0.5 * math.sin(time_value * 13.0) * math.cos(time_value * 7.0)
    base_y = 0.20
    orange_top = 0.70 + 0.13 * flicker
    yellow_top = 0.57 + 0.09 * flicker
    rl.draw_cylinder_ex(v3(0.0, base_y, 0.8), v3(0.0, orange_top, 0.8),
                        0.24, 0.012, 8, rl.Color(245, 76, 18, 245))
    rl.draw_cylinder_ex(v3(0.0, base_y + 0.02, 0.8), v3(0.0, yellow_top, 0.8),
                        0.15, 0.008, 8, rl.Color(255, 174, 38, 255))
    rl.draw_cylinder_ex(v3(0.0, base_y + 0.03, 0.8), v3(0.0, 0.40 + 0.05 * flicker, 0.8),
                        0.075, 0.004, 8, rl.Color(255, 239, 150, 255))


def draw_scene_base():
    rl.draw_cube(v3(0.0, -0.20, 0.0), 18.0, 0.40, 18.0,
                 rl.Color(61, 46, 37, 255))
    rl.draw_plane(v3(0.0, 0.012, 0.0), rl.Vector2(18.0, 18.0),
                  rl.Color(54, 94, 58, 255))
    for i in range(48):
        x = ((i * 37) % 169 - 84) / 10.0
        z = ((i * 61) % 169 - 84) / 10.0
        if abs(x + 2.3) < 2.0 and abs(z + 1.65) < 1.8:
            continue
        if abs(x) < 1.1 and abs(z - 0.8) < 1.0:
            continue
        rl.draw_cylinder_ex(v3(x, 0.02, z), v3(x + 0.04, 0.13, z + 0.02),
                            0.018, 0.004, 4, rl.Color(103, 139, 71, 255))


def draw_night_sky():
    rl.draw_sphere_ex(v3(5.0, 8.0, -6.0), 0.75, 8, 12, rl.Color(255, 235, 185, 255))
    for i in range(24):
        angle = i * 2.399
        x = math.cos(angle) * (3.0 + (i % 5))
        y = 6.0 + (i % 4) * 0.75
        z = -7.0 - (i % 3)
        rl.draw_sphere_ex(v3(x, y, z), 0.035 + (i % 3) * 0.008, 3, 4,
                          rl.Color(255, 248, 220, 255))


def reset_simulations():
    emission_state = {"fire": 0.0, "smoke": 0.0}
    return Towel(), [], Fireflies(), emission_state


def cloth_strain(towel):
    """Regangan rata-rata dan maksimum pada constraint; NumPy dipakai untuk reduksi."""
    positions = np.asarray(towel.positions, dtype=np.float64)
    links = towel.link_indices
    strain = (np.linalg.norm(positions[links[:, 0]] - positions[links[:, 1]], axis=1)
              / towel.link_rest_lengths - 1.0)
    return float(np.mean(np.abs(strain))), float(np.max(np.abs(strain)))


def main():
    rl.init_window(WIDTH, HEIGHT, "Campsite Diorama - Interactive Animation Studies")
    rl.set_target_fps(60)
    cube_model = rl.load_model_from_mesh(rl.gen_mesh_cube(1.0, 1.0, 1.0))
    cylinder_model = rl.load_model_from_mesh(rl.gen_mesh_cylinder(1.0, 1.0, 10))
    towel, particles, fireflies, emission_state = reset_simulations()

    wind_on, cloth_wind_on = True, True
    emission_on, flock_on, paused = True, True, False
    elapsed, camera_angle, camera_distance = 0.72, 17.0, 7.0
    camera_height = 5.2
    cloth_ms = particle_ms = flock_ms = 0.0

    try:
        while not rl.window_should_close():
            # One capped frame dt is shared by all modules; cloth uses three substeps.
            dt = min(rl.get_frame_time(), 1.0 / 30.0)
            if rl.is_key_pressed(rl.KEY_W):
                wind_on = not wind_on
            if rl.is_key_pressed(rl.KEY_C):
                cloth_wind_on = not cloth_wind_on
            if rl.is_key_pressed(rl.KEY_E):
                emission_on = not emission_on
            if rl.is_key_pressed(rl.KEY_G):
                flock_on = not flock_on
            if rl.is_key_pressed(rl.KEY_B):
                for _ in range(35):
                    particles.append(Particle(
                        (random.uniform(-0.15, 0.15), 0.35, 0.8 + random.uniform(-0.15, 0.15)),
                        (random.uniform(-1.8, 1.8), random.uniform(1.4, 3.0),
                         random.uniform(-1.8, 1.8)), random.uniform(0.8, 1.5),
                        random.uniform(0.06, 0.12), "fire"))

            if rl.is_key_pressed(rl.KEY_SPACE):
                paused = not paused
            if rl.is_key_pressed(rl.KEY_R):
                towel, particles, fireflies, emission_state = reset_simulations()
                elapsed = 0.0
            if rl.is_key_down(rl.KEY_LEFT):
                camera_angle -= 0.8
            if rl.is_key_down(rl.KEY_RIGHT):
                camera_angle += 0.8
            if rl.is_key_down(rl.KEY_UP):
                camera_distance = max(5.0, camera_distance - 0.07)
            if rl.is_key_down(rl.KEY_DOWN):
                camera_distance = min(12.0, camera_distance + 0.07)

            camera = rl.Camera3D(
                v3(math.sin(math.radians(camera_angle)) * camera_distance,
                   camera_height,
                   math.cos(math.radians(camera_angle)) * camera_distance),
                v3(0.0, 1.0, 0.0), v3(0.0, 1.0, 0.0), 45.0,
                rl.CAMERA_PERSPECTIVE)

            wind = (0.9 + 0.7 * math.sin(elapsed * 0.8), 0.0,
                    1.0 + 1.2 * math.sin(elapsed * 1.15)) if wind_on else (0.0, 0.0, 0.0)
            if not paused and dt > 0.0:
                elapsed += dt

                wind = (0.9 + 0.7 * math.sin(elapsed * 0.8), 0.0,
                        1.0 + 1.2 * math.sin(elapsed * 1.15)) if wind_on else (0.0, 0.0, 0.0)

                start = time.perf_counter()
                if emission_on:
                    emit_fire(particles, dt, emission_state)
                update_particles(particles, dt, wind)
                particle_ms = (time.perf_counter() - start) * 1000.0

                # Particle drift feeds back into the cloth as local airflow (P17 -> P16).
                smoke_velocities = np.asarray([p.velocity for p in particles if p.kind == "smoke"])
                smoke_drift = np.mean(smoke_velocities, axis=0) if len(smoke_velocities) else np.zeros(3)
                fabric_wind = (wind[0] + 0.35 * float(smoke_drift[0]), 0.0,
                               wind[2] + 0.35 * float(smoke_drift[2])) if cloth_wind_on else (0.0, 0.0, 0.0)
                start = time.perf_counter()
                for _ in range(3):
                    towel.step(dt / 3.0, fabric_wind)
                cloth_ms = (time.perf_counter() - start) * 1000.0

                start = time.perf_counter()
                if flock_on:
                    fireflies.step(dt, wind)
                flock_ms = (time.perf_counter() - start) * 1000.0

            avg_strain, max_strain = cloth_strain(towel)
            avg_boid_speed = float(np.mean(np.linalg.norm(np.asarray(fireflies.velocities), axis=1)))

            rl.begin_drawing()
            rl.clear_background(rl.Color(13, 20, 39, 255))
            rl.begin_mode_3d(camera)
            draw_scene_base()
            for x, z, scale in ((-6.2, -5.6, 1.25), (-5.8, 4.8, 1.1),
                                (5.9, -5.5, 1.3), (6.5, 4.2, 1.15),
                                (-7.0, 0.2, 1.0), (7.0, -1.0, 1.0)):
                draw_tree(cube_model, x, z, scale)
            draw_tent(cube_model)
            draw_hanger()
            towel.draw()
            draw_campfire(cylinder_model)
            draw_particles(particles)
            draw_campfire_flame(elapsed)
            fireflies.draw(elapsed)

            draw_night_sky()
            rl.end_mode_3d()

            rl.draw_rectangle(18, 16, 780, 130, rl.Color(8, 13, 27, 220))
            rl.draw_text("CAMPSITE / INTERACTIVE PHYSICS DIORAMA", 32, 27, 22,
                         rl.Color(255, 220, 165, 255))
            rl.draw_text(f"Cloth: strain avg {avg_strain * 100:.1f}% / max {max_strain * 100:.1f}%  |  {cloth_ms:.2f} ms",
                         32, 59, 16, WHITE)
            rl.draw_text(f"Particles: {len(particles)} alive  |  {particle_ms:.2f} ms  |  emission {'ON' if emission_on else 'OFF'}",
                         32, 83, 16, WHITE)
            rl.draw_text(f"Fireflies: {len(fireflies.positions)}  |  mean speed {avg_boid_speed:.2f} m/s  |  {flock_ms:.2f} ms",
                         32, 107, 16, WHITE)
            rl.draw_text(f"Wind {'ON' if wind_on else 'OFF'} | cloth coupling {'ON' if cloth_wind_on else 'OFF'} | smoke drift feeds cloth; fireflies avoid campfire (r={CAMPFIRE_AVOID_RADIUS:.1f} m)",
                         32, 131, 15, rl.Color(190, 205, 220, 255))
            rl.draw_text("W wind  C cloth airflow  E emit  B sparks  G flock  SPACE pause  R reset",
                         20, HEIGHT - 52, 15, rl.Color(225, 230, 238, 255))
            rl.draw_text("Arrow keys orbit/zoom  |  ESC quit", 20, HEIGHT - 30, 15,
                         rl.Color(225, 230, 238, 255))
            if paused:
                rl.draw_text("PAUSED", WIDTH - 145, 28, 22, rl.Color(255, 220, 165, 255))
            rl.draw_fps(WIDTH - 90, HEIGHT - 34)
            rl.end_drawing()
    finally:
        rl.unload_model(cylinder_model)
        rl.unload_model(cube_model)
        rl.close_window()


if __name__ == "__main__":
    main()
