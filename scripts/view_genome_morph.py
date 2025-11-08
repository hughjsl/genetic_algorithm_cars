# scripts/view_genome_morph.py
from __future__ import annotations
import math
import pathlib
from typing import List, Tuple

import arcade
import numpy as np
from Box2D import b2ChainShape, b2_staticBody, b2RayCastCallback

from boxcar.physics.world import make_world
from boxcar.terrain.generator import stochastic_hills
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.nn import MLP
from boxcar.ai.controller import CarController
from boxcar.ai.ga import MORPH_LEN

# --- match viewer.py constants exactly ---
PPM = 40.0                # pixels per meter
CAMERA_SMOOTH = 0.12
WORLD_Y_OFFSET = 20.0     # lift the whole ground by this many meters
GAP_PX = 80.0             # break drawing if consecutive verts jump more than this (px)

# --- ray/sensor params (mirrors your other viewers/util) ---
RAY_ANGLES_DEG = (-60, -40, -20, 0, 20, 40, 60)   # car-relative, degrees
RAY_MAX_LEN = 22.0                                 # meters

# Genome sources
GENOME_PATH = pathlib.Path("best_genome_morph.npy")
LIVE_PATH   = pathlib.Path("live_best.npy")

LAYER_SIZES = [12, 16, 8, 1]


def _height_at(xq: float, xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.interp(xq, xs, ys))


# ---- raycast helper (ignore car + wheels; stop at first hit) ----
class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0
        self.point = None
    def ReportFixture(self, fixture, point, normal, fraction):
        if fixture.body in self.ignore:
            return -1.0  # keep searching
        self.fraction = fraction
        self.point = point
        return fraction  # take nearest hit


def cast_rays(world, car, wheels, max_len=RAY_MAX_LEN):
    cx, cy = car.worldCenter
    theta = car.angle
    # ↓↓↓ use per-car angles if present
    angles_deg = (getattr(car, "userData", {}) or {}).get("ray_angles_deg",
                                                          (-60, -40, -20, 0, 20, 40, 60))
    results = []
    ignore = {car, *wheels}

    class _HitFirst(b2RayCastCallback):
        def __init__(self): super().__init__(); self.fraction = 1.0; self.point = None
        def ReportFixture(self, fixture, point, normal, fraction):
            if fixture.body in ignore: return -1.0
            self.fraction, self.point = fraction, point
            return fraction

    for a in angles_deg:
        ang = theta + math.radians(float(a))
        p1 = (cx, cy)
        p2 = (cx + math.cos(ang) * max_len, cy + math.sin(ang) * max_len)
        cb = _HitFirst()
        world.RayCast(cb, p1, p2)
        hit_p = cb.point if cb.point is not None else p2
        results.append((p1, hit_p, cb.fraction))
    return results


class GenomeViewer(arcade.Window):
    def __init__(self):
        super().__init__(1000, 600, "BoxCar2D — Genome Viewer")

        # Terrain/world (copy logic from viewer.py)
        self.world = make_world()
        self.x, self.y = stochastic_hills(
            seed=42,
            length=800.0,
            step=2.0,
            floor_y=0.0,
            taper_m=50.0,
            num_bumps=80,
            amp_range=(1.0, 16.0),
            width_range=(1.0, 10.0),
            roughness=0.5,
            max_slope=0.50,
        )
        self.ground = add_chain_ground(self.world, self.x, self.y, y_offset=WORLD_Y_OFFSET)

        # Load genome and spawn car
        self.genome = self._load_genome()
        self._spawn_from_genome()

        # Camera
        self.camera_x = self.car.position[0] * PPM
        self.camera_y = self.car.position[1] * PPM
        self.sim_time = 0.0

    # ---- genome helpers ----
    def _load_genome(self) -> np.ndarray:
        path = LIVE_PATH if LIVE_PATH.exists() else GENOME_PATH
        if not path.exists():
            # fallback: random weights + mid morph
            W = MLP.param_count(LAYER_SIZES)
            rng = np.random.default_rng(0)
            w = rng.normal(0, 0.2, size=W).astype(np.float32)
            m = np.zeros(MORPH_LEN, dtype=np.float32)  # neutral morph
            print("[viewer] No genome file found; using random fallback.")
            return np.concatenate([w, m]).astype(np.float32)
        print(f"[viewer] Loaded genome: {path}")
        return np.load(path)

    def _split(self, genome: np.ndarray):
        W = MLP.param_count(LAYER_SIZES)
        weights = genome[:W]
        morph_g = genome[W:W + MORPH_LEN]
        return weights, morph_g

    # ---- spawn the car from genome (keep terrain logic identical to viewer.py) ----
    def _spawn_from_genome(self):
        # clear previous car/joints but KEEP all static bodies (ground etc.)
        for j in list(self.world.joints):
            self.world.DestroyJoint(j)
        for b in list(self.world.bodies):
            if getattr(b, "type", None) == b2_staticBody:
                continue
            self.world.DestroyBody(b)

        weights, morph_g = self._split(self.genome)
        morph = decode_morph_genes(morph_g)

        spawn_x = float(self.x[0] + 2.0)
        spawn_y = _height_at(spawn_x, self.x, self.y) + WORLD_Y_OFFSET + 1.5
        self.car, self.wheels, self.joints = spawn_car_from_genes(
            self.world, pos=(spawn_x, spawn_y), morph=morph
        )

        # Controller uses morph motor scale; smoothing like GA evaluate()
        self.ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)

        # Nudge camera to current car
        self.camera_x = self.car.position[0] * PPM
        self.camera_y = self.car.position[1] * PPM

    # ---- simulation ----
    def on_update(self, delta_time: float):
        # step controller then physics
        self.ctrl.step(self.world, self.car, self.wheels, self.joints)
        self.world.Step(1 / 60, 6, 2)
        self.sim_time += delta_time

        # camera follow
        target_px = self.car.position[0] * PPM
        target_py = self.car.position[1] * PPM
        self.camera_x += CAMERA_SMOOTH * (target_px - self.camera_x)
        self.camera_y += CAMERA_SMOOTH * (target_py - self.camera_y)

    # ---- rendering (copy of viewer.py terrain drawing) + rays ----
    def on_draw(self):
        self.clear()
        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        # Draw terrain as an OPEN polyline; never close first->last
        for f in self.ground.fixtures:
            shp = f.shape
            if not isinstance(shp, b2ChainShape):
                continue

            verts_world = [self.ground.transform * v for v in shp.vertices]
            if len(verts_world) >= 2 and verts_world[0] == verts_world[-1]:
                verts_world = verts_world[:-1]

            verts_px: List[Tuple[float, float]] = [
                (offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world
            ]
            if len(verts_px) < 2:
                continue

            batch: List[Tuple[float, float]] = [verts_px[0]]
            for i in range(1, len(verts_px)):
                x0, y0 = verts_px[i - 1]
                x1, y1 = verts_px[i]
                if abs(x1 - x0) > GAP_PX or abs(y1 - y0) > GAP_PX:
                    if len(batch) >= 2:
                        arcade.draw_line_strip(batch, arcade.color.AMAZON, 2)
                    batch = [verts_px[i]]
                else:
                    batch.append(verts_px[i])

            if len(batch) >= 2:
                arcade.draw_line_strip(batch, arcade.color.AMAZON, 2)

        # --- sensor rays (ignore car & wheels; color by distance) ---
        rays = cast_rays(self.world, self.car, self.wheels, RAY_MAX_LEN)
        for (p1, p2, frac) in rays:
            x1 = offset_x + p1[0] * PPM; y1 = offset_y + p1[1] * PPM
            x2 = offset_x + p2[0] * PPM; y2 = offset_y + p2[1] * PPM
            # color: red (close) -> green (far)
            t = max(0.0, min(1.0, frac))
            col = (int(255 * (1 - t)), int(255 * t), 64)
            arcade.draw_line(x1, y1, x2, y2, col, 2)
            arcade.draw_circle_filled(x2, y2, 3, col)

        # Wheels: filled discs + spoke
        for wbody in self.wheels:
            cx, cy = wbody.position
            cx, cy = offset_x + cx * PPM, offset_y + cy * PPM
            r_px = wbody.fixtures[0].shape.radius * PPM
            arcade.draw_circle_filled(cx, cy, r_px, arcade.color.DARK_GRAY)
            arcade.draw_circle_outline(cx, cy, r_px, arcade.color.LIGHT_GRAY, 2)
            spoke_len = r_px * 0.92
            ang = wbody.angle
            x2 = cx + spoke_len * math.cos(ang)
            y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, arcade.color.BLACK, 2)

        # Chassis triangles (centroid-star) + outline
        ud = getattr(self.car, "userData", {}) or {}
        tris = ud.get("tris") or []
        cols = ud.get("tri_colors") or []
        if tris and cols and len(tris) == len(cols):
            for (a, b, c), col in zip(tris, cols):
                ax, ay = self.car.GetWorldPoint(a)
                bx, by = self.car.GetWorldPoint(b)
                cx, cy = self.car.GetWorldPoint(c)
                arcade.draw_triangle_filled(
                    offset_x + ax * PPM, offset_y + ay * PPM,
                    offset_x + bx * PPM, offset_y + by * PPM,
                    offset_x + cx * PPM, offset_y + cy * PPM,
                    col
                )
        chassis_shape = self.car.fixtures[0].shape
        verts_world = [self.car.GetWorldPoint(v) for v in chassis_shape.vertices]
        verts_px = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
        arcade.draw_polygon_outline(verts_px, arcade.color.LIGHT_BLUE, 2)

        # HUD
        arcade.draw_text("SPACE: reset car   N: new terrain   L: reload genome",
                         10, self.height - 22, arcade.color.WHITE, 12)

    # ---- keys
    def on_key_press(self, symbol: int, modifiers: int):
        if symbol == arcade.key.SPACE:
            self._spawn_from_genome()
        elif symbol == arcade.key.N:
            # rebuild terrain with the SAME logic used above
            self.world = make_world()
            self.x, self.y = stochastic_hills(
                seed=42,
                length=800.0,
                step=2.0,
                floor_y=0.0,
                taper_m=50.0,
                num_bumps=80,
                amp_range=(1.0, 16.0),
                width_range=(1.0, 10.0),
                roughness=0.5,
                max_slope=0.50,
            )
            self.ground = add_chain_ground(self.world, self.x, self.y, y_offset=WORLD_Y_OFFSET)
            self._spawn_from_genome()
        elif symbol == arcade.key.L:
            self.genome = self._load_genome()
            self._spawn_from_genome()


def main():
    GenomeViewer()
    arcade.run()


if __name__ == "__main__":
    main()
