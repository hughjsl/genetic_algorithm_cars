# scripts/demo_live_best.py
from __future__ import annotations

import math
import pathlib

import arcade
import numpy as np
from Box2D import b2RayCastCallback

from boxcar.physics.world import make_world
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.nn import MLP
from boxcar.ai.controller import CarController
from boxcar.ai.sensors import TerrainProbe
from boxcar.ai.ga import MORPH_LEN
from boxcar.terrain.streaming import (
    StreamingTerrain, StreamParams, add_streaming_chain, rebuild_chain
)

# ---------- viewer constants ----------
PPM = 40.0
WORLD_Y_OFFSET = 20.0
WINDOW_W, WINDOW_H = 1200, 720
CAMERA_SMOOTH = 0.12
RAY_MAX_LEN = 22.0
HZ = 60
GAP_PX = 80.0

LIVE_PATH = pathlib.Path("live_best.npy")

# Match your training controller inputs:
BASE_RAY_EGO = 12  # 7 rays + [sin, cos, vx, vy, ω]
EXTRA_LOOKAHEAD = CarController.extra_lookahead_dim()  # depends on your controller defaults
INPUT_DIM = BASE_RAY_EGO + EXTRA_LOOKAHEAD
LAYER_SIZES = [INPUT_DIM, 96, 48, 1]


def _split(genome: np.ndarray):
    W = MLP.param_count(LAYER_SIZES)
    return genome[:W], genome[W:W + MORPH_LEN]


# ------------ simple ray caster for drawing -------------
class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0
        self.point = None

    def ReportFixture(self, fixture, point, normal, fraction):
        if fixture.body in self.ignore:
            return -1.0
        self.fraction = fraction
        self.point = point
        return fraction


def cast_rays(world, car, wheels, max_len=RAY_MAX_LEN):
    cx, cy = car.worldCenter
    theta = car.angle
    angles = (getattr(car, "userData", {}) or {}).get(
        "ray_angles_deg", (-60, -40, -20, 0, 20, 40, 60)
    )
    ignore = {car, *wheels}
    out = []
    for a in angles:
        ang = theta + math.radians(float(a))
        p1 = (cx, cy)
        p2 = (cx + math.cos(ang) * max_len, cy + math.sin(ang) * max_len)
        cb = _HitFirst(ignore)
        world.RayCast(cb, p1, p2)
        hit_p = cb.point if cb.point is not None else p2
        out.append((p1, hit_p, cb.fraction))
    return out


# ------------------- Arcade Window -------------------
class DemoArcade(arcade.Window):
    def __init__(self):
        super().__init__(WINDOW_W, WINDOW_H, "BoxCar2D — Infinite Stream Demo")
        arcade.set_background_color(arcade.color.BLACK_OLIVE)

        # world & streaming terrain
        self.world = make_world()
        rng = np.random.default_rng(1234)
        self.stream = StreamingTerrain(rng, StreamParams())
        self.stream.ensure_ahead(0.0)
        self.ground = add_streaming_chain(self.world, self.stream, y_offset=WORLD_Y_OFFSET)

        # genome
        if not LIVE_PATH.exists():
            raise FileNotFoundError("live_best.npy not found. Run your trainer to produce it.")
        genome = np.load(LIVE_PATH).astype(np.float32)
        weights, morph_g = _split(genome)
        morph = decode_morph_genes(morph_g)

        # spawn
        sx = 2.0
        sy = float(np.interp(sx, self.stream.x_arr, self.stream.y_arr)) + WORLD_Y_OFFSET + 1.6
        self.car, self.wheels, self.joints = spawn_car_from_genes(self.world, pos=(sx, sy), morph=morph)

        # controller (+ terrain probe that we refresh as terrain grows)
        self.probe = TerrainProbe(self.stream.x_arr, self.stream.y_arr, step=0.25)
        self.ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
        self.ctrl.set_terrain_probe(self.probe)

        # capability flag for live terrain updates
        self._probe_can_reset = hasattr(self.probe, "set_curves")

        # camera
        self.cam_x = self.car.position[0] * PPM
        self.cam_y = self.car.position[1] * PPM

        # runtime
        self._since_rebuild = 0.0
        self._rebuild_every = 0.18  # seconds

    # ---- helpers ----
    def _maybe_stream(self, dt: float):
        self._since_rebuild += dt
        cx = self.car.position[0]

        # grow & trim
        self.stream.ensure_ahead(cx)
        _ = self.stream.drop_behind(cx)

        # refresh the probe: call set_curves if available, else recreate it
        if self._probe_can_reset:
            self.probe.set_curves(self.stream.x_arr, self.stream.y_arr)
        else:
            self.probe = TerrainProbe(self.stream.x_arr, self.stream.y_arr, step=0.25)
            self.ctrl.set_terrain_probe(self.probe)

        # rebuild ground sparingly
        if self._since_rebuild >= self._rebuild_every:
            self.ground = rebuild_chain(self.ground, self.stream, y_offset=WORLD_Y_OFFSET)
            self._since_rebuild = 0.0

    def on_update(self, dt: float):
        self.ctrl.step(self.world, self.car, self.wheels, self.joints)
        self.world.Step(1.0 / HZ, 6, 2)
        self._maybe_stream(dt)

        # camera follow
        tx = self.car.position[0] * PPM
        ty = self.car.position[1] * PPM
        self.cam_x += CAMERA_SMOOTH * (tx - self.cam_x)
        self.cam_y += CAMERA_SMOOTH * (ty - self.cam_y)

    def _draw_terrain(self, offx: float, offy: float):
        # Draw any fixture with .shape.vertices (EdgeShape segments → two points)
        for f in self.ground.fixtures:
            shp = getattr(f, "shape", None)
            verts = getattr(shp, "vertices", None)
            if not verts or len(verts) < 2:
                continue
            (x0, y0), (x1, y1) = verts[0], verts[1]
            arcade.draw_line(offx + x0 * PPM, offy + y0 * PPM,
                             offx + x1 * PPM, offy + y1 * PPM,
                             (40, 160, 90), 2)

    def _draw_car(self, alpha=210, draw_rays=False):
        w, h = self.width, self.height
        offx = w / 2 - self.cam_x
        offy = h / 2 - self.cam_y

        # chassis first (slightly transparent)
        ud = getattr(self.car, "userData", {}) or {}
        tris = ud.get("tris") or []
        cols = ud.get("tri_colors") or []
        if tris and cols and len(tris) == len(cols):
            for (a, b, c), col in zip(tris, cols):
                ax, ay = self.car.GetWorldPoint(a)
                bx, by = self.car.GetWorldPoint(b)
                cx, cy = self.car.GetWorldPoint(c)
                arcade.draw_triangle_filled(
                    offx + ax * PPM, offy + ay * PPM,
                    offx + bx * PPM, offy + by * PPM,
                    offx + cx * PPM, offy + cy * PPM,
                    (col[0], col[1], col[2], alpha)
                )
        shape = self.car.fixtures[0].shape
        verts = [self.car.GetWorldPoint(v) for v in shape.vertices]
        verts2 = [(offx + vx * PPM, offy + vy * PPM) for (vx, vy) in verts]
        arcade.draw_polygon_outline(verts2, (150, 200, 255, alpha), 2)

        # rays (optional; drawn between chassis and wheels)
        if draw_rays:
            for (p1, p2, frac) in cast_rays(self.world, self.car, self.wheels, RAY_MAX_LEN):
                x1, y1 = offx + p1[0] * PPM, offy + p1[1] * PPM
                x2, y2 = offx + p2[0] * PPM, offy + p2[1] * PPM
                t = max(0.0, min(1.0, frac))
                col = (int(255 * (1 - t)), int(255 * t), 64, alpha)
                arcade.draw_line(x1, y1, x2, y2, col, 2)
                arcade.draw_circle_filled(x2, y2, 3, col)

        # wheels last + rotating spoke
        for wb in self.wheels:
            cx, cy = wb.position
            cx, cy = offx + cx * PPM, offy + cy * PPM
            rpx = wb.fixtures[0].shape.radius * PPM
            arcade.draw_circle_filled(cx, cy, rpx, (90, 90, 90, alpha))
            arcade.draw_circle_outline(cx, cy, rpx, (220, 220, 220, alpha), 2)
            spoke = rpx * 0.92
            ang = wb.angle
            x2 = cx + spoke * math.cos(ang)
            y2 = cy + spoke * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, (0, 0, 0, alpha), 2)

    def on_draw(self):
        self.clear()
        offx = self.width / 2 - self.cam_x
        offy = self.height / 2 - self.cam_y
        self._draw_terrain(offx, offy)
        self._draw_car(alpha=210, draw_rays=False)

        hud = "SPACE: reset  R: new terrain  Q: quit"
        arcade.draw_text(hud, 12, self.height - 24, arcade.color.WHITE, 12)

    def _reset_car(self):
        cx = self.car.position[0]
        sy = float(np.interp(cx, self.stream.x_arr, self.stream.y_arr)) + WORLD_Y_OFFSET + 1.6

        # nuke old car
        for j in list(self.world.joints):
            self.world.DestroyJoint(j)
        for b in list(self.world.bodies):
            if b is self.ground:
                continue
            self.world.DestroyBody(b)

        genome = np.load(LIVE_PATH).astype(np.float32)
        weights, morph_g = _split(genome)
        morph = decode_morph_genes(morph_g)
        self.car, self.wheels, self.joints = spawn_car_from_genes(self.world, pos=(cx + 0.5, sy), morph=morph)
        self.ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
        self.ctrl.set_terrain_probe(self.probe)

    def on_key_press(self, symbol: int, modifiers: int):
        if symbol == arcade.key.SPACE:
            self._reset_car()
        elif symbol == arcade.key.R:
            # brand new stream with new seed
            rng = np.random.default_rng()
            self.stream = StreamingTerrain(rng, StreamParams())
            self.stream.ensure_ahead(self.car.position[0])
            self.ground = rebuild_chain(self.ground, self.stream, y_offset=WORLD_Y_OFFSET)
            if self._probe_can_reset:
                self.probe.set_curves(self.stream.x_arr, self.stream.y_arr)
            else:
                self.probe = TerrainProbe(self.stream.x_arr, self.stream.y_arr, step=0.25)
                self.ctrl.set_terrain_probe(self.probe)
        elif symbol in (arcade.key.Q, arcade.key.ESCAPE):
            self.close()


def main():
    DemoArcade()
    arcade.run()


if __name__ == "__main__":
    main()
