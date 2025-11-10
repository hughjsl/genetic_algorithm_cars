# save as scripts/matrix_runner_128.py
from __future__ import annotations
import math
from typing import Optional, Callable

import numpy as np
import arcade
from Box2D import b2ChainShape, b2_staticBody

# ---- your modules (same as visual_trainer) ----
from boxcar.physics.world import make_world
from boxcar.terrain.generator import stochastic_hills
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.controller import CarController
from boxcar.ai.sensors import TerrainProbe
from boxcar.ai.nn import MLP
from boxcar.ai.ga import MORPH_LEN, morph_bounds

# ================= constants (mirrors visual_trainer where relevant) =================
LIVE_BEST_PATH = "live_best.npy"
WORLD_Y_OFFSET = 20.0
RAY_MAX_LEN = 22.0
HZ = 60

# Base ray+ego from your sensors (+ lookahead via TerrainProbe)
BASE_RAY_EGO = 12
EXTRA_LOOKAHEAD = CarController.extra_lookahead_dim()     # same hook as viewer
INPUT_DIM = BASE_RAY_EGO + EXTRA_LOOKAHEAD
LAYER_SIZES = [INPUT_DIM, 96, 48, 1]

# Logical canvas (for your 128×128 LED)
LOGICAL_W = 128
LOGICAL_H = 128

# Visuals: pixels-per-metre for tiny canvas; tweak if you want a different zoom
DEFAULT_PPM = 18.0

# Copy of Difficulty.sample_hills_params() logic from visual_trainer
class _DifficultySampler:
    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    def sample_hills_params(self) -> dict:
        s = self.scale
        num_bumps = int(900 + 300 * s)
        amp_lo, amp_hi = 1.0, 16.0 * s**0.6
        width_lo, width_hi = 1.0, max(3.5, 10.0 / (s**0.3))
        roughness = min(0.85, 0.5 * s**0.4)
        max_slope = min(0.75, 0.50 * s**0.25)
        # NOTE: same track length logic
        length = 6000.0 + 1500.0 * (s - 1.0)

        return dict(
            length=float(length),
            step=2.0,
            floor_y=0.0,
            taper_m=50.0,
            num_bumps=int(num_bumps),
            amp_range=(float(amp_lo), float(amp_hi)),
            width_range=(float(width_lo), float(width_hi)),
            roughness=float(roughness),
            max_slope=float(max_slope),
        )

def _split_genome(g: np.ndarray):
    W = MLP.param_count(LAYER_SIZES)
    return g[:W], g[W:W + MORPH_LEN]

def _load_live_best(expected_len: int) -> np.ndarray:
    g = np.load(LIVE_BEST_PATH)
    g = np.asarray(g).astype(np.float32)
    if g.ndim != 1 or g.size != expected_len:
        raise ValueError(f"live_best.npy length {g.size} != expected {expected_len}")
    return g

class MatrixRunner128(arcade.Window):
    """
    Single-car playback of live_best.npy on terrain generated identically to visual_trainer.
    Logical canvas 128×128 (upscaled by window_scale for visibility).

    frame_callback(frame: np.ndarray) -> None
        Optional; called each frame with (128,128,3) uint8 RGB for LED streaming.
    """
    def __init__(
        self,
        difficulty_scale: float = 1.0,
        seed: Optional[int] = None,
        window_scale: int = 4,         # avoid Arcade's read-only .scale
        ppm: float = DEFAULT_PPM,
        sim_t: float = 120.0,
        title: str = "BoxCar2D — 128×128 Matrix Playback",
        frame_callback: Optional[Callable[[np.ndarray], None]] = None,
    ):
        self.logical_w = LOGICAL_W
        self.logical_h = LOGICAL_H
        self.window_scale = int(window_scale)
        super().__init__(self.logical_w * self.window_scale, self.logical_h * self.window_scale, title)

        arcade.set_background_color(arcade.color.BLACK_OLIVE)

        # render/physics config
        self.PPM = float(ppm)
        self.sim_t = float(sim_t)
        self.frame_callback = frame_callback

        # terrain + RNG
        self.seed = seed
        self.rng = np.random.default_rng(seed if seed is not None else None)
        self.sampler = _DifficultySampler(difficulty_scale)

        # state
        self.world = None
        self.car = None
        self.wheels = None
        self.joints = None
        self.ctrl = None
        self.terrain_x = None
        self.terrain_y = None
        self.start_x = 0.0
        self.elapsed = 0.0

        # camera (mirror viewer’s smoothing style)
        self.camera_x = 0.0
        self.camera_y = 0.0

        # load champion
        W = MLP.param_count(LAYER_SIZES)
        G = W + MORPH_LEN
        genome = _load_live_best(G)
        self.weights, self.morph_g = _split_genome(genome)
        self.morph = decode_morph_genes(self.morph_g)

        # build initial world
        self._build_new_world()

    # ---------- build world/terrain exactly like viewer ----------
    def _build_new_world(self):
        params = self.sampler.sample_hills_params()
        seed = int(self.rng.integers(0, 2**31 - 1)) if self.seed is None else int(self.seed)

        # identical generator path
        x, y = stochastic_hills(seed=seed, **params)

        world = make_world()
        add_chain_ground(world, x, y, y_offset=WORLD_Y_OFFSET)

        sx = float(x[0] + 2.0)
        sy = float(np.interp(sx, x, y)) + WORLD_Y_OFFSET + 1.5
        car, wheels, joints = spawn_car_from_genes(world, pos=(sx, sy), morph=self.morph)

        # TerrainProbe width matches controller’s expectations
        probe = TerrainProbe(x, y, step=0.25)
        ctrl = CarController(LAYER_SIZES, self.weights, drive_speed=self.morph["motor_scale"], smoothing=0.2)
        ctrl.set_terrain_probe(probe)

        # commit
        self.world = world
        self.car = car
        self.wheels = wheels
        self.joints = joints
        self.ctrl = ctrl
        self.terrain_x = x
        self.terrain_y = y
        self.start_x = sx
        self.elapsed = 0.0

        # center camera on car
        bx, by = self.car.position
        self.camera_x = bx * self.PPM
        self.camera_y = by * self.PPM

    # ---------- drawing helpers copied from viewer style ----------
    def _draw_terrain(self, offset_x: float, offset_y: float):
        # find chain ground body (same approach as viewer)
        ground = None
        for b in self.world.bodies:
            if getattr(b, "type", None) == b2_staticBody:
                ground = b
                break
        if not ground:
            return

        # simple contiguous line (no gap splitting — tiny canvas)
        for fix in ground.fixtures:
            shp = fix.shape
            if not isinstance(shp, b2ChainShape):
                continue
            verts_world = [ground.transform * v for v in shp.vertices]
            if len(verts_world) >= 2 and verts_world[0] == verts_world[-1]:
                verts_world = verts_world[:-1]
            verts_px = [(offset_x + vx * self.PPM, offset_y + vy * self.PPM) for (vx, vy) in verts_world]
            if len(verts_px) >= 2:
                arcade.draw_line_strip(verts_px, (40, 160, 90), 1)

    def _draw_car(self, offset_x: float, offset_y: float, alpha=255):
        # fill tris if present (same as viewer’s ordering: chassis before wheels)
        ud = getattr(self.car, "userData", {}) or {}
        tris = ud.get("tris") or []
        cols = ud.get("tri_colors") or []
        if tris and cols and len(tris) == len(cols):
            for (a, b, c), col in zip(tris, cols):
                ax, ay = self.car.GetWorldPoint(a)
                bx, by = self.car.GetWorldPoint(b)
                cx, cy = self.car.GetWorldPoint(c)
                arcade.draw_triangle_filled(
                    offset_x + ax * self.PPM, offset_y + ay * self.PPM,
                    offset_x + bx * self.PPM, offset_y + by * self.PPM,
                    offset_x + cx * self.PPM, offset_y + cy * self.PPM,
                    (int(col[0]), int(col[1]), int(col[2]), alpha)
                )

        # chassis outline
        chassis_shape = self.car.fixtures[0].shape
        verts_world = [self.car.GetWorldPoint(v) for v in chassis_shape.vertices]
        verts_px = [(offset_x + vx * self.PPM, offset_y + vy * self.PPM) for (vx, vy) in verts_world]
        arcade.draw_polygon_outline(verts_px, (150, 200, 255, alpha), 1)

        # wheels on top
        for wbody in self.wheels:
            cx, cy = wbody.position
            cx, cy = offset_x + cx * self.PPM, offset_y + cy * self.PPM
            r_px = wbody.fixtures[0].shape.radius * self.PPM
            arcade.draw_circle_filled(cx, cy, r_px, (90, 90, 90, alpha))
            arcade.draw_circle_outline(cx, cy, r_px, (220, 220, 220, alpha), 1)
            # spoke
            spoke_len = r_px * 0.92
            ang = wbody.angle
            x2 = cx + spoke_len * math.cos(ang)
            y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, (0, 0, 0, alpha), 1)

    # ---------- arcade callbacks ----------
    def on_update(self, dt: float):
        if self.world is None:
            return

        # step controller + physics (same timing as viewer)
        self.ctrl.step(self.world, self.car, self.wheels, self.joints)
        self.world.Step(1.0 / HZ, 6, 2)

        # follow car (smooth like viewer)
        bx, by = self.car.position
        self.camera_x += 0.12 * (bx * self.PPM - self.camera_x)
        self.camera_y += 0.12 * (by * self.PPM - self.camera_y)

        self.elapsed += dt
        # recycle terrain if dead or time up
        if self.elapsed > self.sim_t or (self.car.position[1] < -10):
            self._build_new_world()

    def on_draw(self):
        # same pattern as viewer: no start_render()
        self.clear()

        # offsets to center camera
        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        # terrain & car
        self._draw_terrain(offset_x, offset_y)
        self._draw_car(offset_x, offset_y, alpha=255)

        # HUD: use draw_text like your viewer (accept the warning)
        dist = max(0.0, float(self.car.position[0]) - float(self.start_x))
        arcade.draw_text(f"{dist:6.1f} m", 4, self.height - 16, arcade.color.WHITE, 10)

        # optional: emit a 128×128 RGB frame for your LED pipeline
        if self.frame_callback is not None:
            pil_img = arcade.get_image()              # window buffer
            pil_img = pil_img.resize((self.logical_w, self.logical_h))
            frame = np.asarray(pil_img)[..., :3].copy()  # RGBA->RGB
            self.frame_callback(frame)

    def on_key_press(self, symbol: int, modifiers: int):
        if symbol in (arcade.key.Q, arcade.key.ESCAPE):
            self.close()
        elif symbol == arcade.key.SPACE:
            self._build_new_world()

# ---------------- runner ----------------
def main():
    # window_scale=4 => 512×512 window rendering the 128×128 logical canvas
    _ = MatrixRunner128(difficulty_scale=1.0, seed=None, window_scale=4, ppm=DEFAULT_PPM, sim_t=120.0)
    arcade.run()

if __name__ == "__main__":
    main()
