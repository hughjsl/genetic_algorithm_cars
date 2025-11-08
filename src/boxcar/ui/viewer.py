# src/boxcar/ui/viewer.py
import math
from typing import List, Tuple

import arcade
import numpy as np
from Box2D import b2ChainShape, b2ContactListener

from boxcar.physics.world import make_world
from boxcar.physics.car_builder import spawn_simple_car
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.terrain.generator import rolling_hills, stochastic_hills

PPM = 40.0                # pixels per meter
CAMERA_SMOOTH = 0.12
WORLD_Y_OFFSET = 20.0     # lift the whole ground by this many meters
GAP_PX = 80.0             # break drawing if consecutive verts jump more than this (px)


def _height_at(xq: float, xs: np.ndarray, ys: np.ndarray) -> float:
    return float(np.interp(xq, xs, ys))


class DebugContactListener(b2ContactListener):
    def __init__(self, ground):
        super().__init__()
        self.ground = ground

    def BeginContact(self, contact):
        # Uncomment for debugging contacts not involving the ground
        # a, b = contact.fixtureA.shape, contact.fixtureB.shape
        # if not isinstance(a, b2ChainShape) and not isinstance(b, b2ChainShape):
        #     print("[contact] non-ground bodies touched")
        pass


class BoxCarViewer(arcade.Window):
    def __init__(self):
        super().__init__(1000, 600, "BoxCar2D Viewer")

        # Physics world
        self.world = make_world()

        # Terrain (open polyline; generator does NOT repeat the first vertex at the end)
        x, y = stochastic_hills(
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

        # Create ground, shifted up
        self.ground = add_chain_ground(self.world, x, y, y_offset=WORLD_Y_OFFSET)

        # Optional: contact debug
        # self.world.contactListener = DebugContactListener(self.ground)

        # Spawn car slightly ahead of the first vertex, above shifted ground
        spawn_x = float(x[0] + 2.0)
        spawn_y = _height_at(spawn_x, x, y) + WORLD_Y_OFFSET + 1.5
        self.car, self.wheels, self.joints = spawn_simple_car(self.world, pos=(spawn_x, spawn_y))

        # Camera (track in pixels)
        self.camera_x = self.car.position[0] * PPM
        self.camera_y = self.car.position[1] * PPM

        self.sim_time = 0.0

    # --- Simulation step ---
    def on_update(self, delta_time: float):
        self.world.Step(1 / 60, 6, 2)
        self.sim_time += delta_time

        target_px = self.car.position[0] * PPM
        target_py = self.car.position[1] * PPM
        self.camera_x += CAMERA_SMOOTH * (target_px - self.camera_x)
        self.camera_y += CAMERA_SMOOTH * (target_py - self.camera_y)

    # --- Rendering ---
    def on_draw(self):
        self.clear()

        # Use window size (avoid globals inside methods)
        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        # Draw terrain as an OPEN polyline; never close first->last
        for f in self.ground.fixtures:
            shp = f.shape
            if not isinstance(shp, b2ChainShape):
                continue

            # Local vertices -> world via ground transform
            verts_world = [self.ground.transform * v for v in shp.vertices]

            # If someone ever adds a closing vertex equal to the first, drop it
            if len(verts_world) >= 2 and verts_world[0] == verts_world[-1]:
                verts_world = verts_world[:-1]

            # World -> screen
            verts_px: List[Tuple[float, float]] = [
                (offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world
            ]
            if len(verts_px) < 2:
                continue

            # Split on big gaps so we don't draw a long "teleport" line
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

        # --- draw wheels: solid discs + a spoke that rotates ---
        for wbody in self.wheels:
            cx, cy = wbody.position
            cx, cy = offset_x + cx * PPM, offset_y + cy * PPM
            r_px = wbody.fixtures[0].shape.radius * PPM
            # filled disc
            arcade.draw_circle_filled(cx, cy, r_px, arcade.color.DARK_GRAY)
            arcade.draw_circle_outline(cx, cy, r_px, arcade.color.LIGHT_GRAY, 2)
            # spoke (angle uses body angle)
            spoke_len = r_px * 0.92
            ang = wbody.angle
            x2 = cx + spoke_len * math.cos(ang)
            y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, arcade.color.BLACK, 2)

        # --- draw chassis as colored translucent triangles (pretty) ---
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

        # chassis outline on top (nice crisp edge)
        chassis_shape = self.car.fixtures[0].shape
        verts_world = [self.car.GetWorldPoint(v) for v in chassis_shape.vertices]
        verts_px = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
        arcade.draw_polygon_outline(verts_px, arcade.color.LIGHT_BLUE, 2)


def main():
    BoxCarViewer()
    arcade.run()


if __name__ == "__main__":
    main()
