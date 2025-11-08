# scripts/view_random_car.py
from __future__ import annotations
import math
import random
from typing import List, Tuple

import arcade
import numpy as np
from Box2D import (
    b2ChainShape, b2PolygonShape, b2CircleShape, b2FixtureDef,
    b2_dynamicBody, b2WheelJointDef, b2RayCastCallback
)

from boxcar.physics.world import make_world
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.terrain.generator import stochastic_hills

# -------------------- View + Physics Params --------------------
PPM = 25.0
CAMERA_SMOOTH = 0.12
WORLD_Y_OFFSET = 20.0

RAY_ANGLES_DEG = (-60, -40, -20, 0, 20, 40, 60)
RAY_MAX_LEN = 22.0  # meters

# Suspension/drive feel
SUSP_FREQ_HZ = (3.0, 6.0)       # random in range
SUSP_DAMP = (0.6, 0.9)
DRIVE_SPEED = 10.0              # rad/s
TORQUE_PER_M2 = 90.0
MIN_TORQUE = 20.0

# -------------------- Helpers --------------------
def _poly_area_and_centroid(verts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    a2 = 0.0; cx = 0.0; cy = 0.0
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]; x2, y2 = verts[(i + 1) % n]
        cross = x1 * y2 - x2 * y1
        a2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(a2) < 1e-9:
        return 0.0, 0.0, 0.0
    area = abs(a2) * 0.5
    cx /= (3.0 * a2); cy /= (3.0 * a2)
    return area, cx, cy

def _triangulate_star(verts: List[Tuple[float, float]], center: Tuple[float, float]):
    n = len(verts)
    return [(center, verts[i], verts[(i + 1) % n]) for i in range(n)] if n >= 3 else []

def _rand_pastel_rgba(alpha: int = 110) -> Tuple[int, int, int, int]:
    h = random.random() * 360.0
    s = random.uniform(0.25, 0.45); v = random.uniform(0.86, 0.97)
    c = v * s; x = c * (1 - abs(((h / 60.0) % 2) - 1)); m = v - c
    if   0 <= h < 60:   r,g,b = c,x,0
    elif 60 <= h <120:  r,g,b = x,c,0
    elif 120<= h <180:  r,g,b = 0,c,x
    elif 180<= h <240:  r,g,b = 0,x,c
    elif 240<= h <300:  r,g,b = x,0,c
    else:               r,g,b = c,0,x
    R,G,B = int((r+m)*255), int((g+m)*255), int((b+m)*255)
    return (R, G, B, alpha)

def _random_convex_polygon(rng: random.Random, n_verts=6,
                           rx=(0.8, 1.3), ry=(0.5, 0.9)) -> List[Tuple[float, float]]:
    """
    Generate a simple car-like convex polygon by sampling angles around the origin
    and assigning radii in x/y for a low, wide hull. Returns CCW verts.
    """
    n = max(4, min(8, n_verts))
    angles = sorted([rng.uniform(-math.pi*0.1, math.pi*0.9) for _ in range(n)])  # forward-biased
    verts = []
    for a in angles:
        rxi = rng.uniform(*rx); ryi = rng.uniform(*ry)
        # low & wide
        x = rxi * math.cos(a)
        y = ryi * math.sin(a) - 0.35  # drop the whole hull down a bit
        verts.append((x, y))
    # ensure convex-ish ordering by sorting by angle; minor fix: rotate so lowest y is first
    i0 = min(range(len(verts)), key=lambda i: (verts[i][1], verts[i][0]))
    verts = verts[i0:] + verts[:i0]
    return verts

# -------------------- Raycast for visualization --------------------
class _HitFirst(b2RayCastCallback):
    def __init__(self): super().__init__(); self.fraction = 1.0; self.point = None
    def ReportFixture(self, fixture, point, normal, fraction):
        self.fraction = fraction; self.point = point
        return fraction  # terminate at first hit

def cast_rays(world, car, angles_deg=RAY_ANGLES_DEG, max_len=RAY_MAX_LEN):
    cx, cy = car.worldCenter
    theta = car.angle
    results = []
    for a in angles_deg:
        ang = theta + math.radians(a)
        dx, dy = math.cos(ang), math.sin(ang)
        p1 = (cx, cy)
        p2 = (cx + dx*max_len, cy + dy*max_len)
        cb = _HitFirst()
        world.RayCast(cb, p1, p2)
        hit_p = cb.point if cb.point is not None else p2
        frac = cb.fraction
        results.append((p1, hit_p, frac))
    return results

# -------------------- Random car builder (self-contained) --------------------
def spawn_random_car(world, pos=(0.0, 3.0), rng: random.Random | None = None):
    rng = rng or random.Random()

    # Random convex chassis
    verts = _random_convex_polygon(rng, n_verts=rng.randint(5, 7))
    area, cx, cy = _poly_area_and_centroid(verts)
    tris = _triangulate_star(verts, (cx, cy))
    colors = [_rand_pastel_rgba(110) for _ in tris]

    chassis = world.CreateDynamicBody(
        position=pos,
        type=b2_dynamicBody,
        fixtures=b2FixtureDef(shape=b2PolygonShape(vertices=verts), density=1.0, friction=0.35),
        linearDamping=0.08, angularDamping=1.8,
    )
    chassis.userData = {"tris": tris, "tri_colors": colors, "area_m2": area}

    # Wheels (random radius in a modest range)
    rL = rng.uniform(0.50, 0.75)
    rR = rng.uniform(0.50, 0.75)
    wfixL = b2FixtureDef(shape=b2CircleShape(radius=rL), density=2.5, friction=1.6, restitution=0.0)
    wfixR = b2FixtureDef(shape=b2CircleShape(radius=rR), density=2.5, friction=1.6, restitution=0.0)

    # Anchors: pick two hull vertices far apart horizontally
    xs = [v[0] for v in verts]
    i_min = int(np.argmin(xs)); i_max = int(np.argmax(xs))
    anchorL = verts[i_min]
    anchorR = verts[i_max]

    # Wheel body starting positions (slightly below anchors)
    left_pos = (pos[0] + anchorL[0], pos[1] + anchorL[1] - 0.10)
    right_pos = (pos[0] + anchorR[0], pos[1] + anchorR[1] - 0.10)
    wL = world.CreateDynamicBody(position=left_pos, fixtures=wfixL, bullet=True)
    wR = world.CreateDynamicBody(position=right_pos, fixtures=wfixR, bullet=True)

    # Slight random axis tilt + axle offset
    def rand_axis_tilt():
        deg = random.uniform(-18.0, 18.0)
        rad = math.radians(deg)
        return (math.sin(rad), math.cos(rad))
    axisL = rand_axis_tilt(); axisR = rand_axis_tilt()
    ax_off_L = (random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.10))
    ax_off_R = (random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.10))

    torque_per_wheel = max(MIN_TORQUE, TORQUE_PER_M2 * area)

    jL = b2WheelJointDef(
        bodyA=chassis, bodyB=wL,
        localAnchorA=anchorL, localAnchorB=ax_off_L,
        localAxisA=axisL, enableMotor=True,
        motorSpeed=-DRIVE_SPEED,  # - sign drives right; flip if wrong
        maxMotorTorque=torque_per_wheel,
        frequencyHz=random.uniform(*SUSP_FREQ_HZ),
        dampingRatio=random.uniform(*SUSP_DAMP),
    )
    jR = b2WheelJointDef(
        bodyA=chassis, bodyB=wR,
        localAnchorA=anchorR, localAnchorB=ax_off_R,
        localAxisA=axisR, enableMotor=True,
        motorSpeed=-DRIVE_SPEED,
        maxMotorTorque=torque_per_wheel,
        frequencyHz=random.uniform(*SUSP_FREQ_HZ),
        dampingRatio=random.uniform(*SUSP_DAMP),
    )
    JL = world.CreateJoint(jL); JR = world.CreateJoint(jR)

    return chassis, (wL, wR), (JL, JR)

# -------------------- Viewer --------------------
class RandomCarViewer(arcade.Window):
    def __init__(self):
        super().__init__(1000, 600, "Random BoxCar Viewer")
        self.rng = random.Random(42)
        self._build_world_and_terrain()
        self._spawn_car()

        self.camera_x = self.car.position[0] * PPM
        self.camera_y = self.car.position[1] * PPM
        self.sim_time = 0.0

    def _build_world_and_terrain(self):
        self.world = make_world()
        # Aperiodic hills (same recipe as your viewer, adjust if needed)
        self.x, self.y = stochastic_hills(  # <-- store on self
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

    def _spawn_car(self):
        spawn_x = float(self.x[0] + 2.0)
        spawn_y = float(np.interp(spawn_x, self.x, self.y)) + WORLD_Y_OFFSET + 1.7
        self.car, self.wheels, self.joints = spawn_random_car(self.world, pos=(spawn_x, spawn_y), rng=self.rng)

    def on_key_press(self, symbol: int, modifiers: int):
        if symbol == arcade.key.SPACE:
            # wipe car + joints + wheels, spawn a new random one
            for j in list(self.world.joints): self.world.DestroyJoint(j)
            for b in list(self.world.bodies):
                if b is self.ground: continue
                self.world.DestroyBody(b)
            self._spawn_car()
        elif symbol == arcade.key.N:
            # new terrain and new car
            # clear everything, rebuild
            for j in list(self.world.joints): self.world.DestroyJoint(j)
            for b in list(self.world.bodies): self.world.DestroyBody(b)
            self._build_world_and_terrain()
            self._spawn_car()

    def on_update(self, dt: float):
        self.world.Step(1/60, 6, 2)
        self.sim_time += dt
        target_px = self.car.position[0] * PPM
        target_py = self.car.position[1] * PPM
        self.camera_x += CAMERA_SMOOTH * (target_px - self.camera_x)
        self.camera_y += CAMERA_SMOOTH * (target_py - self.camera_y)

    def on_draw(self):
        self.clear()
        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        # --- draw terrain as open polyline (using body transform) ---
        for f in self.ground.fixtures:
            shp = f.shape
            if isinstance(shp, b2ChainShape):
                verts_world = [self.ground.transform * v for v in shp.vertices]
                if len(verts_world) >= 2:
                    pts = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
                    # split on big gaps just in case
                    GAP_PX = 80.0
                    batch = [pts[0]]
                    for i in range(1, len(pts)):
                        x0, y0 = pts[i-1]; x1, y1 = pts[i]
                        if abs(x1-x0) > GAP_PX or abs(y1-y0) > GAP_PX:
                            if len(batch) >= 2: arcade.draw_line_strip(batch, arcade.color.AMAZON, 2)
                            batch = [pts[i]]
                        else:
                            batch.append(pts[i])
                    if len(batch) >= 2: arcade.draw_line_strip(batch, arcade.color.AMAZON, 2)

        # --- sensor rays ---
        rays = cast_rays(self.world, self.car, RAY_ANGLES_DEG, RAY_MAX_LEN)
        for (p1, p2, frac) in rays:
            x1 = offset_x + p1[0] * PPM; y1 = offset_y + p1[1] * PPM
            x2 = offset_x + p2[0] * PPM; y2 = offset_y + p2[1] * PPM
            # color: red (close) -> green (far)
            t = max(0.0, min(1.0, frac))
            col = (int(255*(1-t)), int(255*t), 64)
            arcade.draw_line(x1, y1, x2, y2, col, 2)
            arcade.draw_circle_filled(x2, y2, 3, col)

        # --- wheels: filled discs + rotating spoke ---
        for wb in self.wheels:
            cx, cy = wb.position; cx, cy = offset_x + cx * PPM, offset_y + cy * PPM
            r_px = wb.fixtures[0].shape.radius * PPM
            arcade.draw_circle_filled(cx, cy, r_px, arcade.color.DARK_GRAY)
            arcade.draw_circle_outline(cx, cy, r_px, arcade.color.LIGHT_GRAY, 2)
            ang = wb.angle; spoke_len = r_px * 0.92
            x2 = cx + spoke_len * math.cos(ang); y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, arcade.color.BLACK, 2)

        # --- chassis: pastel centroid-star triangles ---
        ud = getattr(self.car, "userData", {}) or {}
        tris = ud.get("tris") or []; cols = ud.get("tri_colors") or []
        if tris and cols and len(tris) == len(cols):
            for (a, b, c), col in zip(tris, cols):
                ax, ay = self.car.GetWorldPoint(a)
                bx, by = self.car.GetWorldPoint(b)
                cx, cy = self.car.GetWorldPoint(c)
                arcade.draw_triangle_filled(offset_x + ax*PPM, offset_y + ay*PPM,
                                            offset_x + bx*PPM, offset_y + by*PPM,
                                            offset_x + cx*PPM, offset_y + cy*PPM, col)
        # outline
        poly = self.car.fixtures[0].shape
        verts_world = [self.car.GetWorldPoint(v) for v in poly.vertices]
        pts = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx,vy) in verts_world]
        arcade.draw_polygon_outline(pts, arcade.color.LIGHT_BLUE, 2)


def main():
    RandomCarViewer()
    arcade.run()

if __name__ == "__main__":
    main()
