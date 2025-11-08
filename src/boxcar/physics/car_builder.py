# src/boxcar/physics/car_builder.py
from __future__ import annotations

import math
import random
from typing import List, Tuple

from Box2D import (
    b2PolygonShape,
    b2CircleShape,
    b2FixtureDef,
    b2_dynamicBody,
    b2WheelJointDef,
)

# =============================================================================
# Tunables
# =============================================================================
DRIVE_DIR: float        = -1.0   # +1 or -1; flip if wheels spin the wrong way
MOTOR_SPEED: float      = 10.0   # rad/s target for both wheels

BASE_WHEEL_R: float     = 0.60   # meters
WHEEL_DENSITY: float    = 2.5
WHEEL_FRICTION: float   = 1.6

# Suspension feel (WheelJoint spring + damper)
SUSP_FREQ_HZ: float     = 3    # 3–6 is car-like
SUSP_DAMP_RATIO: float  = 0.7    # 0=no damping, 1=critical

# Visual “offset shock” effects
AXIS_TILT_DEG: float    = 18.0   # max tilt of suspension axis (deg)
AXLE_OFFSET_MAX: float  = 0.10   # wheel localAnchorB random offset (m)

# Drivetrain strength
TORQUE_PER_M2: float    = 90.0   # N·m per m^2 of chassis area (per wheel)
MIN_TORQUE: float       = 20.0   # floor per wheel so tiny bodies still move


# =============================================================================
# Helper geometry / color
# =============================================================================
def _poly_area_and_centroid(verts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    Returns (area, cx, cy) for a simple polygon in local coordinates.
    Area is positive (m^2). Centroid uses standard shoelace/centroid formula.
    """
    a2 = 0.0  # twice signed area
    cx = 0.0
    cy = 0.0
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        cross = x1 * y2 - x2 * y1
        a2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if a2 == 0.0:
        return 0.0, 0.0, 0.0
    area = abs(a2) * 0.5
    cx /= (3.0 * a2)
    cy /= (3.0 * a2)
    return area, cx, cy


def _triangulate_star(verts: List[Tuple[float, float]], center: Tuple[float, float]):
    """Return triangles radiating from a central point: (center, v_i, v_{i+1})."""
    tris = []
    n = len(verts)
    if n < 3:
        return tris
    for i in range(n):
        a = verts[i]
        b = verts[(i + 1) % n]
        tris.append((center, a, b))
    return tris


def _rand_pastel_rgba(alpha: int = 110) -> Tuple[int, int, int, int]:
    """Random pastel RGBA."""
    h = random.random() * 360.0
    s = random.uniform(0.25, 0.45)
    v = random.uniform(0.86, 0.97)
    c = v * s
    x = c * (1 - abs(((h / 60.0) % 2) - 1))
    m = v - c
    if   0 <= h < 60:   r,g,b = c,x,0
    elif 60 <= h <120:  r,g,b = x,c,0
    elif 120<= h <180:  r,g,b = 0,c,x
    elif 180<= h <240:  r,g,b = 0,x,c
    elif 240<= h <300:  r,g,b = x,0,c
    else:               r,g,b = c,0,x
    R,G,B = int((r+m)*255), int((g+m)*255), int((b+m)*255)
    return (R, G, B, alpha)


def _rand_axis_tilt() -> Tuple[float, float]:
    """Random unit vector near 'up' (0,1), tilted within ±AXIS_TILT_DEG."""
    base = math.radians(random.uniform(-AXIS_TILT_DEG, AXIS_TILT_DEG))
    # axis in chassis-local space
    ax = math.sin(base)
    ay = math.cos(base)
    return (ax, ay)


# =============================================================================
# Builder
# =============================================================================
def spawn_simple_car(world, pos: Tuple[float, float] = (0.0, 3.0)):
    """
    Create a BoxCar-style vehicle:
      * Convex polygon chassis (physics)
      * Star of translucent, pastel triangles (visuals) radiating from centroid
      * Two dynamic wheels with wheel joints (suspension + motors)
      * Motor torque per wheel ∝ polygon area (TORQUE_PER_M2)
      * Small random axle/axis offsets for that compliant “shock” look
    Returns: (chassis, (wheelL, wheelR), (jointL, jointR))
    """

    # --- Chassis polygon (low, wide) ---
    chassis_verts: List[Tuple[float, float]] = [
        (-1.15, -0.30),
        (-0.30, -0.48),
        ( 0.65, -0.42),
        ( 1.15, -0.12),
        ( 0.20,  0.38),
        (-0.85,  0.28),
    ]

    chassis = world.CreateDynamicBody(
        position=pos,
        type=b2_dynamicBody,
        fixtures=b2FixtureDef(
            shape=b2PolygonShape(vertices=chassis_verts),
            density=1.0,
            friction=0.35,   # lower so belly can slide if it bottoms
        ),
        linearDamping=0.08,
        angularDamping=1.8,
    )

    # --- Visual triangles (centroid star) & area for torque scaling ---
    area_m2, cx, cy = _poly_area_and_centroid(chassis_verts)
    tris = _triangulate_star(chassis_verts, (cx, cy))
    cols = [_rand_pastel_rgba(110) for _ in tris]
    chassis.userData = {
        "tris": tris,               # list of (center, v_i, v_{i+1}) in chassis-local coords
        "tri_colors": cols,         # matching RGBA colors
        "area_m2": area_m2,         # used for torque scaling
    }

    # --- Wheels (dynamic) ---
    r = BASE_WHEEL_R
    wheel_fix = b2FixtureDef(
        shape=b2CircleShape(radius=r),
        density=WHEEL_DENSITY,
        friction=WHEEL_FRICTION,
        restitution=0.0,
    )

    # Place wheel bodies roughly under these chassis-local anchors
    anchorL_local = (-1.00, -0.46)
    anchorR_local = (+1.00, -0.46)

    # Wheel body initial positions (world space), slightly below anchors
    left_pos  = (pos[0] + anchorL_local[0],  pos[1] + anchorL_local[1] - 0.10)
    right_pos = (pos[0] + anchorR_local[0], pos[1] + anchorR_local[1] - 0.10)

    wL = world.CreateDynamicBody(position=left_pos,  fixtures=wheel_fix, bullet=True)
    wR = world.CreateDynamicBody(position=right_pos, fixtures=wheel_fix, bullet=True)

    # --- Suspension wheel joints with motor ---
    # Small axle offsets in wheel-local space (gives a subtle compliance look)
    ax_off_L = (random.uniform(-AXLE_OFFSET_MAX, AXLE_OFFSET_MAX),
                random.uniform(-AXLE_OFFSET_MAX, AXLE_OFFSET_MAX))
    ax_off_R = (random.uniform(-AXLE_OFFSET_MAX, AXLE_OFFSET_MAX),
                random.uniform(-AXLE_OFFSET_MAX, AXLE_OFFSET_MAX))

    # Random suspension axis tilt (in chassis-local space)
    axisL = _rand_axis_tilt()
    axisR = _rand_axis_tilt()

    # Torque scaling with chassis area (per wheel)
    torque_per_wheel = max(MIN_TORQUE, TORQUE_PER_M2 * area_m2)

    jL_def = b2WheelJointDef(
        bodyA=chassis,
        bodyB=wL,
        localAnchorA=anchorL_local,
        localAnchorB=ax_off_L,            # slight axle offset (compliance look)
        localAxisA=axisL,                  # suspension axis in chassis-local coords
        enableMotor=True,
        motorSpeed=DRIVE_DIR * MOTOR_SPEED,
        maxMotorTorque=torque_per_wheel,
        frequencyHz=SUSP_FREQ_HZ,
        dampingRatio=SUSP_DAMP_RATIO,
    )

    jR_def = b2WheelJointDef(
        bodyA=chassis,
        bodyB=wR,
        localAnchorA=anchorR_local,
        localAnchorB=ax_off_R,
        localAxisA=axisR,
        enableMotor=True,
        motorSpeed=DRIVE_DIR * MOTOR_SPEED,
        maxMotorTorque=torque_per_wheel,
        frequencyHz=SUSP_FREQ_HZ,
        dampingRatio=SUSP_DAMP_RATIO,
    )

    JL = world.CreateJoint(jL_def)
    JR = world.CreateJoint(jR_def)

    return chassis, (wL, wR), (JL, JR)
