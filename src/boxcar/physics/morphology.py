# src/boxcar/physics/morphology.py
from __future__ import annotations
import math
from typing import List, Tuple
import numpy as np
from Box2D import (
    b2PolygonShape, b2CircleShape, b2FixtureDef, b2_dynamicBody, b2WheelJointDef
)

# constants used by old builder; re-use feel
WHEEL_DENSITY = 2.5
WHEEL_FRICTION = 1.6
BASE_TORQUE_PER_M2 = 90.0
MIN_TORQUE = 20.0

def _poly_area_and_centroid(verts):
    a2 = 0.0; cx = 0.0; cy = 0.0
    n = len(verts)
    for i in range(n):
        x1,y1 = verts[i]; x2,y2 = verts[(i+1)%n]
        c = x1*y2 - x2*y1
        a2 += c; cx += (x1+x2)*c; cy += (y1+y2)*c
    if abs(a2) < 1e-9: return 0.0, 0.0, 0.0
    area = abs(a2)*0.5; cx /= (3.0*a2); cy /= (3.0*a2)
    return area, cx, cy

def _triangulate_star(verts, center):
    n = len(verts)
    return [(center, verts[i], verts[(i+1)%n]) for i in range(n)]

def _clamp(v, lo, hi): return max(lo, min(hi, v))

def _rand_pastel_rgba(alpha: int = 110):
    import random
    h = random.random() * 360.0
    s = np.random.uniform(0.25, 0.45)
    v = np.random.uniform(0.86, 0.97)
    c = v * s
    x = c * (1 - abs(((h / 60.0) % 2) - 1))
    m = v - c
    if   0 <= h < 60:   r, g, b = c, x, 0
    elif 60 <= h <120:  r, g, b = x, c, 0
    elif 120<= h <180:  r, g, b = 0, c, x
    elif 180<= h <240:  r, g, b = 0, x, c
    elif 240<= h <300:  r, g, b = x, 0, c
    else:               r, g, b = c, 0, x
    R, G, B = int((r+m)*255), int((g+m)*255), int((b+m)*255)
    return (R, G, B, alpha)

def decode_morph_genes(g: np.ndarray):
    """Return a dict with chassis verts, wheel params, suspension, rays, motor, torque."""
    assert g.shape[0] >= 36, "expected ≥36 morph genes"
    # 0) base angles for a car-ish hull (forward-facing semicircle)
    base_deg = np.linspace(-100, +80, 6, dtype=np.float32)  # 6 verts
    # 1) angle offsets + radial scales
    dtheta = np.clip(g[0:6], -20, 20)
    scale  = np.clip(g[6:12], 0.7, 2.0)
    y_drop = _clamp(float(g[12]), -0.5, 0.2)

    # Build verts in CCW
    verts: List[Tuple[float,float]] = []
    for i in range(6):
        ang = math.radians(float(base_deg[i] + dtheta[i]))
        rx = 1.2 * scale[i]
        ry = 0.80 * scale[i]
        x = rx*math.cos(ang)
        y = ry*math.sin(ang) + y_drop
        verts.append((x, y))
    # Sort by angle around centroid to enforce simple CCW
    cx = sum(v[0] for v in verts)/6.0; cy = sum(v[1] for v in verts)/6.0
    verts = sorted(verts, key=lambda p: math.atan2(p[1]-cy, p[0]-cx))

    # 2) wheels + motor/torque
    rL = _clamp(float(g[13]), 0.45, 0.90)
    rR = _clamp(float(g[14]), 0.45, 0.90)
    motor_scale = _clamp(float(g[15]), 6.0, 30.0)
    torque_mul  = _clamp(float(g[16]), 0.5, 2.4)
    idxL = int(round(_clamp(float(g[17]), 0, 5)))
    idxR = int(round(_clamp(float(g[18]), 0, 5)))
    if idxR == idxL: idxR = (idxL+3)%6  # force separation

    # 3) suspension axis + offsets + params
    axisDegL = _clamp(float(g[19]), -25, 25)
    axisDegR = _clamp(float(g[20]), -25, 25)
    axL = (math.sin(math.radians(axisDegL)), math.cos(math.radians(axisDegL)))
    axR = (math.sin(math.radians(axisDegR)), math.cos(math.radians(axisDegR)))
    offLx = _clamp(float(g[21]), -0.10, 0.10)
    offLy = _clamp(float(g[22]), -0.10, 0.10)
    offRx = _clamp(float(g[23]), -0.10, 0.10)
    offRy = _clamp(float(g[24]), -0.10, 0.10)
    freqL = _clamp(float(g[25]), 2.0, 8.0)
    dampL = _clamp(float(g[26]), 0.3, 1.0)
    freqR = _clamp(float(g[27]), 2.0, 8.0)
    dampR = _clamp(float(g[28]), 0.3, 1.0)

    # 4) ray angles (7)
    rayDeg = np.clip(g[29:36], -80, 80).astype(np.float32)
    rayDeg = list(np.asarray(rayDeg).tolist())

    return dict(
        verts=verts,
        rL=rL, rR=rR,
        idxL=idxL, idxR=idxR,
        axisL=axL, axisR=axR,
        offL=(offLx,offLy), offR=(offRx,offRy),
        freqL=freqL, dampL=dampL, freqR=freqR, dampR=dampR,
        motor_scale=motor_scale,
        torque_mul=torque_mul,
        ray_angles=rayDeg,
    )

def spawn_car_from_genes(world, pos, morph):
    # --- coerce verts to plain floats (avoid numpy.float32) ---
    verts_np = morph["verts"]
    verts = [(float(x), float(y)) for (x, y) in verts_np]   # <-- add this

    area, ccx, ccy = _poly_area_and_centroid(verts)
    tris = _triangulate_star(verts, (ccx, ccy))
    cols = [_rand_pastel_rgba(110) for _ in tris]

    chassis = world.CreateDynamicBody(
        position=(float(pos[0]), float(pos[1])),                          # <-- coerce
        type=b2_dynamicBody,
        fixtures=b2FixtureDef(
            shape=b2PolygonShape(vertices=verts),                         # <-- now pure floats
            density=1.0, friction=0.35
        ),
        linearDamping=0.08, angularDamping=1.8,
    )
    chassis.userData = {
        "tris": tris, "tri_colors": cols,
        "area_m2": float(area),
        "ray_angles_deg": morph["ray_angles"],  # already list of Python floats
    }

    # wheel fixtures
    fixL = b2FixtureDef(shape=b2CircleShape(radius=float(morph["rL"])), density=2.5, friction=1.6)
    fixR = b2FixtureDef(shape=b2CircleShape(radius=float(morph["rR"])), density=2.5, friction=1.6)

    anchorL = (float(verts[morph["idxL"]][0]), float(verts[morph["idxL"]][1]))
    anchorR = (float(verts[morph["idxR"]][0]), float(verts[morph["idxR"]][1]))
    left_pos  = (float(pos[0] + anchorL[0]),  float(pos[1] + anchorL[1]  - 0.10))
    right_pos = (float(pos[0] + anchorR[0]), float(pos[1] + anchorR[1] - 0.10))

    wL = world.CreateDynamicBody(position=left_pos,  fixtures=fixL, bullet=True)
    wR = world.CreateDynamicBody(position=right_pos, fixtures=fixR, bullet=True)

    torque = max(MIN_TORQUE, BASE_TORQUE_PER_M2 * float(morph["torque_mul"]) * float(area))

    # localAxisA, localAnchorB also need native floats
    axLx, axLy = float(morph["axisL"][0]), float(morph["axisL"][1])
    axRx, axRy = float(morph["axisR"][0]), float(morph["axisR"][1])
    offLx, offLy = float(morph["offL"][0]), float(morph["offL"][1])
    offRx, offRy = float(morph["offR"][0]), float(morph["offR"][1])

    jL = b2WheelJointDef(
        bodyA=chassis, bodyB=wL,
        localAnchorA=anchorL, localAnchorB=(offLx, offLy),
        localAxisA=(axLx, axLy), enableMotor=True,
        motorSpeed=-float(morph["motor_scale"]),
        maxMotorTorque=float(torque),
        frequencyHz=float(morph["freqL"]), dampingRatio=float(morph["dampL"]),
    )
    jR = b2WheelJointDef(
        bodyA=chassis, bodyB=wR,
        localAnchorA=anchorR, localAnchorB=(offRx, offRy),
        localAxisA=(axRx, axRy), enableMotor=True,
        motorSpeed=-float(morph["motor_scale"]),
        maxMotorTorque=float(torque),
        frequencyHz=float(morph["freqR"]), dampingRatio=float(morph["dampR"]),
    )

    JL = world.CreateJoint(jL); JR = world.CreateJoint(jR)
    return chassis, (wL, wR), (JL, JR)
