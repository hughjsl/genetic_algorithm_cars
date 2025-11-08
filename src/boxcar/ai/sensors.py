# src/boxcar/ai/sensors.py
from __future__ import annotations
import math
import numpy as np
from Box2D import b2RayCastCallback

class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0
    def ReportFixture(self, fixture, point, normal, fraction):
        if fixture.body in self.ignore:
            return -1.0  # ignore car & wheels
        # ignore non-ground (optional): uncomment next 3 lines if you only want terrain hits
        # if not isinstance(fixture.shape, b2ChainShape):
        #     return -1.0
        self.fraction = fraction
        return fraction  # take nearest hit

def sense(world, car, wheels, *, default_angles=(-60,-40,-20,0,20,40,60), max_len=22.0) -> np.ndarray:
    # get angles from car.userData if present
    ud = getattr(car, "userData", {}) or {}
    angles_deg = ud.get("ray_angles_deg", list(default_angles))
    cx, cy = car.worldCenter
    theta = car.angle
    out = []
    ignore = {car, *wheels}
    for a in angles_deg:
        ang = theta + math.radians(float(a))
        dx, dy = math.cos(ang), math.sin(ang)
        p1 = (cx, cy); p2 = (cx + dx*max_len, cy + dy*max_len)
        cb = _HitFirst(ignore); world.RayCast(cb, p1, p2)
        d = cb.fraction * max_len
        out.append(d / max_len)
    # proprioception
    vx, vy = car.linearVelocity
    out += [math.sin(theta), math.cos(theta)]
    out += [np.clip(vx/20.0, -1, 1), np.clip(vy/20.0, -1, 1)]
    out += [np.clip(car.angularVelocity/10.0, -1, 1)]
    return np.asarray(out, dtype=np.float32)