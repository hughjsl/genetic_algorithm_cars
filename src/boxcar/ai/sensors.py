# src/boxcar/ai/sensors.py
from __future__ import annotations
import math
from typing import Iterable, Tuple
import numpy as np
from Box2D import b2RayCastCallback


# ---------------- Ray-based sensing (unchanged interface) ----------------
class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0  # 1.0 => no hit within segment

    def ReportFixture(self, fixture, point, normal, fraction):
        if fixture.body in self.ignore:
            return -1.0  # ignore car & wheels
        # If you ever want to restrict to terrain only, you can check fixture.userData here.
        self.fraction = fraction
        return fraction  # take nearest hit


def sense(world, car, wheels, *,
          default_angles=(-60, -40, -20, 0, 20, 40, 60),
          max_len=22.0) -> np.ndarray:
    """
    Returns a normalized observation vector:
      [ 7 ray distances (0..1), sin(theta), cos(theta),
        vx/20 clipped, vy/20 clipped, omega/10 clipped ]
    """
    ud = getattr(car, "userData", {}) or {}
    angles_deg = ud.get("ray_angles_deg", list(default_angles))

    cx, cy = car.worldCenter
    theta = car.angle
    ignore = {car, *wheels}
    out = []

    for a in angles_deg:
        ang = theta + math.radians(float(a))
        dx, dy = math.cos(ang), math.sin(ang)
        p1 = (cx, cy)
        p2 = (cx + dx * max_len, cy + dy * max_len)
        cb = _HitFirst(ignore)
        world.RayCast(cb, p1, p2)
        d = cb.fraction * max_len
        out.append(d / max_len)

    # proprioception
    vx, vy = car.linearVelocity
    out += [math.sin(theta), math.cos(theta)]
    out += [np.clip(vx / 20.0, -1, 1), np.clip(vy / 20.0, -1, 1)]
    out += [np.clip(car.angularVelocity / 10.0, -1, 1)]
    return np.asarray(out, dtype=np.float32)


# ---------------- Terrain lookahead probe (now supports live updates) ----------------
class TerrainProbe:
    """
    Preprocess the (x,y) terrain polyline into a uniform grid so we can
    sample height, slope (dy/dx) and curvature (d2y/dx2) ahead of the car cheaply.

    Methods:
      - set_curves(xs, ys): replace underlying curves (for streaming terrain)
      - height_at(x):      interpolated height at world x
      - sample_window(x0, distances): arrays (h, s, c2) at x0 + distances
    """

    def __init__(self, xs: np.ndarray, ys: np.ndarray, step: float = 0.25):
        self.step = float(step)
        # Internals populated by _build_from_curves
        self.xmin: float = 0.0
        self.xmax: float = 0.0
        self.gx: np.ndarray = np.empty(0, dtype=np.float32)
        self.gy: np.ndarray = np.empty(0, dtype=np.float32)
        self.dyg: np.ndarray = np.empty(0, dtype=np.float32)
        self.d2yg: np.ndarray = np.empty(0, dtype=np.float32)
        self.set_curves(xs, ys)  # build once

    # ---- public API ----
    def set_curves(self, xs: np.ndarray, ys: np.ndarray) -> None:
        """
        Replace the probe’s source polyline and rebuild the uniform grid.
        Call this whenever your streaming terrain grows/changes.
        """
        self._build_from_curves(xs, ys, self.step)

    def height_at(self, x: float) -> float:
        i = int(np.clip((x - self.xmin) / self.step, 0, len(self.gx) - 1))
        return float(self.gy[i])

    def sample_window(self, x0: float, distances: Iterable[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return arrays (h, s, c2) for points x = x0 + distances.
          h  = height
          s  = slope  (dy/dx)
          c2 = curvature (d2y/dx2)
        All arrays are float32 and match len(distances).
        """
        d = np.asarray(distances, dtype=np.float32)
        xp = x0 + d
        idx = np.clip(((xp - self.xmin) / self.step).astype(np.int32), 0, len(self.gx) - 1)
        return self.gy[idx], self.dyg[idx], self.d2yg[idx]

    # ---- internals ----
    def _build_from_curves(self, xs: np.ndarray, ys: np.ndarray, step: float) -> None:
        xs = np.asarray(xs, dtype=np.float32)
        ys = np.asarray(ys, dtype=np.float32)
        assert xs.ndim == 1 and ys.ndim == 1 and xs.size == ys.size and xs.size > 1, \
            "TerrainProbe expects 1D xs/ys with the same length (>1)."

        # Ensure strictly increasing x (Box2D chain should already respect this)
        if not np.all(xs[1:] >= xs[:-1]):
            order = np.argsort(xs)
            xs = xs[order]
            ys = ys[order]

        self.xmin = float(xs[0])
        self.xmax = float(xs[-1])

        gx = np.arange(self.xmin, self.xmax, step, dtype=np.float32)
        # If the range is tiny (rare), at least include the last point
        if gx.size < 2:
            gx = np.linspace(self.xmin, self.xmax, num=2, dtype=np.float32)

        gy = np.interp(gx, xs, ys).astype(np.float32)
        dyg = np.gradient(gy, step).astype(np.float32)
        d2yg = np.gradient(dyg, step).astype(np.float32)

        self.gx, self.gy, self.dyg, self.d2yg = gx, gy, dyg, d2yg
