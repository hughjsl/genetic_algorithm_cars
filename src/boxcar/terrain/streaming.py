# src/boxcar/terrain/streaming.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional
import math
import numpy as np

from Box2D import b2World, b2_staticBody, b2EdgeShape


# ------------------ small spline helper ------------------
def _hermite_segment(x0, y0, m0, x1, y1, m1, n=40):
    xs = np.linspace(x0, x1, n, dtype=np.float32)
    t = (xs - x0) / (x1 - x0 + 1e-9)
    h00 =  2*t**3 - 3*t**2 + 1
    h10 =      t**3 - 2*t**2 + t
    h01 = -2*t**3 + 3*t**2
    h11 =      t**3 -     t**2
    dx = (x1 - x0)
    ys = h00*y0 + h10*m0*dx + h01*y1 + h11*m1*dx
    return xs, ys


# ------------------ streaming terrain -------------------
@dataclass
class StreamParams:
    # flowy “park” feel
    roll_amp: Tuple[float, float] = (0.6, 2.0)
    roll_len: Tuple[float, float] = (8.0, 18.0)
    ramp_deg: Tuple[float, float] = (8.0, 16.0)
    land_deg: Tuple[float, float] = (-14.0, -8.0)
    gap: Tuple[float, float]      = (2.0, 6.0)
    table_len: Tuple[float, float] = (6.0, 14.0)

    seg_len_m: float = 80.0         # nominal chunk length to append
    max_slope: float = 0.75         # slope guard (|dy/dx|)
    step_px: float   = 2.5          # ~meters between poly points

    keep_ahead: float  = 240.0      # how much is kept ahead of the car
    drop_behind: float = 160.0      # how much behind is trimmed


class StreamingTerrain:
    """
    Infinite, momentum-friendly terrain:
      - Alternates roller sections with jump/table features.
      - Uses Hermite blending to keep slopes continuous.
      - Grows forward on demand, trims old points behind.
    """
    def __init__(self, rng: np.random.Generator, params: Optional[StreamParams] = None):
        self.rng = rng
        self.p = params or StreamParams()
        self.x: List[float] = [0.0]
        self.y: List[float] = [0.0]
        self.m: float = 0.0  # last slope dy/dx

    @property
    def x_arr(self) -> np.ndarray:
        return np.asarray(self.x, dtype=np.float32)

    @property
    def y_arr(self) -> np.ndarray:
        return np.asarray(self.y, dtype=np.float32)

    # ---- internals ----
    def _append_poly(self, xs: np.ndarray, ys: np.ndarray):
        if len(self.x) > 0:
            xs = xs[1:]
            ys = ys[1:]
        self.x.extend(map(float, xs))
        self.y.extend(map(float, ys))

    def _clip_local_slope(self, xs: np.ndarray, ys: np.ndarray, mmax: float) -> np.ndarray:
        ys = ys.copy()
        for i in range(2, len(xs)):
            dx = xs[i] - xs[i - 1]
            dy = ys[i] - ys[i - 1]
            m = dy / (dx + 1e-9)
            if abs(m) > mmax:
                dy = math.copysign(mmax * dx, dy)
                ys[i] = ys[i - 1] + dy
        return ys

    def _roller(self, L: float):
        x0, y0, m0 = self.x[-1], self.y[-1], self.m
        lam = float(self.rng.uniform(*self.p.roll_len))
        amp = float(self.rng.uniform(*self.p.roll_amp))
        k = max(1, int(round(L / lam)))
        L_actual = k * lam
        x1 = x0 + L_actual
        m1 = float(self.rng.uniform(-0.05, 0.05))

        xs, ys = _hermite_segment(x0, y0, m0, x1, y0, m1, n=max(40, int(L_actual / self.p.step_px)))
        s = 2 * math.pi / lam
        ys = ys + amp * np.sin((xs - x0) * s)
        ys = self._clip_local_slope(xs, ys, self.p.max_slope)
        self.m = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2] + 1e-9)
        self._append_poly(xs, ys)

    def _jump_pair(self):
        x0, y0, m0 = self.x[-1], self.y[-1], self.m
        Lr = self.rng.uniform(6.0, 10.0)
        launch_deg = self.rng.uniform(*self.p.ramp_deg)
        m_launch = math.tan(math.radians(launch_deg))

        xs1, ys1 = _hermite_segment(x0, y0, m0, x0 + Lr, y0 + m_launch * Lr, m_launch,
                                    n=max(30, int(Lr / self.p.step_px)))
        ys1 = self._clip_local_slope(xs1, ys1, self.p.max_slope)

        mode = self.rng.choice(["gap", "table"], p=[0.45, 0.55])
        if mode == "gap":
            gap = self.rng.uniform(*self.p.gap)
            xm0, ym0 = xs1[-1], ys1[-1]
            xs2 = np.linspace(xm0, xm0 + gap, max(6, int(gap / self.p.step_px)), dtype=np.float32)
            ys2 = np.linspace(ym0, ym0 - 0.25 * gap, len(xs2), dtype=np.float32)  # gentle drop while airborne (visual)
        else:
            tab = self.rng.uniform(*self.p.table_len)
            xm0, ym0 = xs1[-1], ys1[-1]
            xs2, ys2 = _hermite_segment(xm0, ym0, m_launch, xm0 + tab, ym0, m_launch,
                                        n=max(24, int(tab / self.p.step_px)))

        land_deg = self.rng.uniform(*self.p.land_deg)
        m_land = math.tan(math.radians(land_deg))
        Ld = self.rng.uniform(8.0, 14.0)
        xe = xs2[-1] + Ld
        ye = ys2[-1] + m_land * Ld
        xs3, ys3 = _hermite_segment(xs2[-1], ys2[-1], m_launch, xe, ye, m_land,
                                    n=max(30, int(Ld / self.p.step_px)))

        xs = np.concatenate([xs1, xs2[1:], xs3[1:]], axis=0)
        ys = np.concatenate([ys1, ys2[1:], ys3[1:]], axis=0)
        ys = self._clip_local_slope(xs, ys, self.p.max_slope)
        self.m = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2] + 1e-9)
        self._append_poly(xs, ys)

    def _append_segment(self, want_len: float):
        if self.rng.random() < 0.5:
            self._roller(want_len)
        else:
            self._jump_pair()
            remain = max(0.0, want_len - (self.x[-1] - self.x[-2]))
            if remain > 12.0:
                self._roller(remain)

    # ---- public API ----
    def ensure_ahead(self, ref_x: float):
        need = ref_x + self.p.keep_ahead
        while self.x[-1] < need:
            self._append_segment(self.p.seg_len_m)

    def drop_behind(self, ref_x: float) -> int:
        cutoff = ref_x - self.p.drop_behind
        if cutoff <= self.x[0]:
            return 0
        idx = next((i for i, xv in enumerate(self.x) if xv >= cutoff), None)
        if idx is None or idx < 2:
            return 0
        self.x = self.x[idx - 1:]
        self.y = self.y[idx - 1:]
        return idx - 1


# ----------------- Box2D attach/rebuild (EdgeShape only) -----------------
def _sanitize_vertices(dx: np.ndarray, dy: np.ndarray) -> list[tuple[float, float]]:
    # cast to float64 → Python float later
    x = np.asarray(dx, dtype=np.float64)
    y = np.asarray(dy, dtype=np.float64)

    # drop non-finite
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        return []

    # drop exact duplicates / near duplicates (keep strictly advancing x or noticeable move)
    keep = [0]
    last = 0
    for i in range(1, x.size):
        if abs(x[i] - x[last]) > 1e-9 or abs(y[i] - y[last]) > 1e-9:
            keep.append(i)
            last = i
    x, y = x[keep], y[keep]
    if x.size < 2:
        return []

    # hand back as Python float tuples
    return [(float(xi), float(yi)) for xi, yi in zip(x, y)]

def _attach_open_chain_fixture(body, verts, *, friction=1.0, restitution=0.0):
    """
    Version-proof ground: create many EdgeShape segment fixtures (works on every pybox2d build).
    """
    fixtures = []
    verts = _sanitize_vertices(verts)
    for i in range(len(verts) - 1):
        v1 = verts[i]
        v2 = verts[i + 1]
        es = b2EdgeShape(vertices=(v1, v2))
        fixtures.append(
            body.CreateFixture(shape=es, density=0.0, friction=friction, restitution=restitution)
        )
    return fixtures


def add_streaming_chain(world: b2World,
                        terrain: StreamingTerrain,
                        y_offset: float = 0.0,
                        user_flag_key: str = "is_ground"):
    """
    Create one static ground body and attach an open chain as EdgeShape segments.
    """
    body = world.CreateStaticBody(position=(0, 0), userData={user_flag_key: True})
    xs = terrain.x_arr
    ys = terrain.y_arr + y_offset
    verts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    _attach_open_chain_fixture(body, verts, friction=1.0, restitution=0.0)
    return body


def rebuild_chain(body, terrain: StreamingTerrain, y_offset: float = 0.0):
    """
    Replace the terrain chain. Recreate the static body to avoid stale fixtures.
    """
    world = body.world
    user_data = getattr(body, "userData", None)
    world.DestroyBody(body)

    new_body = world.CreateStaticBody(position=(0, 0), userData=user_data or {"is_ground": True})
    xs = terrain.x_arr
    ys = terrain.y_arr + y_offset
    verts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    _attach_open_chain_fixture(new_body, verts, friction=1.0, restitution=0.0)
    return new_body
