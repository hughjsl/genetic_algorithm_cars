# src/boxcar/ai/controller.py
from __future__ import annotations
from typing import Optional
import numpy as np

from .nn import MLP
from .sensors import sense  # your existing ray/ego sensor vector
# NOTE: you'll add TerrainProbe to sensors.py (as discussed):
#   class TerrainProbe: ... sample_window(...), height_at(...)
try:
    from .sensors import TerrainProbe  # type: ignore
except Exception:  # allow running without the probe class present
    TerrainProbe = None  # type: ignore

# ---------- Terrain look-ahead defaults (tweak as you like) ----------
LOOKAHEAD_M: float = 60        # how far ahead to sample (meters)
LOOKAHEAD_SAMPLES: int = 64      # number of samples between x..x+LOOKAHEAD_M
INCLUDE_SLOPES: bool = True      # add dy/dx
INCLUDE_CURV: bool = True        # add d2y/dx2
H_REL_SCALE: float = 5.0         # normalize height deltas by ~5 m range
CURV_SCALE: float = 2.0          # scale curvature before clipping


class CarController:
    """
    NN controller. By default uses your existing `sensors.sense(...)` vector.
    If a TerrainProbe is attached via `set_terrain_probe(...)`, we append a
    look-ahead profile (heights [+ slopes + curvature]) to the input vector.
    """

    def __init__(self,
                 layer_sizes,
                 weights,
                 drive_speed: float = 10.0,
                 smoothing: float = 0.2,
                 lookahead_m: float = LOOKAHEAD_M,
                 lookahead_samples: int = LOOKAHEAD_SAMPLES,
                 include_slopes: bool = INCLUDE_SLOPES,
                 include_curvature: bool = INCLUDE_CURV):
        self.net = MLP(layer_sizes, weights)
        self.drive_speed = float(drive_speed)                    # rad/s scale (genetic in your code)
        self._alpha = float(np.clip(smoothing, 0.0, 1.0))        # EMA smoothing
        self._u_prev = 0.0

        # probe config (can be overridden per-controller)
        self.terrain_probe: Optional["TerrainProbe"] = None
        self.lookahead_m = float(lookahead_m)
        self.lookahead_samples = int(lookahead_samples)
        self.include_slopes = bool(include_slopes)
        self.include_curvature = bool(include_curvature)

        # precompute sample distances (uniform)
        self._dists = np.linspace(0.0, self.lookahead_m, self.lookahead_samples, dtype=np.float32)

    # ---- optional helper: lets the spawner attach a probe built from (x,y) ----
    def set_terrain_probe(self, probe: Optional["TerrainProbe"]) -> None:
        self.terrain_probe = probe

    # ---- optional helper: compute expected input width given a base ray/ego dim ----
    @staticmethod
    def extra_lookahead_dim(lookahead_samples: int = LOOKAHEAD_SAMPLES,
                            include_slopes: bool = INCLUDE_SLOPES,
                            include_curvature: bool = INCLUDE_CURV) -> int:
        add = lookahead_samples                    # heights
        if include_slopes:
            add += lookahead_samples
        if include_curvature:
            add += lookahead_samples
        return add

    def _build_obs(self, world, car, wheels) -> np.ndarray:
        """Concatenate your existing sense(...) vector with optional terrain probe features."""
        # 1) existing rays/ego/features
        base = sense(world, car, wheels)                 # shape (B,)
        parts = [base]

        # 2) optional terrain look-ahead
        probe = self.terrain_probe
        if probe is not None:
            cx = float(car.position[0])

            # raw samples from the preprocessed uniform grid
            h, s, c2 = probe.sample_window(cx, self._dists)

            # normalize to be ~[-1,1]
            h0 = probe.height_at(cx)                     # baseline at current x
            h_rel = (h - h0) / H_REL_SCALE              # heights relative to local ground
            h_rel = h_rel.astype(np.float32)

            if self.include_slopes:
                s_n = np.clip(s, -1.0, 1.0).astype(np.float32)
                parts.append(s_n)

            if self.include_curvature:
                c2_n = np.clip(c2 * CURV_SCALE, -1.0, 1.0).astype(np.float32)
                parts.append(c2_n)

            parts.append(h_rel)  # (append heights last or first—order just must match training)

        return np.concatenate(parts, axis=-1).astype(np.float32)

    def step(self, world, car, wheels, joints):
        # Build observation
        obs = self._build_obs(world, car, wheels)

        # Forward pass (scalar in [-1, 1])
        [u_raw] = self.net.forward(obs)

        # Smooth command to avoid Box2D chatter
        u = self._alpha * u_raw + (1.0 - self._alpha) * self._u_prev
        self._u_prev = float(u)

        # Apply symmetric wheel speeds (you can extend to per-wheel if needed)
        target = float(u) * self.drive_speed
        for j in joints:
            j.motorSpeed = target
