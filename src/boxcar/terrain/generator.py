import numpy as np
from typing import Tuple, Optional

def flat(length: float = 800.0, step: float = 2.0, y0: float = 0.0,
         pre_roll: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
    x = np.arange(-pre_roll, length + step, step, dtype=np.float32)
    y = np.full_like(x, y0, dtype=np.float32)
    return x, y

def rolling_hills(
    seed: int,
    *,
    length: float = 800.0,
    step: float = 2.0,
    base_y: float = 0.0,
    amp: float = 5.0,
    freq: float = 0.015,
    jitter: float = 0.2,
    y_floor: Optional[float] = None,     # <- new: hard minimum for y
    endpoints_to_floor: bool = True,     # <- new: start & end exactly at y_floor
    taper_m: float = 40.0,               # <- new: how quickly ends ease to floor
    max_slope: Optional[float] = 0.20    # <- new: clamp |dy/dx| if set (m/m)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sinusoidal 'rolling hills' with noise, constrained so:
      * y >= y_floor everywhere
      * x=0 and x=length sit at y_floor (if endpoints_to_floor)
      * optional slope clamp to avoid wedge-y kinks
    Returns x,y as float32 arrays (strictly increasing x).
    """
    rng = np.random.default_rng(seed)
    x = np.arange(0.0, length + step, step, dtype=np.float32)

    # Base profile + noise
    phase = rng.uniform(0, 2*np.pi)
    y = base_y + amp * np.sin(2*np.pi*freq*x + phase)
    if jitter:
        y = y + rng.normal(0.0, jitter, size=x.shape)

    # Floor
    if y_floor is None:
        y_floor = base_y
    y = np.maximum(y, y_floor)

    # Ease both endpoints to the floor (smoothly)
    if endpoints_to_floor and taper_m > 0:
        def smoothstep01(z):
            z = np.clip(z, 0.0, 1.0)
            return z*z*(3.0 - 2.0*z)

        left_w  = 1.0 - smoothstep01(x / taper_m)              # 1 → 0 over [0, taper_m]
        right_w = 1.0 - smoothstep01((length - x) / taper_m)   # 1 → 0 over [L-taper, L]
        w = np.maximum(left_w, right_w)                        # strongest pull near ends
        y = y_floor + (y - y_floor) * (1.0 - w)

        # Ensure exact floor at the boundaries
        y[0] = y_floor
        y[-1] = y_floor

    # Optional slope clamp (prevents tiny zig-zags making near-vertical micro-edges)
    if max_slope is not None:
        dx = step
        m = np.diff(y) / dx
        m = np.clip(m, -max_slope, max_slope)
        y = y[0] + np.concatenate([[0.0], np.cumsum(m*dx)])

        # Reapply floor & endpoints after clamping
        y = np.maximum(y, y_floor)
        if endpoints_to_floor:
            y[0] = y_floor
            y[-1] = y_floor

    return x.astype(np.float32), y.astype(np.float32)

def stochastic_hills(
    seed: int,
    *,
    length: float = 800.0,
    step: float = 2.0,
    floor_y: float = 0.0,
    taper_m: float = 50.0,          # smooth fade to floor at both ends
    num_bumps: int = 8,             # how many random hills
    amp_range: Tuple[float, float] = (2.5, 8.0),   # hill heights
    width_range: Tuple[float, float] = (18.0, 65.0),  # Gaussian widths (m)
    roughness: float = 0.15,        # small extra smooth irregularity (0 = off)
    max_slope: float | None = 0.22  # clamp |dy/dx| if you want to avoid kinks
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Random smooth hills built as a sum of positive Gaussians, windowed to hit floor at ends.
    Properties:
      • y(x) ≥ floor_y for all x
      • y(0) = y(L) = floor_y (exact)
      • No periodic pattern; shape controlled by random bumps
    """
    rng = np.random.default_rng(seed)
    x = np.arange(0.0, length + step, step, dtype=np.float32)
    y = np.zeros_like(x, dtype=np.float32)

    # Smooth window that is 0 at the ends and ~1 in the middle
    def smoothstep01(z):
        z = np.clip(z, 0.0, 1.0)
        return z*z*(3.0 - 2.0*z)

    if taper_m <= 0:
        win = np.ones_like(x)
    else:
        left  = smoothstep01(x / taper_m)
        right = smoothstep01((length - x) / taper_m)
        win = np.minimum(left, right)  # 0 at ends, 1 in middle

    # Place random positive Gaussian bumps away from the very ends
    xmin = taper_m * 0.75
    xmax = length - taper_m * 0.75
    for _ in range(num_bumps):
        c = rng.uniform(xmin, xmax)                         # center
        w = rng.uniform(*width_range)                       # width (std-like, not FWHM)
        a = rng.uniform(*amp_range)                         # amplitude
        y += a * np.exp(-0.5 * ((x - c) / w) ** 2)

    # Add a small smooth irregularity field (coarse random control points, cubic-ish interp)
    if roughness > 0.0:
        grid_step = max(30.0, width_range[0])               # coarse grid
        xs = np.arange(0.0, length + 1e-6, grid_step, dtype=np.float32)
        ys = rng.uniform(-1.0, 1.0, size=xs.shape).astype(np.float32)
        # smooth via two passes of moving-average (cheap low-pass)
        k = 3
        for _ in range(2):
            ys = np.convolve(ys, np.ones(k)/k, mode="same")
        y += roughness * np.interp(x, xs, ys)

    # Apply window to guarantee y=0 at ends, then lift by floor_y
    y = win * np.maximum(0.0, y)
    y += floor_y

    # Optional slope clamp to avoid sharp micro-edges
    if max_slope is not None and max_slope > 0:
        dx = step
        m = np.diff(y) / dx
        m = np.clip(m, -max_slope, max_slope)
        y = y[0] + np.concatenate([[0.0], np.cumsum(m * dx)]).astype(np.float32)

        # Re-enforce floor and endpoints exactly
        y = np.maximum(y, floor_y)
        y[0] = floor_y
        y[-1] = floor_y

    return x.astype(np.float32), y.astype(np.float32)

def ramp(seed: int = 0, length: float = 800.0, step: float = 2.0, slope: float = 0.02) -> Tuple[np.ndarray, np.ndarray]:
    x = np.arange(0.0, length + step, step, dtype=np.float32)
    y = slope * x
    return x, y

def piecewise_slopes(seed: int, *, length: float = 800.0, seg_len: float = 20.0,
                     max_slope: float = 0.12) -> Tuple[np.ndarray, np.ndarray]:
    """Random segments with clamped slope; continuous but not smooth."""
    rng = np.random.default_rng(seed)
    num_segs = int(length // seg_len)
    slopes = rng.uniform(-max_slope, max_slope, size=num_segs).astype(np.float32)
    xs = [0.0]
    ys = [0.0]
    for m in slopes:
        xs.append(xs[-1] + seg_len)
        ys.append(ys[-1] + m * seg_len)
    # densify to ~2 m spacing for the chain
    x = np.arange(0.0, xs[-1] + 2.0, 2.0, dtype=np.float32)
    y = np.interp(x, xs, ys).astype(np.float32)
    return x, y

def hills_plus_plateaus(seed: int, *, length: float = 800.0, step: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Mix of flats and bumps; good test track."""
    rng = np.random.default_rng(seed)
    x = np.arange(0.0, length + step, step, dtype=np.float32)
    y = np.zeros_like(x)
    # add a few gaussian bumps
    centers = rng.uniform(100, length-100, size=4)
    widths  = rng.uniform(30, 80, size=4)
    amps    = rng.uniform(3, 8, size=4)
    for c, w, a in zip(centers, widths, amps):
        y += a * np.exp(-0.5 * ((x - c) / w) ** 2)
    # small noise for texture
    y += rng.normal(0, 0.1, size=x.shape)
    return x, y
