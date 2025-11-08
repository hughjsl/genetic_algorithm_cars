from dataclasses import dataclass
from typing import Tuple
from .world import make_world
from .car_builder import spawn_simple_car
from boxcar.terrain.generator import flat, ramp, rolling_hills, piecewise_slopes, hills_plus_plateaus
from ..terrain.box_ground import add_chain_ground

@dataclass
class SimCfg:
    dt: float = 1/60
    max_seconds: float = 20.0
    stall_vx_threshold: float = 0.05
    stall_time: float = 1.5

@dataclass
class SimMetrics:
    distance: float
    time: float

def run_one(seed: int, cfg: SimCfg) -> Tuple[SimMetrics, float]:
    world = make_world()
    x, y = hills_plus_plateaus(seed=42)
    add_chain_ground(world, x, y)
    car, _, _ = spawn_simple_car(world)

    t = 0.0
    dt = cfg.dt
    last_x = float(car.position[0])
    still_t = 0.0

    while t < cfg.max_seconds:
        world.Step(dt, 6, 2)
        t += dt
        dx = float(car.position[0]) - last_x
        last_x = float(car.position[0])

        if abs(dx)/dt < cfg.stall_vx_threshold:
            still_t += dt
            if still_t >= cfg.stall_time:
                break
        else:
            still_t = 0.0

    return SimMetrics(distance=float(car.position[0]), time=t), float(car.position[1])
