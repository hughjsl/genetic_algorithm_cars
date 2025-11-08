# src/boxcar/ai/controller.py
from __future__ import annotations
import numpy as np
from .nn import MLP
from .sensors import sense

class CarController:
    def __init__(self, layer_sizes, weights, drive_speed=10.0, smoothing=0.2):
        self.net = MLP(layer_sizes, weights)
        self.drive_speed = float(drive_speed)   # rad/s scale (may come from morph genes)
        self._alpha = float(np.clip(smoothing, 0.0, 1.0))  # EMA smoothing for action
        self._u_prev = 0.0

    def step(self, world, car, wheels, joints):
        # sensors expect (world, car, wheels)
        obs = sense(world, car, wheels)
        [u_raw] = self.net.forward(obs)  # scalar in [-1, 1]

        # smooth the command a little to avoid Box2D chatter
        u = self._alpha * u_raw + (1.0 - self._alpha) * self._u_prev
        self._u_prev = float(u)

        target = float(u) * self.drive_speed
        for j in joints:
            j.motorSpeed = target
