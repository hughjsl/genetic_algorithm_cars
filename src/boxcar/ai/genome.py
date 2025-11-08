# src/boxcar/ai/genome.py
from __future__ import annotations
import numpy as np

def init_population(n, n_params, rng):
    return rng.normal(0, 0.2, size=(n, n_params)).astype(np.float32)

def mutate(weights, rng, sigma=0.1, p=0.1):
    mask = rng.random(weights.shape) < p
    noise = rng.normal(0, sigma, size=weights.shape).astype(np.float32)
    return weights + mask * noise

def crossover(p1, p2, rng):
    # uniform crossover
    mask = rng.random(p1.shape) < 0.5
    child = p1.copy()
    child[mask] = p2[mask]
    return child
