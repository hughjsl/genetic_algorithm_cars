# src/boxcar/ai/ga.py
from __future__ import annotations
import numpy as np
from boxcar.physics.world import make_world
from boxcar.physics.car_builder import spawn_simple_car
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.terrain.generator import stochastic_hills
from .controller import CarController
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.nn import MLP

MORPH_LEN = 36  # as defined above

def morph_bounds():
    # order matches decode_morph_genes() mapping
    lo = np.array([-20]*6 + [0.7]*6 + [-0.5] +
                  [0.45,0.45, 6.0, 0.5, 0.0, 0.0] +   # rL,rR,motor, torque, idxL, idxR (idx bounds later clipped 0..5)
                  [-25,-25, -0.10,-0.10,-0.10,-0.10, 2.0,0.3, 2.0,0.3] +
                  [-80]*7, dtype=np.float32)
    hi = np.array([+20]*6 + [2.0]*6 + [0.2] +
                  [0.90,0.90,30.0, 2.4, 5.0, 5.0] +
                  [+25,+25, +0.10,+0.10,+0.10,+0.10, 8.0,1.0, 8.0,1.0] +
                  [+80]*7, dtype=np.float32)
    return lo, hi

def _split(genome: np.ndarray, layer_sizes):
    W = MLP.param_count(layer_sizes)
    weights = genome[:W]
    morph_g = genome[W:W+MORPH_LEN]
    return weights, morph_g

def evaluate(genome, layer_sizes, sim_t=12.0, hz=60, seed=0):
    world = make_world()
    x, y = stochastic_hills(seed=seed, length=800.0, step=2.0, floor_y=0.0,
                            taper_m=50.0, num_bumps=80, amp_range=(1.0,16.0),
                            width_range=(1.0,10.0), roughness=0.5, max_slope=0.50)
    add_chain_ground(world, x, y)

    # split and build morphology
    weights, morph_g = _split(genome, layer_sizes)
    morph = decode_morph_genes(morph_g)

    sx = float(x[0] + 2.0)
    sy = float(np.interp(sx, x, y)) + 1.5
    car, wheels, joints = spawn_car_from_genes(world, pos=(sx, sy), morph=morph)

    ctrl = CarController(layer_sizes, weights, drive_speed=morph["motor_scale"], smoothing=0.2)

    steps = int(sim_t * hz)
    last_x = car.position[0]
    stalled = 0
    best = 0.0

    for _ in range(steps):
        ctrl.step(world, car, wheels, joints)
        world.Step(1.0/hz, 6, 2)
        cx = car.position[0]
        best = max(best, cx - sx)
        if cx - last_x < 0.005: stalled += 1
        else: stalled = 0
        if stalled > 2*hz: break
        if car.position[1] < -5: break
        last_x = cx

    return float(max(0.0, best))

def evolve(layer_sizes, pop_size=40, gens=30, elite=6, seed=0):
    rng = np.random.default_rng(seed)
    W = MLP.param_count(layer_sizes)
    G = W + MORPH_LEN

    # init population: NN weights N(0,0.2), morph genes uniform in bounds
    pop = np.empty((pop_size, G), dtype=np.float32)
    # weights
    pop[:, :W] = rng.normal(0, 0.2, size=(pop_size, W))
    # morph
    lo, hi = morph_bounds()  # see below
    pop[:, W:] = rng.uniform(lo, hi, size=(pop_size, MORPH_LEN))

    for g in range(gens):
        fits = np.zeros(pop_size, dtype=np.float32)
        for i in range(pop_size):
            f = evaluate(pop[i], layer_sizes, sim_t=12.0, hz=60, seed=g*3+0)
            f += evaluate(pop[i], layer_sizes, sim_t=12.0, hz=60, seed=g*3+1)
            fits[i] = f
        idx = np.argsort(-fits)
        print(f"[gen {g}] best={fits[idx[0]]:.2f} mean={fits.mean():.2f}")

        np.save("live_best.npy", pop[idx[0]])
        np.save("live_best_fit.npy", fits[idx[0]])

        # elitism
        new = [pop[idx[j]].copy() for j in range(elite)]

        # crossover + mutation with **separate** strategies for weights vs morph
        from .genome import crossover
        while len(new) < pop_size:
            a, b = rng.choice(idx[:max(10, elite*3)], 2, replace=True)
            child = crossover(pop[a], pop[b], rng)

            # mutate weights (Gaussian sparse)
            maskW = rng.random(W) < 0.10
            child[:W][maskW] += rng.normal(0, 0.15, size=maskW.sum())

            # mutate morph (Gaussian dense-ish) then clip
            maskM = rng.random(MORPH_LEN) < 0.20
            child[W:][maskM] += rng.normal(0, 0.10, size=maskM.sum())
            lo, hi = morph_bounds()
            child[W:] = np.clip(child[W:], lo, hi)

            new.append(child)
        pop = np.stack(new, axis=0)

    # pick best on held-out seed
    final = np.array([evaluate(p, layer_sizes, sim_t=12.0, hz=60, seed=999) for p in pop])
    return pop[int(np.argmax(final))]
