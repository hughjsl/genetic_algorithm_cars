# scripts/visual_trainer.py
from __future__ import annotations

# ---- limit BLAS threads in child processes (set before NumPy import in children) ----
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import time
import json
import multiprocessing as mp
import queue
from dataclasses import dataclass
from typing import List, Optional

import arcade
import numpy as np
from Box2D import b2ChainShape, b2_staticBody, b2RayCastCallback

# ----- your modules -----
from boxcar.physics.world import make_world
from boxcar.terrain.generator import stochastic_hills
from boxcar.terrain.box_ground import add_chain_ground
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.controller import CarController
from boxcar.ai.sensors import TerrainProbe
from boxcar.ai.nn import MLP
from boxcar.ai.genome import crossover
from boxcar.ai.ga import MORPH_LEN, morph_bounds

# ================= viewer constants =================
PPM = 40.0
CAMERA_SMOOTH = 0.12
WORLD_Y_OFFSET = 20.0
GAP_PX = 80.0
WINDOW_W, WINDOW_H = 2000, 1200
RAY_MAX_LEN = 22.0
HZ = 60

# ================= GA / trainer params =================
# Base ray+ego inputs from sensors.sense(...) = 7 rays + [sin, cos, vx, vy, ω] = 12
BASE_RAY_EGO = 12
# Extra look-ahead inputs contributed by the controller's TerrainProbe config
EXTRA_LOOKAHEAD = CarController.extra_lookahead_dim()  # defaults: 24 heights + 24 slopes + 24 curvature = 72
INPUT_DIM = BASE_RAY_EGO + EXTRA_LOOKAHEAD            # e.g., 12 + 72 = 84

# You can change NN depth/width right here, controller & GA adapt automatically.
LAYER_SIZES = [INPUT_DIM, 96, 64, 48, 1]

POP_SIZE = 800
ELITE = 80
MUT_W_RATE = 0.10
MUT_W_STD  = 0.15
MUT_M_RATE = 0.20
MUT_M_STD  = 0.10
SIM_T = 240
TARGET_SCORE = 5000

TERRAINS_PER_GEN = 32
PREBUFFER = 500
EVAL_WORKERS = max(1, mp.cpu_count() - 2)   # leave 2 cores for UI/OS

# ================= checkpointing =================
CHECKPOINT_DIR = "checkpoints"
# CHANGED: use a separate file so we don't clash with your existing run
LIVE_BEST_PATH = "live_best_2.npy"  # kept up-to-date with the best-ever genome (median-based)

@dataclass
class GenBundle:
    gen: int
    seed: int                 # seed of the FIRST terrain (used for playback)
    terrain_x: np.ndarray     # x of the FIRST terrain (used for playback)
    terrain_y: np.ndarray     # y of the FIRST terrain (used for playback)
    best_index: int
    best_fitness: float       # median fitness across the K terrains
    best_genome: np.ndarray
    others_idx: List[int]
    others_genomes: List[np.ndarray]
    diff_scale: float
    hills_params: dict        # params of the FIRST terrain (for info)

# ---------------- difficulty scheduler ----------------
class Difficulty:
    def __init__(self, rng: np.random.Generator, target=TARGET_SCORE):
        self.rng = rng
        self.target = target
        self.scale = 1.00
        self.over_hits = 0
        self.under_hits = 0

    def update(self, best: float):
        if best >= self.target * 1.05:
            self.over_hits += 1
            self.under_hits = 0
        elif best < self.target * 0.40:
            self.under_hits += 1
            self.over_hits = 0
        else:
            self.over_hits = 0
            self.under_hits = 0

        if self.over_hits >= 3 and self.scale < 2.5:
            self.scale *= 1.05
            self.over_hits = 0
            print(f"[diff] Increased difficulty → {self.scale:.3f}")
        if self.under_hits >= 4 and self.scale > 0.7:
            self.scale *= 0.95
            self.under_hits = 0
            print(f"[diff] Decreased difficulty → {self.scale:.3f}")

    def sample_hills_params(self) -> dict:
        s = self.scale
        num_bumps = int(900 + 300 * s)
        amp_lo, amp_hi = 1.0, 16.0 * s**0.6
        width_lo, width_hi = 1.0, max(3.5, 10.0 / (s**0.3))
        roughness = min(0.85, 0.5 * s**0.4)
        max_slope = min(0.75, 0.50 * s**0.25)

        # NOTE: if you want longer tracks, increase this:
        length = 6000.0 + 1500.0 * (s - 1.0)

        return dict(
            length=float(length),
            step=2.0,
            floor_y=0.0,
            taper_m=50.0,
            num_bumps=int(num_bumps),
            amp_range=(float(amp_lo), float(amp_hi)),
            width_range=(float(width_lo), float(width_hi)),
            roughness=float(roughness),
            max_slope=float(max_slope),
        )

# ---------------- evaluation (picklable) ----------------
def _split(genome: np.ndarray):
    W = MLP.param_count(LAYER_SIZES)
    return genome[:W], genome[W:W + MORPH_LEN]

def evaluate_on_terrain(genome: np.ndarray, x: np.ndarray, y: np.ndarray, sim_t: float = SIM_T) -> float:
    world = make_world()
    add_chain_ground(world, x, y, y_offset=WORLD_Y_OFFSET)

    weights, morph_g = _split(genome)
    morph = decode_morph_genes(morph_g)

    sx = float(x[0] + 2.0)
    sy = float(np.interp(sx, x, y)) + WORLD_Y_OFFSET + 1.5
    car, wheels, joints = spawn_car_from_genes(world, pos=(sx, sy), morph=morph)

    # --- attach terrain probe so inputs match controller's expected width ---
    probe = TerrainProbe(x, y, step=0.25)

    ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
    ctrl.set_terrain_probe(probe)

    steps = int(sim_t * HZ)
    last_x = car.position[0]
    best = 0.0
    stalled = 0

    for _ in range(steps):
        ctrl.step(world, car, wheels, joints)
        world.Step(1.0 / HZ, 6, 2)
        cx = car.position[0]
        best = max(best, cx - sx)
        if cx - last_x < 0.005:
            stalled += 1
        else:
            stalled = 0
        if stalled > 2 * HZ:
            break
        if car.position[1] < -10:
            break
        last_x = cx

    return float(max(0.0, best))

def _eval_one(args):
    genome, x, y = args
    return evaluate_on_terrain(genome, x, y, SIM_T)

# ---------------- best-saver helpers ----------------
def _ensure_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass

def _save_best(genome: np.ndarray, fitness: float, gen: int, layer_sizes: List[int], w_count: int) -> None:
    """Save the running best to live_best_2.npy and archive a checkpoint."""
    _ensure_dir(CHECKPOINT_DIR)
    # live pointer
    try:
        np.save(LIVE_BEST_PATH, genome.astype(np.float32))
    except Exception as e:
        print(f"[save] {LIVE_BEST_PATH} failed: {e}")

    # archive snapshot
    snap_name = f"best_in{layer_sizes[0]}_gen{gen}_fit{fitness:.2f}.npy"
    snap_path = os.path.join(CHECKPOINT_DIR, snap_name)
    try:
        np.save(snap_path, genome.astype(np.float32))
    except Exception as e:
        print(f"[save] snapshot failed: {e}")

    # small meta json
    meta = {
        "gen": int(gen),
        "fitness": float(fitness),
        "layer_sizes": list(map(int, layer_sizes)),
        "weights_param_count": int(w_count),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "live_best_path": LIVE_BEST_PATH,
        "snapshot": snap_path,
    }
    try:
        with open(os.path.join(CHECKPOINT_DIR, "best_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        print(f"[save] meta failed: {e}")

# ----------------- resume-from-saved (minimal & self-contained) -----------------
# Light jitter so the cloned population can evolve; tune here if you like.
_JITTER_W_RATE = 0.50
_JITTER_W_STD  = 0.05
_JITTER_M_RATE = 0.35
_JITTER_M_STD  = 0.02

def _load_saved_best(expected_len: int) -> Optional[np.ndarray]:
    try:
        g = np.load(LIVE_BEST_PATH)
    except Exception:
        return None
    g = np.asarray(g).astype(np.float32)
    if g.ndim != 1 or g.size != expected_len:
        return None
    return g

def _mutate_copy(rng: np.random.Generator, child: np.ndarray, W: int,
                 lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    c = child.copy()
    # jitter weights
    if _JITTER_W_RATE > 0 and _JITTER_W_STD > 0:
        maskW = rng.random(W) < _JITTER_W_RATE
        if maskW.any():
            c[:W][maskW] += rng.normal(0, _JITTER_W_STD, maskW.sum()).astype(np.float32)
    # jitter morph
    if _JITTER_M_RATE > 0 and _JITTER_M_STD > 0:
        maskM = rng.random(MORPH_LEN) < _JITTER_M_RATE
        if maskM.any():
            c[W:][maskM] += rng.normal(0, _JITTER_M_STD, maskM.sum()).astype(np.float32)
    c[W:] = np.clip(c[W:], lo, hi)
    return c
# ---------------------------------------------------------------------------------

# ---------------- trainer process ----------------
def trainer_worker(bundle_q: "mp.Queue", stop_ev: "mp.Event", seed: int = 42):
    rng = np.random.default_rng(seed)
    W = MLP.param_count(LAYER_SIZES)
    G = W + MORPH_LEN
    lo, hi = morph_bounds()

    # population init (unchanged default)
    pop = np.empty((POP_SIZE, G), dtype=np.float32)
    pop[:, :W] = rng.normal(0, 0.2, size=(POP_SIZE, W)).astype(np.float32)
    pop[:, W:] = rng.uniform(lo, hi, size=(POP_SIZE, MORPH_LEN)).astype(np.float32)

    # Try to resume from saved best (optional, silent if missing or mismatched)
    best_saved = _load_saved_best(G)
    if best_saved is not None:
        # clone the champion across the population with jitter (individual 0 is exact copy)
        pop[0] = best_saved
        for i in range(1, POP_SIZE):
            pop[i] = _mutate_copy(rng, best_saved, W, lo, hi)
        print("[seed] Population cloned from live_best_2.npy with jitter.")
    else:
        print("[seed] No saved genome found, starting fresh.")

    diff = Difficulty(rng)
    gen = 0

    # ---- global best tracking across the whole run ----
    best_ever_fit = -1.0
    best_ever_genome = None  # type: ignore

    with mp.Pool(processes=EVAL_WORKERS) as pool:
        while not stop_ev.is_set():
            # backpressure
            try:
                if bundle_q.qsize() >= PREBUFFER:
                    time.sleep(0.02)
                    continue
            except Exception:
                pass

            # ------- build K terrains (save the FIRST for playback) -------
            seeds      = []
            params_k   = []
            terrains_x = []
            terrains_y = []
            for _ in range(TERRAINS_PER_GEN):
                s = int(rng.integers(0, 2**31 - 1))
                p = diff.sample_hills_params()
                xk, yk = stochastic_hills(seed=s, **p)
                seeds.append(s); params_k.append(p)
                terrains_x.append(xk); terrains_y.append(yk)

            # ------- evaluate population across K terrains and compute stats -------
            # Collect a POP_SIZE x K matrix so we can take median (selection) and mean (logging).
            fits_matrix = np.zeros((POP_SIZE, TERRAINS_PER_GEN), dtype=np.float32)
            for k in range(TERRAINS_PER_GEN):
                xk, yk = terrains_x[k], terrains_y[k]
                res = pool.map(_eval_one, [(pop[i], xk, yk) for i in range(POP_SIZE)])
                fits_matrix[:, k] = np.asarray(res, dtype=np.float32)

            fits_median = np.median(fits_matrix, axis=1)  # selection metric
            fits_mean   = fits_matrix.mean(axis=1)        # for logs/monitoring

            order    = np.argsort(-fits_median)
            best_i   = int(order[0])
            best_fit = float(fits_median[best_i])  # median-based best

            # ---- update global best & save if improved (median metric) ----
            if best_fit > best_ever_fit:
                best_ever_fit = best_fit
                best_ever_genome = pop[best_i].copy()
                _save_best(best_ever_genome, best_ever_fit, gen, LAYER_SIZES, W)
                print(f"[best] new best-ever @ gen {gen}: {best_ever_fit:.2f} m (median, saved)")

            # choose 5 random others from the non-elites
            k_others = min(5, POP_SIZE - 1)
            pool_idxs = order[ELITE:] if POP_SIZE > ELITE else order[1:]
            if len(pool_idxs) < k_others:
                pool_idxs = order[1:]
            others_idx = list(rng.choice(pool_idxs, size=k_others, replace=False))

            # ------- publish bundle (playback uses the FIRST terrain) -------
            bundle = GenBundle(
                gen=gen,
                seed=seeds[0],
                terrain_x=terrains_x[0].astype(np.float32),
                terrain_y=terrains_y[0].astype(np.float32),
                best_index=best_i,
                best_fitness=best_fit,  # median
                best_genome=pop[best_i].copy(),
                others_idx=others_idx,
                others_genomes=[pop[i].copy() for i in others_idx],
                diff_scale=diff.scale,
                hills_params=params_k[0],
            )
            bundle_q.put(bundle)

            print(
                f"[gen {gen:4d}] best(median)={best_fit:.2f}  "
                f"mean(pop)={fits_mean.mean():.2f}  "
                f"diff={diff.scale:.3f}  K={TERRAINS_PER_GEN}"
            )

            # difficulty update uses the median-based best
            diff.update(best_fit)

            # ------- next generation (elitism + crossover + mutation) -------
            new_pop = [pop[order[j]].copy() for j in range(min(ELITE, POP_SIZE))]
            while len(new_pop) < POP_SIZE:
                a, b = rng.choice(order[:max(10, ELITE * 3)], 2, replace=True)
                child = crossover(pop[a], pop[b], rng)

                # mutate weights
                maskW = rng.random(W) < MUT_W_RATE
                if maskW.any():
                    child[:W][maskW] += rng.normal(0, MUT_W_STD, size=maskW.sum()).astype(np.float32)

                # mutate morph
                maskM = rng.random(MORPH_LEN) < MUT_M_RATE
                if maskM.any():
                    child[W:][maskM] += rng.normal(0, MUT_M_STD, size=maskM.sum()).astype(np.float32)
                child[W:] = np.clip(child[W:], lo, hi)

                new_pop.append(child)

            pop = np.stack(new_pop, axis=0)
            gen += 1

# ---------------- viewer helpers ----------------
class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0
        self.point = None
    def ReportFixture(self, fixture, point, normal, fraction):
        if fixture.body in self.ignore:
            return -1.0
        self.fraction = fraction
        self.point = point
        return fraction

def cast_rays(world, car, wheels, max_len=RAY_MAX_LEN):
    cx, cy = car.worldCenter
    theta = car.angle
    angles = (getattr(car, "userData", {}) or {}).get("ray_angles_deg", (-60, -40, -20, 0, 20, 40, 60))
    ignore = {car, *wheels}
    out = []
    for a in angles:
        ang = theta + math.radians(float(a))
        p1 = (cx, cy)
        p2 = (cx + math.cos(ang) * max_len, cy + math.sin(ang) * max_len)
        cb = _HitFirst(ignore)
        world.RayCast(cb, p1, p2)
        hit_p = cb.point if cb.point is not None else p2
        out.append((p1, hit_p, cb.fraction))
    return out

# ---------------- viewer ----------------
class VisualTrainer(arcade.Window):
    def __init__(self, bundle_q: "mp.Queue", stop_ev: "mp.Event"):
        super().__init__(WINDOW_W, WINDOW_H, f"BoxCar2D — Visual Trainer (MP, K={TERRAINS_PER_GEN})")
        arcade.set_background_color(arcade.color.BLACK_OLIVE)
        self.bundle_q = bundle_q
        self.stop_ev = stop_ev
        self.current: GenBundle | None = None

        self.worlds: List = []
        self.cars: List = []
        self.wheels: List[List] = []
        self.joints: List[List] = []
        self.controllers: List[CarController] = []
        self.camera_x = 0.0
        self.camera_y = 0.0
        self.elapsed = 0.0
        self.paused = False

        # per-car start x for live distance display
        self.start_x: List[float] = []

        self._load_next_bundle(block=True)

    def _clear_worlds(self):
        self.worlds.clear(); self.cars.clear(); self.wheels.clear()
        self.joints.clear(); self.controllers.clear()
        self.start_x.clear()   # keep distance origins in sync

    def _build_worlds_for(self, b: GenBundle, genomes: List[np.ndarray]):
        for g in genomes:
            world = make_world()
            add_chain_ground(world, b.terrain_x, b.terrain_y, y_offset=WORLD_Y_OFFSET)

            W = MLP.param_count(LAYER_SIZES)
            weights, morph_g = g[:W], g[W:W + MORPH_LEN]
            morph = decode_morph_genes(morph_g)

            sx = float(b.terrain_x[0] + 2.0)
            sy = float(np.interp(sx, b.terrain_x, b.terrain_y)) + WORLD_Y_OFFSET + 1.5

            # remember start x for live distance readout
            self.start_x.append(sx)

            car, wheels, joints = spawn_car_from_genes(world, pos=(sx, sy), morph=morph)

            # attach a probe for this world's terrain so the controller sees look-ahead
            probe = TerrainProbe(b.terrain_x, b.terrain_y, step=0.25)

            ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
            ctrl.set_terrain_probe(probe)

            self.worlds.append(world); self.cars.append(car); self.wheels.append(wheels)
            self.joints.append(joints); self.controllers.append(ctrl)

    def _load_next_bundle(self, block=False):
        try:
            b: GenBundle = self.bundle_q.get(block=block, timeout=None if block else 0.0)  # type: ignore
        except queue.Empty:
            return None
        self._clear_worlds()
        self.current = b

        genomes = [b.best_genome] + b.others_genomes
        self._build_worlds_for(b, genomes)

        bx, by = self.cars[0].position
        self.camera_x = bx * PPM
        self.camera_y = by * PPM
        self.elapsed = 0.0
        return b

    def _respawn_current(self):
        if self.current is None:
            return
        b = self.current
        self._clear_worlds()
        genomes = [b.best_genome] + b.others_genomes
        self._build_worlds_for(b, genomes)
        bx, by = self.cars[0].position
        self.camera_x, self.camera_y = bx * PPM, by * PPM
        self.elapsed = 0.0

    def on_update(self, dt: float):
        if self.paused or self.current is None:
            return

        for world, car, wheels, joints, ctrl in zip(self.worlds, self.cars, self.wheels, self.joints, self.controllers):
            ctrl.step(world, car, wheels, joints)
            world.Step(1.0 / HZ, 6, 2)

        bx, by = self.cars[0].position
        self.camera_x += CAMERA_SMOOTH * (bx * PPM - self.camera_x)
        self.camera_y += CAMERA_SMOOTH * (by * PPM - self.camera_y)

        self.elapsed += dt
        if self.elapsed > SIM_T * 1.05:
            if self._load_next_bundle(block=False) is None:
                self._respawn_current()

    def _draw_terrain(self, offset_x: float, offset_y: float):
        ground = None
        for b in self.worlds[0].bodies:
            if getattr(b, "type", None) == b2_staticBody:
                ground = b
                break
        if not ground:
            return
        for fix in ground.fixtures:
            shp = fix.shape
            if not isinstance(shp, b2ChainShape):
                continue
            verts_world = [ground.transform * v for v in shp.vertices]
            if len(verts_world) >= 2 and verts_world[0] == verts_world[-1]:
                verts_world = verts_world[:-1]
            verts_px = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
            if len(verts_px) < 2:
                continue
            batch = [verts_px[0]]
            for i in range(1, len(verts_px)):
                x0, y0 = verts_px[i - 1]
                x1, y1 = verts_px[i]
                if abs(x1 - x0) > GAP_PX or abs(y1 - y0) > GAP_PX:
                    if len(batch) >= 2:
                        arcade.draw_line_strip(batch, (40, 160, 90), 2)
                    batch = [verts_px[i]]
                else:
                    batch.append(verts_px[i])
            if len(batch) >= 2:
                arcade.draw_line_strip(batch, (40, 160, 90), 2)

    def _draw_car(self, car, wheels, world, offset_x, offset_y,
                  alpha=200, draw_rays=False):  # default main alpha ~200 (not 255)
        # --- draw chassis FIRST (so wheels can be on top) ---
        ud = getattr(car, "userData", {}) or {}
        tris = ud.get("tris") or []
        cols = ud.get("tri_colors") or []

        if tris and cols and len(tris) == len(cols):
            for (a, b, c), col in zip(tris, cols):
                ax, ay = car.GetWorldPoint(a)
                bx, by = car.GetWorldPoint(b)
                cx, cy = car.GetWorldPoint(c)
                arcade.draw_triangle_filled(
                    offset_x + ax * PPM, offset_y + ay * PPM,
                    offset_x + bx * PPM, offset_y + by * PPM,
                    offset_x + cx * PPM, offset_y + cy * PPM,
                    (col[0], col[1], col[2], alpha)  # keep original RGBA handling
                )

        # chassis outline
        chassis_shape = car.fixtures[0].shape
        verts_world = [car.GetWorldPoint(v) for v in chassis_shape.vertices]
        verts_px = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
        arcade.draw_polygon_outline(verts_px, (150, 200, 255, alpha), 2)

        # optional rays (draw between chassis and wheels so spokes remain on top)
        if draw_rays:
            rays = cast_rays(world, car, wheels, RAY_MAX_LEN)
            for (p1, p2, frac) in rays:
                x1 = offset_x + p1[0] * PPM; y1 = offset_y + p1[1] * PPM
                x2 = offset_x + p2[0] * PPM; y2 = offset_y + p2[1] * PPM
                t = max(0.0, min(1.0, frac))
                col = (int(255 * (1 - t)), int(255 * t), 64, alpha)
                arcade.draw_line(x1, y1, x2, y2, col, 2)
                arcade.draw_circle_filled(x2, y2, 3, col)

        # --- draw wheels LAST so they sit "on top" of the chassis ---
        for wbody in wheels:
            cx, cy = wbody.position
            cx, cy = offset_x + cx * PPM, offset_y + cy * PPM
            r_px = wbody.fixtures[0].shape.radius * PPM

            # filled disc + rim
            arcade.draw_circle_filled(cx, cy, r_px, (90, 90, 90, alpha))
            arcade.draw_circle_outline(cx, cy, r_px, (220, 220, 220, alpha), 2)

            # rotating spoke
            spoke_len = r_px * 0.92
            ang = wbody.angle
            x2 = cx + spoke_len * math.cos(ang)
            y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, (0, 0, 0, alpha), 2)

    def on_draw(self):
        self.clear()
        if self.current is None:
            arcade.draw_text("Loading…", 20, 20, arcade.color.WHITE, 16)
            return

        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        self._draw_terrain(offset_x, offset_y)
        self._draw_car(self.cars[0], self.wheels[0], self.worlds[0], offset_x, offset_y, alpha=255, draw_rays=True)
        for i in range(1, len(self.cars)):
            self._draw_car(self.cars[i], self.wheels[i], self.worlds[i], offset_x, offset_y, alpha=80, draw_rays=False)

        b = self.current

        # Live distance of the main/visible car (car 0) from its spawn x
        live_dist = 0.0
        if self.cars and self.start_x:
            live_dist = max(0.0, float(self.cars[0].position[0]) - float(self.start_x[0]))

        hud = (f"Gen {b.gen} | Best (median of {TERRAINS_PER_GEN}): {b.best_fitness:.1f} m | "
               f"Diff× {b.diff_scale:.2f} | Dist {live_dist:.1f} m | (SPACE) next  (P)ause  (Q)uit")
        arcade.draw_text(hud, 12, self.height - 24, arcade.color.WHITE, 12)

    def on_key_press(self, symbol: int, modifiers: int):
        if self._load_next_bundle(block=False) is None and symbol == arcade.key.SPACE:
            self._respawn_current()
        elif symbol == arcade.key.P:
            self.paused = not self.paused
        elif symbol in (arcade.key.Q, arcade.key.ESCAPE):
            self.close()

    def on_close(self):
        super().on_close()
        self.stop_ev.set()

def main():
    mp.set_start_method("spawn", force=True)  # Windows/macOS safe

    bundle_q: "mp.Queue" = mp.Queue(maxsize=PREBUFFER + 1)
    stop_ev = mp.Event()

    proc = mp.Process(target=trainer_worker, args=(bundle_q, stop_ev, 42), daemon=False)
    proc.start()

    app = VisualTrainer(bundle_q, stop_ev)
    arcade.run()

    stop_ev.set()
    proc.join(timeout=1.0)

if __name__ == "__main__":
    main()
