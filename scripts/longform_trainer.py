from __future__ import annotations

# --------------------- env must be set before numpy in children ---------------------
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import time
import json
import pathlib
import multiprocessing as mp
import queue
from dataclasses import dataclass
from contextlib import nullcontext
from typing import List, Tuple, Optional, Set

import numpy as np
import arcade
from Box2D import (
    b2RayCastCallback, b2ChainShape, b2ContactListener
)

# --------------------- project imports (match your repo layout) ---------------------
from boxcar.physics.world import make_world
from boxcar.physics.morphology import decode_morph_genes, spawn_car_from_genes
from boxcar.ai.nn import MLP
from boxcar.ai.controller import CarController
from boxcar.ai.sensors import TerrainProbe
from boxcar.ai.ga import MORPH_LEN, morph_bounds
from boxcar.ai.genome import crossover
import boxcar.terrain.streaming as streaming  # import module to avoid symbol shadowing

# ================= viewer constants =================
PPM = 40.0
CAMERA_SMOOTH = 0.12
WORLD_Y_OFFSET = 20.0
WINDOW_W, WINDOW_H = 2000, 1200
RAY_MAX_LEN = 22.0
HZ = 60
DRAW_RAYS = False  # toggle with 'R' at runtime

# Viewer streaming fill
VIEW_INIT_AHEAD = 600.0   # meters to prefill when a bundle loads
VIEW_LOOKAHEAD  = 120.0   # keep at least this much terrain ahead of best car

# ================= GA / trainer params =================
BASE_RAY_EGO = 12
EXTRA_LOOKAHEAD = CarController.extra_lookahead_dim()
INPUT_DIM = BASE_RAY_EGO + EXTRA_LOOKAHEAD
LAYER_SIZES = [INPUT_DIM, 96, 48, 1]

POP_SIZE = 240
ELITE = 24
MUT_W_RATE = 0.10
MUT_W_STD  = 0.15
MUT_M_RATE = 0.20
MUT_M_STD  = 0.10
SIM_T = 45.0
STALL_T = 2.0

STREAM_PARAMS = streaming.StreamParams()
TERRAINS_PER_GEN = 7
PREBUFFER = 256
EVAL_WORKERS = max(1, mp.cpu_count() - 2)

# Pre-generation policy for training (static ground per eval):
PREEXTEND_DEFAULT = 1200.0     # gen 0 fallback
PREEXTEND_MIN     = 200.0      # hard minimum
PREEXTEND_MAX     = 4000.0     # allow multi-km tracks
PREEXTEND_BUF     = 20.0       # margin
GROWTH_CAP_UP     = 1.5        # increase ≤ +50% per gen (soft cap up; never forced down)

# Static chain build controls (stability for long tracks)
SEGMENT_LEN       = 500.0      # build ground in ~500 m segments
DECIMATE_DX       = 0.50       # keep verts ≥ 0.5 m apart
DECIMATE_ANGLE    = 3.0        # deg; keep vertex if direction change ≥ 3°

# Gap handling (break chains on large jumps / backward x)
GAP_BREAK_DX = 2.0    # meters; if consecutive x jump is bigger, start a new chain
GAP_BACKWARD = 1e-6   # any backward x indicates a gap as well

# ================ collision filtering =================
CAR_GROUP   = -7
CAR_CAT     = 0x0002
GROUND_CAT  = 0x0004

# ================ checkpointing =================
CHECKPOINT_DIR = "checkpoints"
LIVE_BEST_PATH = "live_best.npy"

# ================ dataclasses for packets =================
@dataclass
class GenBundle:
    gen: int
    seed: int
    best_index: int
    best_fitness: float
    best_genome: np.ndarray
    others_idx: List[int]
    others_genomes: List[np.ndarray]
    stream_params: dict

# ---------------- helpers shared by trainer & viewer ----------------
def _split(genome: np.ndarray):
    W = MLP.param_count(LAYER_SIZES)
    return genome[:W], genome[W:W + MORPH_LEN]

def _ensure_dir(path: str) -> None:
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass

def _save_best(genome: np.ndarray, fitness: float, gen: int, layer_sizes: List[int], w_count: int) -> None:
    _ensure_dir(CHECKPOINT_DIR)
    try:
        np.save(LIVE_BEST_PATH, genome.astype(np.float32))
    except Exception as e:
        print(f"[save] live_best.npy failed: {e}")

    snap_name = f"best_in{layer_sizes[0]}_gen{gen}_fit{fitness:.2f}.npy"
    snap_path = os.path.join(CHECKPOINT_DIR, snap_name)
    try:
        np.save(snap_path, genome.astype(np.float32))
    except Exception as e:
        print(f"[save] snapshot failed: {e}")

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

def _tag_ground_fixture(fx):
    fd = fx.filterData
    fd.groupIndex   = 0
    fd.categoryBits = GROUND_CAT
    fd.maskBits     = CAR_CAT
    fx.filterData   = fd

def _tag_ground_body(ground_body):
    for fx in ground_body.fixtures:
        _tag_ground_fixture(fx)
    if isinstance(getattr(ground_body, "userData", None), dict):
        ground_body.userData["is_ground"] = True
    else:
        ground_body.userData = {"is_ground": True}

def _tag_car_and_wheels(car, wheels):
    # mark ALL car fixtures as chassis by default; wheels are marked explicitly below
    for fx in car.fixtures:
        fd = fx.filterData
        fd.groupIndex   = CAR_GROUP
        fd.categoryBits = CAR_CAT
        fd.maskBits     = GROUND_CAT
        fx.filterData   = fd
        try:
            fx.userData = {"is_chassis": True}
        except Exception:
            pass
    for wb in wheels:
        for fx in wb.fixtures:
            fd = fx.filterData
            fd.groupIndex   = CAR_GROUP
            fd.categoryBits = CAR_CAT
            fd.maskBits     = GROUND_CAT
            fx.filterData   = fd
            try:
                fx.userData = {"is_wheel": True}
            except Exception:
                pass

# ---------- Long static ground builder (segments + decimation + gap splitting) ----------
def _decimate_polyline(xs: np.ndarray, ys: np.ndarray,
                       min_dx: float = DECIMATE_DX,
                       min_angle_deg: float = DECIMATE_ANGLE) -> Tuple[np.ndarray, np.ndarray]:
    keep = [0]
    last = 0
    prev_angle = None
    for i in range(1, len(xs) - 1):
        if xs[i] - xs[last] < min_dx:
            continue
        v1x = xs[i]   - xs[last]; v1y = ys[i]   - ys[last]
        v2x = xs[i+1] - xs[i];    v2y = ys[i+1] - ys[i]
        a1 = math.degrees(math.atan2(v1y, v1x))
        a2 = math.degrees(math.atan2(v2y, v2x))
        if prev_angle is None or abs(a2 - a1) >= min_angle_deg:
            keep.append(i)
            last = i
            prev_angle = a2
    keep.append(len(xs) - 1)
    keep = np.unique(np.array(keep, dtype=np.int32))
    return xs[keep], ys[keep]

def _lf_sanitize_vertices_xy(dx: np.ndarray, dy: np.ndarray) -> list[tuple[float, float]]:
    # Cast to float64 & drop non-finite / exact duplicates; return Python float tuples
    x = np.asarray(dx, dtype=np.float64)
    y = np.asarray(dy, dtype=np.float64)

    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 2:
        return []

    keep = [0]
    last = 0
    for i in range(1, x.size):
        if abs(x[i] - x[last]) > 1e-9 or abs(y[i] - y[last]) > 1e-9:
            keep.append(i)
            last = i
    x, y = x[keep], y[keep]
    if x.size < 2:
        return []

    return [(float(xi), float(yi)) for xi, yi in zip(x, y)]

def _split_on_gaps(xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return starts, ends indices for contiguous runs (inclusive) split on gaps/backwards x."""
    dxs = np.diff(xs)
    gaps = np.where((dxs > GAP_BREAK_DX) | (dxs < -GAP_BACKWARD))[0]
    starts = np.concatenate(([0], gaps + 1))
    ends   = np.concatenate((gaps, [xs.size - 1]))
    return starts, ends

def _ensure_chain_vertices(verts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """
    Ensure b2ChainShape gets at least 3 vertices.
    If we only have two points, insert a midpoint; if <2, return empty.
    """
    n = len(verts)
    if n >= 3:
        return verts
    if n == 2:
        (x0, y0), (x1, y1) = verts
        if abs(x1 - x0) < 1e-9 and abs(y1 - y0) < 1e-9:
            return []
        mid = ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        return [(float(x0), float(y0)), (float(mid[0]), float(mid[1])), (float(x1), float(y1))]
    return []

def build_long_ground_segments(world, stream: streaming.StreamingTerrain, extent: float,
                               y_offset: float = WORLD_Y_OFFSET,
                               segment_len: float = SEGMENT_LEN) -> list:
    stream.ensure_ahead(extent)
    xs = np.asarray(stream.x_arr, dtype=np.float64)
    ys = np.asarray(stream.y_arr, dtype=np.float64) + float(y_offset)

    bodies = []
    x0 = 0.0
    while x0 < extent:
        x1 = min(extent, x0 + float(segment_len))
        i0 = int(np.searchsorted(xs, x0, side="left"))
        i1 = int(np.searchsorted(xs, x1, side="right"))
        seg_x = xs[i0:i1]
        seg_y = ys[i0:i1]
        if seg_x.size < 2:
            x0 = x1
            continue

        # --- split this segment into gap-free runs ---
        starts, ends = _split_on_gaps(seg_x)
        for a, b in zip(starts, ends):
            if b - a < 1:
                continue
            run_x = seg_x[a:b+1]
            run_y = seg_y[a:b+1]

            dx, dy = _decimate_polyline(run_x, run_y, min_dx=DECIMATE_DX, min_angle_deg=DECIMATE_ANGLE)
            verts = _lf_sanitize_vertices_xy(dx, dy)
            verts = _ensure_chain_vertices(verts)
            if len(verts) < 3:
                continue

            body = world.CreateStaticBody(position=(0.0, 0.0))
            chain = b2ChainShape(vertices=verts)        # Python floats only
            fx = body.CreateFixture(shape=chain, density=0.0, friction=0.9)
            _tag_ground_fixture(fx)
            _tag_ground_body(body)
            bodies.append(body)

        x0 = x1

    return bodies

# ---------------- precise chassis-ground timing via contact listener ----------------
class ChassisGroundListener(b2ContactListener):
    def __init__(self, car_body, ground_cat: int):
        super().__init__()
        self.car = car_body
        self._ground_cat = ground_cat
        self.first_hit_time: Optional[float] = None
        self._tref: float = 0.0  # set from sim loop before Step

    def set_time(self, t: float):
        self._tref = t

    def _is_chassis_fx(self, fx) -> bool:
        try:
            ud = getattr(fx, "userData", None)
            if ud and ud.get("is_chassis", False):
                return True
            if ud and ud.get("is_wheel", False):
                return False
        except Exception:
            pass
        return fx.body is self.car  # fallback

    def _is_ground_fx(self, fx) -> bool:
        try:
            return fx.filterData.categoryBits == self._ground_cat
        except Exception:
            return False

    def BeginContact(self, contact):
        if self.first_hit_time is not None:
            return
        try:
            fa, fb = contact.fixtureA, contact.fixtureB
            if self._is_chassis_fx(fa) and self._is_ground_fx(fb):
                self.first_hit_time = self._tref
            elif self._is_chassis_fx(fb) and self._is_ground_fx(fa):
                self.first_hit_time = self._tref
        except Exception:
            pass

# ---------------- evaluation on one streaming seed (very long static terrain) ----------------
def _eval_one_stream(args) -> tuple[float, float]:
    genome, seed, preextend_to = args
    world = make_world()
    rng = np.random.default_rng(int(seed))
    stream = streaming.StreamingTerrain(rng, STREAM_PARAMS)

    target_extent = max(PREEXTEND_MIN, min(float(preextend_to), PREEXTEND_MAX)) + PREEXTEND_BUF
    _ = build_long_ground_segments(world, stream, target_extent, y_offset=WORLD_Y_OFFSET)

    weights, morph_g = _split(genome)
    morph = decode_morph_genes(morph_g)

    sx = 2.0
    sy = float(np.interp(sx, stream.x_arr, stream.y_arr)) + WORLD_Y_OFFSET + 1.6
    car, wheels, joints = spawn_car_from_genes(world, pos=(sx, sy), morph=morph)
    _tag_car_and_wheels(car, wheels)

    listener = ChassisGroundListener(car, GROUND_CAT)
    world.contactListener = listener

    probe = TerrainProbe(stream.x_arr, stream.y_arr, step=0.25)
    ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
    ctrl.set_terrain_probe(probe)

    steps = int(SIM_T * HZ)
    last_x = car.position[0]
    best = 0.0
    stalled = 0
    dt = 1.0 / HZ
    t_elapsed = 0.0

    for _ in range(steps):
        ctrl.step(world, car, wheels, joints)

        listener.set_time(t_elapsed)
        world.Step(dt, 6, 2)
        t_elapsed += dt

        if listener.first_hit_time is not None:
            return float(max(0.0, best)), float(min(listener.first_hit_time, SIM_T))

        cur = car.position[0]
        best = max(best, cur - sx)
        if cur - last_x < 0.005:
            stalled += 1
        else:
            stalled = 0

        if stalled > int(STALL_T * HZ):
            return float(max(0.0, best)), float(min(t_elapsed, SIM_T))

        if car.position[1] < -10:
            return float(max(0.0, best)), float(min(t_elapsed, SIM_T))

        last_x = cur

    return float(max(0.0, best)), float(SIM_T)

# ---------------- trainer process (background) ----------------
def trainer_worker(bundle_q: "mp.Queue", stop_ev: "mp.Event", seed: int = 42):
    rng = np.random.default_rng(seed)
    W = MLP.param_count(LAYER_SIZES)
    G = W + MORPH_LEN
    lo, hi = morph_bounds()

    pop = np.empty((POP_SIZE, G), dtype=np.float32)
    if pathlib.Path(LIVE_BEST_PATH).exists():
        try:
            seed_g = np.load(LIVE_BEST_PATH).astype(np.float32)
        except Exception:
            seed_g = None
        if seed_g is not None and seed_g.size >= G:
            pop[0] = seed_g[:G]
        else:
            pop[0, :W] = rng.normal(0, 0.2, size=(W,)).astype(np.float32)
            pop[0, W:] = rng.uniform(lo, hi, size=(MORPH_LEN,)).astype(np.float32)
    else:
        pop[0, :W] = rng.normal(0, 0.2, size=(W,)).astype(np.float32)
        pop[0, W:] = rng.uniform(lo, hi, size=(MORPH_LEN,)).astype(np.float32)

    pop[1:, :W] = rng.normal(0, 0.2, size=(POP_SIZE - 1, W)).astype(np.float32)
    pop[1:, W:] = rng.uniform(lo, hi, size=(POP_SIZE - 1, MORPH_LEN)).astype(np.float32)

    gen = 0
    best_ever_fit = -1.0
    preextend_for_gen = PREEXTEND_DEFAULT

    ctx = mp.get_context("spawn")
    pool_cm = ctx.Pool(processes=EVAL_WORKERS, maxtasksperchild=10) if EVAL_WORKERS > 1 else nullcontext()

    with pool_cm as pool:
        while not stop_ev.is_set():
            try:
                if bundle_q.qsize() >= PREBUFFER:
                    time.sleep(0.02)
                    continue
            except Exception:
                pass

            seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(TERRAINS_PER_GEN)]

            fits = np.zeros(POP_SIZE, dtype=np.float32)
            stop_times = np.zeros(POP_SIZE, dtype=np.float32)
            all_dists: List[np.ndarray] = []

            for k in range(TERRAINS_PER_GEN):
                s = seeds[k]
                jobs = [(pop[i], s, preextend_for_gen) for i in range(POP_SIZE)]
                if EVAL_WORKERS > 1:
                    res = pool.map(_eval_one_stream, jobs)
                else:
                    res = list(map(_eval_one_stream, jobs))

                dists = np.fromiter((r[0] for r in res), dtype=np.float32, count=POP_SIZE)
                times = np.fromiter((r[1] for r in res), dtype=np.float32, count=POP_SIZE)

                fits += dists
                stop_times += times
                all_dists.append(dists)

            fits /= float(TERRAINS_PER_GEN)
            stop_times /= float(TERRAINS_PER_GEN)

            order   = np.argsort(-fits)
            best_i  = int(order[0])
            best_fit= float(fits[best_i])
            best_stop_t = float(stop_times[best_i])

            if best_fit > best_ever_fit:
                best_ever_fit = best_fit
                _save_best(pop[best_i].copy(), best_ever_fit, gen, LAYER_SIZES, W)
                print(f"[best] new best-ever @ gen {gen}: {best_ever_fit:.2f} m  (saved)")

            # publish viewer bundle (random 5 non-elites)
            k_others = min(5, POP_SIZE - 1)
            pool_idxs = order[ELITE:] if POP_SIZE > ELITE else order[1:]
            if len(pool_idxs) < k_others:
                pool_idxs = order[1:]
            others_idx = list(rng.choice(pool_idxs, size=k_others, replace=False))

            bundle = GenBundle(
                gen=gen,
                seed=seeds[0],
                best_index=best_i,
                best_fitness=best_fit,
                best_genome=pop[best_i].copy(),
                others_idx=others_idx,
                others_genomes=[pop[i].copy() for i in others_idx],
                stream_params=STREAM_PARAMS.__dict__.copy(),
            )
            bundle_q.put(bundle)

            # ---- preextend for NEXT gen: 2 × max distance observed this gen (never forced down) ----
            concat = np.concatenate(all_dists) if all_dists else np.array([0.0], dtype=np.float32)
            d_max = float(np.max(concat)) if concat.size else 0.0
            desired = max(PREEXTEND_MIN, min(2.0 * d_max + PREEXTEND_BUF, PREEXTEND_MAX))
            next_preextend = float(min(desired, max(PREEXTEND_MIN, preextend_for_gen * GROWTH_CAP_UP)))

            print(
                f"[gen {gen:4d}] best(avg)={best_fit:.2f}  mean(avg)={fits.mean():.2f}  "
                f"K={TERRAINS_PER_GEN}  best_stop_t={best_stop_t:.2f}s  "
                f"preextend={preextend_for_gen:.1f}  dmax={d_max:.1f}  next_preextend={next_preextend:.1f}"
            )

            preextend_for_gen = next_preextend

            # next generation
            new_pop = [pop[order[j]].copy() for j in range(min(ELITE, POP_SIZE))]
            while len(new_pop) < POP_SIZE:
                a, b = rng.choice(order[:max(10, ELITE * 3)], 2, replace=True)
                child = crossover(pop[a], pop[b], rng)

                maskW = rng.random(W) < MUT_W_RATE
                if maskW.any():
                    child[:W][maskW] += rng.normal(0, MUT_W_STD, size=maskW.sum()).astype(np.float32)

                maskM = rng.random(MORPH_LEN) < MUT_M_RATE
                if maskM.any():
                    child[W:][maskM] += rng.normal(0, MUT_M_STD, size=maskM.sum()).astype(np.float32)
                child[W:] = np.clip(child[W:], lo, hi)

                new_pop.append(child)

            pop = np.stack(new_pop, axis=0)
            gen += 1

# ---------------- viewer helpers ----------------
class _HitFirst(b2RayCastCallback):
    def __init__(self, ignore_bodies: Set):
        super().__init__()
        self.ignore = ignore_bodies
        self.fraction = 1.0
        self.point = None
    def ReportFixture(self, fixture, point, normal, fraction):
        try:
            if fixture is None or fixture.body is None:
                return 1.0
            if fixture.body in self.ignore:
                return -1.0
            self.fraction = float(fraction if np.isfinite(fraction) else 1.0)
            self.point = point
            return self.fraction
        except Exception:
            return 1.0

def cast_rays(world, car, wheels, ignore_bodies: Set, max_len=RAY_MAX_LEN):
    cx, cy = car.worldCenter
    theta = car.angle
    angles = (getattr(car, "userData", {}) or {}).get("ray_angles_deg", (-60, -40, -20, 0, 20, 40, 60))
    out = []
    for a in angles:
        ang = theta + math.radians(float(a))
        p1 = (cx, cy)
        p2 = (cx + math.cos(ang) * max_len, cy + math.sin(ang) * max_len)
        cb = _HitFirst(ignore_bodies)
        world.RayCast(cb, p1, p2)
        hit_p = cb.point if cb.point is not None else p2
        out.append((p1, hit_p, cb.fraction))
    return out

# ---------------- viewer (multi-cars on one live streaming world) ----------------
class VisualLongform(arcade.Window):
    def __init__(self, bundle_q: "mp.Queue", stop_ev: "mp.Event"):
        super().__init__(WINDOW_W, WINDOW_H, "BoxCar2D — Longform Trainer (Streaming, K-avg)")
        arcade.set_background_color(arcade.color.BLACK_OLIVE)
        self.bundle_q = bundle_q
        self.stop_ev = stop_ev
        self.current: GenBundle | None = None

        self.world = None
        self.stream: Optional[streaming.StreamingTerrain] = None
        self.ground_bodies: List = []  # list of static ground bodies

        self.cars: List[Tuple] = []          # (car_body, wheels, joints)
        self.controllers: List[CarController] = []
        self.probes: List[TerrainProbe] = []

        self.camera_x = 0.0
        self.camera_y = 0.0
        self.elapsed = 0.0
        self.paused = False

        self._since_rebuild = 0.0
        self._rebuild_every = 0.18

        # HUD text (faster than draw_text)
        self._hud_main = arcade.Text("", 12, self.height - 24, arcade.color.WHITE, 12, anchor_x="left", anchor_y="top")

        self._load_next_bundle(block=True)

    def _clear_world(self):
        # destroy existing ground bodies if any
        if self.world is not None and self.ground_bodies:
            for b in self.ground_bodies:
                try:
                    self.world.DestroyBody(b)
                except Exception:
                    pass
        self.world = None
        self.stream = None
        self.ground_bodies = []
        self.cars.clear()
        self.controllers.clear()
        self.probes.clear()

    def _viewer_build_chains(self) -> list:
        xs = np.asarray(self.stream.x_arr, dtype=np.float64)
        ys = np.asarray(self.stream.y_arr, dtype=np.float64) + float(WORLD_Y_OFFSET)
        bodies = []
        if xs.size < 2:
            return bodies

        starts, ends = _split_on_gaps(xs)
        for a, b in zip(starts, ends):
            if b - a < 1:
                continue
            run_x = xs[a:b+1]
            run_y = ys[a:b+1]

            dx, dy = _decimate_polyline(run_x, run_y, min_dx=0.25, min_angle_deg=2.0)
            verts = _lf_sanitize_vertices_xy(dx, dy)
            verts = _ensure_chain_vertices(verts)
            if len(verts) < 3:
                continue

            body = self.world.CreateStaticBody(position=(0.0, 0.0))
            chain = b2ChainShape(vertices=verts)
            fx = body.CreateFixture(shape=chain, density=0.0, friction=0.9)
            _tag_ground_fixture(fx)
            _tag_ground_body(body)
            bodies.append(body)

        return bodies

    def _viewer_rebuild_chains(self):
        if self.ground_bodies:
            for b in self.ground_bodies:
                try:
                    self.world.DestroyBody(b)
                except Exception:
                    pass
        self.ground_bodies = self._viewer_build_chains()

    def _build_world_for(self, b: GenBundle):
        self.world = make_world()
        rng = np.random.default_rng(int(b.seed))
        self.stream = streaming.StreamingTerrain(rng, streaming.StreamParams(**b.stream_params))

        sx = 2.0  # spawn x
        self.stream.ensure_ahead(max(VIEW_INIT_AHEAD, sx + VIEW_LOOKAHEAD))

        self.ground_bodies = self._viewer_build_chains()
        if not self.ground_bodies:
            self.stream.ensure_ahead(max(2 * VIEW_INIT_AHEAD, sx + 2 * VIEW_LOOKAHEAD))
            self.ground_bodies = self._viewer_build_chains()

        sy = float(np.interp(sx, self.stream.x_arr, self.stream.y_arr)) + WORLD_Y_OFFSET + 1.6

        genomes = [b.best_genome] + b.others_genomes
        for g in genomes:
            weights, morph_g = _split(g)
            morph = decode_morph_genes(morph_g)
            car, wheels, joints = spawn_car_from_genes(self.world, pos=(sx, sy), morph=morph)
            _tag_car_and_wheels(car, wheels)

            probe = TerrainProbe(self.stream.x_arr, self.stream.y_arr, step=0.25)
            ctrl = CarController(LAYER_SIZES, weights, drive_speed=morph["motor_scale"], smoothing=0.2)
            ctrl.set_terrain_probe(probe)

            self.cars.append((car, wheels, joints))
            self.controllers.append(ctrl)
            self.probes.append(probe)

        bx, by = self.cars[0][0].position
        self.camera_x = bx * PPM
        self.camera_y = by * PPM
        self.elapsed = 0.0
        self._since_rebuild = 0.0

    def _load_next_bundle(self, block=False):
        try:
            b: GenBundle = self.bundle_q.get(block=block, timeout=None if block else 0.0)  # type: ignore
        except queue.Empty:
            return None
        self.current = b
        self._clear_world()
        self._build_world_for(b)
        return b

    def _maybe_stream(self, dt: float):
        if self.world is None or self.stream is None:
            return
        self._since_rebuild += dt

        best_car = self.cars[0][0]
        cx = float(best_car.position[0])

        self.stream.ensure_ahead(cx + VIEW_LOOKAHEAD)
        _ = self.stream.drop_behind(cx)

        xs = self.stream.x_arr
        ys = self.stream.y_arr
        for i, probe in enumerate(self.probes):
            if hasattr(probe, "set_curves"):
                probe.set_curves(xs, ys)
            else:
                probe2 = TerrainProbe(xs, ys, step=0.25)
                self.probes[i] = probe2
                self.controllers[i].set_terrain_probe(probe2)

        if self._since_rebuild >= self._rebuild_every:
            self._viewer_rebuild_chains()
            self._since_rebuild = 0.0

    # --------------- arcade callbacks ---------------
    def on_update(self, dt: float):
        if self.paused or self.current is None or self.world is None:
            return

        for (car, wheels, joints), ctrl in zip(self.cars, self.controllers):
            ctrl.step(self.world, car, wheels, joints)
        self._maybe_stream(dt)
        self.world.Step(1.0 / HZ, 6, 2)

        bx, by = self.cars[0][0].position
        self.camera_x += CAMERA_SMOOTH * (bx * PPM - self.camera_x)
        self.camera_y += CAMERA_SMOOTH * (by * PPM - self.camera_y)

        self.elapsed += dt
        if self.elapsed > SIM_T * 1.05:
            if self._load_next_bundle(block=False) is None:
                self._build_world_for(self.current)
            self.elapsed = 0.0

    def _draw_terrain(self, offset_x: float, offset_y: float):
        if not self.ground_bodies:
            return
        for body in self.ground_bodies:
            for f in body.fixtures:
                shp = getattr(f, "shape", None)
                verts = getattr(shp, "vertices", None)
                if not verts or len(verts) < 2:
                    continue
                last_px = None
                last_vx = None
                for (vx, vy) in verts:
                    px, py = offset_x + vx * PPM, offset_y + vy * PPM
                    if last_px is not None and last_vx is not None:
                        if abs(vx - last_vx) <= GAP_BREAK_DX + 1e-6 and (vx - last_vx) >= -GAP_BACKWARD:
                            arcade.draw_line(last_px[0], last_px[1], px, py, (40, 160, 90), 2)
                    last_px = (px, py)
                    last_vx = vx

    def _draw_car(self, car, wheels, world, offset_x, offset_y, alpha=200, draw_rays=False, ignore_bodies=None):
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
                    (col[0], col[1], col[2], alpha)
                )

        chassis_shape = car.fixtures[0].shape
        verts_world = [car.GetWorldPoint(v) for v in chassis_shape.vertices]
        verts_px = [(offset_x + vx * PPM, offset_y + vy * PPM) for (vx, vy) in verts_world]
        arcade.draw_polygon_outline(verts_px, (150, 200, 255, alpha), 2)

        if draw_rays:
            ignore_bodies = ignore_bodies or set()
            for (p1, p2, frac) in cast_rays(world, car, wheels, ignore_bodies, RAY_MAX_LEN):
                x1 = offset_x + p1[0] * PPM; y1 = offset_y + p1[1] * PPM
                x2 = offset_x + p2[0] * PPM; y2 = offset_y + p2[1] * PPM
                t = max(0.0, min(1.0, frac))
                col = (int(255 * (1 - t)), int(255 * t), 64, alpha)
                arcade.draw_line(x1, y1, x2, y2, col, 2)
                arcade.draw_circle_filled(x2, y2, 3, col)

        for wbody in wheels:
            cx, cy = wbody.position
            cx, cy = offset_x + cx * PPM, offset_y + cy * PPM
            r_px = wbody.fixtures[0].shape.radius * PPM
            arcade.draw_circle_filled(cx, cy, r_px, (90, 90, 90, alpha))
            arcade.draw_circle_outline(cx, cy, r_px, (220, 220, 220, alpha), 2)
            spoke_len = r_px * 0.92
            ang = wbody.angle
            x2 = cx + spoke_len * math.cos(ang)
            y2 = cy + spoke_len * math.sin(ang)
            arcade.draw_line(cx, cy, x2, y2, (0, 0, 0, alpha), 2)

    def on_draw(self):
        self.clear()
        if self.current is None or self.world is None:
            self._hud_main.text = "Loading…"
            self._hud_main.x = 12; self._hud_main.y = self.height - 12
            self._hud_main.draw()
            return

        w, h = self.width, self.height
        offset_x = w / 2 - self.camera_x
        offset_y = h / 2 - self.camera_y

        self._draw_terrain(offset_x, offset_y)

        all_dyn: Set = set()
        for (c, wheels, _) in self.cars:
            all_dyn.add(c)
            for wb in wheels:
                all_dyn.add(wb)

        for i, (car, wheels, _) in enumerate(self.cars):
            self._draw_car(car, wheels, self.world, offset_x, offset_y,
                           alpha=255 if i == 0 else 90,
                           draw_rays=(i == 0 and DRAW_RAYS),
                           ignore_bodies=all_dyn)

        b = self.current
        self._hud_main.text = (f"Gen {b.gen} | Best (avg over {TERRAINS_PER_GEN} streams): {b.best_fitness:.1f} m "
                               f"| (SPACE) next  (P)ause  (R)ays  (Q)uit")
        self._hud_main.x = 12; self._hud_main.y = self.height - 12
        self._hud_main.draw()

    def on_key_press(self, symbol: int, modifiers: int):
        global DRAW_RAYS
        if symbol == arcade.key.SPACE:
            if self._load_next_bundle(block=False) is None:
                if self.current is not None:
                    self._build_world_for(self.current)
        elif symbol == arcade.key.P:
            self.paused = not self.paused
        elif symbol == arcade.key.R:
            DRAW_RAYS = not DRAW_RAYS
        elif symbol in (arcade.key.Q, arcade.key.ESCAPE):
            self.close()

    def on_close(self):
        super().on_close()
        self.stop_ev.set()

# ---------------- main ----------------
def main():
    mp.set_start_method("spawn", force=True)
    ctx = mp.get_context("spawn")
    bundle_q: "mp.Queue" = ctx.Queue(maxsize=PREBUFFER + 1)
    stop_ev = mp.Event()

    proc = ctx.Process(target=trainer_worker, args=(bundle_q, stop_ev, 42))
    proc.start()

    win = VisualLongform(bundle_q, stop_ev)
    try:
        arcade.run()
    finally:
        stop_ev.set()
        try:
            if proc.is_alive():
                proc.join(timeout=2.0)
        except Exception:
            pass

if __name__ == "__main__":
    main()
