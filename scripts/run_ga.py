# scripts/run_ga.py
from boxcar.ai.ga import evolve

def main():
    # obs: len(angles)=7 + sin,cos + vx,vy + ang_vel = 7 + 2 + 2 + 1 = 12
    layer_sizes = [12, 16, 8, 1]  # tweak as you like
    best = evolve(layer_sizes, pop_size=40, gens=30, elite=6, seed=42)
    # save best genome for the viewer to load later
    import numpy as np, pathlib
    out = pathlib.Path("best_genome.npy"); np.save(out, best)
    print("Saved:", out)

if __name__ == "__main__":
    main()
