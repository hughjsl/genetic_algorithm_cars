from boxcar.ai.ga import evolve
from boxcar.ai.nn import MLP
import numpy as np, pathlib

def main():
    layer_sizes = [12, 16, 8, 1]
    best = evolve(layer_sizes, pop_size=400, gens=10000, elite=20, seed=42)
    out = pathlib.Path("best_genome_morph.npy")
    np.save(out, best)
    print("Saved:", out)

if __name__ == "__main__":
    main()