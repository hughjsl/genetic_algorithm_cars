from boxcar.physics.simulate import run_one, SimCfg

def main():
    metrics, y = run_one(seed=42, cfg=SimCfg())
    print(f"Sim finished: distance={metrics.distance:.2f} m, time={metrics.time:.2f} s, y={y:.2f}")

if __name__ == "__main__":
    main()
