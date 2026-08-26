"""
Generates the synthetic ground and drone navigation datasets used by every
other part of NavAI, and writes them to data/generated/.

Run:
    python scripts/generate_demo_data.py
    python scripts/generate_demo_data.py --ground-rows 10000 --drone-rows 10000   (smaller/faster)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from simulation.ground_simulator import generate_ground_dataset
from simulation.drone_simulator import generate_drone_dataset


def main():
    parser = argparse.ArgumentParser(description="Generate NavAI synthetic demo datasets.")
    parser.add_argument("--ground-rows", type=int, default=config.GROUND_ROWS)
    parser.add_argument("--drone-rows", type=int, default=config.DRONE_ROWS)
    parser.add_argument("--ground-runs", type=int, default=config.GROUND_NUM_RUNS)
    parser.add_argument("--drone-runs", type=int, default=config.DRONE_NUM_RUNS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    print("Generating ground navigation dataset...")
    ground_df = generate_ground_dataset(n_rows=args.ground_rows, num_runs=args.ground_runs, seed=args.seed)
    ground_df.to_csv(config.GROUND_DATA_PATH, index=False)
    print(f"  -> {len(ground_df)} rows, {ground_df['run_id'].nunique()} runs -> {config.GROUND_DATA_PATH}")

    print("Generating drone navigation dataset...")
    drone_df = generate_drone_dataset(n_rows=args.drone_rows, num_runs=args.drone_runs, seed=args.seed)
    drone_df.to_csv(config.DRONE_DATA_PATH, index=False)
    print(f"  -> {len(drone_df)} rows, {drone_df['run_id'].nunique()} runs -> {config.DRONE_DATA_PATH}")

    print("Done.")


if __name__ == "__main__":
    main()
