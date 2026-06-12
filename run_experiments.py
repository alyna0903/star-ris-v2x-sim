#!/usr/bin/env python3
"""
Run STAR-RIS V2X experiments (Section VII).

Usage:
  python run_experiments.py              # full sweeps (slow)
  python run_experiments.py --quick     # reduced trials for smoke test
  python run_experiments.py --exp snr   # single sweep
"""

from __future__ import annotations

import argparse
import time 
from dataclasses import replace
from pathlib import Path

import numpy as np

from config import SimConfig
from src.experiments import plots
from src.experiments.runner import ris_sweep, snr_sweep, speed_sweep, user_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="STAR-RIS V2X simulation experiments")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fewer trials/slots/SNR points for a fast smoke run",
    )
    parser.add_argument(
        "--exp",
        choices=["all", "snr", "ris", "speed", "user"],
        default="all",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SimConfig()
    if args.quick:
        cfg = replace(
            cfg,
            n_trials=2,
            n_slots=5,
            snr_db_range=(0, 16, 8),
            ris_sizes=(16, 32),
            speed_points=(5.0, 20.0, 30.0),
            user_counts=((1, 1), (2, 2)),
            classical_iters=15,
            hybrid_classical_iters=10,
            qaoa_shots=64,
        )

    rng = np.random.default_rng(args.seed)
    results_dir = Path(__file__).resolve().parent / "results"
    figures_dir = Path(__file__).resolve().parent / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    frames = []
    runners = []
    if args.exp in ("all", "snr"):
        runners.append(("snr_sweep", snr_sweep))
    if args.exp in ("all", "ris"):
        runners.append(("ris_sweep", ris_sweep))
    if args.exp in ("all", "speed"):
        runners.append(("speed_sweep", speed_sweep))
    if args.exp in ("all", "user"):
        runners.append(("user_sweep", user_sweep))

    for name, fn in runners:
        print(f"Running {name}...")
        start = time.time()
        df = fn(cfg, rng)
        elapsed = time.time() - start
        print(f"{name} finished in {elapsed:.1f} seconds")
        df.to_csv(results_dir / f"{name}.csv", index=False)
        plots.plot_experiment(df, figures_dir, name)
        frames.append(df)
        print(df.groupby(["method"])[["avg_sum_rate", "avg_runtime_s"]].mean())
    if frames:
        combined = __import__("pandas").concat(frames, ignore_index=True)
        combined.to_csv(results_dir / "all_experiments.csv", index=False)
        print(f"\nResults: {results_dir}")
        print(f"Figures: {figures_dir}")


if __name__ == "__main__":
    main()
