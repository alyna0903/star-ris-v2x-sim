"""Plot experiment CSV outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_experiment(df: pd.DataFrame, out_dir: Path, experiment: str) -> None:
    sub = df[df["experiment"] == experiment]
    if sub.empty:
        return
    param = sub["parameter"].iloc[0]
    metrics = [
        ("avg_sum_rate", "Average sum rate (bps/Hz)"),
        ("avg_iterations", "Average iterations"),
        ("avg_runtime_s", "Average runtime (s)"),
        ("avg_energy", "Normalized energy cost"),
    ]
    for col, ylab in metrics:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method in ["classical", "qaoa", "hybrid"]:
            m = sub[sub["method"] == method].sort_values("value")
            ax.plot(m["value"], m[col], marker="o", label=method)
        ax.set_xlabel(param)
        ax.set_ylabel(ylab)
        ax.set_title(f"{experiment}: {ylab}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"{experiment}_{col}.png", dpi=150)
        plt.close(fig)
