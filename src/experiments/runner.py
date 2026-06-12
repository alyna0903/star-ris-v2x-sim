"""Run trials and aggregate metrics for all three methods."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np
import pandas as pd

from config import SimConfig
from src.mobility import init_vehicles
from src.simulator import Method, run_slot


@dataclass
class ExperimentRecord:
    experiment: str
    parameter: str
    value: float
    method: str
    avg_sum_rate: float
    avg_iterations: float
    avg_runtime_s: float
    avg_energy: float


def run_methods_for_config(
    cfg: SimConfig,
    experiment_name: str,
    param_name: str,
    param_value: float,
    rng: np.random.Generator,
    methods: Iterable[Method] = ("classical", "qaoa", "hybrid"),
) -> list[ExperimentRecord]:
    records = []
    for method in methods:
        rates, iters, times, energies = [], [], [], []
        for _ in range(cfg.n_trials):
            pos, vel, _ = init_vehicles(cfg, rng)
            for _slot in range(cfg.n_slots):
                m, pos = run_slot(cfg, pos, vel, rng, method)
                rates.append(m.sum_rate)
                iters.append(m.iterations)
                times.append(m.runtime_s)
                energies.append(m.energy)
        records.append(
            ExperimentRecord(
                experiment=experiment_name,
                parameter=param_name,
                value=param_value,
                method=method,
                avg_sum_rate=float(np.mean(rates)),
                avg_iterations=float(np.mean(iters)),
                avg_runtime_s=float(np.mean(times)),
                avg_energy=float(np.mean(energies)),
            )
        )
    return records


def records_to_df(records: list[ExperimentRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in records])


def snr_sweep(base: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    start, stop, step = base.snr_db_range
    all_recs = []
    for snr_db in range(start, stop, step):
        cfg = replace(base.with_snr_db(float(snr_db)), snr_db=float(snr_db))
        all_recs.extend(
            run_methods_for_config(cfg, "snr_sweep", "snr_db", float(snr_db), rng)
        )
    return records_to_df(all_recs)


def ris_sweep(base: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    all_recs = []
    for n in base.ris_sizes:
        cfg = replace(base, n_ris=n)
        all_recs.extend(
            run_methods_for_config(cfg, "ris_sweep", "n_ris", float(n), rng)
        )
    return records_to_df(all_recs)


def speed_sweep(base: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    all_recs = []
    for speed in base.speed_points:
        cfg = replace(base, speed_min=speed, speed_max=speed)
        all_recs.extend(
            run_methods_for_config(cfg, "speed_sweep", "speed_mps", float(speed), rng)
        )
    return records_to_df(all_recs)


def user_sweep(base: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    all_recs = []
    for kr, kt in base.user_counts:
        cfg = replace(base, k_r=kr, k_t=kt)
        all_recs.extend(
            run_methods_for_config(
                cfg, "user_sweep", "k_total", float(kr + kt), rng
            )
        )
    return records_to_df(all_recs)
