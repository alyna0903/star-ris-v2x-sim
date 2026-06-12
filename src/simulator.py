"""One time-slot simulation step."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Literal

import numpy as np

from config import SimConfig
from src.channels import generate_channels, effective_channels
from src.metrics import normalized_energy_cost, project_power
from src.mobility import doppler_factor, step_mobility
from src.optim.classical import OptimizeResult, classical_optimize
from src.optim.hybrid import hybrid_optimize
from src.optim.qaoa import qaoa_optimize_phases

Method = Literal["classical", "qaoa", "hybrid"]

METHODS: dict[Method, Callable] = {
    "classical": classical_optimize,
    "qaoa": lambda s, c, r: _qaoa_to_result(qaoa_optimize_phases(s, c, r)),
    "hybrid": hybrid_optimize,
}


def _qaoa_to_result(q) -> OptimizeResult:
    from src.optim.classical import OptimizeResult

    return OptimizeResult(
        w=q.w,
        phases=q.phases,
        sum_rate=q.sum_rate,
        iterations=q.iterations,
        runtime_s=q.runtime_s,
        quantum_calls=q.quantum_calls,
    )


@dataclass
class SlotMetrics:
    sum_rate: float
    iterations: int
    runtime_s: float
    energy: float


def run_slot(
    cfg: SimConfig,
    positions: np.ndarray,
    vel: np.ndarray,
    rng: np.random.Generator,
    method: Method,
) -> tuple[SlotMetrics, np.ndarray]:
    dop = doppler_factor(positions, vel, cfg.ris_pos, cfg)
    state = generate_channels(cfg, positions, rng, doppler=dop)

    levels = np.asarray(cfg.phase_levels)
    probe_ph = rng.choice(levels, size=cfg.n_ris)
    if cfg.snr_db is not None:
        h0 = effective_channels(state, probe_ph, cfg)
        w0 = project_power(h0.conj().T, cfg.p_max)
        sig = float(np.mean(np.abs(np.diag(h0 @ w0)) ** 2))
        noise = sig / (10 ** (cfg.snr_db / 10.0))
        cfg = replace(cfg, noise_power=noise)
    opt_fn = METHODS[method]
    if method == "qaoa":
        res = _qaoa_to_result(qaoa_optimize_phases(state, cfg, rng))
    else:
        res = opt_fn(state, cfg, rng)

    energy = normalized_energy_cost(
        res.iterations,
        res.runtime_s,
        res.w,
        cfg.p_max,
        quantum_calls=getattr(res, "quantum_calls", 0),
    )
    metrics = SlotMetrics(
        sum_rate=res.sum_rate,
        iterations=res.iterations,
        runtime_s=res.runtime_s,
        energy=energy,
    )
    new_pos = step_mobility(positions, vel, cfg)
    return metrics, new_pos
