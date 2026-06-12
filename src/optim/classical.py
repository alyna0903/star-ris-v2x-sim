"""Classical alternating optimization: MRT beamforming + discrete phase search."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from config import SimConfig
from src.channels import ChannelState, effective_channels
from src.metrics import project_power, quantize_phases, sum_rate


@dataclass
class OptimizeResult:
    w: np.ndarray
    phases: np.ndarray
    sum_rate: float
    iterations: int
    runtime_s: float
    quantum_calls: int = 0


def _mrt_beamforming(h_eff: np.ndarray, p_max: float) -> np.ndarray:
    """Match channel columns (N_t, K) and enforce total power."""
    w = h_eff.conj().T
    return project_power(w, p_max)


def classical_optimize(
    state: ChannelState,
    cfg: SimConfig,
    rng: np.random.Generator,
    max_iters: int | None = None,
    w_init: np.ndarray | None = None,
    phases_init: np.ndarray | None = None,
) -> OptimizeResult:
    t0 = time.perf_counter()
    k, nt = cfg.k, cfg.n_t
    levels = np.asarray(cfg.phase_levels)
    n = cfg.n_ris
    noise = cfg.noise_power
    iters = max_iters or cfg.classical_iters

    phases = (
        phases_init.copy()
        if phases_init is not None
        else rng.choice(levels, size=n)
    )
    h_eff = effective_channels(state, phases, cfg)
    w = w_init.copy() if w_init is not None else _mrt_beamforming(h_eff, cfg.p_max)
    w = project_power(w, cfg.p_max)

    best_r = sum_rate(h_eff, w, noise)
    total_iter = 0

    for _ in range(iters):
        # (b)–(c) alternate: phases given W, then MRT given phases
        improved = False
        if n > 16:
            idx_list = rng.choice(n, size=min(12, n), replace=False)
        else:
            idx_list = np.arange(n)
        for idx in idx_list:
            best_ph = phases[idx]
            best_local_r = best_r
            for ph in levels:
                trial = phases.copy()
                trial[idx] = ph
                h_t = effective_channels(state, trial, cfg)
                w_t = _mrt_beamforming(h_t, cfg.p_max)
                r = sum_rate(h_t, w_t, noise)
                if r > best_local_r:
                    best_local_r, best_ph = r, ph
                    improved = True
            phases[idx] = best_ph
            best_r = max(best_r, best_local_r)
        if not improved and total_iter > 2:
            break

        phases = quantize_phases(phases, levels)
        h_eff = effective_channels(state, phases, cfg)
        w = _mrt_beamforming(h_eff, cfg.p_max)
        best_r = sum_rate(h_eff, w, noise)
        total_iter += 1

    runtime = time.perf_counter() - t0
    return OptimizeResult(
        w=w,
        phases=phases,
        sum_rate=best_r,
        iterations=total_iter,
        runtime_s=runtime,
    )
