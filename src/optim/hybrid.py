"""Hybrid: QAOA phase init + classical refinement (Section V)."""

from __future__ import annotations

import time

import numpy as np

from config import SimConfig
from src.channels import ChannelState
from src.optim.classical import OptimizeResult, classical_optimize
from src.optim.qaoa import qaoa_optimize_phases


def hybrid_optimize(
    state: ChannelState,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> OptimizeResult:
    t0 = time.perf_counter()
    q = qaoa_optimize_phases(state, cfg, rng)
    ref = classical_optimize(
        state,
        cfg,
        rng,
        max_iters=cfg.hybrid_classical_iters,
        w_init=q.w,
        phases_init=q.phases,
    )
    runtime = time.perf_counter() - t0
    return OptimizeResult(
        w=ref.w,
        phases=ref.phases,
        sum_rate=ref.sum_rate,
        iterations=q.iterations + ref.iterations,
        runtime_s=runtime,
        quantum_calls=q.quantum_calls,
    )
