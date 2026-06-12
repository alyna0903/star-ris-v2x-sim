"""QAOA-based discrete phase selection (Section V) with block decomposition."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from config import SimConfig
from src.channels import ChannelState, effective_channels
from src.metrics import project_power, sum_rate
from src.optim.classical import OptimizeResult, classical_optimize


@dataclass
class QAOAResult:
    phases: np.ndarray
    w: np.ndarray
    sum_rate: float
    iterations: int
    runtime_s: float
    quantum_calls: int


def _apply_mixer(sv: np.ndarray, beta: float, n_qubits: int) -> np.ndarray:
    """Exp(-i β Σ X) applied to all computational basis amplitudes."""
    n_states = len(sv)
    out = np.zeros_like(sv)
    for s_idx in range(n_states):
        amp = 0.0
        for q in range(n_qubits):
            s_flip = s_idx ^ (1 << (n_qubits - 1 - q))
            amp += sv[s_flip]
        out[s_idx] = np.cos(beta) * sv[s_idx] - 1j * np.sin(beta) * amp / n_qubits
    return out


def _cost_for_bitstring(
    bits: str,
    element_indices: list[int],
    phases: np.ndarray,
    state: ChannelState,
    w: np.ndarray,
    cfg: SimConfig,
) -> float:
    levels = np.asarray(cfg.phase_levels)
    trial = phases.copy()
    for local_i, elem in enumerate(element_indices):
        b0 = int(bits[2 * local_i])
        b1 = int(bits[2 * local_i + 1])
        idx = b0 * 2 + b1
        trial[elem] = levels[idx]
    h = effective_channels(state, trial, cfg)
    return -sum_rate(h, w, cfg.noise_power)


def _qaoa_block(
    element_indices: list[int],
    phases: np.ndarray,
    state: ChannelState,
    w: np.ndarray,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """2 qubits per element; statevector QAOA for small blocks, else discrete search."""
    levels = np.asarray(cfg.phase_levels)
    n_qubits = 2 * len(element_indices)
    calls = 0

    if n_qubits > 12:
        for elem in element_indices:
            best_ph, best_r = phases[elem], -np.inf
            for ph in levels:
                trial = phases.copy()
                trial[elem] = ph
                r = sum_rate(effective_channels(state, trial, cfg), w, cfg.noise_power)
                calls += 1
                if r > best_r:
                    best_r, best_ph = r, ph
            phases[elem] = best_ph
        return phases, calls

    n_states = 2**n_qubits
    costs = np.array(
        [
            _cost_for_bitstring(format(s, f"0{n_qubits}b"), element_indices, phases, state, w, cfg)
            for s in range(n_states)
        ]
    )
    diag = -costs
    diag -= diag.min()
    if diag.max() > 0:
        diag /= diag.max()

    best_bits = format(int(np.argmin(costs)), f"0{n_qubits}b")
    best_cost = costs.min()
    gammas = np.linspace(0.3, 1.0, 3)
    betas = np.linspace(0.3, 1.0, 3)

    for gamma in gammas:
        for beta in betas:
            sv = np.ones(n_states, dtype=complex) / np.sqrt(n_states)
            for _ in range(cfg.qaoa_reps):
                sv = sv * np.exp(-1j * gamma * diag)
                sv = _apply_mixer(sv, beta, n_qubits)
            probs = np.abs(sv) ** 2
            probs /= probs.sum()
            samples = rng.choice(n_states, size=min(cfg.qaoa_shots, n_states * 4), p=probs)
            calls += len(samples)
            for s_idx in samples:
                if costs[s_idx] < best_cost:
                    best_cost = costs[s_idx]
                    best_bits = format(s_idx, f"0{n_qubits}b")

    trial = phases.copy()
    for local_i, elem in enumerate(element_indices):
        b0 = int(best_bits[2 * local_i])
        b1 = int(best_bits[2 * local_i + 1])
        trial[elem] = levels[b0 * 2 + b1]
    return trial, calls


def qaoa_optimize_phases(
    state: ChannelState,
    cfg: SimConfig,
    rng: np.random.Generator,
    w_init: np.ndarray | None = None,
) -> QAOAResult:
    t0 = time.perf_counter()
    k, nt = cfg.k, cfg.n_t
    n = cfg.n_ris
    levels = np.asarray(cfg.phase_levels)

    w = (
        w_init.copy()
        if w_init is not None
        else (rng.standard_normal((nt, k)) + 1j * rng.standard_normal((nt, k))) / np.sqrt(2)
    )
    w = project_power(w, cfg.p_max)
    phases = rng.choice(levels, size=n)

    h0 = effective_channels(state, phases, cfg)
    w = project_power(h0.conj().T, cfg.p_max)

    quantum_calls = 0
    block = cfg.qaoa_block_size
    n_blocks = int(np.ceil(n / block))
    for _ in range(1):
        for b in range(n_blocks):
            idx = list(range(b * block, min((b + 1) * block, n)))
            phases, calls = _qaoa_block(idx, phases, state, w, cfg, rng)
            quantum_calls += calls
            h_eff = effective_channels(state, phases, cfg)
            w = project_power(h_eff.conj().T, cfg.p_max)

    ref = classical_optimize(state, cfg, rng, max_iters=15, w_init=w, phases_init=phases)
    runtime = time.perf_counter() - t0
    return QAOAResult(
        phases=ref.phases,
        w=ref.w,
        sum_rate=ref.sum_rate,
        iterations=ref.iterations + n_blocks ,
        runtime_s=runtime,
        quantum_calls=quantum_calls,
    )
