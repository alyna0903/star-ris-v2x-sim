"""SINR, sum-rate, and normalized energy cost (Sections IV & VII)."""

from __future__ import annotations

import numpy as np


def sinr_per_user(h_eff: np.ndarray, w: np.ndarray, noise: float) -> np.ndarray:
    """
    h_eff: (K, N_t), w: (N_t, K)
    SINR_k = |h_k w_k|^2 / (sum_{j!=k} |h_k w_j|^2 + σ²)
    """
    k = h_eff.shape[0]
    sinr = np.zeros(k, dtype=float)
    hw = h_eff @ w  # (K, K) cross terms
    for i in range(k):
        sig = np.abs(hw[i, i]) ** 2
        interf = np.sum(np.abs(hw[i, :]) ** 2) - sig
        sinr[i] = sig / (interf + noise)
    return sinr


def sum_rate(h_eff: np.ndarray, w: np.ndarray, noise: float) -> float:
    s = sinr_per_user(h_eff, w, noise)
    return float(np.sum(np.log2(1.0 + s)))


def project_power(w: np.ndarray, p_max: float) -> np.ndarray:
    p = np.linalg.norm(w, "fro") ** 2
    if p <= p_max or p == 0:
        return w
    return w * np.sqrt(p_max / p)


def quantize_phases(phases: np.ndarray, levels: np.ndarray) -> np.ndarray:
    idx = np.argmin(np.abs(phases[:, None] - levels[None, :]), axis=1)
    return levels[idx]


def normalized_energy_cost(
    iterations: int,
    runtime_s: float,
    w: np.ndarray,
    p_max: float,
    quantum_calls: int = 0,
    max_iter_ref: float = 40.0,
) -> float:
    """
    Normalized cost in [0, ~2]: transmit fraction + iteration + quantum + time penalty.
    """
    p_frac = np.linalg.norm(w, "fro") ** 2 / max(p_max, 1e-12)
    iter_frac = 0.05 *iterations / max_iter_ref
    q_frac = np.log1p(quantum_calls) * 0.05
    time_frac = min(runtime_s / 2.0, 1.0) * 0.25
    return float(p_frac + iter_frac + q_frac + time_frac)
