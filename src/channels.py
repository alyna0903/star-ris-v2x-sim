"""Time-varying Rayleigh channels with distance path loss (Section III)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import SimConfig


def path_loss(
    dist: np.ndarray,
    exponent: float,
    d_ref: float = 1.0,
    gain: float = 1.0,
) -> np.ndarray:
    d = np.maximum(dist, d_ref)
    return gain * (d_ref / d) ** exponent


@dataclass
class ChannelState:
    h_br: np.ndarray  # (N, N_t)
    h_ru: list[np.ndarray]  # K vectors length N
    modes: list[str]  # 'r' or 't' per user


def generate_channels(
    cfg: SimConfig,
    positions: np.ndarray,
    rng: np.random.Generator,
    doppler: np.ndarray | None = None,
) -> ChannelState:
    n = cfg.n_ris
    nt = cfg.n_t
    bs = np.asarray(cfg.bs_pos)
    ris = np.asarray(cfg.ris_pos)

    d_br = np.linalg.norm(ris - bs)
    pl_br = path_loss(
        np.array([d_br]), cfg.pl_exp_br, cfg.d_ref_m, cfg.path_gain
    )[0]
    h_br = (rng.standard_normal((n, nt)) + 1j * rng.standard_normal((n, nt))) / np.sqrt(2 * n * nt)
    h_br *= np.sqrt(pl_br)

    h_ru: list[np.ndarray] = []
    modes: list[str] = []
    for i in range(cfg.k):
        mode = "r" if i < cfg.k_r else "t"
        modes.append(mode)
        d_ru = np.linalg.norm(positions[i] - ris)
        pl_ru = path_loss(
            np.array([d_ru]), cfg.pl_exp_ru, cfg.d_ref_m, cfg.path_gain
        )[0]
        h = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)
        h *= pl_ru
        if doppler is not None:
            h = h * doppler[i]
        h_ru.append(h)

    return ChannelState(h_br=h_br, h_ru=h_ru, modes=modes)


def effective_channels(
    state: ChannelState,
    phases: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    """
    Stack effective row channels h_k (1 x N_t) for all users.
    Reflection users: g^H Θ_r H_BR ; transmission users: g^H Θ_t H_BR.
    """
    h_eff = []
    theta = np.exp(1j * phases)
    for k, (g, mode) in enumerate(zip(state.h_ru, state.modes)):
        beta = cfg.beta_r if mode == "r" else cfg.beta_t
        g_theta = (beta * theta * g).reshape(-1, 1)
        h_k = (g_theta.conj().T @ state.h_br).reshape(-1)
        h_eff.append(h_k)
    return np.vstack(h_eff)
