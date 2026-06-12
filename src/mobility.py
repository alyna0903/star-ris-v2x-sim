"""Vehicular mobility with wrap-around and Doppler (Section VI)."""

from __future__ import annotations

import numpy as np

from config import SimConfig


def wrap_position(pos: np.ndarray, area: tuple[float, float]) -> np.ndarray:
    w, h = area
    p = pos.copy()
    p[0] %= w
    p[1] %= h
    return p


def init_vehicles(cfg: SimConfig, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return positions (K,2), velocities (K,2), speeds (K,)."""
    k = cfg.k
    w, h = cfg.area_m
    pos = rng.uniform([0, 0], [w, h], size=(k, 2))
    angles = rng.uniform(0, 2 * np.pi, size=k)
    speeds = rng.uniform(cfg.speed_min, cfg.speed_max, size=k)
    vel = np.column_stack([speeds * np.cos(angles), speeds * np.sin(angles)])
    return pos, vel, speeds


def step_mobility(
    pos: np.ndarray,
    vel: np.ndarray,
    cfg: SimConfig,
) -> np.ndarray:
    dt = cfg.slot_s
    return wrap_position(pos + vel * dt, cfg.area_m)


def doppler_factor(
    pos: np.ndarray,
    vel: np.ndarray,
    anchor: tuple[float, float],
    cfg: SimConfig,
) -> np.ndarray:
    """Per-user complex phase rotation exp(j 2π f_d Δt)."""
    anchor = np.asarray(anchor)
    los = anchor - pos
    dist = np.linalg.norm(los, axis=1, keepdims=True) + 1e-9
    u = los / dist
    v_rad = np.sum(vel * u, axis=1)
    f_d = (cfg.carrier_hz / cfg.c) * v_rad
    return np.exp(1j * 2 * np.pi * f_d * cfg.slot_s)
