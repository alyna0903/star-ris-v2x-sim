"""Default simulation parameters (Section VII)."""

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


@dataclass
class SimConfig:
    # BS / STAR-RIS
    n_t: int = 4
    n_ris: int = 16
    k_r: int = 2
    k_t: int = 2
    p_max: float = 1.0

    # RF / time
    carrier_hz: float = 5.9e9
    slot_s: float = 1e-3
    noise_power: float = 0.01  # used when snr_db is None
    snr_db: float | None = 20.0  # if set, σ² from instantaneous channel power

    # Mobility / geometry
    speed_min: float = 5.0
    speed_max: float = 30.0
    area_m: Tuple[float, float] = (200.0, 200.0)
    c: float = 3e8

    # Positions (m): BS at road edge, STAR-RIS mid-road
    bs_pos: Tuple[float, float] = (0.0, 100.0)
    ris_pos: Tuple[float, float] = (100.0, 100.0)

    # Path loss: gain = path_gain * (d_ref / max(d, d_ref)) ** exponent
    d_ref_m: float = 1.0
    path_gain: float = 1e4
    pl_exp_br: float = 2.2
    pl_exp_ru: float = 2.8

    # STAR-RIS amplitude split (|beta_r|^2 + |beta_t|^2 = 1)
    beta_r: float = 0.85

    @property
    def beta_t(self) -> float:
        return float(np.sqrt(max(0.0, 1.0 - self.beta_r**2)))

    # Optimizers
    classical_iters: int = 40
    classical_lr_w: float = 0.05
    classical_lr_phi: float = 0.15
    qaoa_reps: int = 2
    qaoa_shots: int = 32
    qaoa_block_size: int = 4  # elements per QAOA subproblem (2 bits each)
    hybrid_classical_iters: int = 50

    # Experiments
    n_trials: int = 10
    n_slots: int = 50
    snr_db_range: Tuple[int, int, int] = (0, 31, 5)  # start, stop, step
    ris_sizes: Tuple[int, ...] = (16, 32, 64)
    speed_points: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)
    user_counts: Tuple[Tuple[int, int], ...] = (
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
    )

    # Discrete 2-bit phases (rad)
    phase_levels: Tuple[float, ...] = field(
        default_factory=lambda: (0.0, 0.5 * 3.141592653589793, 3.141592653589793, 1.5 * 3.141592653589793)
    )

    @property
    def k(self) -> int:
        return self.k_r + self.k_t

    def with_snr_db(self, snr_db: float) -> "SimConfig":
        """Return copy targeting SNR (dB) via adaptive noise in each slot."""
        from dataclasses import replace

        return replace(self, snr_db=snr_db)
