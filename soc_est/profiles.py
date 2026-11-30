"""Synthetic current profiles (positive = discharge).

These are generated, not recorded drive cycles. ``urban`` and ``highway`` mimic
the character of stop-and-go and motorway driving (acceleration bursts,
regenerative braking, idle), scaled to a single 2.5 Ah cell.
"""
from __future__ import annotations

import numpy as np


def _ramp(a: float, b: float, n: int) -> np.ndarray:
    return np.linspace(a, b, n, endpoint=False) if n > 0 else np.empty(0)


def urban(duration_s: float, dt: float = 1.0, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Stop-and-go micro-trips: accelerate, cruise, regen brake, idle."""
    rng = np.random.default_rng(seed)
    n_total = int(duration_s / dt)
    out: list[np.ndarray] = []
    count = 0
    while count < n_total:
        acc = rng.uniform(4.0, 7.5)          # A, ~1.6-3C peak
        cruise = rng.uniform(0.8, 2.0)
        regen = -rng.uniform(1.0, 2.5)
        segs = [
            _ramp(0.0, acc, int(rng.integers(5, 12) / dt)),
            np.full(int(rng.integers(5, 15) / dt), acc),
            _ramp(acc, cruise, int(rng.integers(3, 8) / dt)),
            cruise + 0.3 * rng.standard_normal(int(rng.integers(20, 90) / dt)),
            _ramp(regen, 0.0, int(rng.integers(5, 12) / dt)),
            np.full(int(rng.integers(5, 40) / dt), 0.05),  # idle: auxiliaries
        ]
        trip = np.concatenate(segs)
        out.append(trip)
        count += trip.size
    return scale * np.concatenate(out)[:n_total]


def highway(duration_s: float, dt: float = 1.0, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """Sustained ~1C load with slow speed changes and overtaking bursts."""
    rng = np.random.default_rng(seed)
    n = int(duration_s / dt)
    t = np.arange(n) * dt
    base = 2.2 + 0.4 * np.sin(2 * np.pi * t / 600.0) + 0.2 * np.sin(2 * np.pi * t / 97.0)
    bursts = np.zeros(n)
    for start in rng.integers(0, n, max(1, n // 400)):
        length = int(rng.integers(8, 25) / dt)
        bursts[start:start + length] += rng.uniform(2.0, 3.5)
    noise = 0.15 * rng.standard_normal(n)
    return scale * (base + bursts + noise)


def pulse_test(duration_s: float, dt: float = 1.0, amp: float = 5.0, on_s: float = 30.0,
               off_s: float = 90.0, charge_pulses: bool = True) -> np.ndarray:
    """HPPC-like pulse train: discharge pulse, rest, short charge pulse, rest."""
    n = int(duration_s / dt)
    period = [np.full(int(on_s / dt), amp), np.zeros(int(off_s / dt))]
    if charge_pulses:
        period += [np.full(int(on_s / 3 / dt), -0.75 * amp), np.zeros(int(off_s / 3 / dt))]
    one = np.concatenate(period)
    reps = -(-n // one.size)
    return np.tile(one, reps)[:n]


PROFILES = {"urban": urban, "highway": highway, "pulse": pulse_test}
