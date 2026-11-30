"""Sensor model: additive bias plus white Gaussian noise."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SensorSpec:
    i_bias: float = 0.05       # A (offset of the current sensor, 2 % of 1C)
    i_noise: float = 0.02      # A rms
    v_bias: float = 0.0        # V
    v_noise: float = 0.005     # V rms


def measure(current: np.ndarray, voltage: np.ndarray, spec: SensorSpec,
            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    i_m = current + spec.i_bias + spec.i_noise * rng.standard_normal(current.shape)
    v_m = voltage + spec.v_bias + spec.v_noise * rng.standard_normal(voltage.shape)
    return i_m, v_m
