"""End-to-end comparison: Coulomb counting vs EKF vs bias-augmented EKF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell import CellParams, simulate
from .estimators import EkfConfig, SocEkf, coulomb_count, error_metrics
from .profiles import PROFILES
from .sensors import SensorSpec, measure


# durations that take the cell from 95 % to roughly 15-20 % SOC
DEFAULT_DURATION_S = {"urban": 4800.0, "highway": 3000.0, "pulse": 9000.0}


@dataclass
class RunResult:
    t: np.ndarray
    soc_true: np.ndarray
    soc_cc: np.ndarray
    soc_ekf: np.ndarray
    soc_ekf_bias: np.ndarray
    bias_est: np.ndarray
    voltage_true: np.ndarray
    voltage_meas: np.ndarray
    current_meas: np.ndarray


def run_case(profile: str = "urban", duration_s: float | None = None, dt: float = 1.0, seed: int = 0,
             z0_true: float = 0.95, z0_guess: float = 0.75, plant: CellParams | None = None,
             model: CellParams | None = None, sensors: SensorSpec | None = None,
             ekf_cfg: EkfConfig | None = None) -> RunResult:
    plant = plant or CellParams()
    model = model or plant
    sensors = sensors or SensorSpec()
    duration_s = duration_s or DEFAULT_DURATION_S[profile]
    current = PROFILES[profile](duration_s, dt, seed=seed) if profile != "pulse" else \
        PROFILES[profile](duration_s, dt)
    truth = simulate(plant, current, dt, z0_true)
    rng = np.random.default_rng(10_000 + seed)
    i_m, v_m = measure(truth.current, truth.voltage, sensors, rng)
    cc = coulomb_count(i_m, dt, z0_guess, model)
    ekf, _ = SocEkf(model, dt, z0_guess, ekf_cfg).run(i_m, v_m)
    ekfb, _ = SocEkf(model, dt, z0_guess, ekf_cfg, estimate_bias=True).run(i_m, v_m)
    return RunResult(truth.t, truth.soc, cc, ekf[:, 0], ekfb[:, 0], ekfb[:, 2],
                     truth.voltage, v_m, i_m)


def summarize(res: RunResult, settle_s: float = 600.0, dt: float = 1.0) -> dict:
    skip = int(settle_s / dt)
    return {
        "cc": error_metrics(res.soc_cc, res.soc_true, skip),
        "ekf": error_metrics(res.soc_ekf, res.soc_true, skip),
        "ekf_bias": error_metrics(res.soc_ekf_bias, res.soc_true, skip),
        "bias_final": float(res.bias_est[-1]),
    }
