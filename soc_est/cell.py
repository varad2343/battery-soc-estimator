"""First-order Thevenin (OCV + R0 + one RC pair) equivalent-circuit cell model.

Sign convention: current i > 0 discharges the cell, i < 0 charges it.

Continuous time::

    dz/dt  = -eta * i / (3600 * Q)
    dv1/dt = -v1 / (R1*C1) + i / C1
    v      = OCV(z) - v1 - R0 * i

Discrete time uses the exact zero-order-hold solution for a current that is
constant over each step of length dt::

    z[k+1]  = z[k] - eta * dt * i[k] / (3600 * Q)
    v1[k+1] = a * v1[k] + R1 * (1 - a) * i[k],   a = exp(-dt / (R1*C1))

All parameter values below are ASSUMED, representative of a ~2.5 Ah 18650
cell at room temperature; they are not identified from measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ocv import DEFAULT_OCV, OcvCurve


@dataclass(frozen=True)
class CellParams:
    q_ah: float = 2.5        # capacity [Ah]
    r0: float = 0.045        # ohmic resistance [ohm]
    r1: float = 0.020        # polarisation resistance [ohm]
    c1: float = 1500.0       # polarisation capacitance [F] (tau = 30 s)
    eta: float = 1.0         # coulombic efficiency
    ocv: OcvCurve = field(default=DEFAULT_OCV)

    @property
    def tau(self) -> float:
        return self.r1 * self.c1

    def decay(self, dt: float) -> float:
        return float(np.exp(-dt / self.tau))

    def scaled(self, **factors) -> "CellParams":
        """Copy with parameters multiplied by the given factors (model mismatch)."""
        vals = {k: getattr(self, k) * v for k, v in factors.items()}
        return CellParams(**{**self.__dict__, **vals})


@dataclass
class SimResult:
    t: np.ndarray
    current: np.ndarray
    soc: np.ndarray
    v1: np.ndarray
    voltage: np.ndarray


def simulate(params: CellParams, current: np.ndarray, dt: float, z0: float,
             v1_0: float = 0.0) -> SimResult:
    """Simulate the cell for a sampled current profile (ZOH between samples).

    ``soc[k]``, ``v1[k]`` and ``voltage[k]`` are the values at t = k*dt, with
    the terminal voltage evaluated using ``current[k]``.
    """
    current = np.asarray(current, dtype=float)
    n = current.size
    a = params.decay(dt)
    gain = params.eta * dt / (3600.0 * params.q_ah)
    z = np.empty(n)
    v1 = np.empty(n)
    z[0], v1[0] = z0, v1_0
    for k in range(n - 1):
        z[k + 1] = z[k] - gain * current[k]
        v1[k + 1] = a * v1[k] + params.r1 * (1.0 - a) * current[k]
    v = params.ocv(z) - v1 - params.r0 * current
    return SimResult(np.arange(n) * dt, current, z, v1, v)
