"""State-of-charge estimators: Coulomb counting and extended Kalman filters.

Both estimators only ever see the *measured* (biased, noisy) current and
voltage. Sign convention: positive current discharges the cell.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cell import CellParams


def coulomb_count(i_meas: np.ndarray, dt: float, z0: float, params: CellParams) -> np.ndarray:
    """SOC by integrating measured current (rectangle rule, ZOH current).

    z[k] is the estimate at t = k*dt, using i_meas[0..k-1].
    """
    gain = params.eta * dt / (3600.0 * params.q_ah)
    z = np.empty(np.asarray(i_meas).size)
    z[0] = z0
    z[1:] = z0 - gain * np.cumsum(i_meas[:-1])
    return z


@dataclass
class EkfConfig:
    q_soc: float = 1e-6          # process noise std on SOC per step
    q_v1: float = 1e-4           # process noise std on v1 per step [V]
    q_bias: float = 1e-5         # random-walk std of current bias per step [A]
    r_v: float = 0.01            # measurement noise std [V] (sensor + model error)
    p0_soc: float = 0.3          # initial SOC std
    p0_v1: float = 0.02          # initial v1 std [V]
    p0_bias: float = 0.1         # initial bias std [A]


class SocEkf:
    """EKF on x = [z, v1] (or x = [z, v1, b] with ``estimate_bias=True``).

    With bias estimation the filter models i_meas = i_true + b, b a random walk.
    """

    def __init__(self, params: CellParams, dt: float, z0: float, cfg: EkfConfig | None = None,
                 estimate_bias: bool = False):
        self.p = params
        self.dt = dt
        self.cfg = cfg or EkfConfig()
        self.estimate_bias = estimate_bias
        self.a = params.decay(dt)
        self.gain = params.eta * dt / (3600.0 * params.q_ah)
        c = self.cfg
        if estimate_bias:
            self.x = np.array([z0, 0.0, 0.0])
            self.P = np.diag([c.p0_soc, c.p0_v1, c.p0_bias]) ** 2
            self.Q = np.diag([c.q_soc, c.q_v1, c.q_bias]) ** 2
        else:
            self.x = np.array([z0, 0.0])
            self.P = np.diag([c.p0_soc, c.p0_v1]) ** 2
            self.Q = np.diag([c.q_soc, c.q_v1]) ** 2
        self.R = c.r_v ** 2
        self.P_prior = self.P.copy()

    # --- model -----------------------------------------------------------
    def f(self, x: np.ndarray, i_meas: float) -> np.ndarray:
        i = i_meas - x[2] if self.estimate_bias else i_meas
        z = x[0] - self.gain * i
        v1 = self.a * x[1] + self.p.r1 * (1.0 - self.a) * i
        return np.array([z, v1, x[2]]) if self.estimate_bias else np.array([z, v1])

    def F(self, x: np.ndarray, i_meas: float) -> np.ndarray:
        if self.estimate_bias:
            return np.array([[1.0, 0.0, self.gain],
                             [0.0, self.a, -self.p.r1 * (1.0 - self.a)],
                             [0.0, 0.0, 1.0]])
        return np.array([[1.0, 0.0], [0.0, self.a]])

    def h(self, x: np.ndarray, i_meas: float) -> float:
        i = i_meas - x[2] if self.estimate_bias else i_meas
        return float(self.p.ocv(x[0]) - x[1] - self.p.r0 * i)

    def H(self, x: np.ndarray, i_meas: float) -> np.ndarray:
        row = [float(self.p.ocv.slope(x[0])), -1.0]
        if self.estimate_bias:
            row.append(self.p.r0)
        return np.array(row)

    # --- filter ------------------------------------------------------------
    def update(self, i_meas: float, v_meas: float) -> np.ndarray:
        """Measurement update at the current time step."""
        Hk = self.H(self.x, i_meas)
        S = float(Hk @ self.P @ Hk) + self.R
        K = self.P @ Hk / S
        innov = v_meas - self.h(self.x, i_meas)
        self.x = self.x + K * innov
        I = np.eye(self.x.size)
        KH = np.outer(K, Hk)
        # Joseph form keeps P symmetric positive definite
        self.P = (I - KH) @ self.P @ (I - KH).T + self.R * np.outer(K, K)
        self.last_innov, self.last_S = innov, S
        return self.x

    def predict(self, i_meas: float) -> None:
        Fk = self.F(self.x, i_meas)
        self.x = self.f(self.x, i_meas)
        self.P = Fk @ self.P @ Fk.T + self.Q
        self.P_prior = self.P.copy()

    def run(self, i_meas: np.ndarray, v_meas: np.ndarray):
        """Filter a whole record. Returns (states (n, dim), covariances (n, dim, dim)).

        Row k is the posterior at t = k*dt; the prediction to k+1 uses i_meas[k].
        """
        n = len(i_meas)
        xs = np.empty((n, self.x.size))
        Ps = np.empty((n, self.x.size, self.x.size))
        for k in range(n):
            self.update(i_meas[k], v_meas[k])
            xs[k], Ps[k] = self.x, self.P
            if k < n - 1:
                self.predict(i_meas[k])
        return xs, Ps


def error_metrics(est: np.ndarray, true: np.ndarray, skip: int = 0) -> dict:
    e = np.asarray(est)[skip:] - np.asarray(true)[skip:]
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "max_abs": float(np.max(np.abs(e))),
            "final": float(e[-1])}
