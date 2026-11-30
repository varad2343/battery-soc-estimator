"""Open-circuit voltage curve.

The curve is an ASSUMED smooth analytic shape chosen to look like a generic
NMC/graphite cell (about 3.0 V empty, 4.2 V full, a steep knee below 10 % SOC
and a gentle rise near full charge). It is not fitted to any measured cell.

    OCV(z) = V0 + a*z - b*exp(-c*z) + d*exp(-e*(1 - z))
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OcvCurve:
    v0: float = 3.35
    a: float = 0.70
    b: float = 0.35
    c: float = 15.0
    d: float = 0.15
    e: float = 12.0

    def __call__(self, z):
        z = np.asarray(z, dtype=float)
        return (self.v0 + self.a * z - self.b * np.exp(-self.c * z)
                + self.d * np.exp(-self.e * (1.0 - z)))

    def slope(self, z):
        """dOCV/dz in volts per unit SOC."""
        z = np.asarray(z, dtype=float)
        return (self.a + self.b * self.c * np.exp(-self.c * z)
                + self.d * self.e * np.exp(-self.e * (1.0 - z)))


class LinearOcv:
    """OCV = v0 + k*z. Used to reduce the EKF to a linear Kalman filter in tests."""

    def __init__(self, v0: float = 3.6, k: float = 0.6):
        self.v0, self.k = v0, k

    def __call__(self, z):
        return self.v0 + self.k * np.asarray(z, dtype=float)

    def slope(self, z):
        return np.full_like(np.asarray(z, dtype=float), self.k)


DEFAULT_OCV = OcvCurve()
