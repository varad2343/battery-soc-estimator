"""Cell model, OCV curve and Coulomb counting against independent references."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from soc_est.cell import CellParams, simulate
from soc_est.estimators import coulomb_count
from soc_est.ocv import DEFAULT_OCV
from soc_est.profiles import PROFILES


def test_ocv_slope_matches_finite_difference():
    z = np.linspace(0.02, 0.98, 97)
    h = 1e-6
    fd = (DEFAULT_OCV(z + h) - DEFAULT_OCV(z - h)) / (2 * h)
    assert np.allclose(DEFAULT_OCV.slope(z), fd, rtol=1e-6, atol=1e-6)


def test_ocv_is_monotonic_and_in_range():
    z = np.linspace(0, 1, 1001)
    v = DEFAULT_OCV(z)
    assert np.all(np.diff(v) > 0)
    assert 2.9 < v[0] < 3.1 and 4.1 < v[-1] < 4.3


def test_constant_current_step_matches_analytic_solution():
    p = CellParams()
    dt, n, i0, z0 = 1.0, 3601, 1.0, 0.9
    res = simulate(p, np.full(n, i0), dt, z0)
    t = res.t
    z_ref = z0 - i0 * t / (3600 * p.q_ah)
    v1_ref = p.r1 * i0 * (1 - np.exp(-t / (p.r1 * p.c1)))
    v_ref = DEFAULT_OCV(z_ref) - v1_ref - p.r0 * i0
    assert np.allclose(res.soc, z_ref, atol=1e-12)
    assert np.allclose(res.v1, v1_ref, atol=1e-12)
    assert np.allclose(res.voltage, v_ref, atol=1e-12)
    assert res.soc[-1] == pytest.approx(0.9 - 0.4, abs=1e-12)   # 0.4C for 1 h


def test_discrete_model_matches_ode_integrator():
    # independent reference: integrate the continuous ODE with scipy's RK45
    # under the same piecewise-constant current.
    p = CellParams()
    dt = 1.0
    current = PROFILES["urban"](900, dt, seed=3)
    res = simulate(p, current, dt, 0.8)

    def rhs(t, y):
        i = current[min(int(t // dt), current.size - 1)]
        return [-p.eta * i / (3600 * p.q_ah), -y[1] / (p.r1 * p.c1) + i / p.c1]

    y = np.array([0.8, 0.0])
    z_ref, v1_ref = [y[0]], [y[1]]
    for k in range(current.size - 1):
        sol = solve_ivp(rhs, (k * dt, (k + 1) * dt), y, rtol=1e-10, atol=1e-12,
                        max_step=dt, first_step=dt / 4)
        y = sol.y[:, -1]
        z_ref.append(y[0])
        v1_ref.append(y[1])
    v_ref = DEFAULT_OCV(np.array(z_ref)) - np.array(v1_ref) - p.r0 * current
    assert np.max(np.abs(res.soc - z_ref)) < 1e-9
    assert np.max(np.abs(res.voltage - v_ref)) < 1e-7


def test_coulomb_counting_closed_form_and_bias_drift():
    p = CellParams()
    dt, n = 1.0, 7201
    i_true = np.full(n, 1.25)
    z = coulomb_count(i_true, dt, 0.9, p)
    assert z[-1] == pytest.approx(0.9 - 1.25 * 7200 / (3600 * 2.5), abs=1e-12)
    bias = 0.05
    drift = coulomb_count(i_true + bias, dt, 0.9, p) - z
    assert drift[-1] == pytest.approx(-bias * 7200 / (3600 * 2.5), abs=1e-12)


def test_charge_and_discharge_cancel():
    p = CellParams()
    i = np.concatenate([np.full(600, 3.0), np.full(600, -3.0), [0.0]])
    res = simulate(p, i, 1.0, 0.5)
    assert res.soc[-1] == pytest.approx(0.5, abs=1e-12)
    assert res.soc.min() == pytest.approx(0.5 - 3.0 * 600 / 9000, abs=1e-12)


def test_sensor_model_bias_and_noise_statistics():
    from soc_est.sensors import SensorSpec, measure
    spec = SensorSpec(i_bias=0.05, i_noise=0.02, v_bias=0.003, v_noise=0.005)
    rng = np.random.default_rng(2)
    n = 200_000
    i_m, v_m = measure(np.zeros(n), np.full(n, 3.7), spec, rng)
    assert i_m.mean() == pytest.approx(0.05, abs=4 * 0.02 / np.sqrt(n))
    assert i_m.std() == pytest.approx(0.02, rel=0.01)
    assert v_m.mean() == pytest.approx(3.703, abs=4 * 0.005 / np.sqrt(n))
    assert v_m.std() == pytest.approx(0.005, rel=0.01)
