"""EKF checked against finite differences, the Riccati equation and NEES statistics."""
import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from soc_est.cell import CellParams
from soc_est.estimators import EkfConfig, SocEkf
from soc_est.experiment import run_case, summarize
from soc_est.ocv import LinearOcv


@pytest.mark.parametrize("bias", [False, True])
def test_jacobians_match_finite_differences(bias):
    ekf = SocEkf(CellParams(), 1.0, 0.5, estimate_bias=bias)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = np.array([rng.uniform(0.05, 0.95), rng.uniform(-0.05, 0.05)]
                     + ([rng.uniform(-0.1, 0.1)] if bias else []))
        i = rng.uniform(-3, 6)
        h = 1e-7
        Hn = np.array([(ekf.h(x + h * e, i) - ekf.h(x - h * e, i)) / (2 * h)
                       for e in np.eye(x.size)])
        Fn = np.stack([(ekf.f(x + h * e, i) - ekf.f(x - h * e, i)) / (2 * h)
                       for e in np.eye(x.size)], axis=1)
        assert np.allclose(ekf.H(x, i), Hn, atol=1e-6)
        assert np.allclose(ekf.F(x, i), Fn, atol=1e-6)


def test_linear_case_covariance_converges_to_dare():
    # With a linear OCV the EKF is an ordinary Kalman filter, whose prior
    # covariance must converge to the discrete algebraic Riccati solution.
    p = CellParams(ocv=LinearOcv(3.6, 0.6))
    cfg = EkfConfig(q_soc=1e-4, q_v1=1e-3, r_v=0.01)
    ekf = SocEkf(p, 1.0, 0.5, cfg)
    for _ in range(20000):
        ekf.update(1.0, 3.8)
        ekf.predict(1.0)
    A = ekf.F(ekf.x, 1.0)
    H = ekf.H(ekf.x, 1.0)[None, :]
    P_ref = solve_discrete_are(A.T, H.T, ekf.Q, np.array([[ekf.R]]))
    assert np.allclose(ekf.P_prior, P_ref, rtol=1e-6, atol=1e-14)


def test_filter_is_statistically_consistent_nees_nis():
    # Truth generated from exactly the model the filter assumes (nonlinear OCV,
    # Gaussian process and measurement noise). For a consistent filter the
    # normalised estimation error squared averages the state dimension (2) and
    # the normalised innovation squared averages 1.
    p = CellParams()
    qs = np.array([2e-4, 2e-3])
    cfg = EkfConfig(q_soc=qs[0], q_v1=qs[1], r_v=0.005, p0_soc=0.05, p0_v1=0.01)
    rng = np.random.default_rng(1)
    runs, steps = 30, 600
    nees = np.empty((runs, steps))
    nis = np.empty((runs, steps))
    for r in range(runs):
        i = 2.0 + 1.5 * np.sin(np.arange(steps) / 40) + 0.5 * rng.standard_normal(steps)
        ekf = SocEkf(p, 1.0, 0.6, cfg)
        x = np.array([0.6 + 0.05 * rng.standard_normal(), 0.01 * rng.standard_normal()])
        for k in range(steps):
            y = ekf.h(x, i[k]) + 0.005 * rng.standard_normal()
            ekf.update(i[k], y)
            nis[r, k] = ekf.last_innov ** 2 / ekf.last_S
            e = x - ekf.x
            nees[r, k] = e @ np.linalg.solve(ekf.P, e)
            ekf.predict(i[k])
            x = ekf.f(x, i[k]) + qs * rng.standard_normal(2)
    # samples are correlated in time, so the bands are wider than a naive
    # chi-square interval on runs*steps independent draws
    assert 1.7 < nees.mean() < 2.3
    assert 0.9 < nis.mean() < 1.1


def test_ekf_beats_coulomb_counting_with_bias_and_wrong_start():
    res = run_case("urban", seed=1)          # 0.05 A bias, start guess 0.75 vs 0.95
    s = summarize(res)
    assert s["cc"]["rmse"] > 0.15              # CC never forgets the initial error
    assert s["ekf"]["rmse"] < 0.02
    assert s["ekf_bias"]["rmse"] < s["ekf"]["rmse"]
    assert s["bias_final"] == pytest.approx(0.05, abs=0.01)


def test_ekf_recovers_from_initial_error_quickly():
    res = run_case("highway", seed=2)
    err = np.abs(res.soc_ekf - res.soc_true)
    first_good = int(np.argmax(err < 0.02))
    assert abs(0.75 - res.soc_true[0]) > 0.15     # run_case starts the filter at 0.75
    assert first_good < 300                       # within 2 % after 5 minutes
    assert np.max(err[600:]) < 0.02


def test_filter_process_model_matches_plant_simulator():
    from soc_est.cell import simulate
    from soc_est.profiles import urban
    p = CellParams()
    current = urban(600, 1.0, seed=4)
    truth = simulate(p, current, 1.0, 0.7)
    ekf = SocEkf(p, 1.0, 0.7)
    x = np.array([0.7, 0.0])
    for k in range(current.size - 1):
        assert ekf.h(x, current[k]) == pytest.approx(truth.voltage[k], abs=1e-12)
        x = ekf.f(x, current[k])
    assert x[0] == pytest.approx(truth.soc[-1], abs=1e-12)
    assert x[1] == pytest.approx(truth.v1[-1], abs=1e-12)
