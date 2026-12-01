# battery-soc-estimator

![battery-soc-estimator technical overview](docs/figure.jpg)

State-of-charge (SOC) estimation for a lithium-ion cell. The cell is simulated with an
equivalent-circuit model, the current and voltage sensors add bias and noise, and three
estimators are compared:

- **Coulomb counting (CC)**: integrate the measured current.
- **Extended Kalman filter (EKF)**: state `[SOC, v1]`, corrected by the terminal voltage.
- **EKF with a bias state**: state `[SOC, v1, b]`. It also estimates the current-sensor offset `b`.

> **All cell parameters are assumed.** The OCV curve, R0, R1, C1 and capacity are
> representative values for a generic ~2.5 Ah 18650 NMC cell. They were not identified
> from measurements on a real cell. The drive profiles are synthetic, not recorded cycles.

## Features

- First-order Thevenin model (OCV(SOC) + R0 + one R1‖C1 pair), discretised exactly for
  zero-order-hold current.
- Smooth analytic OCV curve with an analytic slope, used for the EKF Jacobian.
- Synthetic current profiles: `urban` (stop-and-go with regenerative braking),
  `highway` (sustained ~1C with overtaking bursts) and `pulse` (HPPC-like pulses).
- Sensor model with a current offset (0.05 A by default) and white noise on current
  (20 mA rms) and voltage (5 mV rms).
- EKF with a Joseph-form covariance update, plus an optional augmented bias state.
- Three scenarios: wrong initial SOC, correct initial SOC, and plant/model parameter
  mismatch.

Sign convention: **positive current discharges the cell.**

```
dz/dt  = -eta * i / (3600 Q)
dv1/dt = -v1/(R1 C1) + i/C1
v      = OCV(z) - v1 - R0 i
```

Assumed values: Q = 2.5 Ah, R0 = 45 mΩ, R1 = 20 mΩ, C1 = 1500 F (τ = 30 s), η = 1,
OCV(z) = 3.35 + 0.70 z − 0.35 e^(−15 z) + 0.15 e^(−12 (1 − z)) V (3.00 V empty, 4.20 V full).

## How to run

```bash
python -m pip install -r requirements.txt
python -m pytest            # unit and statistical tests
python scripts/demo.py      # writes docs/soc_estimation.png and docs/results.md (~45 s)
```

No install step is needed. `pyproject.toml` puts the repository root on the pytest path.

## Measured results

These come from `python scripts/demo.py` (full tables in [docs/results.md](docs/results.md)).
They are SOC errors in percentage points, taken after a 600 s settling window. Each cell
shows the mean over 5 seeds, with the worst seed in brackets. Every run takes the cell from
95 % SOC down to roughly 8–23 %.

**A. Filter starts at 75 % (true 95 %), current bias +0.05 A, model = plant**

| profile | CC RMSE | EKF RMSE | EKF+bias RMSE | EKF max error |
|---|---|---|---|---|
| urban   | 21.51 | 0.65 (0.68) | 0.01 (0.02) | 1.06 (1.12) |
| highway | 21.01 | 0.30 (0.31) | 0.02 (0.02) | 0.53 (0.54) |
| pulse   | 22.70 | 1.45 (1.47) | 0.01 (0.02) | 2.40 (2.42) |

**B. Correct start, current bias +0.05 A.** Coulomb counting then only drifts because of
the bias. Its RMSE is 1.64 / 1.07 / 2.98 (urban / highway / pulse) and its maximum error is
2.66 / 1.66 / 4.99, which equals the integrated offset (bias × time / capacity). The EKF
errors are essentially the same as in A (within 0.01 points).

**C. As A, but the plant differs from the filter's model** (capacity ×0.95, R0 ×1.2,
R1 ×1.3, C1 ×0.8):

| profile | CC RMSE | EKF RMSE | EKF+bias RMSE | bias estimate [A] (true 0.05) |
|---|---|---|---|---|
| urban   | 19.15 | 1.56 | 2.19 | −0.027 |
| highway | 18.57 | 2.93 | 3.28 | −0.064 |
| pulse   | 20.65 | 1.18 | 1.12 | 0.009 |

What the numbers show:

- **Coulomb counting.** It never recovers from a wrong initial SOC and slowly accumulates
  the sensor offset.
- **Plain EKF.** It removes the initial error within a few minutes. Because it does not
  model the offset, it keeps a residual error that grows over the run and stays below
  about 2.4 points.
- **EKF with a bias state, model matched.** It identifies the 0.05 A offset to within
  ±0.001 A and is almost exact. That is expected: the model is perfect and only white noise
  remains, so this case is optimistic.
- **EKF with a bias state, model mismatched.** The bias state absorbs model error and
  converges to a wrong offset, sometimes with the wrong sign. In that case it is no better
  than the plain EKF, and slightly worse on two of the three profiles. This is the most
  realistic of the three results.

![SOC estimation, urban profile](docs/soc_estimation.png)

## Tests and their independent references

`python -m pytest` runs 14 tests:

| test | reference used |
|---|---|
| OCV slope | central finite difference of the OCV function |
| constant-current step | closed-form solution: linear SOC, exponential RC voltage |
| discrete model vs ODE | `scipy.integrate.solve_ivp` (RK45, rtol 1e-10) on the continuous equations |
| Coulomb counting | closed form `I·t/(3600 Q)` and bias drift `b·t/(3600 Q)` |
| charge/discharge symmetry | equal and opposite charge returns to the start SOC |
| sensor model | sample mean and std over 200 000 draws |
| EKF Jacobians F and H (with and without the bias state) | central finite differences of `f` and `h` |
| EKF process model | the plant simulator `cell.simulate` |
| linear-OCV EKF covariance | `scipy.linalg.solve_discrete_are` (steady-state Riccati) |
| filter consistency | mean NEES ≈ 2 and mean NIS ≈ 1 over 30 Monte Carlo runs × 600 steps, with truth generated with matching noise |
| end-to-end | EKF beats CC, the bias estimate is within ±0.01 A, and the EKF converges to < 2 points within 300 s |

### Deliberately injected bugs

`python tools/mutation_check.py` applies each bug one at a time, runs `pytest -x`, and
restores the file. All 6 bugs were caught:

| injected bug | first failing test |
|---|---|
| RC branch input gain `R1·a` instead of `R1·(1−a)` | `test_ekf_beats_coulomb_counting_with_bias_and_wrong_start` |
| Coulomb counter integrates with the wrong sign | `test_coulomb_counting_closed_form_and_bias_drift` |
| EKF measurement Jacobian has +1 instead of −1 for v1 | `test_jacobians_match_finite_differences[False]` |
| OCV slope loses the chain-rule factor c | `test_jacobians_match_finite_differences[False]` |
| Joseph update drops the K R Kᵀ term | `test_linear_case_covariance_converges_to_dare` |
| bias column of the state Jacobian has the wrong sign | `test_jacobians_match_finite_differences[True]` |

## Layout

```
soc_est/ocv.py          assumed OCV curve and slope (plus a linear OCV for tests)
soc_est/cell.py         Thevenin model and simulator
soc_est/profiles.py     synthetic drive / pulse profiles
soc_est/sensors.py      bias + noise sensor model
soc_est/estimators.py   Coulomb counting, EKF, EKF with bias state
soc_est/experiment.py   end-to-end scenario runner and error metrics
scripts/demo.py         figure + results tables
tools/mutation_check.py bug-injection check
```

## Limitations

- **Assumed parameters.** Nothing is fitted to a real cell, so the absolute error numbers
  say nothing about any real battery.
- **Simple plant.** A single RC pair, no hysteresis, no temperature dependence, no ageing
  during a run, and coulombic efficiency 1. Except in scenario C, the plant and the filter
  share the same model, which flatters the EKF.
- **Synthetic profiles.** They imitate the character of driving but are not standard
  cycles such as UDDS or WLTP.
- **Simple sensor model.** Constant offset plus white Gaussian noise. There is no
  quantisation, gain error, drift, or timing skew between current and voltage.
- **Hand-picked tuning.** The EKF noise covariances were chosen by hand, not optimised.
  The first measurement update can briefly push the SOC estimate above 100 %, because the
  estimate is not clamped.
- **Bias state under model mismatch.** It absorbs model error, as shown in scenario C.
  A real implementation would need excitation-aware tuning or a better model.
- **CI not run yet.** The CI workflow (`.github/workflows/ci.yml`) is written for
  ubuntu-latest but has not been run on GitHub.
