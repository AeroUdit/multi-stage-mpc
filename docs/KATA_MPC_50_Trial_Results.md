# KATA-MPC: 50-Trial Powered-Descent Study

**Study date:** 8 December 2026  
**Workflow:** [KATA-MPC 50-trial landing study, run 48042437991](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/48042437991)  
**Branch:** `gfold-inspired-guidance`  
**Exact controller/source revision used by the run:** `953a2614b669ddcf6b726ec9da9a1061e9b127f1`  
**Source fingerprint:** `1378ca3d5e3a37c1699c4241e8eed6c02be6324c7c201d7cccdab4e19831f3c0`  
**Base random seed:** `20261206`  
**Requested / attempted / completed trials:** 50 / 50 / 50

> **Headline result:** 38 of 50 simulations (76.0%) satisfied all four pre-defined touchdown criteria. All 50 simulations reached ground contact, and no simulation raised an execution error. The 12 criterion failures all exceeded the horizontal landing-position tolerance; their touchdown horizontal speed, vertical speed, and tilt remained within the specified limits. These are results for the complete hybrid SOCP + nonlinear-MPC recovery + terminal-feedback architecture, not for the SOCP planner in isolation.

## 1. Research question and purpose

This screening experiment asks whether a receding-horizon powered-descent controller can guide a two-dimensional, variable-mass rocket model to ground contact while respecting specified touchdown limits under a controlled range of initial-state variation, simulated wind, measurement noise and a rate-limited gimbal actuator.

The study was designed to evaluate the complete simulated guidance architecture, expose failure modes, and produce trial-level telemetry. It is not a flight test, a broad entry-envelope study, or a formal reliability qualification. In particular, this 50-trial screening run does not satisfy or bypass the separate 500-trial qualification gate.

## 2. Controller architecture evaluated

The tested controller is a hybrid predictive-control architecture with three layers:

1. **Primary G-FOLD-inspired SOCP planner.** A fixed-time, receding-horizon second-order cone program is formulated in CVXPY and solved using CLARABEL. The transcription uses log mass and two-axis inertial thrust acceleration. Successive convexification updates the aerodynamic reference and checks the candidate against physical and actuator feasibility conditions. The approach is inspired by G-FOLD-style powered-descent optimisation; it is not NASA/JPL's original G-FOLD implementation and makes no claim to inherit its lossless-convexification or global-optimality guarantees.
2. **Nonlinear MPC recovery planner.** When a primary SOCP plan is rejected, the controller enters a latched recovery mode and replans using a separate nonlinear L-BFGS-B MPC instance. It uses updated state estimates and provides subsequent guidance updates rather than repeatedly retrying the rejected SOCP.
3. **Terminal feedback controller.** At the configured 100 m handover altitude, terminal feedback takes over for the final descent. The terminal controller is part of the evaluated architecture and contributes to the measured landing outcomes.

The emergency state-feedback law is a final bounded backup used when the recovery planner cannot supply a finite bounded candidate. It is not a certified abort system.

**Interpretation rule:** A landing produced after the SOCP has been rejected is a hybrid-controller landing. It must not be reported as an SOCP-only success.

## 3. Simulation configuration

### 3.1 Initial-condition variation

The trial initial states were sampled around these nominal values:

| State | Nominal mean | Standard deviation |
|---|---:|---:|
| Horizontal position, x | 4,000 m | 50 m |
| Altitude | 25,000 m | 50 m |
| Horizontal velocity, vx | -140 m/s | 2 m/s |
| Vertical velocity, vy | -90 m/s | 2 m/s |

Every trial had its own derived seed from base seed `20261206`. The CSV preserves each trial's seed and actual initial state.

These dispersions are deliberately narrow. They do not represent a broad vehicle entry or landing envelope.

### 3.2 Disturbance and measurement assumptions

| Parameter | Simulated value |
|---|---:|
| Horizontal wind process | Ornstein–Uhlenbeck process |
| Wind stationary standard deviation | 15 m/s |
| Wind correlation time | 5 s |
| Wind measurement standard deviation | 5 m/s |
| Wind measurement delay | 0.4 s |
| Wind-estimator low-pass time constant | 1.0 s |
| Position measurement standard deviation | 0.5 m |
| Velocity measurement standard deviation | 0.05 m/s |
| Direct access to true plant wind by guidance | Disabled |

These values are synthetic stress-test assumptions. They are not measured or validated specifications for real flight hardware.

### 3.3 Simulation and actuator configuration

- Numerical plant time step: 0.2 s.
- Maximum simulated flight time: 240 s.
- Gimbal model: rate-saturated first-order response.
- Gimbal time constant: 1.0 s.
- Maximum gimbal rate: 20 degrees/s.
- Primary SOCP target interval: 1.6 s, with 8–64 intervals.
- Terminal feedback handover: 100 m altitude.
- Maximum acceleration constraint in the SOCP: 4.5 g.
- Upward thrust-pointing cone: 35 degrees.
- Candidate SOCP flight-time factors: 2.35, 2.50 and 2.65 times the current ballistic time-to-go.
- Successive aerodynamic-linearisation passes: up to four.
- Propellant reserve target: 2,000 kg, implemented as a **soft penalty**, not a hard protected minimum.

The SOCP includes dry-mass, maximum-thrust, acceleration, thrust-pointing, direction-reachability, above-ground path and fixed-time terminal position/velocity conditions. The first-stage actuator check accounts for the plant's averaged thrust direction and actuator response. Future prediction stages use a direction-rate approximation; the optimisation does not contain a full six-degree-of-freedom attitude state.

## 4. Touchdown success definition

A trial is counted as successful only when all four conditions hold at actual ground contact:

| Metric | Acceptance condition |
|---|---:|
| Absolute horizontal landing offset | < 2.0 m |
| Absolute horizontal touchdown velocity | < 3.0 m/s |
| Absolute vertical touchdown velocity | < 5.0 m/s |
| Touchdown tilt from vertical | < 5.0 degrees |

The denominator is all 50 attempted trials. A completed ground contact outside any one of these limits is a landing-criteria failure, even if the other touchdown measurements are satisfactory. Simulation errors, if any, would count as operational failures; none occurred in this batch.

## 5. Mission-level results

| Outcome | Trials | Percentage |
|---|---:|---:|
| Met all four touchdown criteria | 38 | 76.0% |
| Reached ground but failed one or more criteria | 12 | 24.0% |
| Did not reach ground contact | 0 | 0.0% |
| Simulation execution errors | 0 | 0.0% |
| Total attempted | 50 | 100.0% |

The 95% Wilson score confidence interval for the observed 38/50 success proportion is **62.59%–85.70%**. This interval expresses sampling uncertainty for this set-up; it does not account for model-form error, omitted physics, or the narrowness of the tested initial-condition envelope.

### 5.1 The dominant failure mode

All 12 unsuccessful trials failed only the horizontal landing-position condition. The failed trial indices were:

`1, 2, 10, 13, 18, 19, 20, 29, 30, 31, 32, 34`.

For these 12 trials:

- Absolute horizontal landing offset ranged from 2.119 m to 3.427 m.
- Absolute horizontal touchdown velocity remained below 3.0 m/s.
- Absolute vertical touchdown velocity remained below 5.0 m/s.
- Touchdown tilt remained below 5.0 degrees.

The 38 successful trials had horizontal landing offsets from 0.026 m to 1.979 m.

**Finding:** Within this experiment, horizontal positioning was the limiting touchdown criterion. The final vertical speed, horizontal speed and attitude were all within their specified bounds across all 50 ground contacts. The next guidance improvement should therefore investigate lateral trajectory/position error without degrading the already-satisfactory speed and attitude outcomes.

## 6. Touchdown and performance statistics

The following statistics use all 50 actual ground-contact events. Values are absolute magnitudes where the metric is explicitly labelled absolute.

| Metric | Mean | Standard deviation | Median | 95th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Absolute horizontal landing offset (m) | 1.4519 | 0.9313 | 1.3817 | 3.0103 | 3.4273 |
| Absolute horizontal touchdown speed (m/s) | 0.0907 | 0.0766 | 0.0707 | 0.2017 | 0.4072 |
| Absolute vertical touchdown speed (m/s) | 1.8012 | 0.0249 | 1.8014 | 1.8423 | 1.8515 |
| Touchdown tilt (degrees) | 1.8621 | 1.1884 | 1.8570 | 3.9444 | 4.1028 |
| Fuel consumed (kg) | 18,431.35 | 1,529.85 | 18,121.46 | 20,875.28 | 23,084.39 |
| Fuel remaining (kg) | 5,568.65 | 1,529.85 | 5,878.54 | 7,348.00 | 7,624.11 |
| Flight time (s) | 159.28 | 19.23 | 154.60 | 190.90 | 219.91 |

The minimum fuel remaining in any trial was approximately **915.61 kg**, below the 2,000 kg soft reserve target. This confirms that the reserve penalty is not a hard constraint and must not be described as a guaranteed reserve.

Fuel use is reported as an observed simulation metric. This study did not compare KATA-MPC against a matched baseline controller, so it does not establish fuel savings or prove that the resulting trajectories are fuel-optimal.

## 7. Optimisation and recovery diagnostics

The most important internal finding is the gap between solver output and a guidance plan accepted by all physical and actuator checks.

| Diagnostic | Count | Interpretation |
|---|---:|---|
| Total guidance update/plan attempts | 3,761 | Includes updates handled in recovery mode |
| Accepted SOCP guidance plans | 34 | 0.904% of all guidance updates |
| SOCP rejection events | 50 | 40 no feasible fixed-time candidate; 10 first-stage actuator-compensation thrust-limit rejections |
| Individual CLARABEL conic subproblem calls | 435 | Separate from total guidance updates |
| CLARABEL optimal statuses | 425 | 97.70% of conic subproblem calls |
| CLARABEL infeasible statuses | 10 | 2.30% of conic subproblem calls |
| Non-SOCP/recovery guidance updates | 3,727 | 99.10% of all guidance updates |
| Nonlinear recovery MPC calls | 3,727 | Receding-horizon recovery planner invocations |
| Finite bounded recovery candidates | 3,716 | 99.70% of recovery calls |
| Invalid recovery candidates | 11 | Did not pass the finite/bounded candidate check |
| Emergency-feedback activations | 11 | Used when recovery MPC could not supply an acceptable candidate |

The conic solver's 97.70% optimal status rate should not be mistaken for a 97.70% SOCP guidance-plan acceptance rate. An optimal solution to an individual convex subproblem can still fail the full guidance acceptance checks, including successive-convexification convergence, epigraph tightness, physical thrust after actuator compensation, path feasibility, pointing/rate checks and terminal conditions.

The 50 SOCP rejection events comprised:
- 40 rejections because no feasible fixed-time G-FOLD-inspired SOCP candidate was accepted.
- 10 rejections because first-stage actuator compensation demanded more physical thrust than was available.

After an SOCP rejection, the controller latched into the independent nonlinear MPC recovery mode. The recovery planner produced 3,716 finite bounded candidates in 3,727 calls; 11 calls required emergency state feedback.

**Finding:** Numerical optimality of a convex subproblem is not equivalent to physical executability of a full guidance command. In this batch, the recovery planner supplied almost all subsequent guidance updates. The 76% landing result therefore characterises the complete hybrid architecture, not the SOCP layer on its own.

## 8. What can and cannot be concluded

### Supported conclusions

1. **Repeatable simulated ground contact:** all 50 attempted runs reached ground contact without a simulation exception under the tested model and narrow initial-condition variation.
2. **Measured touchdown performance:** 38/50 runs met all four predefined touchdown criteria (76.0%; 95% Wilson interval 62.59%–85.70%).
3. **Specific dominant limitation:** all 12 criterion failures were horizontal-position misses. Touchdown horizontal speed, vertical speed and tilt were within their limits in every trial.
4. **Recovery planner feasibility:** the nonlinear recovery MPC returned a finite bounded candidate in 3,716 of 3,727 invocations (99.70%); 11 updates fell through to emergency feedback.
5. **Optimisation/plant distinction:** the primary SOCP's rejection and recovery telemetry reveals that solver status alone does not demonstrate a physically executable control plan.

### Conclusions not supported by this experiment

- It does not demonstrate 76% success for the SOCP planner alone.
- It does not establish global optimality, lossless convexification or equivalence to NASA/JPL G-FOLD.
- It does not establish fuel optimality or fuel savings relative to another controller; no matched baseline was tested.
- It does not establish reliability over broad initial states, disturbances or vehicle configurations. The 50 trials use narrow initial-condition dispersions.
- It is not a 3-D or six-degree-of-freedom vehicle simulation, a hardware-in-the-loop test, or a flight demonstration.
- It does not certify a real rocket landing system or the emergency backup law.
- It does not qualify or authorize the separate 500-trial RSI reliability dataset.

## 9. Limitations and next work

The current model is a two-dimensional point-mass translational simulation with a simplified thrust/gimbal actuator and terminal attitude proxy. It does not model full three-dimensional rotational dynamics, angular rates, engine-cluster transients, plume interaction, propellant slosh, flexible structures, landing-leg contact, terrain slope, or calibrated flight sensor hardware. Aerodynamics are updated through sequential reference linearisation; the complete problem is not globally convex. The wind and sensor values are synthetic disturbance assumptions.

The next technical priorities suggested by these results are:

1. Improve lateral-position accuracy, especially the 12 trials with offsets greater than 2 m.
2. Improve SOCP feasibility and first-stage actuator compatibility, so that the primary planner contributes more accepted guidance updates.
3. Investigate why the nonlinear recovery planner needed 11 emergency-feedback activations and retain those cases in subsequent reports.
4. Re-test over a broader initial-condition and disturbance envelope.
5. Compare against a clearly specified baseline under identical initial states, disturbances, vehicle limits and landing criteria before making fuel-efficiency claims.
6. Preserve the 500-trial qualification gate and do not claim reliability qualification until its exact preflight and acceptance conditions are met.

## 10. Reproducibility and archived outputs

### Source and environment

- Driver: `run_kata_monte_carlo.py`
- Main controller: `gfold_mpc.py`
- Plant and landing checks: `KATA_Base_Framework_MPC.py`
- Python: 3.12.16
- NumPy: 2.5.5
- SciPy: 1.18.1
- CVXPY: 1.9.4
- Matplotlib: 3.11.2
- Conic solver: CLARABEL
- Base seed: `20261206`
- Source revision: `953a2614b669ddcf6b726ec9da9a1061e9b127f1`
- Source fingerprint: `1378ca3d5e3a37c1699c4241e8eed6c02be6324c7c201d7cccdab4e19831f3c0`

The workflow completed 50 of 50 trials in 735.24 seconds of measured wall-clock time (about 14.70 seconds per completed trial in that GitHub Actions environment). Runtime is environment-dependent and is not a controller performance guarantee.

### Archived repository data

The following compact records are committed with this report so that the headline metrics and per-trial outcomes remain available beyond the GitHub Actions artifact-retention window:

- [Per-trial metrics CSV](../results/kata_mpc_50_trial_metrics.csv): all 50 trial seeds, landing success flags, touchdown offsets/speeds/tilt, fuel consumed/remaining, flight time, SOCP accepted-plan count, and recovery-MPC candidate counts.
- [Aggregate metrics JSON](../results/kata_mpc_50_trial_metrics_summary.json): the complete aggregate configuration, success criteria, confidence interval, summary performance statistics, controller diagnostics, and interpretation limits.

### GitHub Actions output

The original workflow run uploaded a fuller artifact containing the complete per-trial CSV telemetry, machine-readable run summary, average trajectory plot, checkpoint file, and 50 individual NPZ trajectory files:

[Download the complete 50-trial GitHub Actions artifact](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/48042437991)

The Actions artifact is subject to GitHub's retention period and is not a permanent archive. The run's artifact was configured for 90-day retention. Preserve a local copy alongside this report when preparing a long-term research archive.

### Re-run command

From the exact source revision above, install the pinned dependencies and run:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python run_kata_monte_carlo.py \
  --runs 50 \
  --seed 20261206 \
  --csv results/kata_mpc_50_trials.csv \
  --summary results/kata_mpc_50_trials_summary.json \
  --average-figure results/kata_mpc_50_average_trajectory.png \
  --save-trajectories \
  --trajectory-dir results/kata_mpc_50_trajectories
```

This report records the screening result and its limitations. The experiment should be treated as an exploratory research dataset, not a completed reliability qualification.
