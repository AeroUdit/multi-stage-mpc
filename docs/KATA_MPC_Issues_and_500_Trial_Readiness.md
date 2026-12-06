# KATA-MPC: Issue Register and 500-Trial Readiness Assessment

**Project:** KATA-MPC — Model Predictive Guidance for Variable-Mass Rocket Recovery  
**Assessment date:** 6 December 2026  
**Controller:** `KATA_Base_Framework_MPC.py`  
**Monte Carlo driver:** `run_kata_monte_carlo.py`  
**Repository:** [AeroUdit/multi-stage-mpc](https://github.com/AeroUdit/multi-stage-mpc)

## 1. Executive assessment

**Current decision: HOLD the 500-trial batch until the updated 10-trial diagnostic run has been completed and reviewed.**

The supplied 10-trial experiment completed without software exceptions and achieved 10 successful simulated landings out of 10. That is encouraging evidence that the current controller can complete this particular narrow test distribution.

However, the run reported 746 optimiser non-convergence flags. The supplied summary is from the earlier diagnostics format: it contains only the aggregate flag count, not the individual SciPy termination messages. It therefore does not establish why the optimiser reported unsuccessful termination. The 500-trial run should follow only after the updated telemetry identifies the dominant termination reasons and confirms that finite candidate controls are being returned and applied as expected.

This is a decision about the **quality and interpretability of the experiment**, not a claim that the ten simulated landings failed. All ten landings met the configured mission-success criteria.

## 2. Latest 10-trial baseline

The supplied run used base seed 20261206 and the following narrow initial-condition distributions:

| Variable | Mean | Standard deviation |
|---|---:|---:|
| Downrange position | 4,000 m | 50 m |
| Altitude | 25,000 m | 50 m |
| Horizontal velocity | -140 m/s | 2 m/s |
| Vertical velocity | -90 m/s | 2 m/s |

Disturbances and simulation settings:

- Horizontal wind stationary standard deviation: 15 m/s; correlation time: 5 s.
- Position measurement noise: 0.5 m; velocity measurement noise: 0.05 m/s.
- Simulation time step: 0.2 s; maximum flight duration: 240 s.
- Prediction horizon: 6 s, represented by 12 prediction steps and 3 control blocks.

The acceptance criteria were absolute landing offset below 2 m, absolute touchdown horizontal velocity below 3 m/s, and absolute touchdown vertical velocity below 5 m/s.

| Metric | Result |
|---|---:|
| Completed trials | 10 / 10 |
| Simulation errors | 0 |
| Successful landings | 10 / 10 (100%) |
| 95% Wilson confidence interval | 72.25%–100% |
| Mean absolute landing offset | 0.1156 m |
| Maximum absolute landing offset | 0.3875 m |
| Mean absolute touchdown horizontal velocity | 0.0532 m/s |
| Mean absolute touchdown vertical velocity | 1.8373 m/s |
| Mean propellant consumed | 22,651.83 kg |
| Mean propellant remaining | 1,348.17 kg |
| Mean flight duration | 205.18 s |
| Total optimiser non-convergence flags | 746 |
| Mean flags per trial | 74.6 |
| Trials with one or more flags | 10 / 10 |

The 10/10 result is a sample estimate, not proof of a 100% underlying success probability. The confidence interval is wide because the sample size is small. The narrow initial-condition distribution must be stated explicitly; this experiment does not test a broad vehicle-entry envelope.

## 3. Optimiser convergence issue

### 3.1 What the 746 flags mean

The controller counts an optimiser warning when an MPC solve returns `success=False`. The counter is incremented per optimiser solve, not per flight. Therefore, 746 flags do **not** mean 746 failed landings or 746 failed simulations.

In the current controller, if SciPy returns a finite candidate control vector, the controller can still retain and apply that candidate even when the solver's success flag is false. Consequently, these are distinct outcomes and must be reported separately:

1. SciPy termination status and message.
2. Whether the returned control vector and objective value are finite.
3. Whether the controller applied the returned candidate or fell back to a previous command.
4. Whether the simulated vehicle satisfied the landing criteria.

The old summary contains only the aggregate Boolean warning count, so it is not possible to reconstruct the termination-message distribution from that run.

### 3.2 Most likely contributor — not yet proven

The current L-BFGS-B call uses:

- Maximum iterations: 10.
- Function tolerance: 1e-3.
- Maximum line-search steps: 8.
- No explicitly supplied Jacobian; SciPy therefore estimates derivatives numerically.

A maximum of ten iterations is a restrictive optimisation budget for a nonlinear receding-horizon problem. It is a strong candidate explanation for a high warning count, particularly if the termination messages say that the iteration limit was reached. The line-search limit is also lower than SciPy's usual default and could matter if the messages indicate line-search termination.

The objective contains piecewise or bounded operations. Such features can make numerical finite-difference optimisation less smooth near switching boundaries. This is a plausible contributing factor, not a diagnosed cause.

**Do not change maxiter, maxls, the objective function, or the solver before collecting the termination-message breakdown.** Changing several items at once would make the next experiment harder to interpret.

### 3.3 Diagnostic instrumentation now in the repository

The latest controller and Monte Carlo driver add telemetry for:

- Number of optimiser calls.
- Number of successful optimiser calls.
- Total function evaluations and optimiser iterations.
- Counts of the actual SciPy termination messages.
- Per-trial optimiser message counts in the CSV.
- Aggregate termination-message counts and solver success rate in the JSON summary.

Relevant source files:

- [Controller](https://github.com/AeroUdit/multi-stage-mpc/blob/main/KATA_Base_Framework_MPC.py)
- [Monte Carlo driver](https://github.com/AeroUdit/multi-stage-mpc/blob/main/run_kata_monte_carlo.py)
- [Repository README](https://github.com/AeroUdit/multi-stage-mpc/blob/main/README.md)

### 3.4 Required diagnostic run

First update the local Codespaces workspace to the latest repository version, then run the same ten-trial diagnostic experiment with the same seed:

```bash
git pull origin main
python run_kata_monte_carlo.py --runs 10 --seed 20261206
```

Inspect the generated file:

`results/kata_mpc_monte_carlo_summary.json`

The updated summary should include the `optimizer_diagnostics` fields:

- `total_solver_calls`
- `successful_solver_calls`
- `solver_calls_with_success_false`
- `solver_success_rate_percent`
- `total_function_evaluations`
- `total_optimizer_iterations`
- `termination_message_counts`

The termination-message object should contain the actual messages and non-zero counts. If it is missing or empty, the diagnostic output is not sufficient for a 500-run decision.

## 4. Development issues and how they were handled

| Issue encountered | Status | What has been done / what remains |
|---|---|---|
| Missing Python dependencies (for example NumPy, SciPy, Matplotlib) | Addressed in repository setup | Dependencies are listed in requirements.txt and installed in automated checks. A new environment must still install them before running. |
| Import and working-directory problems in local IDEs / notebooks | Documented operational risk | Run from the repository root and use the repository's Python environment. IDE-specific working directories can still cause import failures if configured incorrectly. |
| Controller and Monte Carlo driver becoming separate implementations | Addressed | The driver imports and calls run_single_simulation() from the controller rather than duplicating the vehicle model or guidance logic. |
| Reproducibility of Monte Carlo trials | Addressed in runner | The base seed and derived trial seeds are recorded so the same run configuration can be reproduced. |
| Partial output lost if a long experiment is interrupted | Mitigated | The trial CSV is flushed as trials complete. A later interruption can still leave an incomplete batch; the JSON summary and denominator must be checked. |
| No ensemble-average trajectory view | Addressed | The runner generates an average-trajectory plot with a mean path and plus/minus one standard deviation. Trajectories are aligned by normalized flight progress because flight times differ. |
| Misinterpretation of the mean trajectory | Documented limitation | The arithmetic ensemble-mean path is a statistical summary, not a separately simulated dynamically feasible trajectory. |
| Results generated in Codespaces not automatically appearing on GitHub | Documented workflow | Generated files must be added, committed, and pushed explicitly. |
| Earlier single-run smoke test had many optimiser warnings | Investigated; root cause open | The earlier sample included one successful landing and 69 optimiser non-convergence flags. New telemetry now captures the termination messages. |
| Older 97% success figure from a different controller/revision | Guardrail added | Do not reuse it as a result for the current revised MPC controller. Use only results generated from a recorded commit and configuration. |
| 746 non-convergence flags in the latest supplied 10-run report | Open; diagnostic instrumentation added | The supplied JSON does not include termination messages. The updated 10-run experiment must identify the reason distribution before the 500-run batch. |

## 5. Modelling and controller limitations

These are scope limitations rather than software defects that can be considered fixed by a successful test:

- The simulation is two-dimensional, not a full three-dimensional landing model.
- Attitude and thrust direction are represented by one angle; full rigid-body rotational dynamics are not modelled.
- Engine-cluster interactions, flexible-body dynamics, propellant slosh, structural loads and actuator hardware dynamics are not represented in full.
- Wind is a stochastic horizontal disturbance; the MPC treats the current estimate as constant over each prediction horizon.
- Predicted horizontal impact location uses ballistic extrapolation beyond the prediction horizon.
- The vertical braking-speed envelope is an approximation.
- Below 60 m, terminal feedback control takes over; the final descent is not governed by the MPC optimiser.
- Entry-state variation in the current experiment is narrow and must not be described as a general rocket entry envelope.
- The study is a numerical simulation and does not constitute real-vehicle or flight validation.

These limitations should appear in any RSI research description that discusses the scope of the KATA-MPC results.

## 6. What is already in place for a larger experiment

The repository includes the controller, a repeatable Monte Carlo driver, dependency declarations, result-writing logic, an ensemble-average trajectory plot, optimiser telemetry, documentation, and automated checks. The latest GitHub Actions workflow completed successfully, including Python syntax checks and solver/plot smoke tests:

[Successful GitHub Actions run](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47624624616)

A passing smoke test confirms that the checked code paths execute; it does not establish optimiser convergence across a large trial set or validate the physical model.

## 7. Go/no-go criteria for the 500-trial run

The 500-run batch should be approved only after the updated ten-run diagnostic results satisfy these checks:

1. All ten trials complete without software exceptions, or any exception is understood and corrected.
2. The summary contains non-empty, correctly aggregated termination-message counts and solver-call totals.
3. It is clear which optimiser messages dominate and whether the controller receives finite candidate controls.
4. The code's handling of unsuccessful solver results is understood; optimiser warnings are not silently presented as mission failures or ignored.
5. No newly discovered numerical instability, invalid state, or unexplained fallback behaviour appears in the diagnostic run.
6. The exact commit, configuration, seed, and output files are preserved for the 500-run experiment.

If the dominant message is an iteration-limit warning, the iteration budget may need a controlled adjustment and another small diagnostic comparison before 500 trials. If line-search failures dominate, investigate objective scaling, finite-difference sensitivity, bounds, and line-search behaviour before increasing the batch. Do not select a remedy until the message counts support it.

**Decision for now: do not start the 500-run batch from the old diagnostic output. Submit the updated 10-run JSON summary for a final go/no-go review.**

## 8. Expected duration and interpretation of 500 trials

The supplied ten runs took 203.15 seconds, approximately 20.31 seconds per completed trial. At that measured rate, 500 sequential trials would take approximately 10,157 seconds, or 2 hours 49 minutes. Treat this as a planning estimate; actual runtime depends on solver workload and machine performance.

If all 500 trials succeed, the sample success rate would be 100%, with a substantially narrower confidence interval than the ten-run result. That claim would still apply only to the tested simulation model, settings, and narrow initial-condition distributions. It would not demonstrate 100% real-world reliability or robustness over an untested entry envelope.

For research reporting, preserve and present:
- the exact source commit and simulation configuration;
- the trial count and deterministic seed;
- the initial-state distributions and disturbance assumptions;
- every trial's outcome, including failures and software errors;
- the 95% Wilson confidence interval;
- landing offset, touchdown velocities, propellant use and flight time;
- optimiser termination-message counts and solver success rate;
- representative and ensemble-average trajectories; and
- model assumptions and limitations.

## 9. Publishing generated Monte Carlo outputs

After the batch completes, inspect the CSV, JSON summary, and average trajectory image. Then publish the generated outputs from Codespaces:

```bash
git add results/
git commit -m "Add KATA-MPC Monte Carlo results"
git push
```

The result files are generated locally by the experiment; they are not automatically committed to the repository.

---

**Research-integrity note:** This document distinguishes software execution, optimiser termination, simulated mission success, statistical uncertainty, and physical validation. They are different claims and should not be conflated in an RSI application or research report.
