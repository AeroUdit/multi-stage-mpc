# KATA-MPC: Model Predictive Guidance for Variable-Mass Rocket Recovery

This revision replaces the former heuristic-only powered-descent command law with a receding-horizon optimiser.

## Run it

Use Python 3.12, then install the pinned dependencies and run:

```bash
python -m pip install -r requirements.txt
python KATA_Base_Framework_MPC.py --runs 1 --no-plot
```

The default is one run because each run performs repeated numerical optimisation. Increase the run count only after checking the run time and failure behaviour on your computer:

```bash
python KATA_Base_Framework_MPC.py --runs 10 --seed 20261206 --no-plot
```

The program writes `kata_mpc_results.csv`. To generate histograms, omit `--no-plot`:

```bash
python KATA_Base_Framework_MPC.py --runs 10 --seed 20261206
```

## What the controller does

1. **Pre-burn aerodynamic guidance:** when the predicted horizontal miss is within the configured aerodynamic-correction threshold, the vehicle can coast with a body-angle correction.
2. **Predictive powered guidance:** the nonlinear model is rolled forward over a 6-second horizon. The optimiser selects three future throttle/tilt control blocks, minimising predicted horizontal impact error, horizontal velocity error, violation of a vertical braking-speed envelope, propellant use and control movement. Only the first control block is applied; the horizon is shifted and solved again from the next navigation estimate.
3. **Terminal descent:** below 1,000 m, a feedback controller takes over. It tracks the thrust-aware descent-speed envelope, damps lateral position/velocity, and compensates the simulated aerodynamic force using the current wind estimate.

The prediction model includes variable mass, altitude-dependent specific impulse and density, aerodynamic lift/drag, a stochastic horizontal wind model, sensor noise, thrust limits, a 4.5 g thrust-acceleration cap and gimbal-angle/rate limits.

## Important research limitations

- This is a **2-D simulation**, not a 3-D flight dynamics model.
- The vehicle attitude and thrust axis are represented by one angle; there is no full rigid-body rotational dynamics, engine cluster, flexible-body, slosh or structural model.
- Wind is represented as a horizontal stochastic velocity disturbance. The MPC assumes the current wind estimate is constant over each prediction horizon.
- The predicted horizontal impact point uses a ballistic extrapolation after the prediction horizon; the vertical braking envelope is an approximation.
- The final approach below 1,000 m uses a terminal feedback controller, not the MPC optimiser. The terminal law receives the simulator's current wind disturbance estimate; this is an idealized sensing assumption that should be listed as a model limitation.
- The nominal 2,000 kg propellant reserve is a soft MPC planning penalty, not a hard engine cutoff. The simulation allows consumption down to dry mass.
- The optimiser convergence warnings are counted in the run summary. They must be investigated before treating a large Monte Carlo success rate as validated.
- Results are simulation results only and must not be used to control a real rocket.

For a research paper or RSI application, report the exact code version, parameter set, random seed, number of runs, solver convergence statistics and all failed trials. Do not reuse the earlier README's 97% figure for this revised controller; rerun and verify a sufficiently large batch first.

## Repository contents

- `KATA_Base_Framework_MPC.py` — nonlinear receding-horizon controller and simulation.
- `requirements.txt` — Python dependencies.
- `results/initial_smoke_test.csv` — one initial smoke-test run, included for traceability only.

The sample CSV is not a Monte Carlo validation dataset. It contains one successful landing with 69 optimiser non-convergence flags; investigate solver convergence before making reliability claims.

## Separate Monte Carlo validation runner

Use `run_kata_monte_carlo.py` to run repeatable trials without changing the controller file. The driver imports and calls the existing `run_single_simulation()` function from `KATA_Base_Framework_MPC.py`; it does not implement a separate dynamics model or controller.

Start with a small batch:

```bash
python run_kata_monte_carlo.py --runs 5 --seed 20261206
```

Then increase the sample size after checking run time and optimiser behaviour:

```bash
python run_kata_monte_carlo.py --runs 100 --seed 20261206 --plot
```

The runner creates:

- `results/kata_mpc_monte_carlo.csv` — one row per trial, including trial seed, landing state, propellant use, solver non-convergence flags, and any simulation error.
- `results/kata_mpc_monte_carlo_summary.json` — experiment settings, mission-success estimate, 95% Wilson confidence interval, performance statistics, and optimiser diagnostics.
- `results/kata_mpc_monte_carlo.png` — histograms when `--plot` is supplied.

Each trial receives a deterministic independent seed derived from the base seed. Re-running with the same base seed reproduces the trial sequence. The runner records the current initial-condition ranges, disturbance parameters, source Git revision, runtime library versions, guidance configuration, and optimiser configuration in the JSON summary. Use --save-trajectories to export every trial's full state history as a compressed NPZ file; use --trial-indices to replay selected original trial seeds. Those entry-state variations are narrow and should not be described as covering the full rocket entry envelope.

The runner flushes the CSV after each trial, so completed rows remain available if a later run is interrupted. Software exceptions are recorded separately from simulated landing failures. Mission-success probability is calculated over completed simulations and is reported with a Wilson confidence interval; optimiser non-convergence flags must be analysed separately.

## Ensemble-average trajectory output

The Monte Carlo runner now stores the full state history for every completed trial and automatically writes an ensemble-average figure after the run:

- `results/kata_mpc_average_trajectory.png` — average downrange/altitude path, mean horizontal and vertical velocity profiles, mean propellant remaining, mean attitude history, and summary statistics for landing accuracy, fuel, flight duration, mission-success confidence interval, and optimiser non-convergence.
- The trajectory panels show a `±1 standard deviation` spread across trials.
- Individual trajectories are aligned by normalized flight progress (0–100%), because runs can have different flight durations. The plotted arithmetic mean is a statistical ensemble summary, not a separately simulated dynamically feasible trajectory.
- All completed simulation trials with valid stored trajectories are included, including landings outside the acceptance limits. Software-error trials are excluded and remain listed in the summary JSON.
- The controller records the exact initial state and interpolated ground-contact state when trajectory recording is enabled.

Run as before:

```bash
python run_kata_monte_carlo.py --runs 10 --seed 20261206
```

The average trajectory plot is generated automatically; `--plot` additionally generates the three performance histograms. You can change its destination with `--average-figure`.

### Commit generated results from Codespaces

The simulation writes output files into the Codespaces workspace under `results/`. To publish a run's outputs to the GitHub repository, open the Codespaces terminal after the run finishes and execute:

```bash
git add results/kata_mpc_average_trajectory.png results/kata_mpc_monte_carlo.csv results/kata_mpc_monte_carlo_summary.json
git commit -m "Add KATA-MPC Monte Carlo results"
git push
```

The controller and Monte Carlo runner are syntax-checked automatically by the GitHub Actions workflow in `.github/workflows/python-syntax.yml`.

## MPC optimiser convergence correction and diagnostics

Each MPC solve records SciPy's termination message, iteration count, function evaluations, and whether the returned control candidate is finite. The Monte Carlo CSV records these values per trial; the JSON summary aggregates them.

The confirmed previous failure mode was the restrictive `maxiter=10` cap: 733 of 1,208 calls stopped at the iteration limit in the 10-trial baseline. The controller has now been updated to use the following L-BFGS-B configuration:

| Option | Current value | Purpose |
|---|---:|---|
| `maxiter` | 30 | Gives the optimiser up to three times the previous iteration budget |
| `ftol` | 1e-3 | Relative objective-reduction stopping tolerance |
| `gtol` | 1e-5 | Projected-gradient stopping tolerance |
| `eps` | 1e-4 | Absolute forward finite-difference step because `jac=None` |
| `maxls` | 20 | Restores SciPy's documented default line-search allowance |

The larger finite-difference step is intended to make numerical gradients less sensitive to round-off in this piecewise rollout objective. The maximum iteration budget and line-search allowance address the two observed termination patterns. These changes are hypotheses to validate experimentally; they do not guarantee every solve will converge.

The controller now checks the result vector's expected shape, finite values, and objective validity before accepting a candidate. The objective's 1e12 invalid-value sentinel is rejected even though it is finite. Invalid candidates trigger reuse of the previous command and increment explicit fallback counters. This behaviour is not a flight-safety certification; fallback use must be reported and reviewed.

### Reproduce the 10-trial diagnostic

```bash
python run_kata_monte_carlo.py --runs 10 --seed 20261206
```

The summary records the exact optimiser configuration, termination-message counts, solver success rate, finite-candidate count, fallback count, and fallback rate. A dedicated GitHub Actions workflow also runs this 10-trial diagnostic after controller/runner changes and stores the CSV, JSON summary, and average-trajectory plot as a workflow artifact.

The current candidate passed the same-seed 10-trial diagnostic and replayed all six previous failure seeds. See Appendix H of the issue report for the metrics, confidence interval, exact source revision, runtime, and fixed-seed results. At the time, this diagnostic was treated as sufficient to begin larger data collection. That provisional GO was subsequently superseded by the independent mathematical and implementation audit in Appendix I, which identified unresolved wind-information, terminal actuator-allocation and fallback-safety issues. The current decision is NO-GO for the 500-trial reliability run. Keep the old 43-trial dataset separate. The trial results remain limited to the narrow configured initial-condition distribution and do not constitute flight validation.


## Latest guidance candidate validated for the replacement 500-trial run

The v5 candidate (source revision b77d85c6fd08eb27cc874f812f1cb3f0d4bf73dc) achieved 10/10 mission successes in the same-seed diagnostic and 6/6 on the six regression seeds from the interrupted 43-trial batch. However, an independent mathematical and literature audit found unresolved wind-state information leakage, terminal thrust-vector allocation/rate-limit inconsistency, and an unsafe unvalidated fallback. The v5 result is preliminary evidence only; the current readiness decision is **NO-GO** for the RSI 500-trial reliability run. See Appendix I of the issue report.

Key metrics from the 10-trial diagnostic:
- Mean absolute landing offset 0.190 m; maximum 0.425 m.
- Mean absolute touchdown horizontal speed 0.038 m/s; maximum 0.080 m/s.
- Mean absolute touchdown vertical speed 1.803 m/s; maximum 1.854 m/s.
- Mean propellant remaining 7,017 kg; minimum 5,901 kg.
- Solver success rate 99.18%; zero invalid candidates and zero fallback commands.
- Mean wall time 5.52 s per trial.

The six-seed replay also passed all cases and retained at least 6,316 kg propellant. Details, exact metrics, limits, and the separate 95% Wilson intervals are in the [issue register, Appendix H](docs/KATA_MPC_Issues_and_500_Trial_Readiness.md).

Do not start the revised 500-trial run yet. The command below is retained as the eventual run command only after Appendix I's NO-GO items are fixed and the final exact commit passes the required diagnostic battery. It uses new output filenames so results are not mixed with the old-controller 43-trial baseline:

```bash
git pull origin main
python -m pip install -r requirements.txt
python run_kata_monte_carlo.py --runs 500 --seed 20261206 --csv results/kata_mpc_monte_carlo_500_revised.csv --summary results/kata_mpc_monte_carlo_500_revised_summary.json --average-figure results/kata_mpc_average_trajectory_500_revised.png --plot --figure results/kata_mpc_monte_carlo_500_revised.png --save-trajectories --trajectory-dir results/kata_mpc_trajectories_500_revised
```

## Issue register and 500-trial readiness

See [KATA-MPC Issues and 500-Trial Readiness Assessment](docs/KATA_MPC_Issues_and_500_Trial_Readiness.md) for the development issue history, convergence diagnosis, current experiment baseline, model limitations, and the go/no-go criteria for the next 500-trial Monte Carlo batch.


## Patched solver diagnostic baseline (10 trials)

The revised L-BFGS-B settings passed the reproducible 10-trial diagnostic on 6 December 2026:
- 10/10 simulated mission successes; 0 simulation errors.
- 1,192/1,210 successful solver calls (98.5124%).
- 3 iteration-limit exits and 15 abnormal line-search exits.
- 1,210/1,210 valid finite candidate outputs; 0 fallback calls.
- Mean wall time 27.72 s/trial in the GitHub Actions environment.

The diagnostic data is preserved in:
- `results/patched_10_trial_diagnostic_summary.json`
- `results/patched_10_trial_diagnostic.csv`

The improved solver diagnostic is useful evidence: the solver-success rate rose to 98.51% in this ten-trial sample, with no invalid candidates or fallback calls. However, it does not resolve the independent control-design findings in Appendix I. **The 500-trial run remains NO-GO.** Do not launch it from this branch until the audit issues have been corrected and the exact final revision passes the required diagnostic and regression gates.

## Conclusion and latest research status (11 December 2026)

KATA-MPC has progressed from a nonlinear receding-horizon controller into a reproducible powered-descent simulation and evaluation framework. The main-branch diagnostic showed that all ten simulated landings met the stated translational criteria, and the patched L-BFGS-B configuration substantially improved solver termination. These results demonstrate that the simulation and optimisation pipeline can produce successful closed-loop landings under the tested conditions. They do not establish a reliable landing system: the sample is small, the initial-state distribution is narrow, and the independent audit in [Appendix I](docs/KATA_MPC_Issues_and_500_Trial_Readiness.md) identified unresolved modelling and control-design issues.

A newer hybrid approach is being evaluated separately in the open, unmerged [G-FOLD-inspired guidance pull request](https://github.com/AeroUdit/multi-stage-mpc/pull/3). Its 8 December 2026 screening study completed 50/50 simulations without execution errors; 38/50 trials (76.0%, 95% Wilson interval 62.59%–85.70%) satisfied all four touchdown criteria. The twelve criterion failures were horizontal-position misses; touchdown horizontal speed, vertical speed and tilt remained within their limits. This result belongs to a **hybrid SOCP + nonlinear-MPC recovery + terminal-feedback architecture**, not to the SOCP planner alone. Across 3,761 guidance-plan attempts, 34 SOCP plans were accepted; 3,727 updates were handled by nonlinear MPC recovery, and emergency feedback activated 11 times. The 97.70% optimal status rate of individual conic solver calls is not the same as the accepted-plan rate or mission-success rate. No matched controller baseline was run, so this study does not establish fuel savings or fuel optimality. The [50-trial report](https://github.com/AeroUdit/multi-stage-mpc/blob/gfold-inspired-guidance/docs/KATA_MPC_50_Trial_Results.md), [per-trial CSV](https://github.com/AeroUdit/multi-stage-mpc/blob/gfold-inspired-guidance/results/kata_mpc_50_trial_metrics.csv) and [aggregate JSON](https://github.com/AeroUdit/multi-stage-mpc/blob/gfold-inspired-guidance/results/kata_mpc_50_trial_metrics_summary.json) preserve the results.

The newer branch has not yet cleared its qualification gate. Its latest 8 December 10-trial diagnostic workflow completed the diagnostic and six-seed replay, but failed at the final landing-outcome validation step; the 500-trial GO-manifest step was therefore skipped. The separate Python validation workflow passed. The pull request remains open and unmerged, so its 50-trial screening result must be presented as a separate experimental branch rather than as the status of the default `main` branch.

**Current conclusion:** KATA-MPC is a substantive simulation research prototype showing the implementation and testing of variable-mass powered-descent guidance, receding-horizon optimisation, hybrid recovery control and Monte Carlo evaluation. The available evidence is encouraging but incomplete. It does not yet support a 500-trial reliability claim, a fuel-optimality claim, broad-envelope robustness, or real-vehicle/flight readiness.

The next research steps are to remove access to the plant's true wind state and validate a realistic estimator; make thrust allocation respect pointing and slew-rate limits; design and test a bounded backup controller; improve horizontal landing accuracy; and pass the exact-commit ten-trial and historical-seed qualification gates. Only then should a larger, immutable Monte Carlo study be authorised. All reported results remain limited to the stated two-dimensional simulation assumptions and are not flight validation.
