# KATA-MPC: Model Predictive Guidance for Variable-Mass Rocket Recovery

This revision replaces the former heuristic-only powered-descent command law with a receding-horizon optimiser.

## Run it

Install Python 3.10 or newer, then run:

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
3. **Terminal descent:** below 60 m, a feedback controller takes over to avoid asking a short-horizon optimiser to resolve the final ground-contact event.

The prediction model includes variable mass, altitude-dependent specific impulse and density, aerodynamic lift/drag, a stochastic horizontal wind model, sensor noise, thrust limits, a 4.5 g thrust-acceleration cap and gimbal-angle/rate limits.

## Important research limitations

- This is a **2-D simulation**, not a 3-D flight dynamics model.
- The vehicle attitude and thrust axis are represented by one angle; there is no full rigid-body rotational dynamics, engine cluster, flexible-body, slosh or structural model.
- Wind is represented as a horizontal stochastic velocity disturbance. The MPC assumes the current wind estimate is constant over each prediction horizon.
- The predicted horizontal impact point uses a ballistic extrapolation after the prediction horizon; the vertical braking envelope is an approximation.
- The final 60 m use a terminal feedback controller, not the MPC optimiser.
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

Each trial receives a deterministic independent seed derived from the base seed. Re-running with the same base seed reproduces the trial sequence. The runner records the current initial-condition ranges and disturbance parameters in the JSON summary. Those entry-state variations are narrow and should not be described as covering the full rocket entry envelope.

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

## MPC optimiser termination diagnostics

Each MPC solve now records SciPy's actual termination message, plus iteration and function-evaluation counts. The Monte Carlo CSV contains per-trial diagnostic fields, and the JSON summary aggregates the termination-message frequencies and solver success rate.

The current controller still uses L-BFGS-B with `maxiter=10`, `ftol=1e-3`, and `maxls=8`. The iteration cap is deliberately small and is a likely contributor to the previous non-convergence count. The earlier run only stored a Boolean failure count, so its 746 flags cannot be retrospectively separated into iteration-limit, line-search, or other exit reasons.

For the next diagnostic run, keep the controller settings unchanged so the new message counts identify the current failure modes:

```bash
python run_kata_monte_carlo.py --runs 10 --seed 20261206
```

Inspect `optimizer_diagnostics.termination_message_counts` in the JSON summary before changing the solver settings. Do not report all optimiser flags as equivalent failures: a finite iterate can be returned with `success=False`, and the current controller uses that finite candidate while marking the solve unsuccessful. The message, finite-candidate validity, actual landing result, and constraint behaviour must be examined separately.


## Issue register and 500-trial readiness

See [KATA-MPC Issues and 500-Trial Readiness Assessment](docs/KATA_MPC_Issues_and_500_Trial_Readiness.md) for the development issue history, convergence diagnosis, current experiment baseline, model limitations, and the go/no-go criteria for the next 500-trial Monte Carlo batch.
