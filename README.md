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
