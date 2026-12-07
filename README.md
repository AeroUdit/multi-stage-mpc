# KATA-MPC: G-FOLD-Inspired Powered-Descent Guidance

KATA-MPC is a two-dimensional, variable-mass rocket recovery simulation. The current development branch replaces the earlier short-horizon L-BFGS-B controller with a **G-FOLD-inspired sequential-convex powered-descent planner** using second-order cone optimization (SOCP).

> **Research status: experimental / NO-GO for the 500-trial RSI reliability dataset.** The new guidance implementation and tests are in a draft development branch. Do not treat it as validated until the automated checks and closed-loop diagnostic batch pass.

## Guidance architecture

The simulation runs a phased guidance architecture:

1. **Coast / aerodynamic alignment.** Before powered descent, a simple attitude command attempts to reduce the predicted downrange miss.
2. **Fuel-optimal powered-descent planning.** The controller solves a full trajectory from the current observed state to a candidate touchdown time. It searches candidate times, maximizes predicted terminal mass (equivalently minimizes propellant under the modeled mass-flow law), applies only the first optimized thrust command, then replans from the next noisy navigation and wind estimate.
3. **Continuous powered-descent replanning.** The SOCP planner remains active down to ground contact, so the plant continues to follow the same trajectory family whose terminal conditions it is optimizing. The first optimized control interval is aligned with the next replan time.
4. **Backup guidance.** If the conic solver throws an exception, returns an unusable plan, or violates the physical checks, an actuator-aware state-feedback backup is recalculated every simulation step. It does not leave an invalid zero-thrust command latched.

## G-FOLD connection and mathematical formulation

The classical G-FOLD formulation uses point-mass powered-descent dynamics, a fuel objective, thrust magnitude and pointing constraints, state/path constraints such as a glide-slope corridor, and terminal landing conditions. It introduces an auxiliary thrust magnitude variable \(\Gamma\) so that \(\|\mathbf{T}\|_2 \leq \Gamma\) and the mass depletion is linear in \(\Gamma\). Under the original problem's assumptions and convexification proof, the relaxation is lossless.

The KATA adaptation uses the analogous structure in 2-D:

\[
\dot{\mathbf r}=\mathbf v,\qquad
\dot{\mathbf v}=\frac{\mathbf T}{m}
+\frac{\mathbf F_{\rm aero}}{m}
+\begin{bmatrix}0\\-g\end{bmatrix},
\qquad
\dot m=-\frac{\Gamma}{I_{\rm sp}g_0}.
\]

The discrete convex subproblem includes:

- Thrust epigraph: \(\|\mathbf T_k\|_2\leq\Gamma_k\).
- Engine maximum: \(\Gamma_k\leq0.98T_{\max}\).
- Acceleration limit: \(\Gamma_k\leq4.5\,g\,m_k\).
- Thrust pointing cone: \(T_{y,k}\geq\cos(35^\circ)\Gamma_k\).
- Variable mass and dry-mass floor.
- A 10-degree glide-slope corridor before the terminal node.
- A 250 m/s predicted path-speed ceiling.
- An explicit endpoint-angle command variable, ±35-degree command bounds, and 20-degree-per-second slew limits. The thrust vector is linked to the midpoint of the beginning/end actuator angles, matching the midpoint-integration model used by the plant.
- Monotonic descent constraints (non-increasing altitude and non-positive predicted vertical velocity).
- Terminal altitude and touchdown position / velocity constraints.

The objective maximizes final mass for each candidate time of flight. The planner searches multiple time-of-flight candidates and then performs sequential-convexification refinements around the best feasible solution. If strict terminal constraints cannot be met, a separate minimum-terminal-error problem relaxes only the terminal position and velocity conditions while retaining the vehicle, thrust, mass and approach-corridor constraints.

### Important distinction from original G-FOLD

This is **not the original JPL G-FOLD software**. KATA includes aerodynamic lift/drag, altitude-dependent specific impulse, a variable-mass thrust-to-mass ratio, a rate-limited thrust axis, a 2-D model and receding-horizon replanning. To handle the nonlinear terms, the implementation locally linearizes \(T/m\) and freezes aerodynamic force and specific impulse around a reference trajectory. Therefore, the original G-FOLD lossless-convexification and global-optimality guarantee does **not** automatically carry over to this adaptation. It is a sequential-convex engineering prototype whose plans are checked against the stated convex-model constraints; its full nonlinear closed-loop performance still has to be validated.

## Wind estimation and actuator model

The plant maintains a hidden Ornstein–Uhlenbeck wind state. The guidance computer does not receive that true state. Instead, the simulation provides a scalar wind-sensor measurement with an assumed 5 m/s standard deviation, then filters it with a first-order estimator with a 1-second time constant.

These are explicit simulation assumptions, not measured hardware specifications. Monte Carlo output records the wind-estimation RMSE and maximum absolute error so that the impact of estimation quality can be assessed.

The plant limits thrust-axis slew to 20 degrees per second and tilt to 35 degrees. The terminal allocator computes throttle using the thrust direction achievable over the integration step, and limits lateral acceleration so that excessive divert demand does not consume the vertical braking margin.

## Vehicle and simulation assumptions

| Parameter | Value |
|---|---:|
| Initial mass | 49,600 kg |
| Dry mass | 25,600 kg |
| Main propellant | 22,000 kg |
| Additional nominal reserve | 2,000 kg |
| Maximum thrust | 1.5 MN |
| Specific impulse | 330 s sea level / 380 s vacuum, interpolated with altitude |
| Maximum thrust acceleration | 4.5 g |
| Maximum tilt | 35 degrees |
| Maximum thrust-axis rate | 20 degrees/s |
| Simulation integration step | 0.2 s |
| Terminal handover | None; the SOCP replans through touchdown |
| Touchdown thrust-axis attitude error | ≤ 10 degrees from vertical (provisional 2-D criterion) |

The Monte Carlo success test requires absolute touchdown offset below 2 m, absolute horizontal speed below 3 m/s, absolute vertical speed below 5 m/s, and touchdown thrust-axis error no greater than 10 degrees. The attitude limit is a study assumption, not a vehicle certification limit.

The nominal 2,000 kg propellant reserve remains a soft planning target in the existing model. It is not a hard reserve constraint and may be consumed down to dry mass.

## Install and run

Use Python 3.12. From the repository root:

\`\`\`bash
python -m pip install -r requirements.txt
python run_kata_monte_carlo.py --runs 1 --seed 20261206
\`\`\`

The run writes a CSV, JSON summary and ensemble trajectory plot. Add \`--plot\` for histograms. To run a small diagnostic batch:

\`\`\`bash
python run_kata_monte_carlo.py --runs 10 --seed 20261206
\`\`\`

The Monte Carlo runner records the source commit, Python/library versions, input distributions, wind-estimation settings, solver configuration, terminal errors, propellant use, conic solver statuses, invalid subproblems, strict versus relaxed terminal plans, backup activations, solver wall time and wind-estimation errors. The conic solver does not expose a directly comparable function-evaluation count, so the report records its iterations and wall time instead. It reports an operational success rate over all attempted trials (simulation exceptions count as unsuccessful attempts) as well as a separate conditional success rate for completed simulations. Interrupted, unattempted trials are excluded from both denominators.

For a larger run, save each trajectory using:

\`\`\`bash
python run_kata_monte_carlo.py --runs 100 --seed 20261206 --save-trajectories --trajectory-dir results/trajectories
\`\`\`

Do not launch the 500-trial run until the final commit passes automated validation, same-seed diagnostics, fixed-seed regression replay and nonlinear closed-loop checks. Preserve every failed trial. Do not tune the controller during a Monte Carlo dataset.

## Research limitations

- Two-dimensional point-mass simulation; not a 3-D or 6-DoF flight-dynamics model.
- No rigid-body angular rates, engine-cluster interactions, propellant slosh, flexible structures, landing-leg contact or structural-load model.
- Aerodynamic coefficients and areas are assumed and not calibrated to a specific vehicle.
- Wind sensor uncertainty and estimator time constant are assumed, not hardware-characterized.
- The SOCP uses local linearization for \(T/m\), and frozen aerodynamic force / specific impulse across each interval.
- The finite time-of-flight search does not establish a global free-final-time optimum.
- The terminal controller and backup are point-mass translational feedback, not certified fault-tolerant flight-control modes.
- No hard reserve-fuel guarantee is currently imposed.
- This is a numerical research simulation, not a controller for a real rocket.

## Repository structure

- \`KATA_Base_Framework_MPC.py\` — plant model, simulation loop, wind estimator, actuator-aware terminal controller and backup guidance.
- \`gfold_guidance.py\` — CVXPY sequential-convex / SOCP powered-descent optimizer.
- \`run_kata_monte_carlo.py\` — reproducible Monte Carlo experiment, telemetry, plots and summaries.
- \`requirements.txt\` — pinned Python packages.
- \`docs/KATA_MPC_Issues_and_500_Trial_Readiness.md\` — issue register, earlier v5 audit and current G-FOLD-inspired implementation notes.
- \`.github/workflows/python-syntax.yml\` — syntax and regression tests.

## Key literature

1. B. Açıkmeşe, J. Casoliva, J. M. Carson and L. Blackmore, “G-FOLD: A Real-Time Implementable Fuel Optimal Large Divert Guidance Algorithm for Planetary Pinpoint Landing,” Concepts and Approaches for Mars Exploration, 2012. [Paper copy](https://www.researchgate.net/publication/258676350_G-FOLD_A_Real-Time_Implementable_Fuel_Optimal_Large_Divert_Guidance_Algorithm_for_Planetary_Pinpoint_Landing).
2. B. Açıkmeşe and S. R. Ploen, “Convex Programming Approach to Powered Descent Guidance for Mars Landing,” Journal of Guidance, Control, and Dynamics, 2007. [DOI: 10.2514/1.27553](https://doi.org/10.2514/1.27553).
3. B. Açıkmeşe, J. M. Carson and L. Blackmore, “Lossless Convexification of Nonconvex Control Bound and Pointing Constraints of the Soft Landing Optimal Control Problem,” 2013. [Related G-FOLD / convexification material](https://www.researchgate.net/publication/258676350_G-FOLD_A_Real-Time_Implementable_Fuel_Optimal_Large_Divert_Guidance_Algorithm_for_Planetary_Pinpoint_Landing).
4. “Robust optimal powered descent guidance via model predictive convex programming,” Aerospace Science and Technology, 2025. [Article](https://www.sciencedirect.com/science/article/pii/S1270963825000719).

The classical G-FOLD work describes an onboard fuel-optimal large-divert algorithm and reports flight-test demonstrations; KATA's implementation is a reduced-order research adaptation and must not claim the same validation or guarantees.
