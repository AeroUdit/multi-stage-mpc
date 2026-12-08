# KATA-MPC: G-FOLD-inspired powered-descent guidance

KATA-MPC is a **2-D research simulation** of variable-mass rocket powered descent. The active guidance path uses a fixed-time, receding-horizon second-order cone program (SOCP) with successive aerodynamic relinearisation. Its structure is inspired by G-FOLD-style fuel-optimal powered-descent guidance; it is not NASA/JPL's G-FOLD implementation and does not claim the original algorithm's proof of lossless convexification or global optimality.

## Current implementation status

The G-FOLD-inspired controller is developed on the `gfold-inspired-guidance` branch. A 50-trial screening study completed on 8 December 2026: **38/50 trials (76.0%) met all four touchdown criteria**, and all 50 reached ground contact. The 12 criterion failures were horizontal-position misses. The study evaluated the complete hybrid SOCP + nonlinear-MPC recovery + terminal-feedback architecture; it does not establish SOCP-only performance, fuel optimality, or broad-envelope reliability.

The controller remains **not approved for the separate 500-trial RSI reliability dataset**. The 50-trial screening run does not bypass the existing preflight / GO-manifest gate. See the [detailed 50-trial results report](docs/KATA_MPC_50_Trial_Results.md) before making research claims.

## Active software path

- \`KATA_Base_Framework_MPC.py\`: 2-D variable-mass plant, aerodynamic forces, measurement noise, guidance phases, terminal allocator, emergency backup and landing acceptance checks.
- \`gfold_mpc.py\`: fuel-optimal receding-horizon SOCP planner with a separately instrumented nonlinear MPC recovery planner for rejected SOCP plans.
- \`run_kata_monte_carlo.py\`: seeded Monte Carlo runner, trial CSV, JSON summary and trajectory outputs.
- \`tests/test_gfold_mpc.py\`: tests for convexity, a local SOCP solution, wind-estimator delay, actuator limits and backup guidance.
- \`docs/KATA_MPC_Issues_and_500_Trial_Readiness.md\`: issue history, audit findings and current readiness decision.

The older \`PoweredDescentMPC\` L-BFGS-B class remains in the plant module for historical comparison and its legacy diagnostics. The powered-descent simulation now instantiates \`GfoldInspiredMPC\`.

## Reproducible 50-trial landing study

The `KATA-MPC 50-trial landing study` GitHub Actions workflow completed 50 independently seeded trials with base seed `20261206` on 8 December 2026. **38 of 50 trials (76.0%) satisfied all four touchdown criteria** (95% Wilson interval: 62.59%–85.70%). All 50 runs reached ground contact without simulation errors. The 12 criterion failures all exceeded the 2 m horizontal landing-offset limit; horizontal touchdown speed, vertical touchdown speed, and touchdown tilt remained within their limits in all 50 runs.

This was a screening experiment with narrow initial-condition dispersions, not a broad landing-envelope or 500-trial qualification campaign. The tested stack is hybrid: it attempts the G-FOLD-inspired CVXPY/CLARABEL SOCP, latches into an independent nonlinear L-BFGS-B MPC recovery planner after an SOCP rejection, and uses terminal feedback below the 100 m handover. Across the run there were 3,761 guidance updates, 34 accepted SOCP guidance plans, 3,727 nonlinear recovery-MPC updates, 3,716 finite bounded recovery candidates, and 11 emergency-feedback activations. Consequently, the 76% landing result belongs to the complete hybrid architecture, not the SOCP planner alone.

The primary remaining landing-performance limitation was horizontal position error. The controller diagnostics also show a gap between a conic subproblem returning an optimal status and a complete guidance plan passing all physical / actuator acceptance checks. Fuel consumption was measured, but no matched baseline was run; no fuel-savings or fuel-optimality claim is made.

Read the [full 50-trial results, methodology, statistics, controller diagnostics, limitations, and reproduction instructions](docs/KATA_MPC_50_Trial_Results.md). The repository permanently archives the [per-trial metrics CSV](results/kata_mpc_50_trial_metrics.csv) and [aggregate metrics JSON](results/kata_mpc_50_trial_metrics_summary.json). The original [GitHub Actions run and downloadable full trial artifact](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/48042437991) contain the complete per-update CSV telemetry, run summary, mean-trajectory plot, checkpoint, and 50 individual NPZ trajectories. The Actions artifact is configured for 90-day retention; save a local archive for long-term preservation.

The 50-trial screening dataset does not run or qualify the separate 500-trial study and does not bypass its GO manifest.

## G-FOLD-inspired optimisation structure

Let the inertial thrust acceleration be

\[
u_k = \frac{T_k}{m_k}\hat{t}_k,\qquad z_k=\ln(m_k).
\]

With constant specific impulse over a prediction interval,

\[
\dot z = -\frac{\|u\|_2}{I_{sp}g_0}.
\]

For interval length \(h_k\), the transcription is

\[
r_{k+1}=r_k+h_kv_k+\frac{h_k^2}{2}(u_k+a^{aero}_k+g),
\]
\[
v_{k+1}=v_k+h_k(u_k+a^{aero}_k+g),
\]
\[
z_{k+1}=z_k-\frac{h_k\gamma_k}{I_{sp}g_0},
\qquad \|u_k\|_2\leq\gamma_k.
\]

The epigraph variable \(\gamma_k\) makes integrated thrust-acceleration norm a convex fuel objective. The SOCP also includes:

- Maximum acceleration (4.5 g).
- A conservative affine upper bound on \(T_{\max}/m\), obtained from the tangent lower bound of \(\exp(-z)\).
- A convex upward thrust-pointing cone of ±35°.
- A first-stage attainable-direction cone computed from the plant's rate-saturated first-order gimbal response; later stages retain a local 20°/s direction-rate approximation.
- A nonnegative-altitude path constraint, evaluated on a 64-node maximum prediction grid.
- Fixed-time terminal position and velocity constraints.
- A soft 2,000 kg reserve penalty. The reserve is **not** a hard protected minimum.

The solver now searches longer candidate times at 2.35, 2.50 and 2.65 times the current ballistic time-to-go. The previous 1.20/1.35/1.50 search band still produced no feasible plan in the 10-trial and six-seed diagnostics. The first SCvx pass now starts from a quintic Hermite coast-to-brake reference that matches the entry state and terminal position/velocity, with aerodynamic acceleration and log-mass iterated along that reference. This avoids linearising around a free-fall trajectory that crosses the ground before the terminal time. Each candidate is updated through up to four successive aerodynamic-linearisation passes and must converge the pointing-rate, aerodynamic-reference and first-interval actuator-gain checks before acceptance. The first action is applied, then the problem is solved again using a physical-time warm start.

## Wind, actuator and fallback corrections

**Wind estimate:** the plant has an Ornstein–Uhlenbeck horizontal wind disturbance. Guidance no longer receives the hidden plant wind state. It receives a synthetic sensor measurement with 5 m/s standard deviation, 0.4 s delay and a 1 s low-pass filter. These are explicit *simulation stress assumptions*, not validated specifications for a real sensor.

**Gimbal and terminal allocator:** the plant uses an explicit 1 s first-order actuator response with a 20°/s rate saturation. The numerical integrator propagates that response exactly at its midpoint and endpoint. The terminal allocator predicts the same midpoint angle when calculating the vertical thrust component; a commanded angle is a setpoint, not an instantaneous achieved angle. Under lateral saturation, vertical braking is prioritised. Between the 100 m handover and contact, the terminal law progressively reduces its permitted lateral thrust direction from 35° to the 5° touchdown-attitude limit.

**SOCP first action:** the first planned vector is interpreted as a time-averaged thrust-acceleration vector over the actual first control interval. The allocator inverts the plant gimbal response to find the setpoint that produces the requested average direction and compensates throttle for the reduced average-vector magnitude during slewing. Physical thrust limits are checked after this compensation. Future prediction intervals still use a direction-rate approximation rather than a full attitude-state optimisation.

**Recovery hierarchy:** an infeasible or invalid SOCP result first invokes a separate instance of the repository's nonlinear L-BFGS-B receding-horizon MPC. After the first SOCP rejection, the controller latches into recovery mode for the remainder of powered descent: nonlinear MPC replans at every subsequent guidance update, and the terminal feedback controller still takes over at the configured low-altitude handover. The SOCP is not silently retried after the latch. If recovery MPC cannot produce a finite bounded candidate, the controller uses the bounded state-based emergency braking/landing feedback law. Telemetry distinguishes SOCP rejections, recovery MPC attempts/candidates, and emergency-feedback activations. A recovery-MPC landing must not be presented as an SOCP-only success; the tested architecture is a hybrid predictive controller. The emergency feedback law is not a certified abort system.

**Terminal descent-speed envelope:** the braking-speed reference uses current mass and reduces maximum vertical thrust acceleration by the altitude-dependent thrust-tilt limit. At the 100 m handover it does not assume that the permitted thrust vector is vertical; near touchdown the permitted tilt fades to 5 degrees.

**Ignition trigger:** the ballistic stopping-distance estimate uses the current fuel-limited one-step thrust capability and assumes that the maximum 35° tilt may be needed. It applies a 1.30 stopping-distance multiplier plus a 75 m trigger margin. If the current fuel-limited thrust cannot create positive vertical braking acceleration at the maximum allowed tilt, the trigger fires immediately. This is a conservative heuristic, not a formal reachability guarantee.

**Touchdown acceptance:** mission success now checks all four conditions: \(|x|<2\) m, \(|v_x|<3\) m/s, \(|v_y|<5\) m/s and thrust/body-axis attitude within 5° of vertical. This remains a 2-D attitude proxy; there is no 3-D angular-rate or structural-load state.

## Install and run

The 500-trial runner supports deterministic trial-level checkpointing and requires a machine-generated GO certificate. The acceptance workflow produces `results/KATA_MPC_500_RUN_GO.json` only after all ten screening trials and all six historical-seed replays pass every landing limit, have no simulation exceptions, and require no emergency-guidance fallback. The runner verifies the certificate against a content fingerprint of the repository; a changed source, dependency, test, or workflow file invalidates it. Generated results, Python bytecode, virtual environments, and local test caches are excluded from that fingerprint. Obtain the certificate from the successful GitHub Actions diagnostic artifact and place it at `results/KATA_MPC_500_RUN_GO.json` in the exact qualified repository checkout.

After each trial CSV row is flushed, an atomic JSON sidecar records the exact experiment signature, cumulative elapsed time, and recorded trial indices. Resume is allowed only when the source revision, repository fingerprint, software environment, seed, trial indices, solver settings, and output paths exactly match. Each trial has a deterministic derived seed.

**Do not launch the 500-trial command until the latest exact branch commit passes the 10-trial diagnostic and six historical-seed replay. The current decision is NO-GO.**

Once a later commit is explicitly marked GO, use:

```bash
python run_kata_monte_carlo.py \
  --runs 500 \
  --seed 20261206 \
  --csv results/kata_mpc_500_trials.csv \
  --summary results/kata_mpc_500_trials_summary.json \
  --average-figure results/kata_mpc_500_average_trajectory.png \
  --save-trajectories \
  --trajectory-dir results/kata_mpc_500_trajectories
```

To continue that exact run after an interruption, use the same arguments and add `--resume`:

```bash
python run_kata_monte_carlo.py \
  --resume \
  --runs 500 \
  --seed 20261206 \
  --csv results/kata_mpc_500_trials.csv \
  --summary results/kata_mpc_500_trials_summary.json \
  --average-figure results/kata_mpc_500_average_trajectory.png \
  --save-trajectories \
  --trajectory-dir results/kata_mpc_500_trajectories
```

Do not use `--overwrite` to continue a partial run; it intentionally starts a fresh experiment and replaces its output files. Preserve failed diagnostic artifacts and do not tune controller settings during the 500-trial batch.


Use Python 3.12:

\`\`\`bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
\`\`\`

Run a small seeded diagnostic:

\`\`\`bash
python run_kata_monte_carlo.py --runs 10 --seed 20261206
\`\`\`

To reproduce the previous six fixed-seed regression cases:

\`\`\`bash
python run_kata_monte_carlo.py --seed 20261206 --trial-indices 12,15,31,37,38,40
\`\`\`

The runner records the checked-out source revision and repository fingerprint, Python/NumPy/SciPy/CVXPY/Matplotlib versions, CLARABEL backend, disturbance assumptions, initial-state distribution, terminal-attitude errors, solver iterations, detailed candidate-rejection reasons and fallback calls. Its CSV uses `landing_*` and `touchdown_*` fields only for actual y=0 ground crossings; a time-limited run keeps its last state in separate `terminal_*` fields. Summary touchdown statistics and touchdown histograms use only landed trials, while terminal-state statistics include every completed simulation. Completed trial rows are flushed to CSV as the run proceeds. The 500-trial mode checks the GO manifest before starting, and `--resume` rejects a changed repository revision/fingerprint, seed, settings, output path or trial-index set.

A 500-trial batch should only be started after:
1. All unit and formulation tests pass.
2. The 10-trial fixed-seed diagnostic has no software errors and meets the agreed landing criteria.
3. The six historical failure seeds pass.
4. The qualification batches require zero emergency-guidance fallback calls; all failures and exceptions in the eventual 500-trial experiment remain in the recorded dataset.

Do not tune the controller during a Monte Carlo batch. Preserve every failed landing and software exception in the CSV and report confidence intervals. Ten successful trials alone do not establish a high reliability probability.

## Model limitations

- Two-dimensional point-mass translational model; not a 3-D, six-degree-of-freedom vehicle.
- The SOCP's first interval accounts for the plant gimbal's averaged direction and thrust-magnitude attenuation. Future intervals use a direction-rate approximation; this is not a full attitude-state trajectory optimisation.
- Aerodynamic force is frozen along a reference trajectory and iteratively updated. The resulting sequential-convexification scheme is not globally convex as a whole and has no inherited G-FOLD global-optimality guarantee.
- The time-of-flight search is a finite heuristic candidate set, not a proof that a feasible solution exists.
- The terminal law below 100 m is feedback control rather than the SOCP.
- Aerodynamic coefficients and areas are assumed model parameters, not calibrated to a validated vehicle database.
- No engine-cluster dynamics, plume interactions, slosh, flexible structures, terrain slope, landing-leg contact, sensor fusion hardware, or 6-DoF rotational dynamics.
- Wind sensor parameters are synthetic stress assumptions.
- The propellant reserve is soft, not hard.
- Simulation success is not flight validation, a safety case, or a claim that this controller can be connected to a real rocket.

## Research references

- Açıkmeşe, B. and Ploen, S. R., “Convex Programming Approach to Powered Descent Guidance for Mars Landing,” *Journal of Guidance, Control, and Dynamics* (2007), [DOI: 10.2514/1.27553](https://doi.org/10.2514/1.27553).
- “Lossless Convexification of Powered-Descent Guidance with Non-convex Thrust Bound and Pointing Constraints,” *American Control Conference* (2011), [DOI: 10.1109/ACC.2011.5990959](https://doi.org/10.1109/ACC.2011.5990959).
- NASA Tech Brief, “Powered Descent Guidance with General Thrust-Pointing Constraints” (2013), [NASA NTRS record 20130009793](https://ntrs.nasa.gov/citations/20130009793).
- CVXPY, [installation and solver documentation](https://www.cvxpy.org/install/).

