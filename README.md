# KATA-MPC: G-FOLD-Inspired Powered-Descent Guidance

This feature branch replaces the previous L-BFGS-B tracking controller in the simulation loop with a G-FOLD-inspired receding-horizon second-order-cone program (SOCP). It is an adaptation for the KATA 2-D point-mass model, not a reproduction of flight-qualified G-FOLD and not flight software.

## Current status

**NO-GO for the 500-trial RSI reliability dataset until this branch passes the automated checks and closed-loop regression battery.** The earlier v5 10-trial and six-seed results apply only to the older v5 controller. They are not results for this branch. The feature branch must be reviewed and validated as its own source revision.

Feature branch: `gfold-inspired-guidance-rework`.

## Run a single simulation

Use Python 3.12 and install the repository dependencies:

```bash
python -m pip install -r requirements.txt
python KATA_Base_Framework_MPC.py --runs 1 --no-plot
```

Run a small reproducible diagnostic:

```bash
python run_kata_monte_carlo.py --runs 1 --seed 20261206 --no-plot
```

The Monte Carlo driver writes a CSV and JSON summary. The JSON records the Git revision, runtime libraries, conic solver, guidance constraints, wind-information assumption, and terminal law.

## Guidance formulation

The planner adapts the main G-FOLD ideas:

- Log-mass state `z = ln(m)).
- Thrust acceleration `u = T/m` and relaxed thrust magnitude `s = Gamma/m`.
- Transformed mass dynamics `z_dot = -s/(Isp*g0)`.
- SOCP thrust relaxation `norm(u, 2) <= s`.
- Thrust-pointing cone `u_y >= cos(max_tilt)*s`.
- Fuel-minimising objective `min sum(s)*dt`, equivalent to maximising final log mass under the transformed model.
- Terminal position and velocity boundary conditions.
- No-subsurface and glide-slope constraints.
- A hard minimum residual propellant constraint of 2,000 kg above dry mass.

Each fixed-time convex problem uses linear translational dynamics with aerodynamic acceleration frozen along a reference trajectory. Three successive-convexification passes update that aerodynamic reference. A finite grid of candidate final times is searched; it is not a continuous global optimisation over flight time.

The conic problem uses CVXPY and Clarabel. The maximum thrust acceleration bound is frozen at the current mass for the horizon, making the upper bound conservative as mass decreases. Sea-level Isp is used as a conservative lower bound.

## How KATA differs from the original G-FOLD formulation

The original G-FOLD planetary formulation is a point-mass model with uniform gravity and no aerodynamic forces. It assumes attitude can be redirected quickly enough to separate attitude and translational guidance. KATA has atmosphere, aerodynamic forces, stochastic horizontal wind, and a 20 degree/second thrust-axis slew limit. This branch adds a successive-convexification drag approximation and locally linearised direction-slew constraints, plus an actuator-aware first-command average-angle mapping.

The plant's true OU wind state is **not passed to the controller**. The planner and terminal controller use a zero-wind nominal estimate; stochastic wind remains an external simulation disturbance. This removes the earlier perfect-wind-information leak, but it is not a validated wind observer or a formal robust/chance-constrained controller.

If a conic solve is infeasible or fails independent residual checks, the controller uses a separate vertical-priority, rate-limited backup feedback law. This is a defined fallback policy, not a formally verified safe mode.

## Important limitations

- 2-D point-mass translation only; no full 6-DoF rigid-body dynamics, angular-rate state, engine-cluster interactions, structural loads, propellant slosh, flexible dynamics, or landing-leg/contact model.
- The aerodynamic acceleration is frozen within each convex subproblem and updated over successive-convexification passes. It is not an exact nonlinear aerodynamic model inside the SOCP.
- The thrust-direction slew constraint is locally linearised and checked after each solve; the first command uses an average-direction approximation for the actual controller hold interval.
- The outer flight-time search is a finite candidate grid.
- The 45-degree glide-slope angle and 2,000 kg minimum landing reserve are explicit modelling assumptions and require mission justification.
- Wind estimation is not modelled; zero wind is assumed by guidance while wind perturbs the plant.
- Touchdown acceptance still checks translational position and velocity only. It does not certify vehicle attitude or rotational state.
- The backup law is not a proven safe mode.
- No real vehicle, engine, or flight validation is claimed.

The SOCP subproblem is convex for each frozen aerodynamic reference and fixed flight time. This does **not** imply global optimality for the complete nonlinear KATA simulation, because of aerodynamic successive convexification, local slew linearisation, finite time search, and model mismatch.

## Validation gates

Before authorising the 500-trial dataset, the branch must pass:

1. Python compilation and dependency/solver availability.
2. SOCP feasibility, terminal residual, thrust-cone, mass-reserve, and slew checks.
3. Rate-limited terminal allocation and backup-law tests.
4. Deterministic scenarios for positive/negative lateral motion, nonzero initial tilt, actuator saturation, and reserve-limited infeasibility.
5. Same-seed 10-trial diagnostic and six fixed-seed replay from the previously failing cases.
6. Integration time-step refinement and a comparison between predicted convex trajectories and nonlinear plant trajectories.
7. Review of every failed or fallback case and actual solver run time.

Do not tune the controller during a Monte Carlo batch. Keep all results linked to an exact immutable source revision and keep them separate from the old 43-trial and v5 datasets.

## Files

- `KATA_Base_Framework_MPC.py` — vehicle model, simulation loop, terminal allocator and backup controller.
- `gfold_mpc.py` — G-FOLD-inspired convex powered-descent planner.
- `run_kata_monte_carlo.py` — reproducible Monte Carlo runner and experiment metadata.
- `requirements.txt` — pinned baseline numerical packages plus CVXPY.
- `.github/workflows/python-syntax.yml` — syntax and regression tests.
- `docs/KATA_MPC_Issues_and_500_Trial_Readiness.md` — issue history, mathematical audit and G-FOLD rework record.

## Research references

- Açıkmeşe et al., [G-FOLD: A Real-Time Implementable Fuel Optimal Large Divert Guidance Algorithm for Planetary Pinpoint Landing / flight-test report](https://govindchari.com/assets/pdf/gfold_paper.pdf).
- Açıkmeşe and Ploen, [Convex Programming Approach to Powered Descent Guidance for Mars Landing](https://doi.org/10.2514/1.27553).
- [NASA: Powered Descent Guidance with General Thrust-Pointing Constraints](https://ntrs.nasa.gov/citations/20130009793).
- [CVXPY installation and solver documentation](https://www.cvxpy.org/install/).

These works motivate the formulation; they do not certify this KATA implementation.
