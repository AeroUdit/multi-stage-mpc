# KATA-MPC: Issue Register and 500-Trial Readiness Assessment

**Project:** KATA-MPC — Model Predictive Guidance for Variable-Mass Rocket Recovery  
**Assessment date:** 7 December 2026  
**Controller:** `KATA_Base_Framework_MPC.py`  
**Monte Carlo driver:** `run_kata_monte_carlo.py`  
**Repository:** [AeroUdit/multi-stage-mpc](https://github.com/AeroUdit/multi-stage-mpc)

## 1. Executive assessment

**Current readiness decision: NO-GO for the RSI 500-trial reliability run.** The L-BFGS-B v5 results in Sections 2–4 are historical baseline data for the legacy controller; they are not evidence about the active G-FOLD-inspired SOCP branch. The active candidate is on the gfold-inspired-guidance branch and has undergone a separate audit. Its first 10-trial run on commit 7e3efa2 produced 0/10 touchdowns. The 2.35/2.50/2.65 time-search and coast-to-brake reference changes are now being screened, but the exact latest 10-trial diagnostic and six-seed replay still must pass all landing and solver gates. Do not begin the 500-trial dataset.

The earlier v5 experiment achieved 10/10 simulated landings, but that result applies only to the old controller and its narrow initial-state distribution. The active SOCP must be judged independently using its own exact commit, full landing criteria, plan/fallback diagnostics, and fixed-seed replay.

This is a decision about the **quality and interpretability of the experiment**, not a claim that the ten simulated landings failed. All ten landings in the original baseline met the configured mission-success criteria.

## 2. Historical v5 10-trial baseline (legacy L-BFGS-B controller)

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

## 3. Historical L-BFGS-B convergence issue (legacy controller)

### 3.1 What the 746 flags mean

The controller counts an optimiser warning when an MPC solve returns `success=False`. The counter is incremented per optimiser solve, not per flight. Therefore, 746 flags do **not** mean 746 failed landings or 746 failed simulations.

In the current controller, if SciPy returns a finite candidate control vector, the controller can still retain and apply that candidate even when the solver's success flag is false. Consequently, these are distinct outcomes and must be reported separately:

1. SciPy termination status and message.
2. Whether the returned control vector and objective value are finite.
3. Whether the controller applied the returned candidate or fell back to a previous command.
4. Whether the simulated vehicle satisfied the landing criteria.

The old summary contains only the aggregate Boolean warning count, so it is not possible to reconstruct the termination-message distribution from that run.

### 3.2 Confirmed primary cause and secondary line-search issue

The updated baseline diagnostics established that:

- 733 of 1,208 solver calls (60.68%) stopped at the total iteration limit.
- Those 733 calls represent 98.26% of the 746 unsuccessful solves.
- 13 calls terminated abnormally in the line search.
- The original controller used `maxiter=10` and `maxls=8`.

The ten-iteration cap is therefore the confirmed dominant cause of the warning count. The 13 abnormal line-search exits are a separate smaller issue. The rollout objective contains piecewise and bounded operations, so finite-difference gradients may be less smooth around switching boundaries; this remains a plausible contributor to line-search difficulty, not a proven explanation for every abnormal exit.

The controller has now been patched. The current settings are documented in Appendix B and in the repository README. The next same-seed 10-trial diagnostic must determine whether the changes materially reduce iteration-limit and line-search exits while preserving landing behaviour.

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

### 3.4 Patched-code diagnostic run

The repository now runs a repeatable 10-trial diagnostic through GitHub Actions whenever the controller or Monte Carlo runner changes. The same experiment can be run in Codespaces:

```bash
git pull origin main
python run_kata_monte_carlo.py --runs 10 --seed 20261206
```

Inspect `results/kata_mpc_monte_carlo_summary.json`. In addition to the termination-message counts and solver success rate, verify that the summary includes the exact solver configuration, finite-candidate calls, fallback calls, and invalid-candidate calls. Finite-candidate calls plus fallback calls must equal total solver calls.

Do not treat a passing syntax check as proof of solver convergence. The patched-code 10-trial run must be reviewed before starting 500 trials.

## 4. Historical development issues and mitigations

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
- In the latest v5 candidate, terminal feedback control takes over below 1,000 m; the final approach is not governed by the MPC optimiser. The terminal law's interaction with pointing and slew-rate limits remains under audit.
- Entry-state variation in the current experiment is narrow and must not be described as a general rocket entry envelope.
- The study is a numerical simulation and does not constitute real-vehicle or flight validation.

These limitations should appear in any RSI research description that discusses the scope of the KATA-MPC results.

## 6. Repository tooling and historical validation

The repository includes the controller, a repeatable Monte Carlo driver, dependency declarations, result-writing logic, an ensemble-average trajectory plot, optimiser telemetry, documentation, and automated checks. The linked run is a historical validation of an earlier controller revision and must not be used as proof that the current SOCP branch is validated:

[Historical Python validation run](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47624624616)

For the current branch, use only the checks linked from the latest commit and its current pull request. A passing unit-test suite confirms software properties; it does not establish landing reliability.

## 7. Current go/no-go criteria for the 500-trial run

**Current decision: NO-GO.** The active candidate is the G-FOLD-inspired SOCP controller on the gfold-inspired-guidance branch. The first end-to-end 10-trial diagnostic at commit 7e3efa2 produced 0/10 touchdowns and exposed a summary-reporting exception. Subsequent commits repaired the reporting path and added plant/allocator actuator consistency, expanded time-of-flight candidates, vertical-priority emergency allocation, and a tilt-aware terminal braking envelope. Python validation has passed on the latest code revision, but the full 10-trial diagnostic and six historical-seed replay are still required on that revision.

The CI acceptance workflow now requires, for both the 10-trial batch and six historical replay cases:
1. Exact requested, attempted, and completed trial counts, with no simulation exceptions or unattempted trials.
2. Every case meets all four touchdown criteria: landing offset below 2 m, horizontal touchdown speed below 3 m/s, vertical touchdown speed below 5 m/s, and touchdown attitude within 5 degrees of vertical.
3. Positive propellant remaining at touchdown.
4. No SOCP-to-emergency fallback calls in the qualification set.
5. Guidance-plan success/fallback accounting and conic-solver optimal/failure accounting reconcile exactly.
6. CSV, JSON summary, and trajectory artifacts are retained even when a validation gate fails.

Do not start 500 trials until the latest commit passes that entire 10+6 gate. If any trial misses a touchdown limit, hits a solver fallback, or has an accounting inconsistency, investigate and rerun only after a documented code correction. Preserve every failure and do not tune the controller during a qualification batch. A passing 10+6 screen is still not a statistical estimate of high reliability; it only qualifies the current candidate for the larger numerical experiment.

## 8. Expected duration and interpretation of 500 trials

The 203.15-second ten-run duration recorded in the historical v5 baseline is not a runtime estimate for the active SOCP controller. Measure the current candidate runtime from its completed 10-trial diagnostic before estimating the 500-trial batch duration. Actual runtime will depend on fixed-time solver workload, SCvx iteration count, and machine performance.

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


## Appendix A. Results of the updated 10-trial optimiser diagnostic

**Diagnostic run received:** 6 December 2026  
**Base seed:** 20261206  
**Trial count:** 10  
**Result:** 10/10 simulated mission successes; 0 simulation errors.

The updated telemetry resolves the main uncertainty from the preceding report. There were 1,208 MPC optimiser calls:
- 462 successful solver calls (38.245%).
- 746 unsuccessful solver calls (61.755%).
- 733 calls terminated with `STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT`.
- 13 calls returned `ABNORMAL:`.
- 452 calls converged by relative reduction of the objective function.
- 10 calls converged by the projected-gradient criterion.

The 733 iteration-limit messages account for **98.26% of all unsuccessful solver calls** and **60.68% of all solver calls**. The current source sets `maxiter=10`; this is now confirmed as the dominant cause of the non-convergence warning count, rather than merely a hypothesis.

The 13 `ABNORMAL:` messages are a separate issue. In L-BFGS-B, the ABNORMAL status denotes abnormal termination in the line search. It represents approximately 1.08% of all solver calls and 1.74% of unsuccessful calls. It should be investigated after the iteration-budget issue is tested, rather than conflated with the iteration-limit exits.

Despite the optimiser warning frequency, all ten closed-loop simulation trials met the mission-success criteria. This is possible because the current controller retains and applies a finite returned control vector even when SciPy reports `success=False`. Mission success and numerical optimiser convergence are therefore different metrics. The 10/10 landing result remains a valid result for this simulation sample, but it does not establish that most optimiser solves converged.

### Updated readiness decision

**NO-GO for the 500-trial batch using the current optimiser configuration.**

The optimiser success rate of 38.25% is too low to treat the current configuration as a stable, well-characterised basis for the planned large Monte Carlo evidence. A 500-run batch at these settings would be expected to accumulate a large number of iteration-limit exits, making its interpretation and computational efficiency unnecessarily weak.

### Next controlled diagnostic

Change only the L-BFGS-B iteration cap from 10 to 50 for an initial diagnostic comparison:

```python
options={"maxiter": 50, "ftol": 1e-3, "maxls": 8},
```

Keep the other optimiser settings, vehicle parameters, initial-condition distributions, and random seed unchanged for the next 10-trial comparison. This is a proposed diagnostic setting, not a claim that 50 iterations is necessarily optimal or that it will eliminate all warnings. It allows the optimiser a larger iteration budget while isolating the effect of that parameter.

After the rerun, compare:
- solver success rate and termination-message counts;
- number of iteration-limit and abnormal line-search exits;
- landing success and touchdown metrics;
- fuel consumed and remaining;
- total function evaluations, iterations, and wall-clock runtime.

If iteration-limit exits fall substantially and landing performance remains acceptable, assess whether the increased solve cost is reasonable. If abnormal line-search exits remain, investigate them separately, including objective scaling, finite-difference sensitivity, and whether the line-search limit should be tested against SciPy's default of 20.

Do not proceed to 500 trials until the next diagnostic demonstrates a materially improved and understood solver termination profile. Retain the old 10-iteration run as a baseline; do not overwrite or omit its warnings from the research record.

### Updated interpretation of the 10-run statistics

The mission success estimate remains 10/10 (100%), with the 95% Wilson confidence interval 72.25%–100%. The trial sample is small, and the tested initial-state distribution remains narrow. These results must be described as numerical simulation results, not flight validation or evidence of broad entry-envelope robustness.


## Appendix B. Corrective optimiser changes committed for validation

**Code revision:** 6 December 2026  
**Controller:** `KATA_Base_Framework_MPC.py`  
**Runner:** `run_kata_monte_carlo.py`

The baseline diagnostics established that 733 of 1,208 solver calls (60.68% of all calls) hit the ten-iteration cap, and 13 calls terminated abnormally in the line search. The following changes have now been committed:

| Setting / control | Old value | Patched value | Rationale |
|---|---:|---:|---|
| L-BFGS-B `maxiter` | 10 | 30 | Removes the unusually restrictive ten-iteration ceiling and allows up to three times as many iterations |
| `ftol` | 1e-3 | 1e-3 | Held constant to isolate the main change |
| `gtol` | SciPy default | 1e-5 (explicit) | Keeps the projected-gradient tolerance explicit and reproducible |
| `eps` | SciPy default | 1e-4 | Uses a larger absolute forward-difference step for the bounded throttle/angle controls |
| `maxls` | 8 | 20 | Restores SciPy's documented default line-search allowance |

SciPy documents `maxiter` as the maximum number of algorithm iterations, `eps` as the absolute forward-difference step when no Jacobian is supplied, and `maxls` as the line-search-step limit (default 20). The patched settings are intended to address the two termination patterns observed in the baseline. They must still be evaluated on the same 10-trial seed before the 500-run batch is approved.

The controller now validates the returned control vector's expected shape and finite values, as well as the objective value. The rollout's 1e12 invalid-objective sentinel is rejected even though it is finite. A malformed, non-finite, or sentinel-valued candidate triggers reuse of the previous command and increments explicit counters. The simulation result and Monte Carlo files now report:
- finite candidate calls;
- fallback command calls;
- invalid candidate/objective calls;
- finite-candidate and fallback rates;
- the exact optimiser configuration used for that run.

The Monte Carlo driver records the optimiser configuration in the JSON experiment metadata. A dedicated workflow, `.github/workflows/mpc-diagnostic.yml`, runs ten trials with seed 20261206 after controller or runner changes and uploads the per-trial CSV, JSON summary, and ensemble plot as a GitHub Actions artifact.

**Superseding status:** This appendix supersedes the proposed 50-iteration-only test in Appendix A. The current code uses 30 iterations, `eps=1e-4`, and `maxls=20`; the old 10-iteration run remains the baseline and must not be overwritten. The patched code was evaluated in the completed 10-trial diagnostic documented in Appendix C. Appendix C supersedes this provisional hold and records the final GO decision.


## Appendix C. Completed patched-code diagnostic and final 500-trial decision

**Diagnostic workflow:** [GitHub Actions run 47628070829](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47628070829)  
**Code tested:** controller/runner revision containing the L-BFGS-B settings in Appendix B  
**Base seed:** 20261206  
**Trials:** 10  
**Workflow result:** success; all ten simulation trials completed without software errors.

### C.1 Mission performance

- 10/10 successful landings (100%).
- 95% Wilson confidence interval: 72.25%–100%.
- Mean absolute landing offset: 0.12605 m; maximum: 0.31720 m.
- Mean absolute touchdown horizontal speed: 0.04609 m/s; maximum: 0.11477 m/s.
- Mean absolute touchdown vertical speed: 2.10285 m/s; maximum: 4.35601 m/s (acceptance limit: 5 m/s).
- Mean fuel consumed: 22,774.83 kg.
- Mean total propellant remaining: 1,225.17 kg.
- Mean flight duration: 206.51 s.
- Mean wall time: 27.72 s/trial; total for ten trials: 277.19 s.

### C.2 Optimiser diagnostics

| Metric | Patched diagnostic |
|---|---:|
| Total solver calls | 1,210 |
| Successful solver calls | 1,192 |
| Solver success rate | 98.5124% |
| Calls with `success=False` | 18 (1.4876%) |
| Iteration-limit terminations | 3 |
| Abnormal line-search terminations | 15 |
| Valid finite candidate calls | 1,210 (100%) |
| Fallback calls | 0 |
| Invalid candidate calls | 0 |
| Total function evaluations | 136,318 |
| Total optimiser iterations | 13,527 |

Compared with the former baseline, the solver success rate increased from 38.25% to 98.51%. Iteration-limit exits decreased from 733 to 3, a reduction of approximately 99.59%. The 15 `ABNORMAL:` line-search exits remain visible and should not be hidden; however, each returned candidate in this diagnostic passed the validity checks, and no previous-command fallback was used.

### C.3 Preserved diagnostic data

- [Patched 10-trial JSON summary](../results/patched_10_trial_diagnostic_summary.json)
- [Patched 10-trial per-trial CSV](../results/patched_10_trial_diagnostic.csv)
- [GitHub Actions run and workflow artifacts](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47628070829)

The JSON and CSV are committed under `results/` so the numerical evidence is not dependent on the temporary 14-day workflow artifact retention period.

### C.4 Fuel-reserve interpretation caveat

The controller initialises 22,000 kg of main fuel plus 2,000 kg labelled reserve, and the current mass/thrust logic treats the full 24,000 kg as available propellant. It does **not** enforce a protected 2,000 kg reserve floor. In this diagnostic, one successful trial landed with only 6.77 kg of total propellant remaining. Therefore, the reported `fuel_remaining_kg` is total propellant remaining, not a guarantee that the 2,000 kg reserve remains unused.

The 500-run study may proceed under the current model provided the research description states this correctly. If the intended vehicle requirement is to retain 2,000 kg as unburnable reserve, that is a separate model change and the present diagnostic/GO decision does not validate that requirement.

### C.5 Final decision

**GO for the 500-trial simulation batch** with:
- the exact patched controller and Monte Carlo runner;
- the recorded optimiser configuration (L-BFGS-B, `maxiter=30`, `ftol=1e-3`, `gtol=1e-5`, `eps=1e-4`, `maxls=20`);
- base seed 20261206;
- the documented narrow initial-condition distributions and disturbances.

Keep the 15 abnormal line-search exits in the results and report the solver success/fallback metrics alongside mission reliability. Record all failures and software errors; do not remove unsuccessful trials from the analysis. The 500-trial estimate will apply only to this simulated model and this narrow input distribution. It is not a flight-validation result and does not demonstrate robustness to a broad rocket entry envelope.


## Appendix D. Partial 43-trial baseline and corrective guidance revision

**Assessment date:** 7 December 2026  
**Experiment:** 500-trial Monte Carlo batch, interrupted after 43 completed trials  
**Base seed:** 20261206  
**Source data:** user-supplied `kata_mpc_monte_carlo_500.csv`  
**Status:** preliminary baseline; not a completed 500-trial experiment

### D.1 Observed mission outcomes

All 43 rows were completed simulations; there were no software exceptions in this partial sample. Thirty-seven trials met all three touchdown acceptance criteria and six landed outside the criteria.

| Metric | Partial baseline |
|---|---:|
| Completed trials | 43 |
| Successful simulated landings | 37 / 43 |
| Mission success proportion | 86.05% |
| 95% Wilson interval | 72.74%–93.44% |
| Simulation errors | 0 |
| Failed touchdown trials | 6 |

All six unsuccessful trials touched the ground and met the horizontal landing-offset and horizontal touchdown-velocity limits. Each failed only because absolute vertical touchdown speed exceeded 5 m/s.

| Trial index | Derived trial seed | Absolute vertical touchdown speed | Propellant remaining |
|---:|---:|---:|---:|
| 12 | 15598602539009187897 | 24.703 m/s | 0.0057 kg |
| 15 | 5931796122341498440 | 5.058 m/s | 5.341 kg |
| 31 | 968259394269293504 | 42.644 m/s | approximately 0 kg |
| 37 | 17068138025726530861 | 13.717 m/s | 0.217 kg |
| 38 | 9736976214101115268 | 47.604 m/s | approximately 0 kg |
| 40 | 1350893351503306624 | 12.454 m/s | 0.339 kg |

The six failed trials retained a mean of 0.984 kg of propellant; the 37 successful trials retained a mean of 1,332.75 kg. Mean absolute vertical touchdown speed was 24.363 m/s for the failed trials and 1.913 m/s for successful trials. The failures therefore show a strong association between propellant exhaustion and excessive terminal descent speed. This association alone does not prove the exact point in the trajectory at which each landing became unrecoverable.

### D.2 Optimiser diagnostics are not the mission failure

The 43 trials generated 5,310 MPC solver calls:
- 5,188 solver-reported successful calls (97.70%);
- 122 unsuccessful termination flags (2.30%);
- 5,145 relative-objective-reduction terminations;
- 109 abnormal line-search terminations;
- 43 projected-gradient convergence terminations;
- 13 iteration-limit terminations;
- 5,310 finite, valid candidate vectors;
- zero invalid candidates and zero fallback commands.

The six mission failures were not software exceptions or invalid-optimizer-output events. The result reinforces the need to report solver termination and closed-loop mission performance as separate measures. It does not establish that abnormal line-search exits had no indirect influence on control quality.

### D.3 Likely guidance weakness and evidence boundary

The previous vertical reference asked the vehicle to track approximately -12 m/s at 500 m and -6 m/s at 100 m. A prolonged low-speed descent can require sustained thrust to oppose gravity and can consume a large fraction of the propellant budget. The six failures all reached touchdown with essentially no propellant remaining.

The CSV contains initial-condition distributions and terminal metrics, but not full per-step altitude, velocity, mass, throttle, or thrust histories. Therefore, the slow-descent reference and fuel depletion are a physically plausible contributing mechanism, not a demonstrated sole root cause. The revised controller must be assessed by replaying the exact six failed trial indices with their original derived seeds.

### D.4 Candidate guidance correction committed for testing

The controller now uses a mass- and thrust-aware descent-speed envelope. In simplified notation:

`v_{y,ref}(h,m) = -\min\left(v_{max},\sqrt{v_{touch}^2+2\alpha a_{net}(m)\max(h-h_0,0)}\right)`

where `a_net(m)` is based on currently available thrust per unit mass minus gravity, `alpha = 0.45` is a conservative braking fraction, `v_touch = 1.8 m/s`, and `v_max = 90 m/s`. The envelope allows efficient descent while altitude is available and progressively reduces the permitted descent speed as the vehicle approaches the pad.

Additional candidate changes:
- Increase the handover altitude from the MPC to terminal feedback from 60 m to 150 m.
- Increase terminal vertical tracking gain from 1.4 to 3.5 so the feedback law follows the decreasing speed reference with less lag.
- Increase the MPC fuel-use objective weight from 0.00015 to 0.002.
- Add a normalized soft penalty when the predicted propellant falls below the nominal 2,000 kg reserve while above the terminal-control handover altitude. This is not a hard engine cutoff; the terminal controller can still use reserve propellant.
- Add initial-condition fields to the per-trial CSV.
- Add `--trial-indices` to reproduce selected Monte Carlo trials using the original derived seeds.
- Add `--save-trajectories` to store each trial's time history as a compressed NPZ file, including position, velocity, mass, and body-axis angle.

These changes are an engineering hypothesis and a new controller revision, not a validated fix. The six-seed replay and same-seed 10-trial diagnostic must be reviewed before starting a replacement large batch.

### D.5 Current experiment decision

**NO-GO for the previous controller revision.** Preserve the interrupted 43-trial CSV as baseline evidence. Do not append results from the revised controller to that file or combine the two controller revisions into one success-rate estimate. A new run must use separate filenames and identify the new source commit, guidance configuration, seed, and trial count.

The 43-trial sample is preliminary and must not be represented as the result of a completed 500-trial study. The 37/43 outcome is a valid interim result for the previous controller under the tested narrow distribution; it is not flight validation.


## Appendix E. First guidance-revision validation and remaining lateral error

**Controller revision:** first thrust-aware braking-envelope update  
**Validation workflow:** [GitHub Actions run 47800815336](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47800815336)  
**Run configuration:** base seed 20261206; ten consecutive trial indices plus a separate replay of indices 12, 15, 31, 37, 38, and 40

### E.1 Ten-trial diagnostic

The revised vertical braking reference markedly reduced propellant use and vertical touchdown speed, but one trial still failed the horizontal offset criterion.

| Metric | Result |
|---|---:|
| Completed trials | 10 |
| Successful landings | 9 / 10 |
| Mean absolute landing offset | 1.140 m |
| Maximum absolute landing offset | 2.761 m |
| Mean absolute touchdown horizontal speed | 0.268 m/s |
| Mean absolute touchdown vertical speed | 1.790 m/s |
| Maximum absolute touchdown vertical speed | 1.834 m/s |
| Mean propellant consumed | 15,086.45 kg |
| Mean propellant remaining | 8,913.55 kg |
| Mean flight duration | 122.67 s |
| Solver success rate | 95.64% |
| Invalid candidate / fallback calls | 0 / 0 |

The single failure was trial 3, which landed 2.761 m from the pad while meeting both touchdown velocity limits. Thus the vertical braking and fuel-use improvements were not yet sufficient to meet the complete landing criteria in every trial.

### E.2 Replay of the six previous vertical-speed failures

The exact six derived seeds from Appendix D were replayed. Four of the six now met all acceptance criteria. The two remaining failures were horizontal-offset violations:

| Trial index | Revised absolute landing offset | Absolute touchdown vertical speed | Propellant remaining | Outcome |
|---:|---:|---:|---:|---|
| 12 | 0.358 m | 1.771 m/s | 8,700.07 kg | Pass |
| 15 | 2.455 m | 1.817 m/s | 8,112.03 kg | Horizontal miss |
| 31 | 0.156 m | 1.846 m/s | 8,687.28 kg | Pass |
| 37 | 0.267 m | 1.843 m/s | 8,035.98 kg | Pass |
| 38 | 0.478 m | 1.767 m/s | 8,625.08 kg | Pass |
| 40 | 3.051 m | 1.794 m/s | 8,436.29 kg | Horizontal miss |

The mean remaining propellant in this replay was 8,432.79 kg, compared with less than 1 kg among the six corresponding failed trials under the previous controller. The original vertical-speed problem was corrected for these replayed seeds, but lateral-position accuracy remained insufficient in trials 15 and 40.

The saved per-trial NPZ trajectories show that the two lateral misses developed during the final descent after horizontal position errors had become small near the 150 m handover. This motivates earlier terminal feedback and explicit aerodynamic-force compensation during the final approach.

### E.3 Interpretation and reproducibility note

The controller revision is an improvement in vertical braking and propellant use, but it is not an accepted final controller because the horizontal landing constraint is still violated in the regression replay. Solver success is also not the same as mission success: all candidate vectors were finite and no fallback commands were used, yet some simulated landings still failed.

Two separate executions of the same ten-trial seed set under this first revision produced 8/10 and 9/10 mission successes. The controller and runner source files and the installed NumPy, SciPy, and Matplotlib versions were checked and matched. The outcome difference indicates that bitwise or outcome-level repeatability has not yet been demonstrated across those workflow executions. Numerical path sensitivity and execution-environment details remain under investigation. Subsequent results now record the exact runtime versions and checked-out source revision; package versions have also been pinned to the versions observed in the successful GitHub Actions environment.

### E.4 Second terminal-guidance refinement

A second revision has been committed for testing:
- terminal feedback handover increased from 150 m to 250 m;
- lateral proportional gain increased from 0.20 to 0.55;
- lateral velocity damping increased from 0.85 to 1.00;
- aerodynamic force from the current simulated wind estimate is subtracted from the requested inertial acceleration before computing thrust direction and throttle.

The objective is to correct late lateral drift while retaining the improved vertical braking envelope and propellant savings. This second revision is not yet validated by the results in this appendix.

**Readiness decision remains NO-GO for a new 500-trial RSI dataset until the second revision passes both the fixed six-seed regression replay and the same-seed 10-trial diagnostic.** Do not combine any of these candidate-controller results with the 43-trial previous-controller baseline.


## Appendix F. Rejection of the aggressive time-to-go lateral controller

**Controller revision:** time-to-go terminal lateral feedback  
**Validation workflow:** [GitHub Actions run 47802457517](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47802457517)  
**Base seed:** 20261206  
**Test cases:** ten consecutive trials and the six fixed baseline-failure replays

### F.1 Observed outcomes

The time-to-go lateral controller produced **0/10 mission successes** in the primary diagnostic and **0/6 successes** in the fixed-seed replay. There were no software exceptions, and the solver reported a 97.54% success rate in the primary diagnostic.

The failure metrics show severe degradation:
- Primary ten-trial sample: touchdown vertical speeds ranged from 10.38 m/s to 110.74 m/s; horizontal offsets ranged from 0.084 m to 134.38 m.
- Fixed-seed replay: touchdown vertical speeds ranged from 17.51 m/s to 74.23 m/s; horizontal offsets ranged from 0.020 m to 127.28 m.
- The trial outcomes were not optimizer-output fallback events; the controller produced finite candidates. The mission failures occurred in the closed-loop vehicle response.

### F.2 Engineering interpretation

The proposed finite-time horizontal acceleration command,
`a_x=-6x/t_{go}^2-4v_x/t_{go}`,
could demand large lateral thrust as the estimated remaining time became small. The terminal controller combines horizontal and vertical acceleration requests into a single thrust magnitude and direction. When the lateral request becomes excessive, the available thrust vector is tilted away from vertical, reducing vertical braking authority. This is consistent with the observed large vertical touchdown speeds and is the reason this law is rejected.

This result demonstrates that high numerical solver convergence (97.54%) does not imply mission success. The optimizer solves the objective it is given; the guidance objective and actuator allocation still need to preserve adequate vertical braking authority.

### F.3 Superseding controller decision

The aggressive time-to-go terminal law has been removed. The current candidate restores proportional/velocity-damping lateral feedback, retains the thrust-aware vertical braking envelope and aerodynamic-force compensation, and keeps the 250 m terminal-control handover for an isolated test of the lateral gain change.

The time-to-go revision is a rejected experiment and must not be used to generate the RSI Monte Carlo dataset. The readiness decision remains **NO-GO** until the current proportional/derivative candidate passes the ten-trial diagnostic and the fixed six-seed regression replay without unexplained failures.


## Appendix G. Conservative terminal PD revision and remaining horizontal misses

**Controller revision:** conservative PD lateral controller with wind-force compensation  
**Validation workflow:** [GitHub Actions run 47803243581](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47803243581)  
**Source revision:** `140620fb3a875fc8f5d58ea147b3499d88ef5ad5`  
**Runtime:** Python 3.12.16; NumPy 2.5.5; SciPy 1.18.1; Matplotlib 3.11.2

### G.1 Ten-trial diagnostic

| Metric | Result |
|---|---:|
| Completed trials | 10 |
| Successful landings | 6 / 10 (60.0%) |
| 95% Wilson interval | 31.27%–83.18% |
| Simulation errors | 0 |
| Mean absolute landing offset | 1.865 m |
| Maximum absolute landing offset | 5.218 m |
| Mean absolute touchdown horizontal speed | 1.048 m/s |
| Maximum absolute touchdown horizontal speed | 2.502 m/s |
| Mean absolute touchdown vertical speed | 1.789 m/s |
| Maximum absolute touchdown vertical speed | 1.846 m/s |
| Mean propellant remaining | 8,734.02 kg |
| Mean flight duration | 124.23 s |
| Solver success rate | 97.34% |
| Invalid candidates / fallback calls | 0 / 0 |

All four unsuccessful trials failed only the 2 m horizontal landing-offset criterion. Vertical speed was consistently within the 5 m/s limit and horizontal touchdown speed remained within 3 m/s.

### G.2 Fixed-seed regression replay

Five of the six original vertical-speed failure seeds now passed every mission criterion. Trial 38 remained a horizontal miss with 2.929 m absolute offset. The replay's mean vertical touchdown speed was 1.773 m/s, and mean remaining propellant was 8,575.72 kg. No simulation errors or fallback calls occurred.

### G.3 Interpretation

The revised vertical braking profile prevents the propellant-exhaustion pattern observed in Appendix D. The remaining weakness is lateral position at ground contact. Trajectory samples show that some trials have small horizontal errors around the 250 m handover but then develop several metres of offset during the remaining descent. The terminal PD controller tracks horizontal state, but the remaining terminal interval is short compared with the lateral error and velocity dynamics.

**Readiness decision: NO-GO.** A 60% mission success sample is not suitable as the final RSI Monte Carlo evidence, even though the optimizer success rate is 97.34% and the vertical touchdown performance is strong. The next candidate starts terminal feedback at 1,000 m and caps the descent-speed reference at 45 m/s to provide a longer lateral-control interval. That candidate requires its own ten-trial diagnostic and six-seed replay. Do not use this revision for the final 500-trial dataset.

## Appendix H. Validated candidate for the replacement 500-trial dataset

**Controller revision:** b77d85c6fd08eb27cc874f812f1cb3f0d4bf73dc  
**Validation workflow:** [GitHub Actions run 47804006236](https://github.com/AeroUdit/multi-stage-mpc/actions/runs/47804006236)  
**Artifact:** kata-mpc-10-trial-diagnostic (contains per-trial CSVs, summaries, plots, and NPZ trajectories)  
**Base seed:** 20261206  
**Runtime:** Python 3.12.16; NumPy 2.5.5; SciPy 1.18.1; Matplotlib 3.11.2

### H.1 Final guidance configuration

The candidate retains the thrust- and mass-aware braking envelope and soft reserve penalty. Its final-approach changes are:
- Terminal feedback begins at 1,000 m rather than 60–250 m.
- Maximum reference descent speed is capped at 45 m/s, followed by the thrust-aware braking envelope toward a 1.8 m/s touchdown target.
- Lateral position and velocity feedback use proportional/derivative gains 0.20 and 0.85.
- The terminal controller compensates the simulated aerodynamic force using the current wind estimate.
- Fuel-use cost weight is 0.002; the nominal 2,000 kg reserve remains a soft MPC planning target, not a hard engine cutoff.

The code also records initial conditions, exact source revision, runtime package versions, optimizer diagnostics, and optional per-trial state histories. The 500-trial dataset should be generated with trajectory logging enabled.

### H.2 Same-seed ten-trial diagnostic

| Metric | Result |
|---|---:|
| Completed simulations | 10 |
| Successful simulated landings | 10 / 10 |
| 95% Wilson interval | 72.25%–100.00% |
| Simulation errors | 0 |
| Mean absolute landing offset | 0.1901 m |
| Maximum absolute landing offset | 0.4249 m |
| Mean absolute touchdown horizontal speed | 0.0379 m/s |
| Maximum absolute touchdown horizontal speed | 0.0799 m/s |
| Mean absolute touchdown vertical speed | 1.8026 m/s |
| Maximum absolute touchdown vertical speed | 1.8543 m/s |
| Mean propellant consumed | 16,982.66 kg |
| Mean propellant remaining | 7,017.34 kg |
| Minimum propellant remaining | 5,900.82 kg |
| Mean flight duration | 141.77 s |
| Optimizer success rate | 99.18% |
| Finite candidate calls | 489 / 489 |
| Invalid candidates / fallback calls | 0 / 0 |
| Solver non-convergence flags | 4 |

All ten trials met all three mission criteria: absolute landing offset below 2 m, absolute horizontal touchdown speed below 3 m/s, and absolute vertical touchdown speed below 5 m/s. All four unsuccessful solver terminations were ABNORMAL line-search exits; they still returned finite candidates, and no fallback was used. Optimizer convergence and mission outcome are reported separately.

### H.3 Regression replay of the six previous failure seeds

| Trial index | Absolute landing offset | Absolute touchdown horizontal speed | Absolute touchdown vertical speed | Propellant remaining |
|---:|---:|---:|---:|---:|
| 12 | 0.057 m | 0.051 m/s | 1.812 m/s | 6,829.65 kg |
| 15 | 0.178 m | 0.008 m/s | 1.822 m/s | 6,553.21 kg |
| 31 | 0.083 m | 0.091 m/s | 1.744 m/s | 6,779.94 kg |
| 37 | 0.146 m | 0.047 m/s | 1.758 m/s | 6,315.87 kg |
| 38 | 0.011 m | 0.010 m/s | 1.811 m/s | 7,068.07 kg |
| 40 | 0.332 m | 0.014 m/s | 1.818 m/s | 6,686.01 kg |

All six fixed regression cases now pass. Their minimum remaining propellant was 6,315.87 kg. The six-seed replay is deliberately not combined with the random ten-trial sample to form a 16-trial success-rate estimate, because these cases were selected based on earlier failures.

### H.4 Readiness decision and limits

**GO for the replacement 500-trial Monte Carlo data collection using this exact controller revision.** The validation battery contains 10 new consecutive sample trials and successful replays of the six previously failing seeds. It is sufficient to begin the larger, final statistical experiment, but the 10-trial Wilson interval remains wide. The 500-trial outcome must be reported whether it contains successes or failures; do not tune the controller in the middle of that run.

This is simulation validation under a narrow, documented entry-state distribution, a 2-D model, and the existing wind/sensor assumptions. It is not a full 6-DoF, engine-cluster, slosh, structural, or flight validation. The nominal reserve remains a soft objective, and no claim should be made that a hard 2,000 kg reserve is guaranteed.

For the replacement data set, use separate output paths and record the source revision and runtime environment from the generated summary. Keep the interrupted 43-trial old-controller dataset as a distinct baseline. Never append new-revision data to the old CSV or quote the mixed results as one Monte Carlo sample.


## Appendix I. Independent mathematical, implementation, and literature audit

**Audit date:** 7 December 2026  
**Audited candidate before audit patches:** v5 controller revision `b77d85c6fd08eb27cc874f812f1cb3f0d4bf73dc`  
**Audit patches:** controller candidate validation `a766fbbd291580a5b38785113025f22155e05b65`; Monte Carlo denominator reporting `b7f7516b43b7e7675d34329b1ac064611a38ab9f`; regression tests `52d89f813de249887d421cdecd201ddabd34e6b4`.

### I.1 Decision

**NO-GO for the 500-trial RSI evidence run at this revision.**

The v5 10-trial diagnostic and six fixed-seed replay remain valid evidence for the exact v5 code, but the independent audit found optimistic information assumptions and unmodelled actuator/terminal constraints that those tests do not exercise. Two reporting/solver-validation defects have been patched, but the patches create a new source revision and the full diagnostic battery must be rerun. More importantly, the wind-information and terminal actuator-allocation issues require a deliberately specified model and closed-loop validation; they must not be patched by choosing arbitrary gains or sensor accuracy values.

### I.2 Mathematical checks

The translational equations implemented in the point-mass model are structurally consistent with `r_dot=v`, `v_dot=(T/m)u + F_aero/m + g`, and `m_dot=-T/(Isp g0)`. The code uses altitude-dependent Isp and a variable mass state. The midpoint integrator is a reasonable second-order numerical method for the implemented smooth portions of the model.

The following are not established by the existing smoke tests:

1. **Actuator-rate and thrust-vector allocation consistency.** The terminal controller computes throttle from the magnitude of the requested acceleration vector and computes a requested tilt using `atan2`, then clips tilt to ±35 degrees. If the requested vector lies outside that cone, the clipped thrust direction no longer produces the requested acceleration, while throttle is still based on the unclipped vector magnitude. In addition, the plant applies a 20 deg/s angle-rate limit, but the terminal controller allocates thrust as if the commanded direction were immediately achieved. At a 0.2 s simulation step, the thrust axis can move at most 4 degrees per step. This can create a material vertical-braking shortfall during rapid attitude changes. The MPC rollout does include angle-rate dynamics; the terminal feedback inversion does not fully account for them.

2. **Perfect wind-state information.** The plant evolves a hidden Ornstein–Uhlenbeck wind state, but the guidance functions receive the exact internal `wind_x` variable under the name `wind_estimate`. Position and velocity have explicit sensor noise; wind has no measurement or estimation error. Therefore, the stated wind-compensated result assumes perfect instantaneous wind knowledge. This is optimistic and must either be modelled as an explicit wind-estimator/sensor with justified error and latency, or the controller must be tested without access to the true disturbance state.

3. **Fallback is not a demonstrated safe mode.** If the first MPC solve returns an invalid candidate, the fallback command is the initial previous command `[0,0]`. Later invalid solves reuse a potentially stale throttle/tilt pair. Finite-candidate acceptance is now stricter, but this does not make the fallback physically safe. A separate, bounded backup guidance law and transition logic require design and tests before claiming fault tolerance.

4. **No touchdown attitude acceptance criterion.** Mission success currently checks touchdown position and translational velocity only. The state contains a body/thrust-axis angle but no angular-rate state, structural-load limit, or touchdown attitude requirement. A trial can therefore be labelled successful without demonstrating acceptable vehicle attitude or rotational state at contact.

5. **Reserve is not a hard constraint.** The 2,000 kg reserve appears as a soft MPC cost while the terminal controller can consume it. This is correctly documented, but the study cannot claim reserve preservation as a guaranteed constraint. A fuel-feasibility or hard minimum-residual-propellant condition is needed if reserve preservation is a mission requirement.

6. **Simplified aerodynamic and environmental model.** The lift/drag coefficients, areas, angle-of-attack clipping, exponential atmosphere, and wind process are assumed model parameters. They are not calibrated against a specified vehicle aerodynamic database. The 2-D model also omits coupled 6-DoF attitude, engine-cluster effects, slosh, flexible dynamics, terrain slope, and landing-leg contact mechanics.

7. **MPC horizon and warm-start timing.** The prediction horizon is 6 s with 2 s control blocks, but the update interval varies between 3.0, 1.5, and 1.0 s. The warm-start shifts by one complete 2 s block at every update regardless of the actual elapsed time. This is not a time-aligned warm start when the update interval differs from 2 s. It is not necessarily destabilizing, but it can degrade solver initialization and should be corrected or ablated in a controlled test.

8. **Ignition threshold simplification.** The ignition threshold is a vertical stopping-distance estimate with a 15% multiplier and 50 m additive margin. It uses maximum available vertical acceleration and does not solve a coupled lateral/attitude/fuel feasibility problem. The lateral trigger is a separate ballistic projection threshold. This is a heuristic switching rule, not a demonstrated reachable-set or robust ignition condition.

### I.3 Monte Carlo and optimizer safeguards patched

Two concrete implementation/reporting issues were corrected:

- **Optimizer candidate validation:** a finite vector and finite `result.fun` are no longer sufficient. Candidate throttle and tilt values are checked against their bounds, and the rollout objective is recomputed at the returned candidate and compared with SciPy's reported objective before the vector is accepted. Otherwise, the controller invokes its existing fallback. This is a defensive software validation patch, not a safe-fallback design.
- **Monte Carlo denominators:** the summary now reports an operational success rate over all attempted trials, counting simulation exceptions as unsuccessful operational outcomes, plus a separate conditional success rate over completed simulations. Trials not attempted after interruption are excluded from both rates. This prevents a run with simulation exceptions from displaying only an inflated completed-trial success rate.

Automated regression tests were added for out-of-bounds optimizer candidates, inconsistent reported objectives, and operational versus conditional Monte Carlo denominators. Passing those tests will not validate the physical guidance law.

### I.4 Literature comparison

The audit compared the implementation against these published approaches:

- Açıkmeşe and Ploen, **“Convex Programming Approach to Powered Descent Guidance for Mars Landing,”** *Journal of Guidance, Control, and Dynamics* (2007), DOI [10.2514/1.27553](https://doi.org/10.2514/1.27553). The paper formulates powered descent with explicit thrust and trajectory constraints in a convex optimization framework. It highlights that thrust constraints and landing boundary conditions are part of the mathematical problem, not merely soft penalties in a generic optimizer.
- Blackmore, **“Minimum Landing Error Powered-Descent Guidance for Planetary Missions,”** NASA Tech Brief (2011), [NASA NTRS record 20120001230](https://ntrs.nasa.gov/citations/20120001230). This work explicitly treats target infeasibility and minimum landing error under available fuel, rather than treating every optimizer output as a feasible landing solution.
- **“Lossless convexification of Powered-Descent Guidance with non-convex thrust bound and pointing constraints,”** AIAA/IEEE conference paper (2011), DOI [10.1109/ACC.2011.5990959](https://doi.org/10.1109/ACC.2011.5990959). It explicitly includes thrust pointing constraints, which reinforces the need to enforce the actual thrust-vector cone in the terminal controller, not only clip a requested angle after computing throttle.
- **“Coupling of Advanced Guidance and Robust Control for the Descent and Precise Landing of Reusable Launchers,”** *Aerospace* 11(11), 914 (2024), [article](https://www.mdpi.com/2226-4310/11/11/914). This work discusses guidance/control coupling, wind modelling, angular-rate and attitude-related constraints, and robustness measures. It is directly relevant to the gap between a desired thrust direction and the rate-limited vehicle response.
- Zaragoza Prous, Grustan-Gutierrez, and Felicetti, **“A Decreasing Horizon Model Predictive Control for Landing Reusable Launch Vehicles,”** *Aerospace* 12(2), 111 (2025), [article](https://www.mdpi.com/2226-4310/12/2/111). It identifies a fixed-horizon MPC issue in which continually deferred landing time can produce hovering-like behaviour. The present implementation uses a separate terminal controller, so this is not proof of the same defect here, but it motivates an explicit check that the phase handover and terminal schedule force finite-time touchdown rather than merely track a speed envelope.
- **“Robust optimal powered descent guidance via model predictive convex programming,”** *Aerospace Science and Technology* 159 (2025), 109999, DOI [10.1016/j.ast.2025.109999](https://doi.org/10.1016/j.ast.2025.109999). Its chance-constrained treatment of uncertainty is a useful comparison: the current KATA-MPC Monte Carlo samples disturbances but does not impose chance constraints or prove a probability bound on constraint satisfaction.

These papers do not prove that KATA-MPC is incorrect; they identify established design practices and constraints that the current simplified implementation does not yet fully include.

### I.5 Required work before changing NO-GO

1. Specify a wind-estimation model with explicit sensor/estimator error and latency, or remove access to the true plant wind from the controller. Record true wind and estimated wind separately.
2. Make terminal thrust allocation respect the actual ±35 degree pointing cone and 20 deg/s rate limit. The allocation must use achievable thrust direction, not only the requested direction. Add tests for saturated lateral demand, attitude lag, and vertical braking authority.
3. Design a backup command for invalid MPC output. Demonstrate that it is bounded and does not silently default to zero thrust on the first solve.
4. Add touchdown attitude (and, when the model is extended, angular-rate) acceptance criteria, or explicitly narrow the mission claim to translational point-mass landing only.
5. Correct the warm-start shift for the actual elapsed interval, or document and compare a non-shifted initialization.
6. Add independent numerical checks: mass-flow integration versus propellant consumed, thrust-vector component checks under angle saturation, time-step refinement (0.2 s versus 0.1 s or finer), and a high-fidelity/reference trajectory comparison.
7. Run the automated workflow, the 10-trial same-seed diagnostic, and the six fixed-seed regression replay on the exact final commit. Only then begin a fresh 500-trial batch with immutable code and separate output paths.

**Final audit disposition: NO-GO.** The v5 data may be retained as preliminary simulation evidence, with its assumptions stated. Do not use it as the final 500-trial RSI reliability result until the wind-information leak, terminal actuator allocation/rate consistency, fallback behaviour, and new regression tests have been addressed and validated.

## Appendix J. G-FOLD-inspired SOCP guidance candidate

**Development branch:** \`gfold-inspired-guidance\`  
**Implementation status:** candidate implementation; diagnostic results pending  
**Readiness decision:** **NO-GO for the 500-trial RSI reliability dataset until the new diagnostic and fixed-seed replay pass**

### J.1 Architectural change

The simulation's active powered-descent path now instantiates \`GfoldInspiredMPC\` from \`gfold_mpc.py\`. The previous nonlinear L-BFGS-B controller remains in \`KATA_Base_Framework_MPC.py\` as a historical comparison and for legacy diagnostic tests; it is no longer instantiated by \`run_single_simulation()\`.

The new planner is inspired by the architecture of fuel-optimal powered-descent guidance: a constrained trajectory optimisation, receding-horizon replanning, explicit thrust magnitude and pointing constraints, and a fuel objective. It uses CVXPY with the CLARABEL conic solver.

This is not a reproduction of the NASA/JPL G-FOLD source code. It does not claim the original G-FOLD lossless-convexification proof. G-FOLD's published work uses convex programming for fuel-optimal pinpoint descent and explicitly treats thrust bounds and pointing constraints. This implementation adds a simplified 2-D aerodynamic model through successive reference-trajectory linearisation, along with an approximate actuator-rate model. Those additions mean the overall sequential algorithm does not inherit a general global-optimality guarantee.

### J.2 Mathematical formulation

The control variable is inertial thrust acceleration:

\[
u_k = \frac{T_k}{m_k}\hat{t}_k,
\qquad z_k=\ln(m_k),
\qquad \gamma_k \geq \|u_k\|_2.
\]

Using the constant specific impulse approximation over one prediction interval,

\[
\dot z=-\frac{\|u\|_2}{I_{sp}g_0}.
\]

For each prediction interval \(h_k\), the translational discretisation is

\[
r_{k+1}=r_k+h_kv_k+\frac{h_k^2}{2}
(u_k+a^{aero}_k+g),
\]

\[
v_{k+1}=v_k+h_k(u_k+a^{aero}_k+g),
\]

\[
z_{k+1}=z_k-\frac{h_k\gamma_k}{I_{sp}g_0}.
\]

The optimiser minimises integrated thrust-acceleration magnitude, with small control-smoothing and soft reserve penalties. Because \(\gamma_k\) is penalised and constrained above \(\|u_k\|_2\), it is driven to the thrust norm at an optimum unless another active constraint changes that trade.

The main convex constraints include:

- \(\|u_k\|_2\leq\gamma_k\), a second-order cone.
- \(\gamma_k\leq4.5g\).
- A conservative affine thrust cap based on the tangent lower bound of \(\exp(-z)\), ensuring that the relaxed acceleration cap does not exceed \(T_{\max}/m\).
- An upward thrust cone with \(u_y\geq0\) and \(|u_x|\leq\tan(35^\circ)u_y\).
- A nonnegative altitude path constraint.
- A lower bound on log mass corresponding to dry mass.
- Fixed-time terminal position \([0,0]\) and terminal velocity \([0,-1.8]\) m/s.

The reserve penalty remains soft; 2,000 kg is not a hard protected residual. The planner tests a finite set of candidate times around the current ballistic time-to-go and performs up to four sequential aerodynamic-reference updates and accepts a plan only after the maximum reference aerodynamic-acceleration change is within 1.0 m/s². A warm start is shifted by interpolation in elapsed physical time, instead of discarding a fixed control block when the update interval changes.

### J.3 Findings from the prior audit and implemented changes

| Earlier finding | Change in this candidate | Remaining limitation |
|---|---|---|
| Perfect access to hidden true wind | Delayed, noisy, low-pass filtered wind measurement is passed to guidance | Sensor noise/delay are assumed stress-test values, not calibrated hardware data |
| Throttle calculated before pointing-angle clipping | Terminal allocator clips the angle and rate first, then calculates throttle to preserve vertical braking authority | Vertical priority can sacrifice lateral correction; full 6-DoF control is absent |
| Invalid MPC result reused stale/zero command | Invalid or infeasible SOCP invokes state-based emergency braking/landing feedback | Backup is not a certified abort or safety controller |
| Touchdown attitude omitted | Success now also requires attitude within 5 degrees of vertical | One planar angle only; no angular-rate or structural-load criteria |
| Warm-start shift ignored variable update interval | Controls are interpolated in physical prediction time | The approximation still needs performance/ablation testing |
| Nonlinear L-BFGS-B used for main path | Main path uses a convex SOCP with explicit thrust cone and log-mass fuel model | Aerodynamic reference updates and time-of-flight selection remain sequential/heuristic |

### J.4 Terminal and fallback control

Below 100 m, a terminal feedback law is used. It tracks the variable-mass thrust-aware descent-speed envelope and applies proportional/derivative lateral correction. Its allocator calculates the achievable thrust axis after applying the pointing cone and rate limit. The requested lateral thrust angle fades from 35 degrees at the handover altitude to the 5-degree touchdown attitude limit at ground level. When the lateral request is infeasible, vertical braking is prioritised. The SOCP's first planned acceleration is converted back to throttle using current mass every simulation step, preventing a held throttle fraction from unintentionally increasing acceleration as mass falls.

If no valid fixed-time SOCP solution is available, a state-based backup controller recomputes thrust from the current observed state and wind estimate. It does not simply reuse the previous optimiser command. It is a numerical/model fallback within this simulation only; it is not a flight-qualified fault-management mode.

### J.5 Wind and touchdown criteria

The plant's hidden Ornstein–Uhlenbeck wind state is no longer passed directly to guidance. A synthetic sensor interface adds 5 m/s standard deviation noise, 0.4 s delay, and a 1.0 s low-pass filter time constant. These settings make the information path explicit but are not justified as real sensor specifications. They must be varied in a sensitivity study.

Mission success now requires:

- \(|x_{touchdown}|<2\) m.
- \(|v_{x,touchdown}|<3\) m/s.
- \(|v_{y,touchdown}|<5\) m/s.
- Planar body/thrust-axis deviation from vertical below 5 degrees.

### J.6 Ignition threshold correction

The powered-descent trigger now estimates vertical stopping distance using the current one-step fuel-limited thrust, not the nominal full-tank thrust. It also projects the maximum 35-degree pointing demand into vertical braking authority and applies a 1.30 distance multiplier plus a 75 m margin. When the remaining thrust cannot create positive vertical braking acceleration, the trigger fires immediately rather than assuming an artificial minimum deceleration. A unit test verifies this near-dry-mass edge case. This trigger is a conservative heuristic, not a formal reachable-set or propellant-feasibility guarantee.

### J.7 Required validation and interpretation

The new implementation adds unit tests for:

1. CVXPY DCP compliance of the SOCP transcription.
2. A local fixed-time SOCP solve with terminal position, velocity, and direction-slew checks.
3. Delayed/filtered wind-estimator behaviour.
4. Terminal angle and gimbal-rate bounds.
5. Nonzero emergency thrust when the state requires vertical braking.
6. Log-mass propellant-dynamics identity.

The GitHub Actions workflow compiles the new module and runs these tests, then runs the ten same-seed trials and the six historical failure-seed replay. The candidate must be evaluated using the exact branch commit. Solver feasibility, backup-guidance use, simulation exceptions, each touchdown limit, propellant residual, and confidence intervals are all separate diagnostics.

No Monte Carlo success metrics are stated in this appendix until those exact workflows have completed. A passing unit test demonstrates a local software property, not vehicle reliability. A ten-trial diagnostic is a screening test, not a reliable estimate of a high success probability. The 500-trial set must remain blocked until the new controller passes the diagnostic/replay, and all failures in the final set must be retained.

### J.8 Research basis

The design choices are informed by:

- Açıkmeşe and Ploen, “Convex Programming Approach to Powered Descent Guidance for Mars Landing,” *Journal of Guidance, Control, and Dynamics* (2007), DOI [10.2514/1.27553](https://doi.org/10.2514/1.27553).
- “Lossless Convexification of Powered-Descent Guidance with Non-convex Thrust Bound and Pointing Constraints,” *American Control Conference* (2011), DOI [10.1109/ACC.2011.5990959](https://doi.org/10.1109/ACC.2011.5990959).
- NASA Tech Brief, “Powered Descent Guidance with General Thrust-Pointing Constraints” (2013), [NTRS 20130009793](https://ntrs.nasa.gov/citations/20130009793).
- CVXPY's [solver and installation documentation](https://www.cvxpy.org/install/).

**Current disposition: NO-GO for the 500-trial RSI evidence run until the candidate's CI diagnostic and six-seed replay are completed and reviewed.** This is a research-simulation controller, not a flight-control implementation.


## Appendix K. Corrections after the first G-FOLD diagnostic

**Assessment date:** 7 December 2026  
**Diagnostic source revision:** 7e3efa2de8a340dae5d59e78d7879211ffec57f5  
**Disposition:** **NO-GO.** The first full diagnostic on this revision produced no touchdowns.

### K.1 Observed failure

The first G-FOLD-branch 10-trial run completed all ten simulations but none reached touchdown before the simulation time limit. The reported horizontal offsets were approximately 8.8–9.9 km, and vertical speeds at the simulation cutoff were approximately 270–286 m/s downward. The per-trial guidance failure counter was 81. These are failed landings. The workflow also terminated while printing its summary because the report still referenced the removed completed_trials_denominator field; this prevented the six-seed replay and final output validation from running.

The time-of-flight candidate set in that revision ended at 1.15 times ballistic time-to-go. A bounded-acceleration reachability check indicates that this upper bound is too short for the configured terminal position and low terminal-speed constraints in the initial entry case, especially after the 35-degree thrust cone reduces vertical acceleration. This is a model-based diagnosis, not proof that the expanded candidate set will solve the mission.

### K.2 Guidance and plant consistency changes

The correction set makes the existing plant gimbal model explicit as a rate-saturated first-order actuator with a 1.0 s time constant and 20 degrees/s maximum rate. The numerical integrator uses the closed-form actuator state at the midpoint and end of each integration interval. The terminal allocator predicts the same midpoint response when calculating the vertical thrust component.

The first SOCP control vector is now treated as a time-averaged thrust-acceleration vector over its actual first interval. The actuator allocator numerically inverts the first-order response to find a setpoint that produces the requested average thrust direction and compensates throttle for the reduced average-vector magnitude during slewing. Physical thrust limits are checked after this compensation. The SOCP first-stage cone uses the set of average directions achievable from the current actuator state; its log-mass, thrust-cap and 4.5-g constraints account for the corresponding physical acceleration. Successive-convexification must also converge the first-stage actuator gain.

Future control intervals still use a direction-rate approximation. The controller is therefore not a full attitude-state or six-degree-of-freedom optimiser, and this correction must not be described as complete actuator-dynamics optimisation.

### K.3 Time search and backup allocation

The fixed-time search now tests 1.20, 1.35 and 1.50 multiples of the current ballistic estimate instead of 0.85, 1.00 and 1.15. The new range is intended to include longer trajectories that can satisfy the touchdown speed boundary condition. It remains a finite heuristic search; infeasibility is still possible.

The emergency guidance law now clips lateral demand using the same altitude-dependent thrust-angle envelope as the terminal law, rather than allowing large lateral error to consume braking authority without an explicit vertical-priority limit. It remains an unqualified simulation fallback.

### K.4 Reporting and CI changes

The Monte Carlo driver now uses the current summary schema consistently when printing the run summary and drawing the average-trajectory plot. The CI gate checks both the 10-trial experiment and the six fixed-seed replays. It verifies exact trial counts, absence of simulation exceptions, all four touchdown criteria (position, horizontal speed, vertical speed and attitude), positive propellant residual, plan/candidate/fallback accounting, and conic-solver accounting. Diagnostic artifacts are uploaded even when a validation step fails, so failed runs remain inspectable.

### K.5 Validation still required

These code changes are not evidence of successful landings. The updated unit suite, local SOCP test, ten-trial batch and six-seed replay must all complete on the same new commit. A result with any no-touchdown trial, failed touchdown threshold, solver fallback, or accounting inconsistency remains a NO-GO for the 500-trial dataset. Even a passing 10+6 screening battery does not establish a 500-trial reliability rate or validate the simplified 2-D model against a real vehicle.

### K.6 Terminal descent-speed envelope consistency

The terminal braking-speed reference previously used full vertical thrust acceleration even when the lateral guidance envelope permitted up to 35 degrees of tilt. This could overestimate the vertical deceleration available to the terminal controller. The reference now multiplies available thrust acceleration by the cosine of the altitude-dependent permitted tilt before applying the braking safety factor. Regression tests check the 100 m handover against the vertical-thrust assumption and verify the touchdown-speed target at ground level.

## Appendix L. Feasibility-seed and horizon correction

The latest completed diagnostic on source revision c5afe6e0d32428684ed96de94169f08f96cf11ec showed 0/10 landings and 0/6 historical seed replays. All guidance-plan attempts selected emergency backup; no SOCP plan passed validation. The 10-trial mean propellant remaining was effectively zero and the simulation reached the 240.2 s time limit without touchdown. This is an unambiguous NO-GO.

The prior first-plan warm start was identically zero thrust. For candidate horizons longer than the ballistic time-to-ground, the reference rollout could pass through the ground early; its altitude was clamped at zero while aerodynamic forces continued to be evaluated on that unphysical below-ground descent. The previous candidate times (1.20, 1.35, 1.50 times ballistic time-to-go) also did not include the longer smooth coast/brake profiles needed under the configured pointing and slew constraints.

The next candidate revision replaces the all-zero initial reference with a quintic Hermite coast-to-brake reference that matches initial position and velocity and the fixed terminal position/velocity. The reference starts with a thrust-free acceleration boundary condition, ends with a gentle terminal acceleration condition, and iterates the aerodynamic acceleration and log-mass profile using the plant's aerodynamic model. It is an initial SCvx reference only; it does not relax the SOCP's physical constraints or landing criteria. The time search is expanded to 2.35, 2.50 and 2.65 times the ballistic estimate and the maximum prediction grid is increased from 36 to 64 intervals.

The revised controller must demonstrate actual SOCP plan acceptance and all 10+6 landing outcomes before being considered for the 500-run study. The earlier 0/10 and 0/6 data remain archived and must not be overwritten or excluded from the research record.

## Appendix M. 500-trial execution and checkpoint integrity

The Monte Carlo driver now supports deterministic trial-level checkpointing and a hard GO-manifest gate for 500 or more trials. The acceptance workflow creates `results/KATA_MPC_500_RUN_GO.json` only after ten screening cases and six historical-seed replays all satisfy the landing limits with zero simulation exceptions and zero emergency-guidance fallbacks. The runner compares the manifest's repository-content fingerprint to the current checkout and refuses to start if any fingerprinted repository file differs.

After each trial CSV row is flushed, an atomic JSON sidecar records the exact experiment signature, elapsed cumulative wall time, and recorded trial indices. The signature includes the source commit, repository fingerprint, tracked and untracked working-tree content outside generated results, Python and package versions, solver/environment metadata, base seed, exact trial-index list, simulation/guidance parameters, and output paths.

Resume mode verifies the checkpoint against the current configuration and checks the CSV schema, trial IDs, derived seeds, status values and duplicate rows. It can recover a CSV row flushed immediately before a process interruption that prevented the sidecar from being updated. It refuses to resume if the checkpoint claims rows missing from the CSV, if completed trajectory files are missing/corrupt, or if the source revision, random seed, configuration, output paths or trial set differs. A simulation exception is retained as a terminal failed trial record; it is not silently retried on resume.

The 500-trial command and matching resume command are documented in the README. They are intentionally marked as blocked until the latest source revision passes the full fixed-seed 10+6 landing gate. A resume is not a mechanism for joining different code revisions; any controller correction requires a new, separately identified experiment.

Checkpoint tests cover matching resume, output-path and source-revision mismatches, wrong trial seeds, duplicate rows, missing checkpoint rows, and the crash window between a flushed CSV row and checkpoint update. Qualification-manifest tests check a valid GO document, mismatched repository fingerprints, and fallback rejection.

## Appendix N. Machine-enforced 500-trial qualification

A 500-or-more-trial invocation now requires a GO manifest at the configured path (default: `results/KATA_MPC_500_RUN_GO.json`). The CI workflow creates this file only after its 10-trial and six-seed replay validation step completes successfully. The manifest contains the 10/10 and 6/6 outcomes, simulation-error counts, emergency fallback counts, source revision, repository-content fingerprint, and GitHub Actions run link.

The repository fingerprint is content-based so that a pull-request merge checkout and the corresponding feature-branch checkout can be compared even when their Git commit identifiers differ. It hashes tracked and untracked repository files while excluding generated files under `results/`, Python bytecode, virtual environments and local test/tool caches. The runner verifies this fingerprint and the manifest's acceptance fields before a 500-trial run. A different source file, test, dependency or workflow invalidates the certificate. The manifest itself can be carried in the diagnostic artifact and placed in `results/` in the qualified Codespaces checkout; it does not need to be committed.

The certificate is an execution gate, not a claim of flight readiness. It only authorises the specified numerical experiment under the qualified model, initial-condition distribution and disturbance assumptions. The active system remains NO-GO until the workflow generates a valid certificate for the exact current repository fingerprint.


## Appendix O. Distinguishing touchdown from terminal state in Monte Carlo results

The simulator's result object preserves the final integrated state in fields historically named landing_x, landing_vx and landing_vy even when the vehicle reaches the simulation time limit above the ground. Those values are not touchdown measurements. The Monte Carlo runner now handles this explicitly: for a completed trial with no y=0 ground crossing, CSV touchdown fields (landing position, touchdown velocities, and landing attitude) are empty, and the final simulated state is stored under terminal_x, terminal_vx, terminal_vy, terminal_theta, terminal_tilt_deg and final_altitude_m. When the vehicle actually crosses y=0, both touchdown and terminal state are retained.

Summary touchdown metrics and touchdown histograms use only rows with landed=1 and report the touchdown sample count. Terminal-state metrics use all completed simulations. The ensemble-average trajectory remains a statistical average of the saved trajectories; the plotted individual touchdown markers include only actual ground crossings. Per-trial console output labels non-landed endpoints as terminal states rather than touchdowns.

Regression tests verify both landed and non-landed row conversion and confirm that a no-touchdown trial contributes no touchdown mean while remaining present in terminal-state statistics. This prevents failed flights from being relabelled as successful contact events or contaminating touchdown accuracy averages.
