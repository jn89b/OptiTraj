# Optimization API audit

Updated 2026-12-06 UTC. Base revision: `3ce2ac065f53a593f5e0488f3ea12a29cfa81c17`.
Changes are prepared on the `codex/directional-mpc` review branch. This is code inspection and automated
regression testing, not an independent review or a flight qualification.

## Changes and findings

| ID | Severity / practical impact | Correction | Verification |
| --- | --- | --- | --- |
| API-01 | High: `solve(..., p=...)` discarded the explicit vector. Extended parameter formulations could fail on dimensions or solve with unintended parameters. | Pass the complete supplied vector to CasADi; reject incorrect length and nonfinite entries before invoking the solver. The omitted-vector default remains initial + target states. | Passed: captured solver arguments, invalid inputs, and an actual IPOPT problem with a third parameter and a different initial/target pair. |
| API-02 | High: a second `init_optimization()` cleared dynamics and subclass constraints. Rebuilding solver options could remove feasibility requirements. | Retain the existing constraint expression while rebuilding cost, bounds and solver. | Passed: dynamics and custom expression preserved; an actual integrator solve obeys dynamics before and after reinitialization. |
| API-03 | Medium, existing limitation: base `solve()` sizes equality bounds for dynamics only. | Unchanged. Subclasses adding extra or inequality constraints must override solve/bound handling. Constraint retention does not add generic custom-bound support. | Inspection only; not exercised by the directional adapter, which uses dynamics constraints only. |
| API-04 | Performance limitation: each solve initializes constant state/control guesses; the solver option for warm starts does not itself shift the previous solution. | Unchanged; evaluate separately with measured timing and trajectory validity. | Inspection only. |

No objective, aircraft model, horizon, dependency version, or default solver
options changed in this repository. Explicit `p` now overrides the parameter
vector, while `x0` and `u0` still seed the numerical initial guess. Subclasses
must construct additional constraints once, not append duplicates from their
cost function on every initialization.

## Evidence

From this repository, with CasADi and NumPy installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m unittest discover -s tests -p test_optimization_api.py -v
```

Executed in the parent workspace's network-disabled `mide-mpc:dev` container,
Python 3.10.12, CasADi 3.7.2, NumPy 1.26.4, AMD64, IPOPT/MUMPS:

- Original installed API: 5 tests run, **failed** (7 failing assertions/subtests,
  1 error). This intentionally reproduces both defects and absent validation.
- Patched source: **5 tests passed**, no skips, 0.237 seconds on the first run.
- Parent `scripts/check_mpc.sh` now runs these regressions along with the
  directional controller and ROS stack checks.

Raw reproduction logs are in the parent workspace's ignored
`.mide-sitl/mpc/optitraj-api/{before,after}.log`. Integrated build, image identity,
source hashes and timing results are reported in
[`../../docs/mpc-integration.md`](../../docs/mpc-integration.md) when used in the
MIDE Vanguard workspace. This relative link requires that workspace layout.

The parent integration review branch pins this fix. Review it before merging.
Generic constraint bounds were subsequently addressed below; shifted warm starting remains separate work.

## Camera-study constraint API follow-up

API-03 is now addressed by an overridable `constraint_bounds()` method. The
base returns equality bounds sized from the complete `g` vector, instead of
assuming dynamics-only constraints. `solve()` validates matching dimensions,
ordered bounds and absence of NaN before calling IPOPT; one-sided infinity is
allowed. Existing dynamics-only callers retain identical bounds. This supports
the aircraft/target separation inequality in the optional camera study without
copying solver invocation into the adapter. Added real inequality-constrained
integrator coverage and malformed-bound rejection tests. Verification results
will be recorded after the image harness runs; implementation alone is not a pass.

Verification: the camera-study Docker harness ran **7 API tests successfully**, including the real inequality problem and malformed-bound checks. Evidence: parent `.mide-sitl/mpc/camera-health-fixed/tests.log`; CasADi 3.7.2, NumPy 1.26.4, AMD64. The change does not alter solver options, aircraft objective or state/control limits.

## Primal warm-start API (2026-12-06)

API-04 is addressed for callers that supply `initial_guess=(X,U)` to `solve`.
The keyword is optional and validated for exact model/horizon shapes and finite
values before solver invocation. Calls without it retain the previous seed.
A reusable `rollout_initial_guess(state, controls)` helper uses the same RK4
integration as dynamic constraints. It guarantees neither obstacle nor state
bound feasibility. It does not cache solver state or dual multipliers; the
caller owns trajectory selection, acceptance and reset policy.

The directional adapter owns elapsed-time control shifting and accepts only
validated successful trajectories into its cache. No OptiTraj objective,
constraint, tolerance, solver option or dependency changed. This is a missing
initialization capability, not proof of a timing improvement or a solver bug.

Focused network-disabled Docker check: **10 API tests passed**, including exact
seed packing, unchanged default seed, malformed/nonfinite seed rejection,
RK4 rollout and a real seeded IPOPT solve. Parent artifact:
`.mide-sitl/mpc/warm-start-validation/focused.log`. Integrated checks and timing
will be recorded in parent `docs/mpc-warm-start.md` after completion.

Final integration evidence: 10 API + 32 MPC + 123 stack/ROS tests passed (165,
no skips); 36 overlapping CMake checks passed. Installed/source optimization
module hashes match. The direct 120-call matched constant-seed replay timed out
on all calls; rollout and reused-seed variants each succeeded on all 120 calls.
Reused seeds were not faster than fresh rollouts in that single replay. The
adapter still missed 2 deadlines in 30 seconds, so fresh 20 Hz acceptance remains
failed. See parent `docs/mpc-warm-start.md` for commands, limits and raw data.
