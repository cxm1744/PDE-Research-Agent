# Low-token research workflow

第一次读代码，可先看[中文源码阅读指南](research-code-guide-zh.md)，从一条请求追踪读题、
检索、求解分流与累计报告。

This entrypoint uses the same Foundation OpenFOAM v10 native runner as the
general workflow. It covers three fixed, unforced incompressible Navier-Stokes
families: a two-dimensional periodic Taylor-Green vortex, a two-dimensional
lid-driven cavity initially at rest, and three-dimensional periodic ABC
Beltrami flow with equal coefficients. The analytic benchmarks vary size,
amplitude, viscosity and numerical controls while keeping matched references.
It also accepts custom initial fields for unforced, doubly periodic 2D
incompressible flow on rectangles starting at the origin.

Build the small extension from an installed local Foundation v10 image:

```bash
docker build -f docker/Dockerfile.research -t foamagent:research .
```

Create an output directory on the host and bind it as `/research`. With no
network and no model credentials, run one of the three configurations in
`examples/research/`:

```powershell
$resultRoot = (New-Item -ItemType Directory -Force research-runs).FullName
docker run --rm --pull=never --network none --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_cli.py --config examples/research/taylor_green.json --output /research/taylor-first
```

For a custom case use `examples/research/custom_rectangle.json`. Set
`length` (Lx), `length_y` (Ly), `cells_per_axis` (nx), `cells_y` (ny),
viscosity, end time, and an `initial_condition`. Choose
`{"kind":"streamfunction","psi":"..."}` for velocity (psi_y, -psi_x), or
`{"kind":"velocity","u":"...","v":"..."}` for two velocity components.
Use only x, y, Lx, Ly, pi, arithmetic, and sin/cos of affine integer Fourier
phases. Multiplication must be explicit. The local verifier rejects
nonperiodic data, nonzero or unverified divergence, and syntax outside the
supported grammar. Start pressure is zero as a numerical guess; no analytic
error is claimed for a custom case. Other PDEs, forced problems, and arbitrary
boundaries or coordinate origins remain outside this workflow.

The alternative `--prompt` or `--prompt-file` path uses the configured DeepSeek
provider to return one JSON plan. Pass `--env-file .env` and omit `--network none`
for that path. A supported plan is validated again before launch. An incomplete
or unsupported request stops before the solver and prints the reason. There is
no automatic model retry, solver retry, or new simulation to generate advice.

Each run needs a new output directory. `case/` retains the OpenFOAM inputs,
logs, mesh and fields. `results.json` records acceptance and the model usage
reported by DeepSeek; `metrics.csv` records measurements at saved times. On
accepted runs, the Markdown and rendered PDF reports include the diagnostic
figures and cite the benchmark and grid verification references. A failed
delivery does not publish a plot as the requested final field.

The runner matches the last solver time and verifies both `U` and `p` at the
requested output time. It adjusts the write interval to a divisor of the total
step count, without changing the terminal time. Energy uses the native cell
volumes, with 2D interpreted per unit depth; the velocity error is a weighted
comparison of point values at the same cell centers. The cavity has no matched
exact solution in this release. Its cited Ghia reference is for steady flow,
not a ground truth for this transient run.

For a numerical cavity comparison, first run `examples/research/cavity_fine.json`
into `/research/cavity-fine`. Run `examples/research/cavity.json` with
`--fine-reference /research/cavity-fine` and a fresh output directory. Both runs
can use `--network none`. The reference must have matching physical parameters,
final time and time step, and an integer grid refinement ratio. Fine velocities
are volume averaged into coarse cells before the weighted L2 difference is
computed. Two grids provide a comparison, not a convergence estimate.

To run a controlled refinement study, use  `--study grid` or `--study time`
for one additional solve, or `--study both` for a total of three solves.
The grid trial doubles both cell counts at fixed time step; the time trial
halves the time step at fixed grid and preserves the physical write interval.
Other physical and numerical settings remain fixed. The CLI rejects plans
that exceed the built-in mesh, time-step or output limits.

```powershell
docker run --rm --pull=never --network none --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_cli.py --config examples/research/custom_rectangle.json --study both --output /research/custom-study
```

The study writes a rendered PDF, Markdown, a comparison plot and
`study_results.json`. The selected `--study-tolerance` (default `0.01`,
or 1%) is a screening threshold for the measured terminal velocity
difference. It is not a certification of accuracy. Child runs do not call
a model; natural-language input, if used, is parsed once before the study.

For explicit problem intake, use `--problem-file`. This interface distinguishes
matched, incomplete/contradictory, and unsupported requests before any solve.
`--check-only` prints its decision without needing `--output`. To validate a
proposed solver configuration, also pass `--candidate-config`: changes to
physical data or explicitly chosen numerical controls are listed and the run
stops. A user must supply a corrected or revised problem and configuration
before running. The guarantee concerns the declared structured problem; the
older direct `--prompt` route still uses model extraction and is not an
independent check of an arbitrary natural-language statement.

Use `--equations-file` to submit equations without a benchmark or equation-family name.
The first supported notation is a sum of scalar multiples of `dt(w)`,
`advect(w,w)`, `grad(q)`, `lap(w)` and `div(w)`, with an equals sign in each
equation. Names may vary; terms may appear on either side. See
`equations_rearranged.json` for the complete periodic rectangular problem.
Viscosity must be an explicit numeric coefficient or a defined parameter in the
equation. Unsupported derivatives, force terms, unmatched fields, and unknown
conditions prevent launch. No model is used to classify this notation.

The first gate writes an operator/source trace: equation number, side, raw term,
coefficient sign and referenced parameter names. The second gate independently
checks the actual solver, region, periodic patches, initial velocity, viscosity
and terminal time. Inspect `equation_submission.json` and `equation_audit.json`
alongside the normal report. `--check-only` prints the decision without
creating a run, and `--candidate-config` checks a proposed config before launch.
This is a bounded notation and backend match, not a general algebraic equivalence checker.

The same equation input routes a supported 2D periodic scalar equation to
`pdeScalarFoam`, a finite-volume solver built using OpenFOAM v10 and `wmake`.
It accepts constant coefficients on `dt(s)`, `dx(s)`, `dy(s)`, `lap(s)`
and `value(s)`.
Full matching includes a single field, forward (nonnegative) diffusivity,
a periodic rectangle, a bounded stable step and resolvable finite Fourier
initial data (`{"kind":"scalar","value":"..."}`). The scalar solver
does not require an equation name or a per-equation template. See
`equations_scalar_transport.json` and `equations_scalar_drift_growth.json`.
The scalar case writes verified snapshots in `fields.npz`, plots
its own field, and compares against analytic Fourier-mode evolution of the
original initial data. To refine a scalar case, submit separate configurations
with changed grids or steps to the same research archive.

The old finite-difference artifacts and replay scripts are historical. Use
`scripts/benchmark_openfoam_only.py` for current execution benchmarks.

`--question-file` accepts UTF-8 natural-language lines in the supported Chinese
phrasing shown in `examples/research/question_directional_diffusion.txt`. The
rule route requires a source span for every nonblank line and preserves the
original text in `question_source.txt`. Unrecognized lines block launch.
`--draft-with-model PATH` explicitly enables at most one DeepSeek extraction
when rules cannot ground the whole input; it only writes a draft. To run a
reviewed draft, pass `--review-plan PATH --accept-review` with the same question
file and a fresh `--output`. The review is bound to the exact source and cannot
alter already-grounded equations or parameters. The older `--prompt` route is
still available; use `--question-file` for source auditing.

The scalar matcher now accepts `dxx(s)` and `dyy(s)` individually or together
with `lap(s)`. It checks each *net* directional diffusivity after combining all
terms. The native diffusion tensor and the Fourier reference both use the
same effective directional coefficients.

The optional tutorial-assisted route is `python src/research_tutorial_cli.py
--question /research/problem.txt --draft /research/plan.json`. It uses one
model request for intake and the original local FAISS index for retrieval.
It makes at most one additional request for an algorithm fallback when no
existing execution path applies. After reviewing the executable plan
against the exact same question, execute with `--confirmed-plan
/research/plan.json --output /research/new-result` instead of `--draft`.
Only adapters with explicit input contracts run. For `icoFoam` the tutorial
supplies `fvSchemes` and `fvSolution`; mesh and physical inputs are built from
the confirmed problem. A closed two-phase box adapter also verifies the
water cells written by `setFields`. Finding a reference is not a claim that
its entire physical setup was compatible with the problem.

If a retrieved tutorial has no verified adapter, the same draft command can
generate OpenFOAM discretization code for a supported scalar equation.
Heat diffusion uses `laplacianFoam`. Constant-coefficient periodic scalar
transport uses a checked C++ equation in the OpenFOAM extension
`pdeScalarFoam`. The runtime creates the physical input files from independently
checked source conditions and restricts the generated code to verified forms.

If the bounded recipe cannot represent the original question, DeepSeek can
still design a method from the exact question. The Chinese advisory JSON
covers mesh, spatial discretization, initial and boundary conditions, time
integration, coupling, gaps and verification. A local audit checks its source
quotes; it does not verify the mathematics. Advisory designs cannot run with
`--confirmed-plan`. Use `--algorithm-design /research/design.json` instead
of `--draft` for one direct design request with no tutorial search or solve.

Use `--question /research/problem.txt --auto-run --case-library /research/openfoam-cases
--output /research/new-run` for verified native fallback execution. A new scalar
case is admitted to the library only after reaching the requested time and
passing an independent analytic comparison at 3% relative L2 error. Files are
hashed, and the entire supported physical and numerical configuration must
match. On a hit, model calls and tutorial retrieval are bypassed; any extension
is built using the current OpenFOAM environment. The installed OpenFOAM
tutorials are not modified. Other unsupported problems produce an advisory
design without a solve; there is no Python PDE fallback at either research CLI.

Eval suite `benchmarks/research/openfoam_only_v3.json` and
`python scripts/benchmark_openfoam_only.py --output NEW_DIRECTORY` exercise
the current route with 20 new complete problems. Analytic errors, independent
spectral references, same-method refinements and unsupported paths are reported
separately. Python is used in evaluation only as a reference or data processor.

For a persistent equation study, pass `--study-dir /research/my-study` instead
of `--output` to either research CLI. Use the same directory when changing
parameters. The study records each run, the exact changed settings, and the
cumulative Chinese PDF with full originals appended. Its `study.json` points
to the latest version. Original solver directories and older revisions stay
under `runs/` and `revisions/`.

For a new question following the prior report, add `--follow-recommendation`
and optionally `--study-parent R001` to choose an older parent; otherwise the
latest archived run is used. The source recommendation and the actual setting
changes are both recorded. Native `--follow-up` automatically links to the
exact archived grid/time study that it uses. Its source must already be in the
archive. For an existing result, run `python src/research_history_cli.py
--study-dir /research/my-study --add-run /research/old-result`. With
`--show` instead of `--add-run`, the command prints the latest PDF path.
No model calls are made to archive or merge reports. Different equation
families are kept in separate archives. Curves are overlaid only when the
region, initial and boundary conditions and diagnostic quantity match.

Five advisory benchmark designs have been mapped to explicit reviewed inputs in
`benchmarks/research/reviewed_design_flows.json`. Reproduce the local runs with
`python scripts/run_reviewed_flow_designs.py --designs PATH_TO_DESIGN_BUNDLE --output NEW_DIRECTORY`.
The command checks the exact question hashes and uses local solver code, not
model text as executable instructions. It writes terminal fields, histories,
comparison data and a Chinese PDF. Two cases use analytic references; the
remaining three report a same-method refinement comparison. This command
does not automatically turn an arbitrary advisory draft into a solver.

For a broader offline baseline, run `scripts/benchmark_research_agent.py`
in `foamagent:research` with the local corpus, `--network none`,
`-e FOAMAGENT_OPENFOAM_TARGET=foundation-v10` and a new `--output` directory
under the bound `/research` path. The frozen v1 cases are in
`benchmarks/research/v1.json`. The benchmark checks independent analytic
formulas, original-to-runtime fidelity, correct pre-launch refusals, simulated
human review, and local solve budgets. A separate track measures exact
tutorial-plus-solver matches in the initial raw FAISS retrieval. It is a small
regression baseline, not an LLM extraction score or retrieval improvement claim.

The four acceptance templates under `examples/research/` are `intake_exact.json`,
`periodic_problem.json` (use a numerical study for reference), `intake_missing.json`,
and `intake_unsupported.json`. Heat is intentionally unsupported at this stage
so routing can be tested independently of the future heat solver.

For a budgeted follow-up, make the complete `--study both` run visible below
`/research`, then use:

```powershell
docker run --rm --pull=never --network none --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_cli.py --follow-up /research/custom-study --original-problem examples/research/periodic_problem.json --max-extra-runs 1 --output /research/custom-followup
```

If the original study was run with `--problem-file`, the follow-up can use its
saved `original_problem.json`. It rechecks the native boundary patches, initial
velocity, viscosity, solver and declared time against the original problem and
archive. `--max-extra-runs 0` records a decision without an extra solve. The
follow-up chooses a third ratio-two grid only if the earlier evidence supports
grid-first investigation. It reports adjacent velocity differences in the same
coarse-cell space and withholds an observed order when projection, direction,
or time-step checks do not support it. Budget 2 permits a finer-grid time-step
probe only when the spatial checks passed and the earlier time-step signal is
large enough. All added solves are local; the report includes per-run wall
time, grid size and solver attempts separately from any model usage.
