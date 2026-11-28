# Terminal field accuracy benchmark

Use the `foamagent:research` image, mount a writable output directory at
`/research`, and run `python scripts/benchmark_pde_fields.py --output /research/pde-fields-v1`
with `--network none`, `HF_HUB_OFFLINE=1`, and `FOAMAGENT_OPENFOAM_TARGET=foundation-v10`.
The destination must be fresh. No credentials are needed.

- Gold: seven scalar equations or coefficient combinations, two Taylor–Green
  flows, and a three-dimensional ABC flow. Closed-form velocity or scalar
  values are evaluated independently at the delivered cell centers.
- Challenge: eight nonlinear two-dimensional periodic flows initialized with
  several nonparallel modes, plus two transient lid-driven cavities. There is
  no matched analytic reference in this suite. The periodic comparison uses
  a separate dealiased vorticity solver; the cavity uses finer OpenFOAM runs.
  The latter can share discretization bias with the candidate run.

The scoring rule is the volume-weighted relative L2 error of the terminal
velocity or scalar field. Limits fixed in the manifest are 3% for gold and
8% for challenge. A challenge reference is marked inconclusive before scoring
if either its spatial refinement gap at fixed dt or temporal refinement gap
at fixed mesh exceeds 1%, measured at the same submitted cell centers. These
gaps screen references; they are not certified bounds on the reference error.
Only velocity is graded for fluid cases, and delivery errors are listed
separately. Stable input/output matching is a prerequisite for an error score.

The suite reuses the available geometry families: periodic rectangles or
boxes and square cavities. It varies bounds, initial fields, coefficients and
terminal times, but does not certify support for arbitrary geometry or PDEs.
The gold and challenge cases are curated, not a hidden generalization set.

Results include all attempted cases, score status, reference evidence and
separate local timings. Each scored case stores the submitted configuration,
Agent artifacts and the actual comparison arrays in `terminal_comparison.npz`.
The existing `pde-harness-bench-v1` remains the behavior and retrieval baseline.
