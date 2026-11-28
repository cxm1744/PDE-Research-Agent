"""Legacy finite-difference reference for regression tests (not a CLI backend)."""

import numpy as np

from .research_scalar_spec import ScalarPeriodicSpec, cell_centres, initial_values


def rhs(spec, field):
    xplus, xminus = np.roll(field, -1, axis=1), np.roll(field, 1, axis=1)
    yplus, yminus = np.roll(field, -1, axis=0), np.roll(field, 1, axis=0)
    dx = (xplus - xminus) / (2 * spec.dx)
    dy = (yplus - yminus) / (2 * spec.dy)
    diff_x, diff_y = spec.diffusion_axes
    dxx = (xplus + xminus - 2 * field) / spec.dx**2
    dyy = (yplus + yminus - 2 * field) / spec.dy**2
    return -spec.drift_x * dx - spec.drift_y * dy + diff_x * dxx + diff_y * dyy + spec.reaction * field


def solve_scalar(spec):
    x, y = cell_centres(spec)
    value = initial_values(spec, x, y)
    snapshots, times = [value.copy()], [0.]
    h = spec.delta_t
    for step in range(1, spec.steps + 1):
        a = rhs(spec, value)
        b = rhs(spec, value + .5*h*a)
        c = rhs(spec, value + .5*h*b)
        d = rhs(spec, value + h*c)
        value += h / 6 * (a + 2*b + 2*c + d)
        if not np.isfinite(value).all():
            raise ValueError(f"The scalar solver produced non-finite values at step {step}.")
        if step % spec.output_interval == 0:
            times.append(step * h)
            snapshots.append(value.copy())
    return x, y, np.array(times), np.stack(snapshots)


def scalar_plans(spec, mode):
    plans = {"baseline": spec}
    config = spec.model_dump()
    if mode in {"grid", "both"}:
        plans["grid-fine"] = ScalarPeriodicSpec.model_validate(config | {"nx": 2*spec.nx, "ny": 2*spec.ny})
    if mode in {"time", "both"}:
        plans["time-fine"] = ScalarPeriodicSpec.model_validate(
            config | {"delta_t": spec.delta_t/2, "write_every": 2*spec.output_interval},
        )
    return plans
