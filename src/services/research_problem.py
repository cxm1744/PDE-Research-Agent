"""Separate the user's declared physical problem from the solver configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .research_case import ResearchSpec
from .research_initial import StreamFunction, VelocityComponents

if TYPE_CHECKING:
    from .research_scalar_spec import ScalarPeriodicSpec


class NamedInitial(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["benchmark"]
    name: str
    amplitude: float = 1.0


class NumericalControls(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    nx: int = 20
    ny: int | None = None
    dt: float = 0.005
    write_every: int = 20


class ProblemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    equation: str | None = None
    dimension: int | None = None
    bounds: list[tuple[float, float]] | None = None
    boundary: str | None = None
    initial: Annotated[StreamFunction | VelocityComponents | NamedInitial, Field(discriminator="kind")] | None = None
    viscosity: float | None = None
    forcing: str | None = None
    final_time: float | None = None
    numerics: NumericalControls = Field(default_factory=NumericalControls)


@dataclass(frozen=True)
class IntakeResult:
    status: str
    diagnostic: str
    detail: str
    specification: ResearchSpec | ScalarPeriodicSpec | None = None

    def summary(self):
        return {"status": self.status, "diagnostic": self.diagnostic, "detail": self.detail,
                "specification": self.specification.model_dump() if self.specification else None}


def _validation_message(error: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, issue['loc'])) or 'problem'}: {issue['msg']}"
                     for issue in error.errors(include_url=False, include_input=False, include_context=False))


def intake_problem(source: str) -> tuple[ProblemRequest | None, IntakeResult]:
    try:
        request = ProblemRequest.model_validate_json(source)
    except ValidationError as error:
        return None, IntakeResult("needs_information", "invalid_input", _validation_message(error))
    return request, resolve_problem(request)


def resolve_problem(request: ProblemRequest) -> IntakeResult:
    for value, supported, label in (
        (request.equation, "incompressible_navier_stokes", "equation"),
        (request.dimension, 2, "dimension"),
        (request.boundary, "periodic", "boundary"),
        (request.forcing, "none", "forcing"),
    ):
        if value is not None and value != supported:
            return IntakeResult("unsupported", f"unsupported_{label}",
                                f"The explicit intake does not support {label}={value!r}.")
    missing = [name for name in ("equation", "dimension", "bounds", "boundary", "initial",
                                "viscosity", "forcing", "final_time") if getattr(request, name) is None]
    if missing:
        return IntakeResult("needs_information", "missing_conditions", "Supply " + ", ".join(missing) + ".")
    if len(request.bounds) != request.dimension or any(hi <= lo for lo, hi in request.bounds):
        return IntakeResult("needs_information", "contradictory_conditions",
                            "Bounds must contain one increasing interval for each stated dimension.")
    if any(lo != 0 for lo, _ in request.bounds):
        return IntakeResult("unsupported", "unsupported_region", "This workflow requires intervals starting at zero.")
    lx, ly = [hi for _, hi in request.bounds]
    control = request.numerics
    values = {"dimension": 2, "length": lx, "viscosity": request.viscosity, "end_time": request.final_time,
              "cells_per_axis": control.nx, "delta_t": control.dt, "write_every": control.write_every}
    if isinstance(request.initial, NamedInitial):
        if request.initial.name != "taylor_green_2d":
            return IntakeResult("unsupported", "unsupported_initial_reference", "The named initial field is not registered.")
        if lx != ly or (control.ny is not None and control.ny != control.nx):
            return IntakeResult("needs_information", "contradictory_conditions",
                                "The registered exact Taylor-Green case requires a square box and equal grid counts.")
        values.update(benchmark="taylor_green_2d", amplitude=request.initial.amplitude)
    else:
        values.update(benchmark="periodic_2d", length_y=ly, cells_y=control.ny, initial_condition=request.initial)
    try:
        spec = ResearchSpec.model_validate(values)
    except ValidationError as error:
        return IntakeResult("needs_information", "contradictory_conditions", _validation_message(error))
    return IntakeResult("supported", "matched", "Mapped without changing the declared physical problem.", spec)


def _physical_fingerprint(spec: ResearchSpec) -> dict:
    if spec.initial_condition:
        initial = spec.initial_condition.model_dump()
        # Whitespace is not a change to the expression. Be conservative about
        # other rewrites unless equivalence has actually been established.
        initial = {key: "".join(value.split()) for key, value in initial.items()}
    else:
        initial = {"kind": "benchmark", "name": spec.benchmark, "amplitude": spec.amplitude}
    return {"equation": spec.equation, "dimension": spec.ndim, "bounds": [[0, side] for side in spec.domain_sides],
            "boundary": "periodic" if spec.periodic else "cavity_walls",
            "initial": initial, "viscosity": spec.viscosity, "final_time": spec.end_time}


def problem_differences(original: ResearchSpec, proposed: ResearchSpec) -> dict:
    left, right = _physical_fingerprint(original), _physical_fingerprint(proposed)
    return {key: {"requested": left[key], "proposed": right[key]}
            for key in left if left[key] != right[key]}


def numerical_differences(original: ResearchSpec, proposed: ResearchSpec) -> dict:
    pairs = {"grid": (original.cell_counts, proposed.cell_counts),
             "delta_t": (original.delta_t, proposed.delta_t),
             "save_interval": (original.output_interval, proposed.output_interval)}
    return {key: {"requested": a, "proposed": b} for key, (a, b) in pairs.items() if a != b}
