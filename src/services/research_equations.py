"""Source-traced parsing of a bounded vector PDE notation."""

from __future__ import annotations

import ast
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import json
import re
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from .research_initial import StreamFunction, VelocityComponents
from .research_problem import IntakeResult, NamedInitial, ProblemRequest, _validation_message, resolve_problem
from .research_scalar_spec import ScalarInitial, ScalarPeriodicSpec


class EquationSubmission(ProblemRequest):
    # The equation family and viscosity are derived from user-written equations.
    equation: Literal[None] = None
    equations: list[str] = Field(min_length=1, max_length=6)
    parameters: dict[str, Decimal] = Field(default_factory=dict, max_length=24)
    initial: Annotated[StreamFunction | VelocityComponents | NamedInitial | ScalarInitial,
                       Field(discriminator="kind")] | None = None


_ARITY = {"dt": 1, "advect": 2, "grad": 1, "lap": 1, "div": 1, "dx": 1, "dy": 1,
          "dxx": 1, "dyy": 1, "value": 1}
_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,19}\Z", re.ASCII)
_NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?\Z", re.ASCII)


class _Issue(ValueError):
    def __init__(self, status: str, diagnostic: str, detail: str, source=None):
        super().__init__(detail)
        self.status, self.diagnostic, self.source = status, diagnostic, source


def _unsupported(detail, source):
    return _Issue("unsupported", "unsupported_equation_term", detail, source)


def _parse_side(text: str, equation: int, side: str):
    text = text.strip()
    if not text or len(text) > 420:
        raise _Issue("needs_information", "invalid_equation_syntax", "Use a nonempty, bounded equation on each side.",
                     {"equation": equation, "side": side})
    try:
        node = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise _Issue("needs_information", "invalid_equation_syntax",
                     "Use operator calls and explicit arithmetic in the documented notation.",
                     {"equation": equation, "side": side, "text": text}) from error
    if sum(1 for _ in ast.walk(node)) > 100:
        raise _unsupported("This side exceeds the local equation verifier's complexity limit.",
                           {"equation": equation, "side": side, "text": text})
    # Preflight all calls before resolving coefficients. Unknown or nested
    # operators are refused even if they are multiplied by a literal zero.
    for item in ast.walk(node):
        if not isinstance(item, ast.Call):
            continue
        name = item.func.id if isinstance(item.func, ast.Name) else ""
        source = {"equation": equation, "side": side, "text": ast.get_source_segment(text, item)}
        if name not in _ARITY:
            raise _unsupported(f"Unsupported operator {name or '<expression>'}.", source)
        if (item.keywords or len(item.args) != _ARITY[name] or
                any(not isinstance(arg, ast.Name) or not _IDENTIFIER.fullmatch(arg.id) for arg in item.args)):
            raise _unsupported(f"{name} accepts field names only; composed derivatives are not supported.", source)
    return text, node.body


def _terms(node, sign=1):
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        yield from _terms(node.left, sign)
        yield from _terms(node.right, sign if isinstance(node.op, ast.Add) else -sign)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        yield from _terms(node.operand, sign if isinstance(node.op, ast.UAdd) else -sign)
    else:
        yield sign, node


def _factor(node, parameters, source, side_text):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        literal = ast.get_source_segment(side_text, node)
        match = _NUMBER.fullmatch(literal) if literal and len(literal) <= 48 else None
        if not match or abs(int(match[1] or 0)) > 64:
            raise _unsupported("Use bounded decimal coefficients.", source)
        value = Fraction(literal)
        if abs(value) > 10**12:
            raise _unsupported("A numeric coefficient is outside the supported range.", source)
        return value, None, set()
    if isinstance(node, ast.Name):
        if node.id not in parameters:
            raise _Issue("needs_information", "missing_parameter",
                         f"Supply a numeric value for coefficient {node.id!r}.", source | {"parameter": node.id})
        return Fraction(parameters[node.id]), None, {node.id}
    if isinstance(node, ast.Call):
        return Fraction(1), (node.func.id, *(arg.id for arg in node.args)), set()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        factor, operator, used = _factor(node.operand, parameters, source, side_text)
        return (factor if isinstance(node.op, ast.UAdd) else -factor), operator, used
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        a, op_a, used_a = _factor(node.left, parameters, source, side_text)
        b, op_b, used_b = _factor(node.right, parameters, source, side_text)
        if op_a and op_b or isinstance(node.op, ast.Div) and op_b:
            raise _unsupported("Products or quotients of differential terms are not supported.", source)
        if isinstance(node.op, ast.Div) and b == 0:
            raise _Issue("needs_information", "contradictory_conditions", "Division by a zero coefficient.", source)
        value = a * b if isinstance(node.op, ast.Mult) else a / b
        if abs(value) > 10**12:
            raise _unsupported("An evaluated coefficient is outside the finite range.", source)
        return value, op_a or op_b, used_a | used_b
    raise _unsupported("Use scalar multiples and sums of supported differential terms.", source)


def _parse_group(req: EquationSubmission, audit: dict):
    if any(not _IDENTIFIER.fullmatch(key) or not value.is_finite() or abs(value) > 10**12
           or len(value.as_tuple().digits) > 48 or abs(value.as_tuple().exponent) > 80
           for key, value in req.parameters.items()):
        raise _Issue("needs_information", "invalid_input", "Use short parameter names and bounded numeric values.")
    equations = []
    parsed = []
    for number, equation in enumerate(req.equations, 1):
        if equation.count("=") != 1:
            raise _Issue("needs_information", "invalid_equation_syntax", "Each equation needs exactly one equals sign.",
                         {"equation": number, "text": equation})
        left, right = equation.split("=")
        parsed.append((_parse_side(left, number, "left"), _parse_side(right, number, "right")))
    for number, sides in enumerate(parsed, 1):
        balance = defaultdict(Fraction)
        operators_seen = set()
        for name, (text, side), direction in zip(("left", "right"), sides, (1, -1)):
            for sign, term in _terms(side, direction):
                source = {"equation": number, "side": name, "text": ast.get_source_segment(text, term)}
                if not any(isinstance(node, ast.Call) for node in ast.walk(term)):
                    if any(isinstance(node, ast.Name) for node in ast.walk(term)):
                        raise _unsupported("A standalone source or body-force term is not supported.", source)
                coeff, operator, used = _factor(term, req.parameters, source, text)
                if operator is None and coeff != 0:
                    raise _unsupported("A nonzero standalone source or body-force term is not supported.", source)
                if operator:
                    operators_seen.add(operator)
                    balance[operator] += sign * coeff
                audit["terms"].append(source | {"operator": list(operator) if operator else None,
                                                "signed_coefficient": str(sign * coeff),
                                                "parameters": sorted(used)})
        equations.append(({key: value for key, value in balance.items() if value}, operators_seen))
    return equations


def _match_vector(req: EquationSubmission, audit: dict, equations):
    momentum = [item for item in equations if any(key[0] == "dt" for key in item[0])]
    if len(equations) != 2 or len(momentum) != 1:
        raise _Issue("unsupported", "unsupported_equation_group",
                     "The backend requires one velocity momentum equation and one incompressibility equation.")
    coefficients, seen = momentum[0]
    temporal = [term for term in coefficients if term[0] == "dt"]
    pressure_gradient = [term for term in coefficients if term[0] == "grad"]
    if len(temporal) != 1 or len(pressure_gradient) != 1:
        raise _Issue("unsupported", "unsupported_coupling", "Expected one time-evolving velocity and one pressure gradient.")
    velocity, pressure = temporal[0][1], pressure_gradient[0][1]
    if {velocity, pressure} & req.parameters.keys():
        raise _Issue("needs_information", "contradictory_conditions",
                     "Field names cannot also be declared as scalar coefficients.")
    transport, lap = ("advect", velocity, velocity), ("lap", velocity)
    expected = {temporal[0], pressure_gradient[0], transport, lap}
    other = next(item for item in equations if item is not momentum[0])
    continuity = {("div", velocity)}
    if (pressure == velocity or set(coefficients) != expected or seen != expected or
            set(other[0]) != continuity or other[1] != continuity):
        raise _Issue("unsupported", "unsupported_coupling",
                     "All momentum terms and div(velocity)=0 must couple the same velocity to one distinct pressure field.")
    scale = coefficients[temporal[0]]
    if coefficients[transport] != scale or coefficients[pressure_gradient[0]] != scale:
        raise _Issue("unsupported", "unsupported_coefficients",
                     "After normalizing the time derivative, advection and the kinematic pressure gradient need coefficient +1.")
    nu = -coefficients[lap] / scale
    if not Fraction("1e-8") <= nu <= 10:
        raise _Issue("unsupported", "unsupported_viscosity",
                     "The normalized diffusion term must give positive viscosity in the supported range [1e-8, 10].")
    value = float(nu)
    if req.viscosity is not None and Fraction(str(req.viscosity)) != nu:
        raise _Issue("needs_information", "contradictory_conditions",
                     "The separate viscosity value disagrees with the coefficient in the original equation.")
    if req.forcing not in (None, "none"):
        raise _Issue("unsupported", "unsupported_forcing", "The separate forcing declaration is not supported.")
    audit["interpretation"] = {
        "backend": "foundation_openfoam_v10_icofoam",
        "family": "incompressible_navier_stokes", "velocity": velocity, "pressure": pressure,
        "normalized_viscosity": str(nu),
        "normalized_momentum_terms": [
            {"operator": list(term), "coefficient": str(coefficient / scale)}
            for term, coefficient in sorted(coefficients.items())
        ],
        "normalized_constraint": {"operator": ["div", velocity], "coefficient": "1"},
        "viscosity_sources": [term for term in audit["terms"] if term["operator"] == list(lap)],
        "forcing": {"value": "none", "basis": "Every term was checked; no standalone source or extra operator was accepted."},
        "native_fields": {velocity: "U", pressure: "p"},
    }
    return value


def _match_scalar(req: EquationSubmission, audit: dict, equations) -> ScalarPeriodicSpec:
    if len(equations) != 1:
        raise _Issue("unsupported", "unsupported_equation_group", "The scalar backend requires one evolution equation.")
    coefficients, seen = equations[0]
    temporal = [op for op in coefficients if op[0] == "dt"]
    if len(temporal) != 1:
        raise _Issue("unsupported", "unsupported_equation_group", "The scalar backend requires one nonzero time derivative.")
    field = temporal[0][1]
    if seen - {(op, field) for op in ("dt", "dx", "dy", "lap", "dxx", "dyy", "value")}:
        raise _Issue("unsupported", "unsupported_coupling", "All scalar terms must operate on the same single field.")
    if field in req.parameters:
        raise _Issue("needs_information", "contradictory_conditions", "A field name is also declared as a parameter.")
    scale = coefficients[temporal[0]]
    normalized = {op: coefficients.get((op, field), Fraction()) / scale
                  for op in ("dx", "dy", "lap", "dxx", "dyy", "value")}
    effective = {axis: -(normalized["lap"] + normalized[op]) for axis, op in (("x", "dxx"), ("y", "dyy"))}
    if any(value < 0 for value in effective.values()):
        raise _Issue("unsupported", "unsupported_diffusivity",
                     "Each net directional diffusivity must be nonnegative after combining lap and directional terms.")
    numerical = [normalized["dx"], normalized["dy"], normalized["value"], *effective.values()]
    if any(abs(value) > 100 or (value and float(value) == 0) for value in numerical):
        raise _Issue("unsupported", "unsupported_coefficients", "Normalized coefficients exceed the representable backend range.")
    for value, expected, key in ((req.dimension, 2, "dimension"), (req.boundary, "periodic", "boundary"),
                                 (req.forcing, "none", "forcing")):
        if value is not None and value != expected:
            raise _Issue("unsupported", f"unsupported_{key}", f"The scalar backend does not support {key}={value!r}.")
    missing = [field_key for field_key in ("dimension", "bounds", "boundary", "initial", "final_time")
               if getattr(req, field_key) is None]
    if missing:
        raise _Issue("needs_information", "missing_conditions", "Supply " + ", ".join(missing) + ".")
    if len(req.bounds) != 2 or any(hi <= lo for lo, hi in req.bounds):
        raise _Issue("needs_information", "contradictory_conditions", "Give two increasing rectangular intervals.")
    if any(lo != 0 for lo, _ in req.bounds):
        raise _Issue("unsupported", "unsupported_region", "Use a periodic rectangle starting at the origin.")
    if not isinstance(req.initial, ScalarInitial) or req.viscosity is not None:
        raise _Issue("needs_information", "contradictory_conditions",
                     "Supply scalar initial data and put diffusivity in the equation rather than the viscosity field.")
    lx, ly = (hi for _, hi in req.bounds)
    audit["interpretation"] = {
        "backend": "openfoam_periodic_scalar", "family": "linear_constant_coefficient_scalar_evolution", "field": field,
        "normalized_terms": {key: str(value) for key, value in normalized.items()},
        "effective_diffusivity": {axis: str(value) for axis, value in effective.items()},
        "forcing": {"value": "none", "basis": "Every term was checked; no standalone source or extra operator was accepted."},
        "native_fields": {field: "field"},
        "capabilities_checked": ["one scalar field", "constant coefficients", "2D periodic rectangle",
                                 "nonnegative net diffusivity in each direction", "finite periodic Fourier initial data"],
    }
    n = req.numerics
    directional = (("dxx", field) in seen or ("dyy", field) in seen)
    try:
        return ScalarPeriodicSpec(
            field=field, length_x=lx, length_y=ly, nx=n.nx, ny=n.ny if n.ny is not None else n.nx,
            drift_x=float(normalized["dx"]), drift_y=float(normalized["dy"]),
            diffusivity=0.0 if directional else float(effective["x"]),
            diffusivity_x=float(effective["x"]) if directional else None,
            diffusivity_y=float(effective["y"]) if directional else None,
            reaction=float(-normalized["value"]),
            initial=req.initial, end_time=req.final_time, delta_t=n.dt, write_every=n.write_every,
        )
    except ValidationError as error:
        raise _Issue("needs_information", "contradictory_conditions", _validation_message(error)) from None


def _selected_group(equations):
    """Select a candidate from coupled operators, then validate its whole contract."""
    operations = {term[0] for _, seen in equations for term in seen}
    if operations & {"advect", "grad", "div"}:
        return "vector"
    return "scalar"


def intake_equations(source: str) -> tuple[ProblemRequest | None, IntakeResult, dict]:
    audit = {"version": 1, "terms": [], "stage": "original_to_structure"}

    def unique_keys(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"Duplicate field {key!r} in the original submission.")
            obj[key] = value
        return obj

    try:
        req = EquationSubmission.model_validate(json.loads(source, parse_float=Decimal, object_pairs_hook=unique_keys))
    except ValidationError as error:
        return None, IntakeResult("needs_information", "invalid_input", _validation_message(error)), audit
    except (ValueError, RecursionError) as error:
        return None, IntakeResult("needs_information", "invalid_input", str(error)), audit
    audit["original_equations"] = req.equations
    audit["declared_parameters"] = {k: str(v) for k, v in req.parameters.items()}
    raw = req.model_dump(exclude={"equations", "parameters"})
    audit["declared_conditions"] = {name: raw[name] for name in ("dimension", "bounds", "boundary", "initial", "final_time")}
    try:
        equations = _parse_group(req, audit)
        if _selected_group(equations) == "scalar":
            scalar = _match_scalar(req, audit, equations)
            return req, IntakeResult("supported", "matched", "Selected the periodic scalar finite-difference backend.", scalar), audit
        nu = _match_vector(req, audit, equations)
        if isinstance(req.initial, ScalarInitial):
            raise _Issue("needs_information", "contradictory_conditions", "Supply velocity initial data for the vector equation.")
    except _Issue as issue:
        if issue.source:
            audit["blocked_source"] = issue.source
        return None, IntakeResult(issue.status, issue.diagnostic, str(issue)), audit
    # Only the recognized full equation group supplies these fields. Other
    # physical data are retained as declared, and missing data still block.
    problem = ProblemRequest.model_validate(raw | {"equation": "incompressible_navier_stokes",
                                                    "viscosity": nu, "forcing": "none"})
    intake = resolve_problem(problem)
    return problem, intake, audit
