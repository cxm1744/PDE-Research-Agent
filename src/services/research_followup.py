"""Use accepted evidence and a local solve budget to choose a follow-up."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from pydantic import ValidationError

from .research_case import ResearchSpec, exact_fields, read_field
from .research_initial import sample_initial
from .research_problem import numerical_differences, problem_differences
from .research_study import FinalField, _final_field, _history, compare_fields, study_plan


LIMITS = {"grid_to_time_ratio": 2.0, "time_fraction": 0.2, "projection_order_spread": 0.3,
          "min_alignment": 0.8, "min_mid_fine_signal_retained": 0.8}


class FollowupProblemChanged(ValueError):
    def __init__(self, changes):
        super().__init__("Original problem and archive differ; no solver was started.")
        self.changes = changes


def _matching_native_case(root: Path, spec: ResearchSpec) -> FinalField:
    """Recheck the archived physical inputs, not just a derived PDF or status."""
    case = root / "case"
    control = (case / "system/controlDict").read_text(encoding="ascii")
    for key, wanted in (("application", "icoFoam"), ("startFrom", "startTime"), ("stopAt", "endTime"),
                        ("startTime", 0), ("endTime", spec.end_time), ("deltaT", spec.delta_t)):
        entry = re.search(rf"(?m)^\s*{key}\s+([^;]+);", control)
        actual = entry[1].strip() if entry else None
        matched = actual == wanted if isinstance(wanted, str) else (
            actual is not None and math.isclose(float(actual), wanted, rel_tol=1e-13, abs_tol=0))
        if not matched:
            raise ValueError(f"{root.name}: native controlDict no longer matches {key}.")
    physics = (case / "constant/physicalProperties").read_text(encoding="ascii")
    viscosity = re.search(r"(?m)^\s*nu\s*\[\s*0\s+2\s+-1\s+0\s+0\s+0\s+0\s*\]\s*([^;]+);", physics)
    if viscosity is None or not math.isclose(float(viscosity[1]), spec.viscosity, rel_tol=1e-13, abs_tol=0):
        raise ValueError(f"{root.name}: native viscosity does not match the problem.")
    if (case / "constant/fvModels").exists() or (case / "system/fvModels").exists():
        raise ValueError(f"{root.name}: an unexpected forcing dictionary is present.")
    for relative in ("0/U", "0/p", "constant/polyMesh/boundary"):
        boundary = (case / relative).read_text(encoding="ascii")
        for name, neighbour in (("xMin", "xMax"), ("xMax", "xMin"), ("yMin", "yMax"), ("yMax", "yMin")):
            entry = re.search(rf"\b{name}\s*\{{([^}}]*)\}}", boundary)
            if not entry or not re.search(r"\btype\s+cyclic\s*;", entry[1]):
                raise ValueError(f"{root.name}: {relative} no longer specifies periodic {name}.")
            if relative.endswith("boundary") and not re.search(rf"\bneighbourPatch\s+{neighbour}\s*;", entry[1]):
                raise ValueError(f"{root.name}: native periodic pair {name}/{neighbour} does not match.")
    count = math.prod(spec.cell_counts)
    centres = read_field(case / "0/C", 3, count)
    actual = read_field(case / "0/U", 3, count)
    wanted = (exact_fields(spec, centres, 0)[0] if spec.has_exact else
              sample_initial(spec.initial_condition, *spec.domain_sides, centres))
    if not np.allclose(actual, wanted, rtol=1e-12, atol=2e-14):
        raise ValueError(f"{root.name}: the written initial velocity differs from the declared problem.")
    return _final_field(root, spec)


def _project(base: FinalField, other: FinalField, method: str) -> np.ndarray:
    ny, nx = base.volumes.shape
    oy, ox = other.volumes.shape
    ry, dy = divmod(oy, ny)
    rx, dx = divmod(ox, nx)
    if dy or dx or min(rx, ry) < 1:
        raise ValueError("Common monitoring requires integer nested Cartesian grids.")
    blocks = other.velocity.reshape(ny, ry, nx, rx, 3)
    volumes = other.volumes.reshape(ny, ry, nx, rx)
    grouped = volumes.sum(axis=(1, 3))
    if not np.allclose(grouped, base.volumes, rtol=1e-8, atol=0):
        raise ValueError("The grids do not cover the same common cells.")
    if method == "volume":
        return (blocks * volumes[..., None]).sum(axis=(1, 3)) / grouped[..., None]
    # At a uniform coarse cell center, separable linear interpolation uses the
    # central 2x2 samples for even refinement ratios (one sample for odd ratios).
    iy, ix = slice((ry-1)//2, ry//2+1), slice((rx-1)//2, rx//2+1)
    return blocks[:, iy, :, ix, :].mean(axis=(1, 3))


def _weighted_norm(values, volumes) -> float:
    return math.sqrt(float(np.sum(volumes[..., None] * values**2)))


def spatial_evidence(coarse: FinalField, middle: FinalField, fine: FinalField) -> dict:
    if any(c != 2*b or b != 2*a for a, b, c in zip(coarse.volumes.shape, middle.volumes.shape, fine.volumes.shape)):
        raise ValueError("Observed order requires three grids with a common factor of two in each direction.")
    probes, reasons = {}, []
    for method in ("volume", "center"):
        uc, um, uf = (_project(coarse, field, method) for field in (coarse, middle, fine))
        a, b = uc - um, um - uf
        first, second = (_weighted_norm(diff, coarse.volumes) for diff in (a, b))
        floor = 1e-10 * max(_weighted_norm(uf, coarse.volumes), 1e-15)
        observed, alignment = None, None
        if first > floor and second > floor:
            observed = math.log(first / second, 2)
            alignment = float(np.sum(coarse.volumes[..., None] * a * b)) / (first * second)
        probes[method] = {"coarse_middle": first, "middle_fine": second,
                          "candidate_order": observed, "alignment": alignment}
        if observed is None or observed <= 0:
            reasons.append(f"{method}: adjacent differences do not establish a decaying signal above the floor.")
        elif alignment < LIMITS["min_alignment"]:
            reasons.append(f"{method}: the adjacent field changes do not have a consistent leading direction.")
    candidates = [probe["candidate_order"] for probe in probes.values()]
    if all(order is not None for order in candidates) and abs(candidates[0] - candidates[1]) > LIMITS["projection_order_spread"]:
        reasons.append("The candidate order changes with the transfer to the common grid.")
    native = _weighted_norm(middle.velocity - _project(middle, fine, "volume"), middle.volumes)
    retained = probes["volume"]["middle_fine"] / native if native > 0 else None
    if retained is None or retained < LIMITS["min_mid_fine_signal_retained"]:
        reasons.append("Restriction to the common grid removes a substantial part of the middle-to-fine signal.")
    return {"screening_passed": not reasons, "probes": probes, "native_middle_fine": native,
            "retained_fraction": retained, "reasons": reasons,
            "candidate_order": candidates[0] if not reasons else None}


def _choose_third(base: ResearchSpec, fine: ResearchSpec) -> tuple[str, ResearchSpec]:
    for label, source, factor in (("finer", fine, 2), ("coarser", base, 0.5)):
        counts = tuple(n * factor for n in source.cell_counts)
        if any(n != int(n) for n in counts):
            continue
        nx, ny = (int(n) for n in counts)
        values = source.model_dump() | {"cells_per_axis": nx}
        if source.benchmark == "periodic_2d":
            values["cells_y"] = ny
        try:
            return label, ResearchSpec.model_validate(values)
        except ValidationError:
            continue
    raise ValueError("No third ratio-two grid fits the current mesh bounds.")


def report_context(source: Path, base: ResearchSpec) -> dict:
    history = _history(source / "baseline")
    energies = [row["energy"] for row in history]
    increases = sum(b > a + 1e-8 * max(energies[0], 1e-30) for a, b in zip(energies, energies[1:]))
    return {"reference_status": "matched_exact_benchmark" if base.has_exact else "no_matching_exact_reference",
            "baseline_energy": {"start": energies[0], "final": energies[-1],
                                "saved_samples": len(energies), "increases_above_tolerance": increases}}


def run_followup(source: Path, out: Path, problem: ResearchSpec, budget: int, runner) -> dict:
    from .research_followup_report import write_followup_report

    if not 0 <= budget <= 2:
        raise ValueError("The follow-up budget must be 0, 1 or 2 extra solves.")
    archived = json.loads((source / "study_results.json").read_text(encoding="utf-8"))
    if archived["status"] != "complete" or archived["mode"] != "both":
        raise ValueError("A complete grid-and-time study is required before a follow-up.")
    base = ResearchSpec.model_validate(archived["base_specification"])
    if not base.periodic or base.ndim != 2:
        raise ValueError("This follow-up currently supports 2D periodic problems.")
    changes = problem_differences(problem, base) | numerical_differences(problem, base)
    if changes:
        raise FollowupProblemChanged(changes)
    plans = study_plan(base, "both")
    fields = {name: _matching_native_case(source / name, spec) for name, spec in plans.items()}
    grid = compare_fields(fields["baseline"], fields["grid-fine"])["relative_l2_difference"]
    time = compare_fields(fields["baseline"], fields["time-fine"])["relative_l2_difference"]
    screening = float(archived["tolerance"])
    if not math.isfinite(screening) or not 0 < screening <= 1:
        raise ValueError("The source screening threshold is invalid.")
    result = {"source": str(source), "requested_problem_verified": True, "base": base.model_dump(),
              "prior": {"grid_difference": grid, "time_difference": time, "screening_threshold": screening},
              "budget": budget, "extra_runs": [], "screening_rules": LIMITS, "llm_calls": 0,
              "observation": None, "observed_order": None,
              "limitations": "Fixed-dt three-grid observation only; not an exact error or a convergence proof.",
              **report_context(source, base)}
    out.mkdir(parents=True, exist_ok=False)
    if grid is None or time is None or grid <= screening or grid < LIMITS["grid_to_time_ratio"] * time:
        result.update(status="stopped", decision="Existing data do not justify a grid-first extra solve.")
    elif budget == 0:
        result.update(status="stopped", decision="Grid-first follow-up is justified, but no extra solve was authorized.")
    else:
        try:
            position, spec = _choose_third(base, plans["grid-fine"])
        except ValueError as error:
            result.update(status="stopped", decision=str(error))
        else:
            result.update(status="observed", decision=f"Use a {position} third grid at fixed dt: grid sensitivity dominates.")
            usage = {"mode": "follow_up", "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

            def execute(name, requested):
                if problem_differences(problem, requested):
                    raise ValueError("Follow-up may not change the declared physical problem.")
                record = {"name": name, "grid": requested.cell_counts, "delta_t": requested.delta_t}
                result["extra_runs"].append(record)
                started = perf_counter()
                print(f"[{len(result['extra_runs'])}/{budget}] {name}: {requested.cell_counts}, dt={requested.delta_t:g}", flush=True)
                try:
                    path = out / name
                    delivery = runner(requested, path, usage.copy())
                    record.update(solver_attempts=int((path / "case/log.icoFoam").is_file()))
                    if delivery["status"] != "passed":
                        raise ValueError("; ".join(delivery["errors"]) or "Delivery verification failed.")
                    saved = _matching_native_case(path, requested)
                    record.update(status="passed")
                    return saved
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                    record.update(status="failed", detail=str(error))
                    return None
                finally:
                    record["elapsed_seconds"] = round(perf_counter() - started, 3)

            third = execute("third-grid", spec)
            if third is None:
                result["status"] = "incomplete"
            else:
                sequence = sorted([(base, fields["baseline"]), (plans["grid-fine"], fields["grid-fine"]),
                                   (spec, third)], key=lambda pair: pair[0].cells_per_axis)
                (coarse_spec, coarse), (middle_spec, middle), (fine_spec, fine) = sequence
                observation = spatial_evidence(coarse, middle, fine)
                result["grid_sequence"] = [entry.cell_counts for entry in (coarse_spec, middle_spec, fine_spec)]
                result["observation"] = observation
                gap = observation["probes"]["volume"]["middle_fine"]
                original_time = _weighted_norm(_project(coarse, fields["baseline"], "volume")
                                               - _project(coarse, fields["time-fine"], "volume"), coarse.volumes)
                ratio = original_time / gap if gap > 0 else None
                result["time_screen"] = {"probe_grid": base.cell_counts, "fraction": ratio}
                if observation["screening_passed"] and ratio is not None and ratio > LIMITS["time_fraction"] and budget > 1:
                    result["time_check_decision"] = "Use the remaining solve on the finest grid with dt halved."
                    try:
                        fine_time = study_plan(fine_spec, "time")["time-fine"]
                    except ValueError as error:
                        result["time_check_decision"] += f" Not runnable: {error}"
                    else:
                        time_field = execute("finest-half-dt", fine_time)
                        if time_field is not None:
                            updated = _weighted_norm(_project(coarse, fine, "volume")
                                                     - _project(coarse, time_field, "volume"), coarse.volumes)
                            ratio = updated / gap
                            result["time_screen"] = {"probe_grid": fine_spec.cell_counts, "fraction": ratio}
                        else:
                            result["status"] = "incomplete"
                if observation["screening_passed"] and ratio is not None and ratio <= LIMITS["time_fraction"]:
                    result["observed_order"] = observation["candidate_order"]
                else:
                    reasons = observation["reasons"].copy()
                    if ratio is None or ratio > LIMITS["time_fraction"]:
                        reasons.append("The available time-step signal is inconclusive or comparable to the spatial signal.")
                    result["withheld_order_reasons"] = reasons
                for probe in observation["probes"].values():
                    probe.pop("candidate_order", None)
                observation.pop("candidate_order", None)
    write_followup_report(out, result)
    return result
