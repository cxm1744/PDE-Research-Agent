"""Bounded, model-free discretization studies for 2D research cases."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from pydantic import ValidationError

from .research_case import ResearchSpec, check_delivery, read_field


METHODS = {"grid-fine": "Grid refinement", "time-fine": "Time-step refinement"}


def study_plan(base: ResearchSpec, mode: str) -> dict[str, ResearchSpec]:
    if mode not in {"grid", "time", "both"} or base.ndim != 2:
        raise ValueError("Refinement studies currently support the registered 2D workflow only.")
    plans = {"baseline": base}
    config = base.model_dump()
    overrides = {}
    if mode in {"grid", "both"}:
        nx, ny = base.cell_counts
        grid = {"cells_per_axis": 2 * nx}
        if base.benchmark == "periodic_2d":
            grid["cells_y"] = 2 * ny
        overrides["grid-fine"] = grid
    if mode in {"time", "both"}:
        # Preserve the physical interval between saved snapshots.
        overrides["time-fine"] = {"delta_t": base.delta_t / 2, "write_every": 2 * base.output_interval}
    for key, change in overrides.items():
        try:
            plans[key] = ResearchSpec.model_validate(config | change)
        except ValidationError as error:
            detail = "; ".join(item["msg"] for item in error.errors(include_url=False))
            raise ValueError(f"{METHODS[key]} exceeds the configured experiment limits: {detail}") from None
    return plans


@dataclass(frozen=True)
class FinalField:
    velocity: np.ndarray  # ny x nx x 3 in physical Cartesian order
    volumes: np.ndarray  # ny x nx


def _final_field(run: Path, spec: ResearchSpec) -> FinalField:
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    if result["acceptance"]["status"] != "passed" or ResearchSpec.model_validate(result["specification"]) != spec:
        raise ValueError("The run metadata do not establish a matched, accepted result.")
    nx, ny = spec.cell_counts
    case = run / "case"
    count = nx * ny
    accepted = check_delivery(case, spec.end_time, count, [])
    if accepted["status"] != "passed":
        raise ValueError("The saved fields no longer pass terminal-time verification.")
    centres = read_field(case / "0" / "C", 3, count)[:, :2]
    volume = read_field(case / "0" / "V", 1, count)[:, 0]
    values = read_field(case / accepted["target_directory"] / "U", 3, count)
    widths = np.array(spec.domain_sides) / spec.cell_counts
    slots = centres / widths - 0.5
    indices = np.rint(slots).astype(int)
    if np.any(indices < 0) or np.any(indices >= spec.cell_counts) or not np.allclose(slots, indices, rtol=0, atol=1e-8):
        raise ValueError("Cell centers do not match the declared Cartesian grid.")
    ix, iy = indices.T
    order = np.argsort(iy * nx + ix)
    if not np.array_equal((iy * nx + ix)[order], np.arange(count)):
        raise ValueError("Missing or duplicate cells in the declared Cartesian grid.")
    if np.any(volume <= 0) or not np.allclose(volume, math.prod(widths), rtol=1e-8, atol=0):
        raise ValueError("Native cell volumes do not match the declared mesh.")
    return FinalField(values[order].reshape(ny, nx, 3), volume[order].reshape(ny, nx))


def compare_fields(coarse: FinalField, refined: FinalField) -> dict:
    ny, nx = coarse.volumes.shape
    other_ny, other_nx = refined.volumes.shape
    ry, mod_y = divmod(other_ny, ny)
    rx, mod_x = divmod(other_nx, nx)
    if min(rx, ry) < 1 or mod_x or mod_y:
        raise ValueError("Comparison requires the same grid or an integer nested refinement.")
    components = coarse.velocity.shape[-1]
    if refined.velocity.shape[-1] != components:
        raise ValueError("The compared fields have different numbers of components.")
    weights = refined.volumes.reshape(ny, ry, nx, rx)
    grouped_volumes = weights.sum(axis=(1, 3))
    if not np.allclose(coarse.volumes, grouped_volumes, rtol=1e-8, atol=0):
        raise ValueError("The compared fields do not occupy the same control volumes.")
    expanded = refined.velocity.reshape(ny, ry, nx, rx, components)
    ref = (expanded * weights[..., None]).sum(axis=(1, 3)) / grouped_volumes[..., None]
    abs_l2 = math.sqrt(float(np.sum(coarse.volumes[..., None] * (coarse.velocity - ref)**2)))
    ref_l2 = math.sqrt(float(np.sum(coarse.volumes[..., None] * ref**2)))
    base_energy = 0.5 * float(np.sum(coarse.volumes[..., None] * coarse.velocity**2))
    refined_energy = 0.5 * float(np.sum(refined.volumes[..., None] * refined.velocity**2))
    return {
        "absolute_l2_difference": abs_l2,
        "relative_l2_difference": abs_l2 / ref_l2 if ref_l2 > 1e-15 else None,
        "relative_energy_difference": abs(base_energy - refined_energy) / refined_energy if refined_energy > 1e-30 else None,
        "comparison_method": "volume_average_to_baseline" if (rx, ry) != (1, 1) else "same_cell_centers",
    }


def study_recommendation(comparisons: dict, tolerance: float) -> str:
    if not comparisons:
        return "Inspect failed runs before making a sensitivity claim."
    qualified = {kind: value["relative_l2_difference"] for kind, value in comparisons.items()
                 if value["relative_l2_difference"] is not None}
    if len(qualified) != len(comparisons):
        return "The reference velocity norm is too small for a relative measure. Use the reported absolute L2 difference."
    if max(qualified.values()) <= tolerance:
        return "All tested differences are within the chosen screening threshold. Use a third level before claiming convergence."
    leading = max(qualified, key=qualified.get)
    if len(qualified) == 2 and min(qualified.values()) > .8 * qualified[leading]:
        return "Both changes have comparable observed effects. Test a third level in each direction before allocating more compute."
    tested = "largest" if len(qualified) > 1 else "only tested"
    next_action = "a third grid while holding dt fixed" if leading == "grid-fine" else "a third time step on the same grid"
    return f"The {tested} observed change is {METHODS[leading].lower()}. Prioritize {next_action}."


def _history(run: Path) -> list[dict]:
    with (run / "metrics.csv").open(encoding="ascii", newline="") as stream:
        out = [{"time": float(row["time"]), "energy": float(row["energy"])} for row in csv.DictReader(stream)]
    if not out or not all(math.isfinite(row["time"]) and math.isfinite(row["energy"]) for row in out):
        raise ValueError("Missing finite energy history.")
    return out


def run_study(base: ResearchSpec, out: Path, mode: str, tolerance: float, usage: dict,
              runner: Callable) -> dict:
    from .research_report import write_study_report

    if not math.isfinite(tolerance) or not 0 < tolerance <= 1:
        raise ValueError("Study tolerance must be a relative number in (0, 1].")
    plans = study_plan(base, mode)
    out.mkdir(parents=True, exist_ok=False)
    runs, comparisons, histories = {}, {}, {}
    baseline_field = None
    child_usage = {"mode": "study_member", "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for index, (key, spec) in enumerate(plans.items(), 1):
        run_path = out / key
        record = {"grid": spec.cell_counts, "delta_t": spec.delta_t,
                  "saved_interval": spec.delta_t * spec.output_interval}
        runs[key] = record
        if key != "baseline" and baseline_field is None:
            record.update(status="skipped", reason="The baseline did not provide a verified field.")
            continue
        print(f"[{index}/{len(plans)}] {key}: {spec.cell_counts}, dt={spec.delta_t:g}", flush=True)
        try:
            delivery = runner(spec, run_path, child_usage.copy())
            if delivery["status"] != "passed":
                raise ValueError("; ".join(delivery["errors"]) or "Delivery verification failed.")
            final = _final_field(run_path, spec)
            history = _history(run_path)
            if key == "baseline":
                baseline_field = final
            else:
                comparisons[key] = compare_fields(baseline_field, final)
            histories[key] = history
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            record.update(status="failed", reason=str(error))
            continue
        record.update(status="passed", final_time=delivery["solver_last_time"], report=f"{key}/research_report.pdf")
    complete = all(record["status"] == "passed" for record in runs.values())
    observed = study_recommendation(comparisons, tolerance)
    recommendation = observed if complete else (
        "The requested study is incomplete; inspect failed runs before comparing both sensitivities."
    )
    result = {"status": "complete" if complete else "incomplete", "mode": mode, "tolerance": tolerance,
              "base_specification": base.model_dump(), "runs": runs, "comparisons": comparisons,
              "recommendation": recommendation, "llm": usage,
              "limits": "Pairwise differences are neither exact errors nor a convergence estimate."}
    write_study_report(out, base, result, histories)
    return result
