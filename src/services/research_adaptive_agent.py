"""Bounded experiment planner. Model output selects registered tools, never commands."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from .research_case import ResearchSpec
from .research_problem import problem_differences
from .research_study import _final_field, compare_fields

Action = Literal["grid", "time", "scheme", "stop"]


class ExperimentPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Action
    evidence: list[Literal["grid", "time", "cost", "diagnostics"]] = Field(max_length=3)
    rationale: str = Field(min_length=1, max_length=500)


@dataclass(frozen=True)
class Candidate:
    spec: ResearchSpec
    scheme: str

    @property
    def cost(self) -> int:
        return math.prod(self.spec.cell_counts) * self.spec.steps


class SolveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    name: str = Field(pattern=r"^(baseline|round-[1-4]-(probe-)?(grid|time|scheme))$")
    item: Candidate


class CompareArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    left: object
    right: object


class RecordArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolRegistry:
    """Bind typed arguments to local handlers, with a timing and status receipt."""

    def __init__(self, events):
        self.events = events
        self.handlers = {}

    def register(self, name, schema, handler):
        if name in self.handlers:
            raise ValueError("Duplicate experiment tool.")
        self.handlers[name] = schema, handler

    def invoke(self, name, /, **kwargs):
        schema, handler = self.handlers[name]
        args = schema.model_validate(kwargs)
        event = {"tool": name, "run": kwargs.get("name"), "status": "failed"}
        if name != "record":
            self.events.append(event)
        tick = perf_counter()
        try:
            result = handler(**{k: getattr(args, k) for k in kwargs})
            event["status"] = "failed" if name == "solve" and result[1] is None else "passed"
            return result
        finally:
            event["seconds"] = perf_counter() - tick


def candidate(base: Candidate, action: str) -> Candidate:
    spec = base.spec
    values = spec.model_dump()
    if action == "grid":
        nx, ny = spec.cell_counts
        values["cells_per_axis"] = 2 * nx
        if spec.benchmark == "periodic_2d":
            values["cells_y"] = 2 * ny
    elif action == "time":
        values.update(delta_t=spec.delta_t / 2, write_every=2 * spec.output_interval)
    elif action == "scheme" and base.scheme == "Euler":
        return Candidate(spec, "backward")
    else:
        raise ValueError("Unsupported or already applied action.")
    derived = ResearchSpec.model_validate(values)
    if problem_differences(spec, derived):
        raise ValueError("The proposal changed the original physical problem.")
    return Candidate(derived, base.scheme)


def decide(gaps: dict, choices: dict, tolerance: float, strategy: str, model_left: int):
    """Return policy reason, local fallback and whether one LLM request is useful."""
    if not choices:
        return "no_feasible_action", "stop", False
    if strategy == "model-led":
        return ("deepseek_design", "stop", True) if model_left else ("no_decision_allowance", "stop", False)
    if strategy == "fixed":
        return "fixed_time_baseline", "time" if "time" in choices else "stop", False
    if any(gaps.get(k) is None for k in ("grid", "time")):
        return "insufficient_independent_probes", "stop", False
    grid, time = (gaps[k] for k in ("grid", "time"))
    if max(grid, time) <= tolerance:
        return "tested_sensitivities_below_threshold", "stop", False
    ordered = sorted(("grid", "time"), key=gaps.__getitem__, reverse=True)
    fallback = next((name for name in ordered if name in choices), "stop")
    if grid >= 2 * time or time >= 2 * grid:
        return "one_sensitivity_dominates", fallback, False
    if strategy == "model" and model_left and len(choices) >= 2:
        return "comparable_signals_multiple_feasible_actions", fallback, True
    return "deterministic_fallback", fallback, False


def run_iteration(base: ResearchSpec, out: Path, runner, *, strategy: str, budget: int,
                  model_budget: int, rounds: int, tolerance: float, call_model=None) -> dict:
    if base.ndim != 2 or not base.periodic or not 0 < tolerance < 1:
        raise ValueError("This workflow supports 2D periodic flow and a tolerance between 0 and 1.")
    if strategy not in {"fixed", "rules", "model", "model-led"} or not 1 <= rounds <= 4 or not 0 <= model_budget <= 4:
        raise ValueError("Invalid strategy or decision allowance.")
    if strategy == "model-led" and model_budget < rounds:
        raise ValueError("Model-led design needs a decision allowance for every requested round.")
    current = Candidate(base, "Euler")
    if not current.cost <= budget <= 100_000_000:
        raise ValueError("Budget must cover the initial solve and not exceed 100 million cell updates.")
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    observations, decisions, events = [], [], []
    registry = ToolRegistry(events)
    remaining, attempts = budget, 0
    cache = {}
    source = base.model_dump(mode="json")

    def record():
        report = {"strategy": strategy, "original": source, "budget_cell_updates": budget,
                  "used_cell_updates": budget - remaining, "model_attempts": attempts,
                  "rounds": decisions, "runs": observations, "tool_events": events, "final_run": selected,
                  "elapsed_seconds": perf_counter() - start,
                  "reference_access": "none; only trial diagnostics",
                  "status": ("failed" if not selected else "incomplete" if any(
                      "failed_run" in d or "decision_error" in d for d in decisions)
                             else "passed")}
        (out / "iteration.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                            encoding="utf-8")
        return report

    def solve(name, item):
        nonlocal remaining
        key = item.spec.model_dump_json(), item.scheme
        if key in cache:
            return cache[key]
        if item.cost > remaining or problem_differences(base, item.spec):
            raise ValueError("Action exceeds the budget or changes the physical problem.")
        remaining -= item.cost
        row = {"tool": "solve", "id": name, "configuration": item.spec.model_dump(mode="json"),
               "scheme": item.scheme, "cell_updates": item.cost}
        observations.append(row)
        tick = perf_counter()
        path = out / name
        result = None
        try:
            delivery = runner(item.spec, path, {"mode": "adaptive_tool", "calls": 0, "total_tokens": 0},
                              time_scheme=item.scheme)
            if delivery["status"] != "passed":
                raise ValueError("Native solver did not deliver a verified terminal field.")
            result = _final_field(path, item.spec)
            log = (path / "case/log.icoFoam").read_text(encoding="utf-8", errors="replace")
            values = [float(x) for x in re.findall(r"Courant Number mean:\s*[\d.eE+-]+\s+max:\s*([\d.eE+-]+)", log)]
            co = max(values, default=None)
            row["max_courant"] = co
            if co is None or not math.isfinite(co) or co > 1:
                raise ValueError("The observed Courant diagnostic is missing or exceeds the screening limit.")
            pressure_residuals = re.findall(r"Solving for p, Initial residual = ([\d.eE+-]+)", log)
            continuity = re.findall(r"continuity errors.*?cumulative = ([\d.eE+-]+)", log)
            summary = json.loads((path / "results.json").read_text(encoding="utf-8"))
            metrics = summary.get("final_metrics") or {}
            row["diagnostics"] = {
                "last_pressure_initial_residual": float(pressure_residuals[-1]) if pressure_residuals else None,
                "last_cumulative_continuity": float(continuity[-1]) if continuity else None,
                "final_energy": metrics.get("energy"),
            }
            row["status"] = "passed"
            cache[key] = row, result
            return row, result
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            row.update(status="failed", reason=str(exc))
            return row, None
        finally:
            row["seconds"] = perf_counter() - tick

    registry.register("solve", SolveArgs, solve)
    registry.register("compare", CompareArgs, lambda left, right: compare_fields(left, right))
    registry.register("record", RecordArgs, record)
    selected = None
    row, field = registry.invoke("solve", name="baseline", item=current)
    if field is None:
        return registry.invoke("record")
    selected = row["id"]
    for j in range(1, rounds + 1):
        options, gaps = {}, {}
        for action in ("grid", "time", "scheme"):
            try:
                options[action] = candidate(current, action)
            except ValueError:
                continue
        evidence = {}
        if strategy != "fixed":
            for action in ("grid", "time"):
                if action not in options or options[action].cost > remaining:
                    continue
                trial, compared = registry.invoke("solve", name=f"round-{j}-probe-{action}", item=options[action])
                if compared is not None:
                    gap = registry.invoke("compare", left=field, right=compared)["relative_l2_difference"]
                    gaps[action] = gap
                    evidence[action] = {"relative_terminal_difference": gap, "seconds": trial["seconds"],
                                        "max_courant": trial["max_courant"], "run": trial["id"],
                                        "diagnostics": trial["diagnostics"]}
                else:
                    options.pop(action)
        options = {k: v for k, v in options.items()
                   if v.cost <= remaining or (v.spec.model_dump_json(), v.scheme) in cache}
        reason, action, consult = decide(gaps, options, tolerance, strategy, model_budget - attempts)
        entry = {"round": j, "parent": selected, "trigger": reason, "evidence": evidence,
                 "remaining_cell_updates": remaining, "fallback": action, "model_called": consult}
        decisions.append(entry)
        if consult:
            attempts += 1
            if call_model is None:
                from .research_router import _call_json as call_model
            task = {"original": source, "current": current.spec.model_dump(mode="json"),
                    "current_scheme": current.scheme, "probes": evidence,
                    "diagnostics": next(run["diagnostics"] for run in observations if run["id"] == selected),
                    "previous_actions": [d["action"] for d in decisions[:-1]],
                    "candidate_costs": {k: (0 if (v.spec.model_dump_json(), v.scheme) in cache else v.cost)
                                        for k, v in options.items()},
                    "remaining_cell_updates": remaining}
            try:
                raw, usage = call_model(json.dumps(task), "Select one available action or stop. Cite only available "
                                        "probe, current diagnostics or cost evidence. If diagnostics are insufficient, identify "
                                        "what a proposed experiment would test or choose stop. Field differences "
                                        "are sensitivity measurements, not true errors. "
                                        "Never change the problem. Return JSON.", ExperimentPlan.model_json_schema(), 280)
                entry["usage"] = usage
                plan = ExperimentPlan.model_validate_json(raw)
                if (plan.action != "stop" and plan.action not in options) or not plan.evidence or any(
                    key not in {*evidence, "cost", "diagnostics"} for key in plan.evidence
                ):
                    raise ValueError("Model action or cited evidence is unavailable.")
                entry["proposal"] = plan.model_dump()
                action = plan.action
            except (RuntimeError, ValueError, KeyError) as exc:
                if strategy == "model-led":
                    entry["decision_error"] = str(exc)
                else:
                    entry["fallback_reason"] = str(exc)
        entry["action"] = action
        if action == "stop":
            entry["tools"] = ["record"]
            registry.invoke("record")
            break
        entry["tools"] = ["solve", "compare", "record"]
        next_row, next_field = registry.invoke("solve", name=f"round-{j}-{action}", item=options[action])
        if next_field is None:
            entry["failed_run"] = next_row["id"]
            registry.invoke("record")
            break
        next_gap = registry.invoke("compare", left=field, right=next_field)["relative_l2_difference"]
        current, field, selected = options[action], next_field, next_row["id"]
        entry.update(selected=selected, compared_terminal_difference=next_gap)
        registry.invoke("record")
    return registry.invoke("record")
