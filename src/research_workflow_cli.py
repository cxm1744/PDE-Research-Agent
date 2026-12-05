"""Internal stages for the single-command, isolated Docker study workflow."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import shutil
from time import perf_counter

from services import research_openfoam_library as foam
from services.research_case import ResearchSpec
from services.research_history import _native, append_run, prepare_study_run, study_parent
from services.research_tutorial_execution import build_spec, execute_verified
from services.research_tutorial_plan import TutorialPlan, explicit_abc_input


def save(path: Path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def config_from(question):
    try:
        config = foam.source_configuration(question)
    except ValueError:
        return None
    if config["solver"] not in {"laplacianFoam", "pdeScalarFoam"}:
        raise ValueError("Unified workflow currently supports verified heat, periodic scalar, 2D periodic flows and the 3D ABC benchmark.")
    return config


def scalar_cost(config):
    p = config.get("problem") or config["specification"]
    return p["nx"] * p["ny"] * round(p.get("end", p.get("end_time")) / p.get("dt", p.get("delta_t")))


def estimated_cost(config, spec):
    return scalar_cost(config) if config else prod(spec.cell_counts) * spec.steps


def allowed_archive(study, family):
    manifest = study / "study.json"
    if manifest.is_file() and json.loads(manifest.read_bytes())["equation_key"] != family:
        raise ValueError("This question belongs to a different equation family; choose a new study folder.")


def scalar_family(config):
    return "heat_2d" if config["solver"] == "laplacianFoam" else _native(config["specification"])[0]


def checked_tutorial_spec(plan: TutorialPlan, question: str) -> ResearchSpec:
    if plan.unresolved or plan.route not in {"periodic", "abc"}:
        raise ValueError("This workflow supports the reviewed 2D periodic route and the 3D ABC benchmark.")
    if plan.route == "abc":
        expected = explicit_abc_input(question)
        if expected is None or plan.abc is None:
            raise ValueError("The original source must explicitly define the unforced periodic ABC benchmark.")
        actual = plan.abc
        if expected.numerics.write_every is None:
            actual = actual.model_copy(update={"numerics": actual.numerics.model_copy(update={"write_every": None})})
        if actual != expected:
            raise ValueError("The ABC plan changes an explicitly supplied condition.")
    spec, _ = build_spec(plan)
    expected_dim = 3 if plan.route == "abc" else 2
    if not isinstance(spec, ResearchSpec) or not spec.periodic or spec.ndim != expected_dim:
        raise ValueError("Unsupported tutorial specification.")
    return spec


def prepare_plan(question, state_path, state, library, root):
    from research_tutorial_cli import draft_tutorial_plan
    from services.research_case_synthesis import design
    from services.research_hybrid_retrieval import retrieve

    config = config_from(question)
    if config:
        profile, query = (("heat_diffusion", "heat diffusion temperature")
                          if config["solver"] == "laplacianFoam" else
                          ("periodic_scalar", "periodic scalar advection diffusion reaction"))
        if estimated_cost(config, None) > state["budget"]:
            raise ValueError("The requested first solve exceeds the cell-update budget.")
        references = retrieve(query, profile, root, mode="hybrid-gated", library=library)
        prior = foam.lookup(library, config)
        state["route"] = "synthesized_case"
        state["plan"] = design(question, reference=references, verified_previous=prior)
    else:
        package = draft_tutorial_plan(question, state["source_sha256"], root, retrieval="hybrid")
        plan = TutorialPlan.model_validate(package["plan"])
        reference = package["reference"]
        if plan.unresolved or plan.route not in {"periodic", "abc"} or package.get("openfoam_plan") or (
            reference.get("relation") != "reference_settings" or reference.get("solver") != "icoFoam"
        ):
            state.update(status="blocked", plan=package)
            save(state_path, state)
            raise ValueError("No reviewed executable route preserves the current question.")
        try:
            spec = checked_tutorial_spec(plan, question)
        except ValueError as error:
            state.update(status="blocked", plan=package, error=str(error))
            save(state_path, state)
            raise
        if estimated_cost(None, spec) > state["budget"]:
            raise ValueError("The requested first solve exceeds the cell-update budget.")
        state.update(route="tutorial", dimension=spec.ndim, plan=package, status="review_required")
        save(state_path, state)
        return
    state["status"] = "ready"
    save(state_path, state)


def workflow(args):
    from services.research_case_synthesis import execute
    study = args.study.resolve()
    ticket = args.ticket.resolve()
    if ticket.parent != study / ".workflow":
        raise ValueError("Invalid workflow ticket directory.")
    raw = (ticket / "question.txt").read_bytes()
    question = raw.decode("utf-8")
    digest = sha256(raw).hexdigest()
    state_path = ticket / "workflow.json"
    library = study / "openfoam-cases"
    start = perf_counter()
    if args.phase == "check":
        if state_path.exists() or not 1 <= args.cell_updates <= 100_000_000:
            raise ValueError("Use a new ticket and a valid budget of cell updates.")
        parent = study_parent(study)
        state = {"status": "needs_design", "policy": "deepseek_design", "source_sha256": digest, "budget": args.cell_updates,
                 "parent": parent["id"] if parent else None}
        config = config_from(question)
        if config:
            allowed_archive(study, scalar_family(config))
            if estimated_cost(config, None) > args.cell_updates:
                raise ValueError("The requested first solve exceeds the cell-update budget.")
        save(state_path, state)
        return 0

    state = json.loads(state_path.read_bytes())
    if state["source_sha256"] != digest:
        raise ValueError("The stored workflow question was modified.")
    root = Path(os.environ["FOAM_TUTORIALS"])
    if args.phase == "plan" and state["status"] == "needs_design":
        prepare_plan(question, state_path, state, library, root)
        return 0
    if args.phase == "continue":
        return continue_study(args, ticket, study, state, state_path)
    if args.phase != "apply" or (state["status"] != "ready" and not (
        state["status"] == "review_required" and args.accept_tutorial
    )):
        raise ValueError("This workflow is not ready to execute or still requires tutorial review.")

    config = config_from(question)
    route = state["route"]
    if route not in {"tutorial", "synthesized_case"}:
        raise ValueError("This saved task bypassed DeepSeek design. Submit the original question as a new task.")
    spec = None
    if route == "tutorial":
        if state["plan"]["source_sha256"] != digest:
            raise ValueError("Tutorial plan does not belong to the original question.")
        plan = TutorialPlan.model_validate(state["plan"]["plan"])
        if config is not None:
            raise ValueError("The verified scalar source cannot use a fluid tutorial.")
        spec = checked_tutorial_spec(plan, question)
        allowed_archive(study, f"incompressible_{spec.ndim}d")
    elif config is None:
        raise ValueError("The original source no longer yields the verified scalar configuration.")
    else:
        allowed_archive(study, scalar_family(config))
    cost = estimated_cost(config, spec)
    if cost > state["budget"]:
        raise ValueError("The checked solver configuration exceeds the cell-update budget.")
    output, parent = prepare_study_run(study, state["parent"])
    if parent != state["parent"]:
        raise ValueError("The study changed during planning; restart from the current parent.")
    state.update(status="running", initial_cell_updates=cost, pending=output.name)
    save(state_path, state)
    try:
        if route == "synthesized_case":
            # A previous run can inform a new plan, but never overrides it.
            # The exact-key archive is immutable; a new run is still recorded separately.
            admission_library = library if foam.lookup(library, config) is None else None
            result = execute(question, state["plan"], output, admission_library)
        else:
            # This stage is offline; use the reviewed, recorded candidate and recheck native files.
            result = execute_verified(plan, state["plan"]["reference"], root, question, output)
        if result["status"] not in {"passed", "delivered"}:
            raise ValueError("OpenFOAM did not deliver an accepted terminal field.")
        report = append_run(study, output, parent=parent, adopt=True, initial=parent is None)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        state.update(status="execution_failed", error=str(error))
        save(state_path, state)
        raise
    manifest = json.loads((study / "study.json").read_bytes())
    entry = next(r for r in manifest["runs"] if Path(r["path"]).name == report.parent.name)
    state.update(status="completed", archived_run=entry["id"], report=str(report.relative_to(study)),
                 execution_seconds=perf_counter() - start)
    save(state_path, state)
    print(f"研究完成：{entry['id']}，累计报告 {state['report']}")
    return 0


def continue_study(args, ticket, study, state, state_path):
    from research_cli import run_experiment
    from services.research_adaptive_agent import run_iteration

    if state["status"] != "completed":
        raise ValueError("Follow-up requires a completed workflow.")
    if state["route"] != "tutorial":
        raise ValueError("Model-guided continuation currently supports only 2D periodic flow; submit a revised scalar question.")
    parent = study_parent(study, state["archived_run"])
    original = json.loads((study / parent["path"] / parent["result_file"]).read_bytes())
    spec = ResearchSpec.model_validate(original["specification"])
    if spec.ndim != 2 or not spec.periodic:
        raise ValueError("Automatic continuation currently supports only the 2D periodic flow route.")
    remaining = state["budget"] - state["initial_cell_updates"]
    if remaining < estimated_cost(None, spec):
        raise ValueError("Remaining budget cannot cover the diagnostic baseline.")
    trace_root = ticket / "iteration"
    result = run_iteration(spec, trace_root, run_experiment, strategy="model-led",
                           budget=remaining, model_budget=args.rounds, rounds=args.rounds, tolerance=1e-4)
    state["continuation"] = {"trace": "iteration/iteration.json", "status": result["status"],
                             "actual_cell_updates": result["used_cell_updates"],
                             "model_attempts": result["model_attempts"]}
    if result["status"] == "passed":
        previous = parent["id"]
        archived = []
        for decision in result["rounds"]:
            selected = decision.get("selected")
            if selected is None:
                continue
            chosen, prior = prepare_study_run(study, previous)
            shutil.copytree(trace_root / selected, chosen)
            shutil.copyfile(ticket / "question.txt", chosen / "question_source.txt")
            save(chosen / "decision.json", decision)
            shutil.copyfile(trace_root / "iteration.json", chosen / "iteration.json")
            report = append_run(study, chosen, parent=prior, adopt=True,
                                note=f"DeepSeek 第 {decision['round']} 轮续算；与前一轮对照。")
            current = json.loads((report.parent / "manifest.json").read_bytes())["runs"][-1]["id"]
            state["report"] = str(report.relative_to(study))
            archived.append(current)
            previous = current
        state["continuation"]["archived_runs"] = archived
    save(state_path, state)
    return 0 if result["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "plan", "apply", "continue"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--ticket", type=Path, required=True)
    parser.add_argument("--cell-updates", type=int, default=0)
    parser.add_argument("--accept-tutorial", action="store_true")
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        return workflow(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Workflow stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
