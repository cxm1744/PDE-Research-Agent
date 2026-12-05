"""Standalone v2 entrypoints: bounded iteration, retrieval, and sourced case synthesis."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from services.research_case import ResearchSpec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="tool", required=True)
    iteration = sub.add_parser("iterate")
    iteration.add_argument("--config", type=Path, required=True)
    iteration.add_argument("--output", type=Path, required=True)
    iteration.add_argument("--strategy", choices=("model", "rules", "fixed"), default="model")
    iteration.add_argument("--cell-updates", type=int, required=True)
    iteration.add_argument("--model-calls", type=int, help="Optional decision ceiling; defaults to one call per requested round.")
    iteration.add_argument("--rounds", type=int, default=1)
    iteration.add_argument("--tolerance", type=float, default=.0001)
    native = sub.add_parser("native-study", help="Let DeepSeek design each round of a source-locked tutorial study")
    native.add_argument("--tutorial", choices=("R01", "R02", "R03", "R04", "R05"), required=True)
    native.add_argument("--output", type=Path, required=True)
    native.add_argument("--rounds", type=int, default=5)
    native.add_argument("--cell-updates", type=int, required=True)
    native.add_argument("--planning", choices=("evidence", "config-only"), default="evidence",
                        help="Evidence-led planning (default), or direct configuration as a control")
    native.add_argument("--final-time-factor", type=int, help="Optional final time-step reduction factor")
    review = sub.add_parser("review-delivery", help="Review accepted saved terminal fields without solving again")
    review.add_argument("--archive", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    review.add_argument("--allow-earlier-steps", action="store_true",
                        help="Evaluate all accepted rounds, waiving the historical last-step target for this review only")
    search = sub.add_parser("retrieve")
    search.add_argument("--query", required=True)
    search.add_argument("--profile", required=True)
    search.add_argument("--mode", default="hybrid-gated", choices=("dense", "sparse", "hybrid", "hybrid-gated"))
    search.add_argument("--case-library", type=Path)
    search.add_argument("--output", type=Path)
    design = sub.add_parser("design-case")
    design.add_argument("--question", type=Path, required=True)
    design.add_argument("--plan", type=Path, required=True)
    execution = sub.add_parser("execute-case")
    execution.add_argument("--question", type=Path, required=True)
    execution.add_argument("--plan", type=Path, required=True)
    execution.add_argument("--output", type=Path, required=True)
    execution.add_argument("--case-library", type=Path, required=True)
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Research workflow stopped: {error}\n")


def run(args):
    if args.tool == "native-study":
        from services.research_native_study import run_study
        state = run_study(args.tutorial, Path(os.environ["FOAM_TUTORIALS"]).resolve(), args.output,
                          rounds=args.rounds, cell_update_budget=args.cell_updates,
                          final_time_factor=args.final_time_factor, planning=args.planning)
        delivery = state.get("delivery")
        detail = f"; delivery: {delivery['status']} (round {delivery['deliver_round']})" if delivery else ""
        print(f"Native study: {state['status']}{detail}; records: {args.output / 'study.json'}")
        return 0 if state["status"] == "complete" else 2
    if args.tool == "review-delivery":
        from services.research_native_study import replay_delivery
        result = replay_delivery(args.archive, args.output, allow_earlier_steps=args.allow_earlier_steps)
        print(f"Delivery review: {result['status']}; report: {args.output / 'delivery.md'}")
        return 2 if result["status"] == "review_needed" else 0
    if args.tool == "iterate":
        from research_cli import run_experiment
        from services.research_adaptive_agent import run_iteration
        base = ResearchSpec.model_validate_json(args.config.read_bytes())
        strategy = "model-led" if args.strategy == "model" else args.strategy
        result = run_iteration(base, args.output, run_experiment, strategy=strategy, budget=args.cell_updates,
                               model_budget=args.rounds if args.model_calls is None else args.model_calls,
                               rounds=args.rounds, tolerance=args.tolerance)
        print(f"Decision trace: {args.output / 'iteration.json'}")
        return 0 if result["status"] == "passed" else 2
    if args.tool == "retrieve":
        from services.research_hybrid_retrieval import retrieve
        result = retrieve(args.query, args.profile, Path(os.environ["FOAM_TUTORIALS"]), mode=args.mode,
                          library=args.case_library)
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        else:
            print(text)
        return 0
    from services import research_case_synthesis as synthesis
    question = args.question.read_bytes().decode("utf-8")
    if args.tool == "design-case":
        from services.research_hybrid_retrieval import retrieve
        if args.plan.exists() or args.plan.is_symlink():
            raise ValueError("Select a fresh plan output.")
        config = synthesis.foam.source_configuration(question)
        profiles = {"laplacianFoam": ("heat_diffusion", "heat equation diffusion temperature"),
                    "pdeScalarFoam": ("periodic_scalar", "periodic scalar advection diffusion reaction")}
        if config["solver"] not in profiles:
            raise ValueError("This solver is not supported by the complete-case synthesizer.")
        profile, query = profiles[config["solver"]]
        references = retrieve(query, profile, Path(os.environ["FOAM_TUTORIALS"]), mode="hybrid-gated")
        if any(c["applicability"] == "adapter_candidate" for c in references["candidates"]):
            raise ValueError("A reviewed template adapter is available; do not synthesize a duplicate.")
        package = synthesis.design(question, reference=references)
        with args.plan.open("x", encoding="utf-8") as stream:
            json.dump(package, stream, ensure_ascii=False, indent=2)
        return 0
    result = synthesis.execute(question, json.loads(args.plan.read_bytes()), args.output, args.case_library)
    print(f"OpenFOAM delivery: {result['status']}; admitted: {result['registered']}")
    return 0 if result["registered"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
