"""Low-token research entrypoint for Foundation OpenFOAM v10."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from services.research_case import (
    ResearchSpec, check_delivery, compute_history, create_case, fine_cavity_difference,
    load_fine_cavity_reference, read_field, write_fields,
)


def _run_utility(argv: list[str], case: Path, log_name: str) -> None:
    with (case / log_name).open('wb') as stream:
        complete = subprocess.run(argv, cwd=case, stdin=subprocess.DEVNULL, stdout=stream,
                                  stderr=subprocess.STDOUT, timeout=90, check=False)
    if complete.returncode:
        raise RuntimeError(f'{argv[0]} exited {complete.returncode}; see case/{log_name}.')


def run_experiment(spec: ResearchSpec, out: Path, usage: dict, fine=None, template: Path | None = None, *, time_scheme: str = "Euler") -> dict:
    from services.research_report import write_report
    from services.research_native_runner import require_foundation_v10, run_native_solver

    if time_scheme not in {"Euler", "backward"} or (template is not None and time_scheme != "Euler"):
        raise ValueError("Unsupported time scheme or template override.")
    require_foundation_v10()
    out.mkdir(parents=True, exist_ok=False)
    case = out / 'case'
    points, rows, evidence, comparison = None, [], {}, None
    delivery = {'status': 'failed', 'requested_time': spec.end_time, 'solver_last_time': None,
                'latest_saved_time': None, 'target_directory': None, 'required_fields': ['U', 'p'],
                'verified_fields': [], 'errors': [], 'solver_passed': False}
    try:
        print('[1/4] Preparing the OpenFOAM case and mesh', flush=True)
        create_case(case, spec, template=template)
        if time_scheme != "Euler":
            schemes = case / "system/fvSchemes"
            text = schemes.read_text(encoding="ascii")
            default = "ddtSchemes { default Euler; }"
            if text.count(default) != 1:
                raise ValueError("Unexpected native time scheme.")
            schemes.write_text(text.replace(default, "ddtSchemes { default backward; }"), encoding="ascii")
        _run_utility(['blockMesh'], case, 'log.blockMesh')
        _run_utility(['postProcess', '-func', 'writeCellCentres', '-time', '0'], case, 'log.centres')
        _run_utility(['postProcess', '-func', 'writeCellVolumes', '-time', '0'], case, 'log.volumes')
        count = math.prod(spec.cell_counts)
        points = read_field(case / '0' / 'C', 3, count)
        weights = read_field(case / '0' / 'V', 1, count)[:, 0]
        if np.any(weights <= 0) or not np.isclose(weights.sum(), math.prod(spec.domain_sides), rtol=1e-8, atol=0.0):
            raise ValueError('Mesh volume does not match the specified domain.')
        write_fields(case, spec, points)
        print('[2/4] Running icoFoam (one attempt)', flush=True)
        errors, evidence = run_native_solver(case, 'icoFoam')
        print('[3/4] Checking requested output time and native fields', flush=True)
        delivery = check_delivery(case, spec.end_time, count, errors)
        if delivery['status'] == 'passed':
            rows = compute_history(case, spec, points, weights)
            if fine is not None:
                velocity = read_field(case / delivery['target_directory'] / 'U', 3, count)
                difference = fine_cavity_difference(fine, spec, points, weights, velocity)
                rows[-1]['relative_fine_grid_difference'] = difference
                comparison = {'run': fine.run_name, 'cells_per_axis': fine.cells_per_axis,
                              'relative_l2_difference': difference}
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        delivery['status'] = 'failed'
        delivery['errors'].append(str(error))
        rows = []
    print('[4/4] Writing local diagnostics, figures and report', flush=True)
    write_report(out, spec, delivery, rows, points, usage, evidence, comparison)
    print(f"Delivery: {delivery['status']}; report: {out / 'research_report.pdf'}", flush=True)
    return delivery


def _record_equation_run(out, original_bytes, audit, cases, finished):
    from services.research_followup import _matching_native_case

    native = {"status": "not_verified", "verified_cases": []}
    try:
        for label, path, spec in cases:
            _matching_native_case(path, spec)
            native["verified_cases"].append(label)
        if finished and native["verified_cases"]:
            native["status"] = "matched"
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        native.update(status="mismatch", reason=str(error))
    (out / "equation_submission.json").write_bytes(original_bytes)
    record = {"original_to_structure": audit, "structure_to_native": native}
    (out / "equation_audit.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Equation audit: {native['status']}; {out / 'equation_audit.json'}")
    return native["status"] == "matched"


def _store_question_artifacts(out, raw, trace):
    (out / "question_source.txt").write_bytes(raw)
    (out / "question_audit.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _prepare_question(args):
    from services.research_question import materialize_draft, parse_question, question_submission, read_review_plan

    raw = args.question_file.read_bytes()
    parsed = parse_question(raw)
    if args.draft_with_model:
        literal, status = question_submission(parsed)
        if literal is not None:
            proposal = {"submission": json.loads(literal), "unresolved": [],
                        "evidence": [{"field": key, "quote": span["quote"]}
                                     for key, spans in parsed.spans.items() for span in spans]}
            usage = {"mode": "rule_draft", "calls": 0, "total_tokens": 0}
        elif parsed.conflicts or not parsed.unresolved:
            print(json.dumps(status, ensure_ascii=False))
            return raw, None, None, 2
        else:
            from services.research_equations import intake_equations
            from services.research_router import propose_question

            if parsed.known.get("equations"):
                _, known, known_trace = intake_equations(json.dumps(parsed.known, ensure_ascii=False))
                if known.diagnostic in {"unsupported_equation_term", "unsupported_diffusivity",
                                         "unsupported_boundary", "unsupported_forcing"}:
                    print(json.dumps(known.summary() | {"source_trace": known_trace, "question_trace": parsed.audit()},
                                     ensure_ascii=False))
                    return raw, None, None, 2
            if args.draft_with_model.exists() or args.draft_with_model.is_symlink():
                raise ValueError("Choose a fresh draft path.")
            proposal, usage = propose_question(parsed.text)
        draft = materialize_draft(parsed, proposal, usage)
        with args.draft_with_model.open("x", encoding="utf-8") as stream:
            json.dump(draft, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"status": draft["status"], "draft": str(args.draft_with_model),
                          "llm": usage, "solver_started": False}, ensure_ascii=False))
        return raw, None, None, 0
    review = read_review_plan(args.review_plan.read_text(encoding="utf-8-sig")) if args.review_plan else None
    submission, trace = question_submission(parsed, review)
    if submission is None:
        print(json.dumps(trace, ensure_ascii=False))
        return raw, None, None, 2
    return raw, submission, trace, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--config', type=Path, help='Validated JSON, with zero model requests')
    input_group.add_argument('--prompt', help='Natural-language research request, at most one model request')
    input_group.add_argument('--prompt-file', type=Path, help='UTF-8 natural-language request')
    input_group.add_argument('--problem-file', type=Path, help='Original physical question as structured JSON')
    input_group.add_argument('--equations-file', type=Path, help='User-written equations and declared conditions as JSON')
    input_group.add_argument('--question-file', type=Path, help='Ground a UTF-8 question in the original text before solving')
    input_group.add_argument('--follow-up', type=Path, help='Reuse an accepted grid-and-time study')
    parser.add_argument('--output', type=Path, help='A fresh output directory')
    from services.research_history import add_study_arguments, configure_study_archive

    add_study_arguments(parser)
    parser.add_argument('--check-only', action='store_true', help='Classify a problem without running a solver')
    parser.add_argument('--candidate-config', type=Path, help='Verify a proposed solver config against --problem-file')
    parser.add_argument('--draft-with-model', type=Path, help='Write a draft to a new file; never launch a solver')
    parser.add_argument('--review-plan', type=Path, help='Plan reviewed against the original question')
    parser.add_argument('--accept-review', action='store_true', help='Confirm this reviewed plan for this exact question')
    parser.add_argument('--original-problem', type=Path, help='Original question for --follow-up if not saved with the study')
    parser.add_argument('--max-extra-runs', type=int, help='Follow-up solve budget: 0, 1 or 2 (default 1)')
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--fine-reference', type=Path, help='Existing accepted finer cavity run directory')
    comparison.add_argument('--study', choices=['grid', 'time', 'both'], help='Run one or two matched 2D refinements')
    parser.add_argument('--study-tolerance', type=float, help='Screening threshold as a fraction (default: 0.01)')
    args = parser.parse_args()
    try:
        finish = configure_study_archive(
            args, can_run=not (args.check_only or args.draft_with_model),
            followup_source=args.follow_up, error_stream=sys.stderr,
        )
        if (args.check_only or args.candidate_config) and not (args.problem_file or args.equations_file or args.question_file):
            raise ValueError('--check-only and --candidate-config require a problem, equations, or question file.')
        if (args.draft_with_model or args.review_plan or args.accept_review) and not args.question_file:
            raise ValueError('Draft and review flags require --question-file.')
        if bool(args.review_plan) != args.accept_review:
            raise ValueError('Execution from a reviewed plan requires --review-plan and --accept-review together.')
        if args.draft_with_model and (args.review_plan or args.output or args.study or args.fine_reference or args.candidate_config):
            raise ValueError('--draft-with-model is a plan-only mode; do not pass execution options.')
        if (args.original_problem is not None or args.max_extra_runs is not None) and not args.follow_up:
            raise ValueError('--original-problem and --max-extra-runs require --follow-up.')
        if args.follow_up and (args.study or args.fine_reference):
            raise ValueError('--follow-up reuses existing evidence; do not combine it with --study or --fine-reference.')
        if args.output is None and not args.check_only and not args.draft_with_model:
            raise ValueError('Provide --output for any run.')
        if args.output is not None and not args.check_only and (args.output.exists() or args.output.is_symlink()):
            raise ValueError('Choose a new output directory; existing results are never overwritten.')
        if args.study_tolerance is not None and not args.study:
            raise ValueError('--study-tolerance requires --study.')
        original = None
        equation_bytes, equation_audit = None, None
        question_raw, question_trace = None, None
        zero_usage = {'mode': 'configuration', 'calls': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        if args.problem_file or args.equations_file or args.question_file or args.follow_up:
            from services.research_problem import intake_problem, numerical_differences, problem_differences

            if args.equations_file or args.question_file:
                from services.research_equations import intake_equations

                if args.question_file:
                    question_raw, equation_bytes, question_trace, draft_code = _prepare_question(args)
                    if draft_code is not None:
                        return draft_code
                else:
                    equation_bytes = args.equations_file.read_bytes()
                original, intake, equation_audit = intake_equations(equation_bytes.decode('utf-8-sig'))
            else:
                original_file = args.problem_file or args.original_problem or args.follow_up / 'original_problem.json'
                original, intake = intake_problem(original_file.read_text(encoding='utf-8-sig'))

            summary = intake.summary()
            if equation_audit is not None:
                if question_trace is not None:
                    equation_audit["question_to_equation"] = question_trace
                summary["source_trace"] = equation_audit
            if intake.status != 'supported':
                print(json.dumps(summary, ensure_ascii=False))
                return 2
            spec, usage = intake.specification, zero_usage
            if equation_audit and equation_audit["interpretation"]["backend"] == "openfoam_periodic_scalar":
                from services.research_openfoam_library import canonical_transport, default_code, run_case
                from services.research_scalar_spec import ScalarPeriodicSpec

                if args.fine_reference:
                    raise ValueError("The scalar backend uses its matched analytic field or a controlled --study.")
                if args.candidate_config:
                    proposed = ScalarPeriodicSpec.model_validate_json(args.candidate_config.read_text(encoding='utf-8-sig'))
                    wanted = spec.model_dump()
                    proposed_values = proposed.model_dump()
                    changes = {name: {"requested": value, "proposed": proposed_values[name]}
                               for name, value in wanted.items() if value != proposed_values[name]}
                    if changes:
                        summary.update(status="needs_information", diagnostic="changes_require_confirmation",
                                       detail="Review the changes; no solver was started.", differences=changes)
                        print(json.dumps(summary, ensure_ascii=False, default=str))
                        return 2
                if args.check_only:
                    print(json.dumps(summary, ensure_ascii=False))
                    return 0
                if args.study:
                    raise ValueError("标量加密请分别提交网格或时间步不同的原题到同一研究档案。")
                config = canonical_transport(spec)
                run_case((question_raw or equation_bytes).decode("utf-8-sig"), config,
                         default_code(config), args.output)
                (args.output / "equation_audit.json").write_text(
                    json.dumps(equation_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                (args.output / "equation_submission.json").write_bytes(equation_bytes)
                if question_raw is not None:
                    _store_question_artifacts(args.output, question_raw, question_trace)
                print(f"OpenFOAM scalar delivery: {args.output / 'research_report.pdf'}")
                return finish(0)
            if args.candidate_config:
                proposed = ResearchSpec.model_validate_json(args.candidate_config.read_text(encoding='utf-8-sig'))
                changes = problem_differences(spec, proposed) | numerical_differences(spec, proposed)
                if changes:
                    summary.update(status='needs_information', diagnostic='changes_require_confirmation',
                                   detail='Review the changes; no solver was started.', differences=changes)
                    print(json.dumps(summary, ensure_ascii=False))
                    return 2
            if args.check_only:
                print(json.dumps(summary, ensure_ascii=False))
                return 0
            if args.follow_up:
                from services.research_followup import FollowupProblemChanged, run_followup

                budget = 1 if args.max_extra_runs is None else args.max_extra_runs
                try:
                    result = run_followup(args.follow_up, args.output, spec, budget, run_experiment)
                except FollowupProblemChanged as error:
                    print(json.dumps({'status': 'needs_information', 'diagnostic': 'changes_require_confirmation',
                                      'detail': str(error), 'differences': error.changes}, ensure_ascii=False))
                    return 2
                (args.output / 'original_problem.json').write_text(original.model_dump_json(indent=2) + '\n', encoding='utf-8')
                print(f"Follow-up: {result['status']}; report: {args.output / 'followup_report.pdf'}")
                return finish(1 if result['status'] == 'incomplete' else 0)
            if equation_audit is not None:
                inferred = equation_audit['interpretation']
                print(f"Source equations matched: velocity {inferred['velocity']}, pressure {inferred['pressure']}, "
                      f"viscosity {spec.viscosity:g}; all terms checked.")
        elif args.config:
            spec = ResearchSpec.model_validate_json(args.config.read_text(encoding='utf-8-sig'))
            usage = zero_usage
        else:
            from services.research_router import resolve_prompt

            prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding='utf-8-sig')
            route, usage = resolve_prompt(prompt)
            if route.status != 'supported':
                print(json.dumps({'status': route.status, 'message': route.message, 'llm': usage}, ensure_ascii=False))
                return 2
            spec = route.specification
        if args.study:
            from services.research_study import run_study, study_plan

            tolerance = 0.01 if args.study_tolerance is None else args.study_tolerance
            result = run_study(spec, args.output, args.study, tolerance, usage, run_experiment)
            if original is not None:
                (args.output / 'original_problem.json').write_text(original.model_dump_json(indent=2) + '\n', encoding='utf-8')
            if equation_audit is not None:
                cases = [(name, args.output / name, candidate) for name, candidate in study_plan(spec, args.study).items()
                         if result['runs'][name]['status'] == 'passed']
                matched = _record_equation_run(args.output, equation_bytes, equation_audit,
                                               cases, result['status'] == 'complete')
                if question_raw is not None:
                    _store_question_artifacts(args.output, question_raw, question_trace)
                if not matched:
                    return 1
            print(f"Study: {result['status']}; report: {args.output / 'study_report.pdf'}")
            return finish(0 if result['status'] == 'complete' else 1)
        fine = load_fine_cavity_reference(args.fine_reference, spec) if args.fine_reference else None
        delivery = run_experiment(spec, args.output, usage, fine)
        finished = delivery['status'] == 'passed'
        if original is not None:
            (args.output / 'original_problem.json').write_text(original.model_dump_json(indent=2) + '\n', encoding='utf-8')
            if equation_audit is not None:
                cases = [('case', args.output, spec)] if finished else []
                matched = _record_equation_run(args.output, equation_bytes, equation_audit, cases, finished)
                if question_raw is not None:
                    _store_question_artifacts(args.output, question_raw, question_trace)
                if not matched:
                    return 1
            elif finished:
                from services.research_followup import _matching_native_case

                _matching_native_case(args.output, spec)
                print("Original problem matches the executed native inputs.")
        return finish(0 if finished else 1)
    except (OSError, ValidationError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f'Research input or run error: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
