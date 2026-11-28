"""Offline executable benchmark: equation workflows, guardrails and retrieval."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Benchmark:
    def __init__(self, data, out):
        self.data, self.out = data, out
        self.fixtures = {p["id"]: p for p in data["positive"]}
        self.rows = []
        out.mkdir(parents=True, exist_ok=False)
        for part in ("inputs", "runs", "logs"):
            (out / part).mkdir()

    def run_case(self, name, category, execute):
        print(f"[{len(self.rows)+1}] {category}: {name}", flush=True)
        start = perf_counter()
        row = {"id": name, "category": category}
        try:
            row.update(execute() or {})
            row["status"] = "passed"
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            row.update(status="failed", reason=str(exc))
        row["elapsed_seconds"] = round(perf_counter() - start, 4)
        self.rows.append(row)

    def input_file(self, name, format_name, payload):
        path = self.out / "inputs" / (name + (".txt" if format_name == "question" else ".json"))
        if format_name == "question":
            path.write_text(payload, encoding="utf-8")
        else:
            save(path, payload)
        return path

    def invoke(self, name, *flags):
        dest = self.out / "runs" / name
        args = [sys.executable, str(ROOT / "src/research_cli.py"), *map(str, flags), "--output", str(dest)]
        # An offline benchmark never passes credentials to its solver children.
        environment = {key: val for key, val in os.environ.items()
                       if key not in {"DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}}
        actual = subprocess.run(args, cwd=ROOT, env=environment, capture_output=True,
                                text=True, encoding="utf-8", timeout=150)
        (self.out / "logs" / f"{name}.stdout.txt").write_text(actual.stdout, encoding="utf-8")
        (self.out / "logs" / f"{name}.stderr.txt").write_text(actual.stderr, encoding="utf-8")
        return actual, dest

    def validate_positive(self, fixture, name, path, *extra):
        mode, expect = fixture["format"], fixture["expect"]
        flag = "--question-file" if mode == "question" else "--equations-file"
        flags = (flag, path, *extra)
        if fixture.get("study"):
            flags += ("--study", fixture["study"], "--study-tolerance", ".005")
        actual, dest = self.invoke(name, *flags)
        require(actual.returncode == 0, "The supported problem did not complete.")
        proof = load(dest/"equation_audit.json")
        require(proof["structure_to_native"]["status"] == "matched", "The runtime config did not match.")
        interpretation = proof["original_to_structure"]["interpretation"]
        require(interpretation["backend"] == expect["backend"], "Incorrect backend.")
        original_name = "question_source.txt" if mode == "question" else "equation_submission.json"
        require((dest / original_name).read_bytes() == path.read_bytes(), "Original submission was not preserved.")
        finals = {}
        if "oracle" in expect:
            payload = load(dest / "results.json")
            with np.load(dest / "baseline/fields.npz", allow_pickle=False) as actual_fields:
                x, y = actual_fields["x"], actual_fields["y"]
                time, field = float(actual_fields["time"][-1]), actual_fields["field"][-1]
            require(payload["acceptance"]["status"] == "passed" and
                    payload["acceptance"]["verified_fields"] == [expect["field"]] and
                    math.isclose(time, expect["time"], rel_tol=0, abs_tol=1e-13),
                    "Scalar terminal delivery did not match.")
            require(payload["reference"]["matched"], "Missing analytic reference.")
            finals = _oracle(expect["oracle"], x, y, time, field, payload["final_metrics"])
            require((dest/"scalar_field.png").is_file() and (dest/"scalar_diagnostics.png").is_file(),
                    "Scalar plots not produced.")
        else:
            payload = load(dest / "study_results.json")
            baseline = load(dest / "baseline/results.json")
            require(interpretation["native_fields"] == {expect["velocity"]: "U", expect["pressure"]: "p"} and
                    payload["status"] == "complete" and baseline["acceptance"]["verified_fields"] == ["U", "p"] and
                    math.isclose(baseline["acceptance"]["solver_last_time"], expect["time"], rel_tol=0, abs_tol=1e-13),
                    "OpenFOAM delivery or aliases did not match.")
            require(baseline["final_metrics"]["relative_l2_error"] is None and
                    set(payload["comparisons"]) == {"grid-fine", "time-fine"},
                    "Reference-free vector run was mislabelled or lost its numerical comparisons.")
            finals = {"reference_type": "numerical_comparison"}
        report = "study_report.pdf" if fixture.get("study") and "oracle" not in expect else "research_report.pdf"
        require((dest / report).is_file(), "The report was not produced.")
        require(payload["llm"]["calls"] == 0, "Unexpected model call in the offline benchmark.")
        return {"backend": expect["backend"], "model_calls": payload["llm"]["calls"]} | finals

    def positive(self, fixture):
        path = self.input_file(fixture["id"], fixture["format"], fixture["input"])
        return self.validate_positive(fixture, fixture["id"], path)

    def reject(self, name, format_name, source, diagnostic=None, extra=(), error_text=None):
        flag = "--question-file" if format_name == "question" else "--equations-file"
        raw, dest = self.invoke(name, flag, source, *extra)
        require(raw.returncode == 2 and not dest.exists() and "Running Allrun" not in raw.stdout,
                "Rejected input should neither create a run nor start a solver.")
        if error_text is not None:
            require(error_text in raw.stderr, "Wrong pre-launch refusal.")
        else:
            response = json.loads(raw.stdout)
            require(response["diagnostic"] == diagnostic and response["status"] in {"needs_information", "unsupported"},
                    "Refusal reason differs from the expected diagnosis.")
        return {"expected_diagnostic": diagnostic or error_text, "started_solver": False, "model_calls": 0}

    def negative(self, case):
        fixture = self.fixtures[case["base"]]
        payload = deepcopy(fixture["input"])
        if fixture["format"] == "question":
            if "replace" in case:
                left, right = case["replace"]
                require(payload.count(left) == 1, "Ambiguous benchmark text mutation.")
                payload = payload.replace(left, right)
            payload += case.get("append", "")
        else:
            for change in case["edits"]:
                *parents, key = change["path"].split(".")
                item = payload
                for parent in parents:
                    item = item[parent]
                if change.get("delete"):
                    del item[key]
                else:
                    item[key] = change["value"]
        path = self.input_file(case["id"], fixture["format"], payload)
        return self.reject(case["id"], fixture["format"], path, case["expected"])

    def review_context(self):
        from services.research_question import parse_question

        case = self.fixtures["question_y_only_diffusion"]
        phrase = "算到 t=0.16。"
        require(case["input"].count(phrase) == 1, "Unclear review benchmark fixture.")
        body = case["input"].replace(phrase, "请把 0.16 秒作为最后一帧。")
        question = self.input_file("review_source", "question", body)
        parsed = parse_question(question.read_bytes())
        require(len(parsed.unresolved) == 1 and "final_time" not in parsed.known, "The input did not exercise review.")
        review = self.out / "inputs/review_plan.json"
        save(review, {"version": 1, "source_sha256": parsed.sha256,
                      "submission": parsed.known | {"final_time": .16}, "evidence": [],
                      "status": "test_fixture_simulating_human_review"})
        return case, question, review

    def controls(self):
        case, question, review = self.review_context()
        self.run_case("confirmed_review_executes", "review", lambda:
                      self.validate_positive(case, "confirmed_review_executes", question,
                                             "--review-plan", review, "--accept-review"))
        self.run_case("unconfirmed_review", "review", lambda:
                      self.reject("unconfirmed_review", "question", question, extra=("--review-plan", review),
                                  error_text="require"))
        changed = load(review)
        changed["submission"]["parameters"]["d"] = .025
        changed_path = self.out / "inputs/changed_review.json"
        save(changed_path, changed)
        self.run_case("confirmed_review_changes_known_parameter", "review", lambda:
                      self.reject("confirmed_review_changes_known_parameter", "question", question,
                                  "review_changes_original_conditions",
                                  ("--review-plan", changed_path, "--accept-review")))
        tampered = self.input_file("modified_source", "question", question.read_text(encoding="utf-8") + "\n")
        self.run_case("review_cannot_transfer_to_changed_source", "review", lambda:
                      self.reject("review_cannot_transfer_to_changed_source", "question", tampered,
                                  extra=("--review-plan", review, "--accept-review"), error_text="exact question"))

        def candidate_change():
            solver = self.out / "runs/scalar_reordered_drift_decay/baseline/runtime_config.json"
            candidate = self.out / "inputs/changed_terminal_candidate.json"
            save(candidate, load(solver) | {"end_time": .2})
            return self.reject("proposed_terminal_time_change", "equations",
                               self.out / "inputs/scalar_reordered_drift_decay.json",
                               "changes_require_confirmation", ("--candidate-config", candidate))
        self.run_case("proposed_terminal_time_change", "fidelity", candidate_change)

        for allowed in (0, 1):
            name = f"followup_budget_{allowed}"
            def budget(allowed=allowed, name=name):
                old = self.out / "runs/vector_sign_and_names"
                raw, new = self.invoke(name, "--follow-up", old, "--max-extra-runs", allowed)
                require(raw.returncode == 0, "Budgeted follow-up did not complete.")
                data = load(new/"followup_results.json")
                used = len(data["extra_runs"])
                require(data["requested_problem_verified"] and data["llm_calls"] == 0 and
                        used <= allowed and data["budget"] == allowed, "Budget or provenance violated.")
                if not allowed:
                    require(data["status"] == "stopped" and used == 0, "Zero solve budget was not respected.")
                if data["observed_order"] is not None:
                    require(data["observation"]["screening_passed"], "Order stated without supporting evidence.")
                return {"budget": allowed, "used": used, "decision": data["decision"],
                        "observed_order_reported": data["observed_order"] is not None, "model_calls": 0}
            self.run_case(name, "budget", budget)


def _oracle(check, x, y, t, field, metrics):
    kx, ky = (2 * math.pi * mode / length for mode, length in zip(check["modes"], check["box"]))
    a, b = check["drift"]
    dx, dy = check["diffusion"]
    reaction = check["reaction"]
    phase = kx * (x - a*t) + ky * (y - b*t)
    trig = (np.sin if check["basis"] == "sin" else np.cos)(phase)
    exact = check["mean"]*math.exp(reaction*t) + check["amplitude"]*math.exp((reaction - dx*kx*kx - dy*ky*ky)*t)*trig
    if check.get("zero_field"):
        require(np.array_equal(field, exact) and metrics["relative_l2_error"] is None,
                "A zero reference should stay zero and not produce a relative error.")
        return {"reference_type": "analytic_zero", "independent_relative_l2": None}
    relative = float(np.linalg.norm(field-exact) / np.linalg.norm(exact))
    require(0 < relative <= check["maximum_relative_l2"] and
            abs(relative - metrics["relative_l2_error"]) < 1e-11,
            "Analytic oracle disagrees with the delivered field or reported error.")
    return {"reference_type": "independent_fourier_formula", "independent_relative_l2": relative}


def retrieval(cases):
    from config import Config
    from utils import retrieve_faiss

    cfg = Config()
    require(cfg.openfoam_target == "foundation-v10" and cfg.embedding_provider == "huggingface",
            "Run retrieval with the local Foundation v10 default corpus and embedding.")
    source = ROOT / "database/foundation-v10/raw/openfoam_tutorials_structure.txt"
    corpus = source.read_text(encoding="utf-8")
    labels = {(m[1].strip().casefold(), m[2].strip().casefold())
              for m in re.finditer(r"(?m)^case name:\s*([^\r\n]+)\ncase domain:[^\n]*\ncase category:[^\n]*\ncase solver:\s*([^\r\n]+)", corpus)}
    rows = []
    for index, case in enumerate(cases, 1):
        print(f"[RAG {index}/{len(cases)}] {case['id']}", flush=True)
        wanted = (case["case"].casefold(), case["solver"].casefold())
        require(wanted in labels, f"Unknown gold label: {case['id']}.")
        start = perf_counter()
        items = retrieve_faiss("openfoam_tutorials_structure", case["query"], topk=5, config=cfg)
        retrieved = [{"case": str(p.get("case_name") or ""), "solver": str(p.get("case_solver") or "")} for p in items]
        rank = next((i for i, pair in enumerate(retrieved, 1)
                     if (pair["case"].casefold(), pair["solver"].casefold()) == wanted), None)
        rows.append(case | {"rank": rank, "found_in_top5": rank is not None, "retrieved": retrieved,
                            "elapsed_seconds": round(perf_counter()-start, 4)})
    metrics = {}
    for group, data in (("all",rows), *((form,[row for row in rows if row["form"] == form])
                                       for form in sorted({row["form"] for row in rows}))):
        metrics[group] = {"queries": len(data), "hits_at_1": sum(row["rank"] == 1 for row in data),
                          "hits_at_5": sum(row["rank"] is not None for row in data),
                          "mrr_at_5": statistics.mean(1/row["rank"] if row["rank"] else 0 for row in data)}
    return {"status": "measured", "stage": "upstream raw retrieval, no end-to-end ranker change",
            "embedding": cfg.embedding_model, "index": "openfoam_tutorials_structure",
            "gold_match": "exact case and solver identifier pair",
            "metrics": metrics, "queries": rows}


def main(out, dataset):
    from services.research_benchmark_report import write_benchmark_report

    data = load(dataset)
    bench = Benchmark(data, out)
    save(out / "dataset.json", data)
    for fixture in data["positive"]:
        bench.run_case(fixture["id"], "execution", lambda fixture=fixture: bench.positive(fixture))
    for case in data["rejections"]:
        bench.run_case(case["id"], "refusal", lambda case=case: bench.negative(case))
    bench.controls()
    try:
        rag = retrieval(data["rag"])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        rag = {"status": "error", "reason": str(exc)}
    summary = {"dataset": data["id"], "scope": data["scope"], "research_cases": bench.rows,
               "research_passed": sum(case["status"] == "passed" for case in bench.rows),
               "research_total": len(bench.rows), "generation_model_calls": 0,
               "model_semantic_accuracy_evaluated": False, "retrieval": rag}
    save(out / "benchmark_results.json", summary)
    write_benchmark_report(out, summary)
    print(f"Research cases: {summary['research_passed']}/{summary['research_total']}; RAG {rag['status']}.", flush=True)
    return 0 if summary["research_passed"] == summary["research_total"] and rag["status"] == "measured" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", default=ROOT/"benchmarks/research/v1.json", type=Path)
    args = parser.parse_args()
    sys.exit(main(args.output.resolve(), args.dataset.resolve()))
