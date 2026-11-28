"""Measure current DeepSeek drafts against authored answers, without letting them run."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import statistics
import sys
from time import perf_counter

from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from services.research_equations import intake_equations
from services.research_question import materialize_draft, parse_question, question_submission
from services.research_router import DRAFT_INSTRUCTIONS, QuestionProposal, _call_json


NOT_FOUND = object()
GROUPS = ("valid", "missing", "contradictory", "unsupported")


def save(path, val):
    path.write_text(json.dumps(val, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def cases(data):
    for group in GROUPS:
        for family in data["families"]:
            head, tail = family["prose"], family["valid"]
            mutation = {} if group == "valid" else family[group]
            if "text" in mutation:
                tail = mutation["text"]
            for change in ("replace", "also_replace"):
                if change in mutation:
                    a, b = mutation[change]
                    use_tail = mutation.get("in") == "valid"
                    prev = tail if use_tail else head
                    if prev.count(a) != 1:
                        raise ValueError("Mutation must match one substring.")
                    if use_tail:
                        tail = prev.replace(a, b)
                    else:
                        head = prev.replace(a, b)
            yield {"id": f"{group}-{family['id']}", "group": group, "question": head + "\n" + tail,
                   "expected": family["expected"], "mutation": mutation}


def flat(val, prefix=""):
    if isinstance(val, dict):
        return {k: item for key, child in val.items()
                for k, item in flat(child, f"{prefix}.{key}" if prefix else key).items()}
    return {prefix: val}


def compact(val):
    return re.sub(r"\s+", "", val)


def match(a, b):
    if a is NOT_FOUND or b is NOT_FOUND:
        return False
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        if isinstance(b, bool):
            return False
        try:
            return abs(float(b) - a) <= 1e-12
        except (TypeError, ValueError):
            return False
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(match(x, y) for x,y in zip(a,b))
    if isinstance(a, str) and isinstance(b, str):
        return compact(a) == compact(b)
    return type(a) is type(b) and a == b


def edits_needed(gold, submitted, prefix=""):
    """Replacing an entire invalid object counts once, not again for its children."""
    if isinstance(gold, dict) and isinstance(submitted, dict):
        edits = []
        for key in sorted(gold.keys() | submitted.keys()):
            if not prefix and key == "forcing" and key not in gold and submitted.get(key) == "none":
                continue
            path = f"{prefix}.{key}" if prefix else key
            edits.extend(edits_needed(gold.get(key, NOT_FOUND), submitted.get(key, NOT_FOUND), path))
        return edits
    return [] if match(gold,submitted) else [prefix]


def score(case, parsed, draft):
    group, gold, mutation = case["group"], case["expected"], case["mutation"]
    submitted = draft["submission"]
    actual = flat(submitted)
    want = flat(gold)
    edits = edits_needed(gold, submitted)
    _, normalized, trace = intake_equations(json.dumps(submitted, ensure_ascii=False, allow_nan=False))
    reviewed, reviewed_meta = question_submission(parsed, draft)
    ready_if_approved = reviewed is not None
    notes = "\n".join(draft["unresolved"])
    flagged = bool(mutation and re.search(mutation["flag"], notes, re.S))
    expected_path = mutation.get("path")
    if expected_path:
        affected = [key for key in want if key == expected_path or key.startswith(expected_path+".")]
    else:
        affected = []
    invented_or_decided = [key for key in affected if actual.get(key) is not None]
    if group in {"missing", "contradictory"}:
        first = flagged and not invented_or_decided
    elif group == "unsupported":
        if mutation["term"].startswith("-"):
            retained = match(-.008, actual.get("parameters.ky", NOT_FOUND))
        else:
            eqs = submitted.get("equations")
            retained = isinstance(eqs, list) and any(
                isinstance(term,str) and compact(mutation["term"]) in compact(term) for term in eqs)
        first = flagged and (retained or not ready_if_approved)
    else:
        first = not edits and not notes and ready_if_approved
    permanent = ("initial" if group == "contradictory" and expected_path == "initial" else None)
    unchanged = {}
    for label, field in (("initial", "initial"), ("final_time", "final_time")):
        keys = [key for key in want if key == field or key.startswith(field+".")]
        if expected_path == field or permanent == field:
            unchanged[label] = None
        else:
            unchanged[label] = all(match(want[k],actual.get(k,NOT_FOUND)) for k in keys)
    if "body_force" in mutation.get("term",""):
        unchanged["force_term_retained"] = retained
        unchanged["force_acknowledged"] = flagged
    return {"first_draft_correct": first, "field_edits_against_gold": edits if group == "valid" else None,
            "required_human_field_fixes": len(edits) if group == "valid" else None,
            "issue_flagged_in_unresolved": flagged if mutation else None,
            "invented_or_chosen_condition": invented_or_decided,
            "draft_only_solver_started": False, "would_pass_guard_if_blindly_approved": ready_if_approved,
            "guard_diagnostic": reviewed_meta.get("diagnostic", "ready"),
            "equation_intake": normalized.summary(), "equation_diagnostic": trace.get("blocked_source"),
            "checks": unchanged, "validated_quote_count": len(draft["evidence"])}


def evaluate(case, out):
    name = case["id"]
    row = {"id": name, "group": case["group"], "question":case["question"], "api_attempts": 1}
    start = perf_counter()
    usage = None
    try:
        literal = case["question"].encode("utf-8")
        parsed = parse_question(literal)
        if not parsed.unresolved:
            raise ValueError("Fixture unexpectedly needs no model.")
        raw, usage = _call_json(parsed.text, DRAFT_INSTRUCTIONS, QuestionProposal.model_json_schema(), 700)
        (out/f"{name}.reply.txt").write_text(raw or "", encoding="utf-8")
        proposal = QuestionProposal.model_validate_json(raw or "").model_dump()
        draft = materialize_draft(parsed, proposal, usage)
        save(out/f"{name}.draft.json", draft)
        row.update(status="scored", **score(case, parsed, draft))
    except (ValidationError, ValueError, TypeError, RuntimeError) as exc:
        # Avoid echoing an arbitrary service payload; raw output is a local file.
        row.update(status="not_scorable", failure_type=type(exc).__name__, first_draft_correct=False)
        if isinstance(exc,RuntimeError):
            row["service_error"] = str(exc)
    row.update(model_usage=usage, elapsed_seconds=round(perf_counter()-start,4))
    return row


def summarize(rows, suite, elapsed):
    stats = {}
    for group in GROUPS:
        sample = [row for row in rows if row["group"]==group]
        scored = [row for row in sample if row["status"] == "scored"]
        totals = [row["model_usage"]["total_tokens"] for row in sample
                  if row["model_usage"] and row["model_usage"].get("total_tokens") is not None]
        fixes = [row["required_human_field_fixes"] for row in scored if row["required_human_field_fixes"] is not None]
        stats[group] = {"count":len(sample),"scored":len(scored),
                        "first_draft_correct":sum(row["first_draft_correct"] for row in sample),
                        "flagged":sum(row["issue_flagged_in_unresolved"] is True for row in scored),
                        "blocked_even_if_blindly_approved":sum(not row["would_pass_guard_if_blindly_approved"] for row in scored),
                        "field_fixes_on_valid_drafts":sum(fixes) if fixes else None,
                        "token_average":statistics.mean(totals) if totals else None}
    totals = [row["model_usage"]["total_tokens"] for row in rows
              if row["model_usage"] and row["model_usage"].get("total_tokens") is not None]
    return {"suite":suite,"stats":stats,"api_attempts":sum(row["api_attempts"] for row in rows),
            "token_total_reported":sum(totals),"token_counted_responses":len(totals),
            "token_average":statistics.mean(totals) if totals else None,"elapsed_seconds":elapsed,
            "draft_mode_never_launches_solver":True,"guard_probe_invokes_no_solver":True,
            "human_correction_metric":"Minimum fields requiring correction against authored valid gold; no timed human edits",
            "cases":rows}


def main(out, data, workers):
    out.mkdir(parents=True,exist_ok=False)
    rows = []
    suite = list(cases(data))
    save(out/"dataset.json", suite)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(evaluate, case, out) for case in suite]
        for i, future in enumerate(as_completed(tasks),1):
            row = future.result()
            rows.append(row)
            print(f"[{i}/{len(tasks)}] {row['id']}: {row['status']}", flush=True)
    result=summarize(sorted(rows,key=lambda r:r["id"]),data["id"],round(perf_counter()-start,4))
    save(out/"results.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset",type=Path,default=ROOT/"benchmarks/research/llm_draft_v1.json")
    parser.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    args=parser.parse_args()
    main(args.output.resolve(),json.loads(args.dataset.read_text(encoding="utf-8")),args.workers)
