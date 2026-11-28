"""End-to-end acceptance of a grounded question and a directional capability."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "examples/research/question_directional_diffusion.txt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def invoke(source, *options, expected=0):
    command = [sys.executable, str(ROOT/"src/research_cli.py"), "--question-file", str(source), *map(str, options)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=150)
    check(result.returncode == expected, f"Unexpected invocation result {result.returncode}:\n"
                                         f"{result.stdout}\n{result.stderr}")
    return result


def verify(root):
    root.mkdir(parents=True, exist_ok=False)
    raw = FIXTURE.read_bytes()
    source = raw.decode("utf-8")
    run = root/"directional"
    print("[1/3] Solve a new original question and verify both source gates.", flush=True)
    invoke(FIXTURE, "--study", "both", "--output", run)
    check((run/"question_source.txt").read_bytes() == raw, "Original text changed.")
    audit = read(run/"equation_audit.json")
    question = read(run/"question_audit.json")
    check(question["mode"] == "rules" and question["source_sha256"] == hashlib.sha256(raw).hexdigest(),
          "Rule grounding is missing or does not bind to the source.")
    covered = set()
    for spans in question["known_source_spans"].values():
        for span in spans:
            check(source[span["start"]:span["end"]] == span["quote"], "Source span mismatch.")
            covered.add(span["line"])
    check(covered == {n for n,line in enumerate(source.splitlines(), 1) if line.strip()}, "Not every line was grounded.")
    check(audit["structure_to_native"]["status"] == "matched"
          and set(audit["structure_to_native"]["verified_cases"]) == {"baseline", "grid-fine", "time-fine"},
          "Execution fidelity is unverified.")
    result = read(run/"results.json")
    backend = audit["original_to_structure"]["interpretation"]
    check(backend["backend"] == "periodic_scalar_fd"
          and backend["effective_diffusivity"] == {"x":"3/200","y":"1/25"}
          and result["llm"]["calls"] == 0, "Wrong normalized coefficients or model use.")
    with np.load(run/"baseline/fields.npz", allow_pickle=False) as measured:
        x, y, t = measured["x"], measured["y"], measured["time"][-1]
        exact = .2 + np.exp(-t*(.015*np.pi**2 + .04*(2*np.pi)**2)) * np.sin(np.pi*(x-.35*t))*np.cos(2*np.pi*y)
        error = np.linalg.norm(measured["field"][-1]-exact)/np.linalg.norm(exact)
    check(abs(float(error)-result["final_metrics"]["relative_l2_error"]) < 1e-12
          and 0 < error < .03 and abs(t-.1) < 1e-12, "Independent directional reference did not agree.")
    check(set(result["comparisons"]) == {"grid-fine","time-fine"}, "Confirmed comparison runs are missing.")

    print("[2/3] Verify distinct refusal reasons before any solver starts.", flush=True)
    fixtures = {
        "unknown-force": (source + "体力需要根据实验条件再决定。\n", "unconfirmed_original_text"),
        "missing-parameter": (source.replace("，correction=0.025", ""), "missing_parameter"),
        "conflicting-time": (source + "算到 t=0.2。\n", "contradictory_conditions"),
        "backward-axis": (source.replace("correction=0.025", "correction=0.05"), "unsupported_diffusivity"),
    }
    rejected = {}
    for name, (extra, diagnostic) in fixtures.items():
        path, dest = root/(name+".txt"), root/("run-"+name)
        path.write_text(extra, encoding="utf-8")
        reply = json.loads(invoke(path,"--output",dest,expected=2).stdout)
        check(reply["diagnostic"] == diagnostic and not dest.exists(), f"{name}: unsafe or wrong routing.")
        rejected[name] = diagnostic

    print("[3/3] Verify that a draft cannot run unconfirmed or change grounded conditions.", flush=True)
    draft = root/"draft.json"
    d = json.loads(invoke(FIXTURE,"--draft-with-model",draft).stdout)
    check(d["solver_started"] is False and d["llm"]["calls"] == 0, "A grounded draft used an unnecessary model.")
    unconfirmed = root/"unconfirmed-run"
    invoke(FIXTURE,"--review-plan",draft,"--output",unconfirmed,expected=2)
    check(not unconfirmed.exists(), "Unconfirmed draft launched.")
    approved = json.loads(invoke(FIXTURE,"--review-plan",draft,"--accept-review","--check-only").stdout)
    check(approved["status"] == "supported", "Reviewed unchanged draft failed.")
    changed = read(draft)
    changed["submission"]["final_time"] = .2
    changed_path = root/"changed-review.json"
    changed_path.write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    bad = root/"run-changed-review"
    refusal = json.loads(invoke(FIXTURE,"--review-plan",changed_path,"--accept-review","--output",bad,expected=2).stdout)
    check(refusal["diagnostic"] == "review_changes_original_conditions" and not bad.exists(),
          "A reviewed draft changed a grounded condition.")
    verified = {"status": "passed", "stages_passed": 3, "experiment_model_calls": 0,
                "baseline": result["final_metrics"], "comparisons": result["comparisons"],
                "effective_diffusivity": backend["effective_diffusivity"], "blocked_before_solver": rejected,
                "review_requires_opt_in": True, "review_cannot_change_grounded_facts": True}
    (root/"verification.json").write_text(json.dumps(verified, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"All three stages passed: {root/'verification.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args().output.resolve())
