"""Verify the four equation-to-report stages using the installed local runtime."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "research"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def invoke(source, dest, *args, expected=0):
    p = subprocess.run([sys.executable, str(ROOT/"src/research_cli.py"), "--equations-file", str(source),
                        "--output", str(dest), *args], cwd=ROOT, text=True, capture_output=True, timeout=180)
    _check(p.returncode == expected, f"{dest.name}: unexpected exit {p.returncode}\n{p.stdout}\n{p.stderr}")
    if expected:
        _check(not dest.exists(), f"{dest.name}: a rejected problem started a run.")
        return json.loads(p.stdout)
    _check((dest/"equation_submission.json").read_bytes() == source.read_bytes(),
           f"{dest.name}: original equation submission was changed.")
    audited = _read(dest/"equation_audit.json")
    _check(audited["structure_to_native"]["status"] == "matched", f"{dest.name}: source/runtime mismatch.")
    return audited


def verify(root):
    root.mkdir(parents=True, exist_ok=False)
    print("[1/4] Match original renamed/rearranged vector equations through OpenFOAM.", flush=True)
    vector = root/"vector"
    audit = invoke(EXAMPLES/"equations_rearranged.json", vector, "--study", "grid")
    _check(audit["original_to_structure"]["interpretation"]["native_fields"] == {"w": "U", "q": "p"},
           "Vector aliases were not preserved.")
    v = _read(vector/"study_results.json")
    _check(v["status"] == "complete" and v["llm"]["calls"] == 0 and "grid-fine" in v["comparisons"],
           "The numerical-reference vector study did not complete locally.")
    vb = _read(vector/"baseline"/"results.json")
    _check(vb["acceptance"]["solver_last_time"] == .12 and vb["final_metrics"]["exact_energy"] is None,
           "The vector delivery or no-exact-reference distinction failed.")

    print("[2/4] Route two unnamed scalar structures to the same backend.", flush=True)
    a, b = root/"transport", root/"drift-growth"
    invoke(EXAMPLES/"equations_scalar_transport.json", a, "--study", "both")
    invoke(EXAMPLES/"equations_scalar_drift_growth.json", b)
    scalar = [_read(path/"results.json") for path in (a, b)]
    _check(all(item["backend"] == "periodic_scalar_fd" for item in scalar), "Scalar routes do not share a backend.")
    _check(scalar[0]["specification"]["diffusivity"] > 0 and scalar[1]["specification"]["diffusivity"] == 0,
           "The scalar tests did not cover different operator sets.")

    print("[3/4] Verify reports, references, saved fields, and bounded numerical studies.", flush=True)
    for path, result in zip((a, b), scalar):
        _check(result["acceptance"]["status"] == "passed" and math.isclose(
            result["acceptance"]["latest_saved_time"], result["acceptance"]["requested_time"], rel_tol=1e-12),
            f"{path.name}: incorrect terminal field.")
        _check(result["reference"]["matched"] and 0 < result["final_metrics"]["relative_l2_error"] < .03,
               f"{path.name}: independent analytic reference did not verify.")
        _check(all((path/file).stat().st_size > 0 for file in
                   ("research_report.pdf", "scalar_field.png", "scalar_diagnostics.png", "baseline/fields.npz")),
               f"{path.name}: missing deliverable.")
        _check(result["llm"]["calls"] == 0, f"{path.name}: nonzero model use.")
    _check(set(scalar[0]["comparisons"]) == {"grid-fine", "time-fine"}, "Scalar study did not use both local controls.")

    print("[4/4] Reject missing, unsupported and changed originals before solving.", flush=True)
    for filename, subdir, status, reason in (
        ("equations_missing_nu.json", "reject-missing", "needs_information", "missing_parameter"),
        ("equations_fourth_order.json", "reject-fourth", "unsupported", "unsupported_equation_term"),
    ):
        reply = invoke(EXAMPLES/filename, root/subdir, expected=2)
        _check((reply["status"], reply["diagnostic"]) == (status, reason), f"Wrong decision: {filename}.")
    reply = invoke(EXAMPLES/"equations_rearranged.json", root/"reject-vector-change", "--candidate-config",
                   str(EXAMPLES/"taylor_green.json"), expected=2)
    _check(reply["diagnostic"] == "changes_require_confirmation" and "final_time" in reply["differences"],
           "Vector physical changes were not listed.")
    scalar_changed = root/"scalar_candidate_with_change.json"
    scalar_changed.write_text(json.dumps(scalar[0]["specification"] | {"end_time": .3}), encoding="utf-8")
    reply = invoke(EXAMPLES/"equations_scalar_transport.json", root/"reject-scalar-change", "--candidate-config",
                   str(scalar_changed), expected=2)
    _check(reply["diagnostic"] == "changes_require_confirmation" and "end_time" in reply["differences"],
           "Scalar terminal-time changes were not listed.")
    evidence = {"status": "passed", "stages_passed": 4, "model_calls": 0,
                "vector_comparison": v["comparisons"]["grid-fine"],
                "scalar": {path.name: {"backend": result["backend"],
                                       "terminal": result["final_metrics"],
                                       "runs": result["runs"]}
                           for path, result in zip((a,b), scalar)},
                "rejected_before_solver": ["missing_parameter", "fourth_order_term", "vector_problem_change",
                                           "scalar_problem_change"]}
    (root/"verification.json").write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"All four stages passed: {root / 'verification.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args().output.resolve())
