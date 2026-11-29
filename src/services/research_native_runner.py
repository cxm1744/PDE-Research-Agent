"""Run the two fixed Foundation v10 solvers used by the research adapters."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

SOLVERS = frozenset({"icoFoam", "interFoam"})
END_MARKER = re.compile(rb"(?m)^[ \t]*End[ \t\r]*$")
FATAL_MARKER = re.compile(rb"FOAM FATAL(?: IO)? ERROR", re.IGNORECASE)


def require_foundation_v10() -> None:
    if os.getenv("WM_PROJECT_VERSION", "").removeprefix("v") != "10":
        raise ValueError("Load Foundation OpenFOAM v10 before running this research case.")


def run_native_solver(case: Path, solver: str, *, timeout: int = 180) -> tuple[list[dict], dict]:
    """Run a fresh case using a fixed executable; field/time checking stays with its adapter."""
    if solver not in SOLVERS:
        raise ValueError(f"Unsupported research solver: {solver}")
    require_foundation_v10()
    log = case / f"log.{solver}"
    evidence = {"solver": solver, "log": log.name, "returncode": None, "end_marker": False,
                "timed_out": False, "status": "failed"}
    # Exclusive creation makes it impossible to accept completion from a previous run.
    with log.open("xb") as stream:
        try:
            process = subprocess.run([solver], cwd=case, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            evidence["timed_out"] = True
            reason = f"{solver} exceeded the {timeout} second limit."
        except OSError as error:
            reason = f"Could not start {solver}: {error}"
        else:
            evidence["returncode"] = process.returncode
            reason = f"{solver} exited with code {process.returncode}." if process.returncode else ""

    with log.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        stream.seek(max(0, stream.tell() - 65536))
        tail = stream.read()
    evidence["end_marker"] = bool(END_MARKER.search(tail))
    if not reason:
        if FATAL_MARKER.search(tail):
            reason = f"{solver} printed a fatal OpenFOAM diagnostic."
        elif not evidence["end_marker"]:
            reason = f"{solver} exited without an OpenFOAM End marker."
    if reason:
        return [{"file": log.name, "error_content": reason}], evidence
    evidence["status"] = "passed"
    return [], evidence
