"""Run one research request through the independent OpenFOAM study container."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from uuid import uuid4


def model_env(file):
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    if file:
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            key, sep, val = line.strip().partition("=")
            if sep and key in {"DEEPSEEK_API_KEY", "FOAMAGENT_MODEL_VERSION"}:
                env[key] = val.strip().strip('"').strip("'")
    return env


def execute(args, ticket, phase, *, online=False):
    env = model_env(args.model_env) if online else {
        k: v for k, v in os.environ.items() if k not in {"DEEPSEEK_API_KEY", "OPENAI_API_KEY"}
    }
    if online and not env.get("DEEPSEEK_API_KEY"):
        raise ValueError("This phase needs DEEPSEEK_API_KEY. Use --model-env for a dotenv file.")
    study = args.study.resolve()
    argv = ["docker", "run", "--rm", "--cpus", "2", "--memory", "3g", "--pids-limit", "160",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-e", "MPLCONFIGDIR=/tmp/mpl", "-e", "OMP_NUM_THREADS=2",
            "--mount", f"type=bind,source={study},target=/study"]
    if online:
        argv += ["--env", "DEEPSEEK_API_KEY"]
        if "FOAMAGENT_MODEL_VERSION" in env:
            argv += ["--env", "FOAMAGENT_MODEL_VERSION"]
        if args.qwen_model:
            argv += ["--mount", f"type=bind,source={args.qwen_model.resolve()},target=/models/qwen,readonly",
                     "-e", "PDE_AGENT_EMBEDDING_MODEL_PATH=/models/qwen", "-e", "HF_HUB_OFFLINE=1"]
        else:
            argv += ["--mount", "type=volume,source=pde-qwen-cache,target=/qwen-cache",
                     "-e", "HF_HOME=/qwen-cache"]
    else:
        argv += ["--network", "none"]
    argv += [args.image, "python", "src/research_workflow_cli.py", phase,
             "--study", "/study", "--ticket", f"/study/.workflow/{ticket.name}",
             "--cell-updates", str(args.cell_updates)]
    if phase == "apply" and args.approve_tutorial:
        argv += ["--accept-tutorial"]
    if phase == "continue":
        argv += ["--rounds", str(args.rounds)]
    print(f"研究流程：{phase}（{'联网规划' if online else '离线'}）", flush=True)
    subprocess.run(argv, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--question", type=Path)
    mode.add_argument("--resume", help="Resume the printed ticket ID after reviewing its proposed tutorial.")
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--cell-updates", type=int, default=500_000)
    p.add_argument("--approve-tutorial", action="store_true", help="Approve a reviewed tutorial in a previously saved ticket.")
    p.add_argument("--followup", nargs="?", const="model", choices=("model",), help="Request a DeepSeek-designed continuation.")
    p.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    p.add_argument("--model-env", type=Path)
    p.add_argument("--qwen-model", type=Path, help="Use locally downloaded Qwen weights.")
    p.add_argument("--image", default="pde-research-agent:workflow")
    args = p.parse_args()
    study = args.study.resolve()
    if "," in str(study) or (args.qwen_model and "," in str(args.qwen_model.resolve())):
        p.error("Docker bind-mount paths cannot contain commas in this launcher.")
    if args.approve_tutorial and not args.resume:
        p.error("Review the saved proposal first; --approve-tutorial requires --resume.")
    try:
        if args.resume:
            if not re.fullmatch(r"[0-9a-f]{32}", args.resume):
                raise ValueError("Invalid workflow ticket ID.")
            ticket = study / ".workflow" / args.resume
        else:
            ticket = study / ".workflow" / uuid4().hex
            question = args.question.read_bytes()
            ticket.mkdir(parents=True, exist_ok=False)
            (ticket / "question.txt").write_bytes(question)
            print(f"研究票据：{ticket.name}", flush=True)
            execute(args, ticket, "check")
        state_file = ticket / "workflow.json"
        status = lambda: json.loads(state_file.read_bytes())
        if status()["status"] == "needs_design":
            execute(args, ticket, "plan", online=True)
        state = status()
        if state["status"] == "review_required" and not args.approve_tutorial:
            print(f"请先核对原题、结构化条件和候选教程：{state_file}\n"
                  f"核对后用 --resume {ticket.name} --approve-tutorial 继续。")
            return 0
        if args.followup and (state.get("route") != "tutorial" or state.get("dimension", 2) != 2):
            raise ValueError("Automatic follow-up only covers 2D periodic flow; for other supported cases, send a revised question.")
        if state["status"] != "completed":
            execute(args, ticket, "apply")
        if args.followup:
            execute(args, ticket, "continue", online=True)
        print(f"累计报告：{study / status()['report']}")
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        p.exit(2, f"Research workflow stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
