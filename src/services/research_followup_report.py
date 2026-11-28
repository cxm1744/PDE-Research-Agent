"""Evidence and decision records for a bounded grid follow-up."""

import json
from pathlib import Path
import textwrap

from .research_report import GRID_REFERENCE, INK, ORANGE, TEAL, PdfPages, plt


def write_followup_report(root: Path, result: dict):
    (root / "followup_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    previous = result["prior"]
    evidence = [
        f"Original problem and native archived inputs verified: {result['requested_problem_verified']}.",
        f"Prior relative field differences: grid {previous['grid_difference']:.5%}, "
        f"time step {previous['time_difference']:.5%}."
        if previous["grid_difference"] is not None and previous["time_difference"] is not None
        else "Prior relative differences were not both defined.",
        f"Local budget: {result['budget']} extra solves; used {len(result['extra_runs'])}. Model calls: {result['llm_calls']}.",
    ]
    for row in result["extra_runs"]:
        counts = " x ".join(str(n) for n in row["grid"])
        evidence.append(f"{row['name']}: {counts}, dt={row['delta_t']:g}; delivery {row['status']}; "
                        f"{row.get('solver_attempts', 0)} solver attempt(s); {row['elapsed_seconds']:.3g} s wall time.")
    choice = [result["decision"]]
    if result.get("time_check_decision"):
        choice.append(result["time_check_decision"])
    observation = result["observation"]
    if observation:
        grid_sequence = " / ".join(" x ".join(str(n) for n in counts) for counts in result["grid_sequence"])
        differences = [f"Grid sequence (coarse / middle / fine): {grid_sequence}.",
                       "Both adjacent L2 differences are measured on the same coarsest grid."]
        for name, pair in observation["probes"].items():
            differences.append(f"{name.title()} transfer: coarse-middle {pair['coarse_middle']:.6g}; "
                               f"middle-fine {pair['middle_fine']:.6g}.")
        probe = result.get("time_screen", {})
        if probe.get("fraction") is not None:
            sizes = " x ".join(str(n) for n in probe["probe_grid"])
            differences.append(f"Time-step change on {sizes}, divided by middle-to-fine gap: {probe['fraction']:.3%}.")
    else:
        differences = ["No three-grid comparison was computed."]
    if result["observed_order"] is None:
        conclusion = ["Observed order: withheld.", *result.get("withheld_order_reasons", [])]
    else:
        conclusion = [f"Observed order: {result['observed_order']:.4g}, conditional on these grids and this fixed dt."]
    conclusion.append(result["limitations"])
    reference_status = ("The archived case matches an exact benchmark. The grid comparisons are separate."
                        if result["reference_status"] == "matched_exact_benchmark" else
                        "No matching exact solution is registered. These are numerical comparisons.")
    energy = result["baseline_energy"]
    physics = (f"Baseline kinetic energy: {energy['start']:.6g} to {energy['final']:.6g} over "
               f"{energy['saved_samples']} saved times; {energy['increases_above_tolerance']} increases above tolerance. "
               "An energy trend does not quantify velocity error.")
    sections = [("Run evidence", evidence), ("Decision", choice), ("Common-grid evidence", differences),
                ("Reference and physical evidence", [reference_status, physics]),
                ("Conclusion", conclusion), ("Reference", [f"{GRID_REFERENCE[0]} ({GRID_REFERENCE[1]})."])]
    lines = ["# Budgeted grid follow-up", "", f"Status: **{result['status']}**", ""]
    for title, items in sections:
        lines += [f"## {title}", "", *["- " + item for item in items], ""]
    for row in result["extra_runs"]:
        if row.get("detail"):
            lines.append(f"- {row['name']}: {row['detail']}")
    (root / "followup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with PdfPages(root / "followup_report.pdf") as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.09, .945, "FOAM-AGENT / BUDGETED REFINEMENT", color=TEAL, size=10, weight="bold")
        fig.text(.09, .902, "Grid follow-up decision", color=INK, size=21, weight="bold")
        fig.text(.09, .866, result["status"].upper(), color=TEAL if result["observed_order"] is not None else ORANGE,
                 size=11, weight="bold")
        y = .825
        for title, items in sections:
            fig.text(.09, y, title, color=INK, size=11.5, weight="bold")
            y -= .024
            for item in items:
                for line in textwrap.wrap(item, 87):
                    fig.text(.09, y, line, color=INK, size=9.2)
                    y -= .017
                y -= .005
            y -= .014
        fig.text(.09, .043, r"$d_{ij}=\|R_c U_i - R_c U_j\|_{L^2(\Omega)}$", color=TEAL, size=10.5)
        fig.text(.91, .043, "01", color=INK, size=9, ha="right")
        pdf.savefig(fig)
        plt.close(fig)
        if observation:
            fig, ax = plt.subplots(figsize=(8.27, 4.9), layout="constrained")
            for name, row in observation["probes"].items():
                ax.plot(["Coarse-middle", "Middle-fine"], [row["coarse_middle"], row["middle_fine"]],
                        "o-", lw=1.9, label=name.capitalize() + " transfer",
                        color=TEAL if name == "volume" else ORANGE)
            ax.set(title="Adjacent differences on common cells", ylabel=r"Absolute $L^2$ difference")
            ax.legend(frameon=False)
            ax.grid(alpha=.2)
            fig.savefig(root / "followup_differences.png", dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
