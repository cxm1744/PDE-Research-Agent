"""Local analysis figures and a reproducible research report."""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

from .research_case import DISPLAY, ResearchSpec, read_field
from .research_initial import initial_math


REFERENCES = {
    "taylor_green_2d": [
        ("Burkardt, Navier-Stokes 2D Exact, Taylor test case", "https://people.sc.fsu.edu/~jburkardt/py_src/navier_stokes_2d_exact/navier_stokes_2d_exact.html"),
    ],
    "cavity_2d": [
        ("Ghia et al. (1982), steady lid-driven cavity velocity benchmark", "https://doi.org/10.1016/0021-9991(82)90058-4"),
    ],
    "abc_3d": [
        ("Dombre et al. (1986), Chaotic streamlines in the ABC flows", "https://doi.org/10.1017/S0022112086002859"),
    ],
    "periodic_2d": [],
    "wall_box_2d": [],
}
GRID_REFERENCE = ("Celik et al. (2008), CFD discretization uncertainty", "https://doi.org/10.1115/1.2960953")
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "axes.titleweight": "bold", "figure.facecolor": "white", "axes.grid": False}
INK, TEAL, ORANGE = "#153047", "#087e80", "#bf5519"


def _interpret(spec: ResearchSpec, delivery: dict, rows: list[dict], comparison) -> tuple[str, str, list[str]]:
    reference = ("Registered exact solution for this periodic initial and boundary data." if spec.has_exact
                 else "No matching exact reference registered for these initial and boundary data.")
    if delivery["status"] != "passed":
        reason = "The requested delivery did not pass. A final-time plot would be misleading."
        direction = ("Check output scheduling if the solver reached the target; otherwise inspect the solver log "
                     "and its last reached time before retrying.")
        return reference, reason, [direction]
    if not spec.periodic:
        if spec.benchmark=="wall_box_2d":
            return (reference,"Moving walls can supply kinetic energy; monotone decay is not expected.",
                    ["Compare a finer grid at the same physical time and wall speeds."])
        if comparison:
            return (f"Numerical comparison with the {comparison['cells_per_axis']} x {comparison['cells_per_axis']} "
                    "matched cavity run, conservatively averaged onto the coarse cells.",
                    "The moving lid supplies kinetic energy. A fine-grid solution is not an exact solution.",
                    ["Run a third grid level at the same time step before making a grid-convergence claim.",
                     "Use Ghia only for a matched Reynolds number, steady-state centerline comparison."])
        return ("No exact reference registered for this transient cavity configuration.",
                "The moving lid can supply kinetic energy. Monotone decay is not required for this boundary condition.",
                ["Run the same transient problem on a finer mesh and compare both solutions at the same time.",
                 "Use the Ghia paper only for a matched Reynolds number, steady-state centerline comparison."])
    jumps = np.diff([r["energy"] for r in rows])
    threshold = 1e-8 * max(rows[0]["energy"], 1e-30)
    violations = int(np.count_nonzero(jumps > threshold))
    observed = ("No increases above the diagnostic tolerance were observed."
                if violations == 0 else f"{violations} increases above the diagnostic tolerance were observed.")
    if violations:
        advice = "Check the time step and discrete velocity field before interpreting the energy curve."
    else:
        advice = "Halve the time step at fixed grid, then refine the grid at fixed time step to separate error sources."
    return (reference,
            f"Viscosity dissipates kinetic energy in the unforced periodic problem. {observed}",
            [advice])


def _history_figure(rows, exact):
    times = [r["time"] for r in rows]
    fig, (energy, other) = plt.subplots(2, 1, figsize=(7.8, 7.9), layout="constrained")
    energy.plot(times, [r["energy"] for r in rows], "o-", label="OpenFOAM", lw=2, ms=3, color=TEAL)
    if exact:
        energy.plot(times, [r["exact_energy"] for r in rows], "--", label="Exact", color=ORANGE)
    energy.set(title="Kinetic energy at saved times", xlabel="Time", ylabel="Kinetic energy")
    energy.legend(frameon=False)
    energy.grid(alpha=.2)
    if exact:
        errors = [np.nan if r["relative_l2_error"] is None else 100 * r["relative_l2_error"] for r in rows]
        other.plot(times, errors, "o-", color=ORANGE, lw=2, ms=3)
        other.set(title="Velocity error at cell centers", xlabel="Time", ylabel=r"Relative $L^2$ error (%)")
    else:
        other.plot(times, [r["velocity_l2"] for r in rows], "o-", color=TEAL, lw=2, ms=3)
        other.set(title="Velocity norm at saved times", xlabel="Time", ylabel=r"Velocity $L^2$ norm")
    other.grid(alpha=.2)
    return fig


def _velocity_figure(spec, points, u):
    sizes, lengths = np.asarray(spec.cell_counts), np.asarray(spec.domain_sides)
    ijk = np.rint(points[:, :spec.ndim] * sizes / lengths - 0.5).astype(int)
    if np.any(ijk < 0) or np.any(ijk >= sizes) or len(np.unique(ijk, axis=0)) != np.prod(sizes):
        raise ValueError("Cannot plot: cell centers do not form the expected Cartesian grid.")
    extent = (0, lengths[0], 0, lengths[1])
    speed = np.linalg.norm(u, axis=1)
    if spec.ndim == 2:
        x, y = ijk.T
        nx, ny = spec.cell_counts
        ax_x, ax_y = [(np.arange(n) + 0.5) * length / n for n, length in zip(sizes, lengths)]
        components = np.empty((ny, nx, 3))
        components[y, x] = u
        mag = np.linalg.norm(components, axis=2)
        height = float(np.clip(6.1 * lengths[1] / lengths[0] + 0.9, 3.1, 8.0))
        fig, ax = plt.subplots(figsize=(7.8, height), layout="constrained")
        shown = ax.imshow(mag, extent=extent, origin="lower", interpolation="nearest", cmap="viridis")
        sx, sy = max(nx // 14, 1), max(ny // 14, 1)
        ax.quiver(ax_x[::sx], ax_y[::sy], components[::sy, ::sx, 0],
                  components[::sy, ::sx, 1], color="white", alpha=.85, pivot="mid", width=.003)
        ax.set(xlabel="x", ylabel="y", title=f"Final 2D velocity field at t = {spec.end_time:g}")
        fig.colorbar(shown, ax=ax, label="Speed |U|", shrink=.9, pad=.035)
    else:
        n = spec.cells_per_axis
        axis = (np.arange(n) + 0.5) * spec.domain_length / n
        x, y, z = ijk.T
        cube = np.empty((n, n, n))
        cube[z, y, x] = speed
        mid = n // 2
        fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.2), layout="constrained")
        slices = ((cube[mid, :, :], "x", "y", "z"), (cube[:, mid, :], "x", "z", "y"),
                  (cube[:, :, mid], "y", "z", "x"))
        for ax, (slice_values, x_axis, y_axis, fixed) in zip(axes, slices):
            shown = ax.imshow(slice_values, extent=extent, origin="lower", interpolation="nearest",
                              vmin=0, vmax=float(speed.max()), cmap="viridis")
            ax.set(xlabel=x_axis, ylabel=y_axis, title=f"{fixed} = {axis[mid]:.3g}")
        fig.colorbar(shown, ax=list(axes), label="Speed |U|", shrink=.73)
        fig.suptitle(f"Final 3D velocity field: orthogonal slices at t = {spec.end_time:g}", weight="bold")
    return fig


def write_report(
    root: Path, spec: ResearchSpec, delivery: dict, rows: list[dict], points,
    usage: dict, execution_evidence: dict, comparison: dict | None = None,
) -> None:
    reference, physical, next_steps = _interpret(spec, delivery, rows, comparison)
    last = rows[-1] if rows and delivery["status"] == "passed" else None
    refs = [*REFERENCES[spec.benchmark], GRID_REFERENCE]
    summary = {
        "specification": spec.model_dump(), "dimension": spec.ndim, "length": spec.domain_length,
        "domain_sides": spec.domain_sides, "cell_counts": spec.cell_counts,
        "output_every_steps": spec.output_interval, "solver": "Foundation OpenFOAM v10 / icoFoam",
        "acceptance": delivery, "native_evidence": execution_evidence, "final_metrics": last,
        "fine_reference": comparison,
        "reference": reference, "physical_interpretation": physical, "recommendations": next_steps,
        "references": [{"title": title, "url": url} for title, url in refs], "llm": usage,
    }
    (root / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                       encoding="utf-8")
    if rows:
        with (root / "metrics.csv").open("w", encoding="ascii", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    dimensions = " x ".join(f"{side:.8g}" for side in spec.domain_sides)
    cells = " x ".join(str(count) for count in spec.cell_counts)
    params = (f"Box: {dimensions}; nu: {spec.viscosity:.8g}. "
              f"Grid: {cells}; dt: {spec.delta_t:.8g}; saved every {spec.output_interval} steps.")
    if spec.initial_condition is None:
        params += f" Amplitude: {spec.amplitude:.8g}."
    facts = [
        f"Target time: {spec.end_time:g}. Solver last time: {delivery['solver_last_time']}. Latest output: {delivery['latest_saved_time']}.",
        "Verified target fields: " + (", ".join(delivery["verified_fields"]) or "none") + ".",
        params,
        f"Model calls: {usage['calls']}. All post-processing and reporting ran locally.",
        *delivery["errors"],
    ]
    if last:
        facts.append(f"Final kinetic energy: {last['energy']:.8g}; velocity L2 norm: {last['velocity_l2']:.8g}.")
        if last["relative_l2_error"] is not None:
            facts.append(f"Final relative velocity L2 error at cell centers: {last['relative_l2_error']:.6%}.")
        if comparison and comparison["relative_l2_difference"] is not None:
            facts.append(f"Final relative velocity L2 difference from the fine grid: {comparison['relative_l2_difference']:.6%}.")
    initial_data, formulas = [], []
    if spec.initial_condition is not None:
        facts.append("User-supplied initial velocity checked symbolically for periodicity and zero divergence.")
        formulas = initial_math(spec.initial_condition, *spec.domain_sides)
        initial_data = ["", "## Initial data", "", *["$$" + formula + "$$" for formula in formulas],
                        "", "Initial pressure is zero as a numerical starting guess."]
    measure = ("2D results are interpreted per unit depth. " if spec.ndim == 2 else "")
    measure += "Energy uses cell-volume weights; the velocity error compares center samples, not an integrated reconstruction."
    body = ["# " + DISPLAY[spec.benchmark], "", f"Delivery: **{delivery['status'].upper()}**", "",
            *[f"- {item}" for item in facts], *initial_data, "", "## Reference and interpretation", "",
            reference, "", physical, "", measure, "",
            r"$E_h=\frac{1}{2}\sum_i V_i \lvert U_i\rvert^2$", "",
            "## Next experiments", "", *["- " + item for item in next_steps], "",
            "## References", "", *[f"- [{title}]({url})" for title, url in refs]]
    if last:
        body += ["", "![Time-series diagnostics](energy.png)", "", "![Final velocity field](velocity.png)"]
    (root / "research_report.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    with plt.rc_context(STYLE), PdfPages(root / "research_report.pdf") as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(.09, .94, "FOAM-AGENT / NUMERICAL EXPERIMENT", color=TEAL, size=10, weight="bold")
        cover.text(.09, .90, DISPLAY[spec.benchmark], color=INK, size=20, weight="bold")
        cover.text(.09, .863, "DELIVERY  /  " + delivery["status"].upper(),
                   color=TEAL if last else ORANGE, size=12, weight="bold")
        y = .825

        def write_section(title, paragraphs):
            nonlocal y
            cover.text(.09, y, title, color=INK, size=11.5, weight="bold")
            y -= .022
            for para in paragraphs:
                for line in textwrap.wrap(para, width=87, break_long_words=False, break_on_hyphens=False):
                    cover.text(.09, y, line, color=INK, size=9.2)
                    y -= .019
                y -= .007
            y -= .008

        write_section("Run evidence", facts[:7])
        if formulas:
            cover.text(.09, y, "Initial data", color=INK, size=11.5, weight="bold")
            y -= .022
            parser = MathTextParser("agg")
            for formula in formulas:
                line = "$" + formula + "$"
                try:
                    width = parser.parse(line, dpi=72, prop=FontProperties(size=10)).width
                except ValueError:
                    width = float("inf")
                if width > 470:
                    line = "Full expression recorded in results.json."
                cover.text(.09, y, line, color=INK, size=10)
                y -= .037
            y -= .01
        write_section("Reference and interpretation", [reference, physical, measure])
        write_section("Next experiments", next_steps)
        write_section("References", [f"{title}\n{url}" for title, url in refs])
        cover.text(.09, .041, r"$E_h=\frac{1}{2}\sum_i V_i\,|U_i|^2$", color=TEAL, size=11)
        cover.text(.91, .041, "01", color=INK, ha="right", size=9)
        pdf.savefig(cover)
        plt.close(cover)
        if last:
            history = _history_figure(rows, spec.has_exact)
            history.savefig(root / "energy.png", dpi=170)
            pdf.savefig(history)
            plt.close(history)
            u = read_field(root / "case" / delivery["target_directory"] / "U", 3, len(points))
            field = _velocity_figure(spec, points, u)
            field.savefig(root / "velocity.png", dpi=170)
            pdf.savefig(field)
            plt.close(field)


_STUDY_LABEL = {"baseline": "Baseline", "grid-fine": "Finer grid", "time-fine": "Smaller time step"}
_STUDY_COLOR = {"baseline": TEAL, "grid-fine": ORANGE, "time-fine": "#6264a7"}


def _study_figure(result, histories):
    fig, (energy, sensitivity) = plt.subplots(2, 1, figsize=(8.27, 8.15), layout="constrained")
    for name, rows in histories.items():
        energy.plot([row["time"] for row in rows], [row["energy"] for row in rows],
                    "o-", ms=3, color=_STUDY_COLOR[name], lw=1.6, label=_STUDY_LABEL[name])
    energy.set(title="Kinetic energy on each run's native grid", xlabel="Time", ylabel="Kinetic energy")
    energy.legend(frameon=False)
    energy.grid(alpha=.22)
    reported = [(name, 100 * row["relative_l2_difference"]) for name, row in result["comparisons"].items()
                if row["relative_l2_difference"] is not None]
    if reported:
        labels, values = zip(*reported)
        bars = sensitivity.barh([_STUDY_LABEL[label] for label in labels], values,
                                color=[_STUDY_COLOR[label] for label in labels], height=.46)
        sensitivity.invert_yaxis()
        target = result["tolerance"] * 100
        sensitivity.axvline(target, ls="--", lw=1, color=INK)
        sensitivity.set(xlim=(0, max(max(values), target) * 1.29),
                        title="Terminal velocity difference from baseline",
                        xlabel=rf"Relative $L^2$ difference (%)   |   Dashed line: {target:g}% screening threshold")
        sensitivity.bar_label(bars, labels=[f"{value:.4g}%" for value in values], padding=4)
        sensitivity.grid(axis="x", alpha=.18)
    else:
        sensitivity.set_axis_off()
        sensitivity.text(0.05, .55, "No defined relative field differences.", color=INK)
    return fig


def write_study_report(root: Path, spec: ResearchSpec, result: dict, histories: dict) -> None:
    (root / "study_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )
    runs, comparisons = result["runs"], result["comparisons"]
    def format_grid(row):
        return " x ".join(str(n) for n in row["grid"])

    def percent(value):
        return "undefined (near-zero reference)" if value is None else f"{value:.5%}"

    evidence = [f"Final time: {spec.end_time:g}. Viscosity: {spec.viscosity:g}. Model calls: {result['llm']['calls']}.",
                f"Relative screening threshold: {result['tolerance']:.3%}."]
    trials = [f"{_STUDY_LABEL[name]}: {format_grid(row)}, dt={row['delta_t']:g}, {row['status']}."
              for name, row in runs.items()]
    findings = []
    for name, value in comparisons.items():
        findings.append(f"{_STUDY_LABEL[name]}: relative velocity L2 difference "
                        f"{percent(value['relative_l2_difference'])}; absolute L2 "
                        f"{value['absolute_l2_difference']:.6g}; energy difference "
                        f"{percent(value['relative_energy_difference'])}.")
    if not findings:
        findings = ["No accepted comparison is available."]
    method = ("Fine-grid velocity is volume averaged onto the baseline control volumes. "
              "Time refinements compare corresponding cells on the same mesh. "
              "Energy uses each run's own grid.")
    notes = ["# Discretization study: " + DISPLAY[spec.benchmark], "",
             f"Study status: **{result['status'].upper()}**", "",
             *[f"- {line}" for line in evidence], "", "## Trials", "",
             *[f"- {line}" for line in trials], ""]
    for name, row in runs.items():
        if row.get("report"):
            notes.append(f"- [{_STUDY_LABEL[name]} case report]({row['report']})")
        if row.get("reason"):
            notes.append(f"- {_STUDY_LABEL[name]}: {row['reason']}")
    notes += ["", "## Comparison and recommendation", "", *[f"- {line}" for line in findings],
              "", method, "", result["limits"], "", result["recommendation"],
              "", f"Reference: [{GRID_REFERENCE[0]}]({GRID_REFERENCE[1]})."]
    if histories:
        notes += ["", "![Discretization comparison](study_comparison.png)"]
    (root / "study_report.md").write_text("\n".join(notes) + "\n", encoding="utf-8")
    with plt.rc_context(STYLE), PdfPages(root / "study_report.pdf") as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(.09, .943, "FOAM-AGENT / REFINEMENT STUDY", color=TEAL, size=10, weight="bold")
        cover.text(.09, .902, "Grid and time-step sensitivity", color=INK, size=20, weight="bold")
        cover.text(.09, .869, f"{DISPLAY[spec.benchmark]}  /  {result['status'].upper()}",
                   color=TEAL, size=10.5, weight="bold")
        y = .828
        sections = [
            ("Run evidence", evidence + trials),
            ("Measured differences", findings),
            ("Method and limits", [method, result["limits"]]),
            ("Next experiment", [result["recommendation"]]),
            ("Reference", [f"{GRID_REFERENCE[0]} {GRID_REFERENCE[1]}"]),
        ]
        for title, items in sections:
            cover.text(.09, y, title, color=INK, size=11, weight="bold")
            y -= .025
            for item in items:
                for line in textwrap.wrap(item, width=87):
                    cover.text(.09, y, line, color=INK, size=9.2)
                    y -= .018
                y -= .004
            y -= .017
        cover.text(.09, .046, r"$d_U=\|U_{\rm base}-U_{\rm ref}\|_{L^2}/\|U_{\rm ref}\|_{L^2}$",
                   color=TEAL, size=10.5)
        cover.text(.91, .046, "01", color=INK, ha="right", size=9)
        pdf.savefig(cover)
        plt.close(cover)
        if histories:
            figure = _study_figure(result, histories)
            figure.savefig(root / "study_comparison.png", dpi=170)
            pdf.savefig(figure)
            plt.close(figure)
