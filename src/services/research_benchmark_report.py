"""Render the measured benchmark results without invoking a model."""

from collections import defaultdict
import textwrap

from .research_report import INK, ORANGE, TEAL, PdfPages, plt


def write_benchmark_report(out, measured):
    cases = measured["research_cases"]
    roles = defaultdict(list)
    for row in cases:
        roles[row["category"]].append(row)
    rag = measured["retrieval"]
    lines = [
        "# PDE research agent benchmark", "", measured["scope"], "",
        f"Research checks: {measured['research_passed']}/{measured['research_total']}.",
        "Generation model calls: 0. The review cases simulate a human-reviewed plan; model extraction accuracy is not scored.",
        "", "## Research cases", "",
        "| Case | Check | Result | Seconds | Detail |", "|---|---|---:|---:|---|",
    ]
    for row in cases:
        extra = row.get("reason") or row.get("expected_diagnostic") or row.get("decision") or row.get("backend", "")
        lines.append(f"| {row['id']} | {row['category']} | {row['status']} | {row['elapsed_seconds']:g} | "
                     + " ".join(extra.split()).replace("|", "/") + " |")
    lines += ["", "## Raw OpenFOAM retrieval", ""]
    if rag["status"] == "measured":
        lines += [f"Embedding: {rag['embedding']}. Index: {rag['index']}. Scored target: {rag['gold_match']}.",
                  "", "| Query form | Count | Hit@1 | Hit@5 | MRR@5 |", "|---|---:|---:|---:|---:|"]
        for form, row in rag["metrics"].items():
            lines.append(f"| {form} | {row['queries']} | {row['hits_at_1']} | {row['hits_at_5']} | {row['mrr_at_5']:.3f} |")
        lines += ["", "Detailed rankings are in benchmark_results.json."]
    else:
        lines += ["Retrieval did not complete: " + rag["reason"]]
    lines += ["", "The small, authored suite is a regression check. It is not general PDE accuracy, LLM extraction accuracy, "
              "or evidence of improvement over the inherited retrieval baseline."]
    (out / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with PdfPages(out/"benchmark_report.pdf") as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(.09, .944, "FOAM-AGENT / OFFLINE BENCHMARK", color=TEAL, weight="bold", size=10)
        cover.text(.09, .900, "Equation-to-result benchmark", color=INK, weight="bold", size=20)
        cover.text(.09, .862, f"{measured['research_passed']} / {measured['research_total']} research checks passed",
                   color=TEAL if measured["research_passed"] == measured["research_total"] else ORANGE, size=12, weight="bold")
        groups = [
            ("Research checks", [f"{key}: {sum(item['status']=='passed' for item in rows)}/{len(rows)} passed."
                                  for key, rows in roles.items()]),
            ("Independently checked scalar error", [
                f"{row['id'].replace('_',' ')}: {row['independent_relative_l2']:.5%} relative L2 error."
                for row in cases if row.get("independent_relative_l2") is not None
            ]),
            ("Usage and scope", [
                "Zero generation model calls. Timings include CLI and reporting overhead.",
                "The reviewed-input test uses a simulated human-reviewed plan.",
                "This authored suite is a regression check, not a generalization or LLM extraction score.",
            ]),
        ]
        if rag["status"] == "measured":
            groups.insert(2, ("Raw OpenFOAM retrieval", [
                f"{form}: Hit@1 {metric['hits_at_1']}/{metric['queries']}, "
                f"Hit@5 {metric['hits_at_5']}/{metric['queries']}, MRR@5 {metric['mrr_at_5']:.3f}."
                for form, metric in rag["metrics"].items()
            ] + ["A hit requires both the specified tutorial and its specified solver."]))
        else:
            groups.insert(2, ("Raw OpenFOAM retrieval", [rag["reason"][:170]]))
        y = .816
        for section, content in groups:
            cover.text(.09, y, section, color=INK, weight="bold", size=11)
            y -= .025
            for paragraph in content:
                for line in textwrap.wrap(paragraph, 87):
                    cover.text(.09, y, line, color=INK, size=9.2)
                    y -= .019
                y -= .005
            y -= .018
        cover.text(.09, .043, r"$e_{\rm rel}=\|u_{\rm saved}-u_{\rm ref}\|_{L^2}/\|u_{\rm ref}\|_{L^2}$",
                   color=TEAL, size=10)
        cover.text(.91, .043, "01", color=INK, size=9, ha="right")
        pdf.savefig(cover)
        plt.close(cover)
        detail = plt.figure(figsize=(8.27, 11.69))
        detail.text(.09, .933, "Case-level acceptance", color=INK, weight="bold", size=18)
        detail.text(.09, .885, "CASE", color=INK, weight="bold", size=10)
        detail.text(.64, .885, "CATEGORY", color=INK, weight="bold", size=10)
        detail.text(.84, .885, "RESULT", color=INK, weight="bold", size=10)
        y = .855
        for row in cases:
            detail.text(.09, y, row["id"].replace("_", " "), color=INK, size=9)
            detail.text(.64, y, row["category"], color=INK, size=9)
            detail.text(.84, y, row["status"], color=TEAL if row["status"] == "passed" else ORANGE, size=9)
            y -= .029
        detail.text(.09, .06, "Inputs, full diagnostics, and rankings are stored alongside this report.", color=INK, size=9)
        detail.text(.91, .043, "02", color=INK, size=9, ha="right")
        pdf.savefig(detail)
        plt.close(detail)
