"""Summary of frozen PDE field error scores."""

from collections import Counter
import statistics
import textwrap

from .research_report import INK, ORANGE, TEAL, PdfPages, plt


def pct(number):
    return "-" if number is None else f"{number:.4%}"


def write_report(root, result):
    data = result["design"]
    rows = result["cases"]
    overview = [
        f"Gold: terminal relative L2 error <= {data['gold_limit']:.0%} against an analytic field.",
        f"Challenge: relative L2 difference <= {data['challenge_limit']:.0%} against a numerical reference.",
        f"Challenge references are scored only if both refinement gaps are <= {data['challenge_reference_gap_limit']:.0%}.",
        "References are compared at the submitted cell centers. Volume weights are used.",
        "For challenge cases, reference gaps are empirical checks, not rigorous error bounds.",
        "The suite spans supported periodic boxes and square cavities. It is a designed regression test.",
        f"Generation model calls: {result['generation_model_calls']}.",
    ]
    md = ["# PDE field accuracy benchmark", "", *["- " + line for line in overview]]
    with PdfPages(root/"benchmark.pdf") as pdf:
        for page,track in enumerate(("gold","challenge"),1):
            selected = [row for row in rows if row["track"] == track]
            counts = Counter(row["status"] for row in selected)
            values = [row["relative_l2"] for row in selected if row["status"] in {"passed","failed"}]
            verdict = f"{counts['passed']}/{len(selected)} passed"
            median = f"Median scored error: {pct(statistics.median(values))}" if values else "No scored field errors"
            md.extend(["",f"## {track.title()}: {verdict}","",median,"",
                       "| ID | Family | Domain sides | t | Relative L2 | Ref. spatial gap | Ref. temporal gap | Status |",
                       "|---|---|---|---:|---:|---:|---:|---|"])
            for row in selected:
                ref = row.get("reference", {})
                box = " x ".join(str(n) for n in row["domain_sides"])
                md.append(f"| {row['id']} | {row['family']} | {box} | {row['terminal_time']} | "
                          f"{pct(row.get('relative_l2'))} | {pct(ref.get('spatial_gap'))} | "
                          f"{pct(ref.get('temporal_gap'))} | {row['status']} |")
            fig = plt.figure(figsize=(8.27,11.69))
            fig.text(.075,.944,"FOAM-AGENT / NUMERICAL BENCHMARK",color=TEAL,size=10,weight="bold")
            fig.text(.075,.899,"Gold / analytic solutions" if track=="gold" else "Challenge / numerical references",
                     color=INK,size=20,weight="bold")
            fig.text(.075,.859,f"{verdict}  |  {median}",color=TEAL,size=11,weight="bold")
            columns = [.075,.139,.443,.570,.668,.780]
            table_y = .803
            headers = ["Case","Problem","t","Rel. L2","Ref. gap*","Status"]
            for x,item in zip(columns,headers):
                fig.text(x,table_y,item,color=INK,size=8.4,weight="bold")
            for i,row in enumerate(selected,1):
                ref = row.get("reference",{})
                label = {"execution_failed":"run failed","reference_inconclusive":"inconclusive"}.get(row["status"],row["status"])
                gap = max(ref["spatial_gap"],ref["temporal_gap"]) if "spatial_gap" in ref else None
                items = [row["id"],row["family"].replace("_"," "),str(row["terminal_time"]),
                         pct(row.get("relative_l2")),pct(gap),label]
                for j,(x,item) in enumerate(zip(columns,items)):
                    fig.text(x,table_y-i*.025,item,color=(TEAL if label=="passed" else ORANGE) if j==5 else INK,size=8.2)
            y = .508
            notes = overview.copy()
            if track=="challenge":
                notes += ["* Max of spatial and temporal reference gaps. Unstable references are marked inconclusive.",
                          "Periodic flow uses an independent Fourier vorticity solver; cavity uses refined OpenFOAM."]
            else:
                notes += ["* Analytic solutions do not need a numerical reference refinement check."]
            for note in notes:
                for line in textwrap.wrap(note,91):
                    fig.text(.075,y,line,color=INK,size=8.8)
                    y -= .017
                y -= .008
            fig.text(.075,.048,r"$e_{\mathrm{rel}}=\sqrt{\frac{\sum_i V_i\,|u_i-u_i^{\rm ref}|^2}{\sum_i V_i\,|u_i^{\rm ref}|^2}}$",
                     color=TEAL,size=11)
            fig.text(.915,.045,f"{page:02d}",ha="right",size=9,color=INK)
            pdf.savefig(fig)
            plt.close(fig)
    md.extend(["","## Knowledge index inventory","",
               *[f"- {key}: {value}" for key,value in result["knowledge_indices"].items()],
               "", "Full configurations, scores and reference evidence are stored in benchmark_results.json."])
    (root/"benchmark.md").write_text("\n".join(md)+"\n",encoding="utf-8")
