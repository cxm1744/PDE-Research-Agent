"""Evaluate the OpenFOAM-only route; full source checks precede every solve."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
from time import perf_counter

from benchmark_complete_new import check_native, evaluate, read
from benchmark_llm_complete import make_question
from benchmark_llm_drafts import ROOT, save
from verify_tutorial_replay import extract_one
from research_tutorial_cli import closed_dam_plan
from services import research_openfoam_library as native
from services.research_algorithm_design import propose_algorithm_design
from services.research_tutorial_execution import execute_verified
from services.research_tutorial_plan import find_reference
from services.research_vof_box import run_closed_dam


def run(catalog, out):
    model = read(catalog)
    cases=[]
    for track in ("gold", "challenge"):
        assert len(model[track]) == 10
        for i, case in enumerate(model[track]):
            question, expected=make_question(case,i)
            cases.append(case|{"question":question,"expected":expected,"track":track,"family":case["name"]})
    assert len({c["id"] for c in cases})==len({c["question"] for c in cases})==20
    started=perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"dataset.json",cases)
    prior=set()
    for sibling in (out.parent/"openfoam-only-new20-20261125-170027/dataset.json",
                    out.parent/"complete-new-20-20261124-230908/dataset.json",
                    out.parent/"tutorial-generated-live-20261124-221048/dataset.json"):
        if sibling.exists():
            prior.update(c["question"] for c in read(sibling))
    assert not any(case["question"] in prior for case in cases)
    answers={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(extract_one,case,out) for case in cases]
        for i, f in enumerate(as_completed(futures),1):
            row,plan=f.result()
            answers[row["id"]]=(row,plan)
            print(f"[读题 {i}/20] {row['id']}：{row['status']}",flush=True)
    tutorials=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    rows=[]
    library=out/"openfoam-cases"
    for i,case in enumerate(cases,1):
        name,q=case["id"],case["question"]
        row,plan=answers[name]
        print(f"[检索、实算与验收 {i}/20] {name} {case['name']}",flush=True)
        t=perf_counter()
        dest=out/name
        if plan is not None:
            try:
                candidate=find_reference(plan,tutorials)
            except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
                candidate={"status":"error","reason":str(error)}
            row["reference"]=candidate
            try:
                config=native.source_configuration(q)
            except ValueError:
                config=None
            dam=closed_dam_plan(plan,candidate,q)
            try:
                if config:
                    compiled=native.make_plan(q,config)
                    row["design_usage"]=compiled["usage"]
                    save(out/(name+".openfoam-plan.json"),compiled)
                    proof=native.run_case(q,config,compiled["code"],dest,library=library,usage=compiled["usage"])
                    row.update(backend=proof["backend"],status="delivered",registered=proof["registered"])
                    if not math.isclose(proof["terminal"]["time"],case.get("t",config.get("flow",{}).get("end")),
                                        rel_tol=0,abs_tol=1e-10):
                        raise ValueError("终止时刻未命中题集。")
                    if proof["source"] in {"native_openfoam_flow","native_openfoam_extra"}:
                        evidence=proof["validation"]
                        if evidence["kind"]=="analytic":
                            row["accuracy"]={"kind":"analytic","relative_l2":{"field":evidence["relative_l2_error"]},
                                             "assessment":"passed" if evidence["passed"] else "failed",
                                             "threshold":evidence["threshold"]}
                        elif evidence["kind"]=="reference_unavailable":
                            row["accuracy"]=evidence
                        else:
                            row["accuracy"]={"kind":"self_refinement",
                                             "relative_l2":evidence.get("field_differences",
                                               {"velocity":evidence["relative_l2_difference"]}),
                                             "threshold":evidence["threshold"],
                                             "admission_passed":evidence["passed"]}
                    else:
                        error=proof["terminal"]["relative_l2_error"]
                        row["accuracy"]={"kind":"analytic","relative_l2":{"field":error},"threshold":.03,
                                         "assessment":"passed" if error is not None and error<=.03 else "failed"}
                elif dam:
                    route=(tutorials/candidate["native_path"]).resolve()
                    if not route.is_relative_to(tutorials):
                        raise ValueError("教程路径失效。")
                    proof=run_closed_dam(dest,route,dam)
                    save(dest/"vof_report.json",proof)
                    (dest/"question_source.txt").write_bytes(q.encode("utf-8"))
                    row.update(backend="interFoam",status="delivered")
                else:
                    issues=check_native(case,plan)
                    if issues or candidate.get("status")!="selected" or candidate.get("solver")!="icoFoam":
                        design=propose_algorithm_design(q,openfoam=True)
                        row.update(status="blocked_before_solver",reason="当前没有能核验原题条件的原生适配",
                                   design_status=design["status"],design_usage=design.get("usage"),
                                   review_differences=issues)
                        save(out/(name+".design.json"),design)
                    else:
                        proof=execute_verified(plan,candidate,tutorials,q,dest)
                        if proof["status"]!="passed":
                            raise ValueError("OpenFOAM 运行未通过交付验收。")
                        row.update(backend=proof["solver_backend"],status="delivered")
                if row["status"]=="delivered" and not config:
                    try:
                        row["accuracy"]=evaluate(case,dest,row["backend"],plan,candidate,tutorials,dam)
                    except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                        row["accuracy"]={"kind":"reference_unavailable","reason":str(error)}
            except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                row.update(status="failed" if dest.exists() else "blocked_before_solver",reason=str(error))
                if isinstance(error,native.NativePlanError):
                    row["design_usage"]=error.usage
        row["seconds_after_intake"]=round(perf_counter()-t,3)
        rows.append(row)
        save(out/"progress.json",rows)
        print(f"  {name} {row['status']} {row.get('backend','-')} {row.get('accuracy',{}).get('kind','-')}",flush=True)
    save(out/"results.json",{"suite":model.get("id",catalog.stem),"seconds":round(perf_counter()-started,3),
                             "cases":rows,"python_pde_fallback_enabled":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",type=Path,default=ROOT/"benchmarks/research/openfoam_only_v3.json")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.catalog,args.output)
