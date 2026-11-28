"""Rerun the frozen 10+10 original questions through live extraction and native retrieval."""

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from pydantic import ValidationError

from benchmark_llm_drafts import edits_needed, match, save
from replay_llm_complete import score_field
from benchmark_pde_fields import relative
from services.research_case import read_field
from services.research_algorithm_design import draft_algorithm_fallback
from services.research_flow_fallback import run_flow_algorithm
from services.research_generated_algorithm import run_reviewed
from services.research_router import _call_json
from services.research_tutorial_plan import INSTRUCTIONS,TutorialPlan,find_reference,grounding,normalize_explicit_notation
from services.research_tutorial_execution import execute_verified,periodic_payload
from services.research_vof_box import closed_dam_from_source,run_closed_dam


EXTRA_SCOPE={
    "G06":{"route":"walls","box":[3.,1.],"viscosity":.02,"end_time":.2,
           "horizontal_boundary":"periodic_x","top_speed":.4,"bottom_speed":0.,
           "initial_kind":"linear_shear","initial_shear_gradient":.4,
           "numerics":{"nx":30,"ny":20,"dt":.004}},
    "G09":{"route":"abc","side":2*math.pi,"viscosity":.03,"end_time":.16,"amplitude":.5,
           "numerics":{"nx":18,"ny":18,"nz":18,"dt":.004}},
    "C05":{"route":"walls","box":[.1,.1],"viscosity":.002,"end_time":.18,
           "horizontal_boundary":"stationary_side_walls","top_speed":.6,"bottom_speed":0.,
           "initial_kind":"rest","numerics":{"nx":32,"ny":32,"dt":.002}},
    "C06":{"route":"walls","box":[.2,.1],"viscosity":.003,"end_time":.2,
           "horizontal_boundary":"stationary_side_walls","top_speed":.35,"bottom_speed":-.15,
           "initial_kind":"rest","numerics":{"nx":40,"ny":20,"dt":.002}},
}


def contains_expected(gold,observed,prefix=""):
    if isinstance(gold,dict) and isinstance(observed,dict):
        return [field for key,value in gold.items()
                for field in contains_expected(value,observed.get(key),f"{prefix}.{key}" if prefix else key)]
    return [] if match(gold,observed) else [prefix]


def fidelity(plan,case):
    if plan.unresolved:
        return ["unresolved: "+item for item in plan.unresolved]
    if case["expected"] is not None:
        if plan.route!="periodic":
            return ["route"]
        return edits_needed(case["expected"],periodic_payload(plan))
    extra=EXTRA_SCOPE.get(case["id"])
    if extra is None:
        return ["no verified adapter for this original physics"]
    if plan.route!=extra["route"]:
        return ["route"]
    obj=plan.wall if plan.route=="walls" else plan.abc
    data=obj.model_dump(mode="json",exclude_none=True) if obj else {}
    expected={k:v for k,v in extra.items() if k!="route"}
    return contains_expected(expected,data)


def extract_one(case,out,saved_replies=None):
    row={"id":case["id"],"track":case["track"],"family":case["family"],"status":"draft_failed","usage":None}
    start=perf_counter()
    try:
        if saved_replies is not None:
            raw=(saved_replies/(row["id"]+".reply.txt")).read_text(encoding="utf-8")
            usage={"calls":0,"prompt_tokens":0,"completion_tokens":0,"total_tokens":0,"mode":"saved_live_reply"}
        else:
            raw,usage=_call_json(case["question"],INSTRUCTIONS,TutorialPlan.model_json_schema(),950)
        row["usage"]=usage
        (out/(row["id"]+".reply.txt")).write_text(raw or "",encoding="utf-8")
        normalized,edits=normalize_explicit_notation(json.loads(raw or ""),case["question"])
        plan=TutorialPlan.model_validate(normalized)
        save(out/(row["id"]+".plan.json"),plan.model_dump())
        row.update(status="drafted",route=plan.route,source_normalizations=edits,
                   valid_source_quotes=grounding(plan,case["question"]))
        return row,plan
    except (ValueError,ValidationError,RuntimeError) as error:
        row["reason"]=str(error) if isinstance(error,RuntimeError) else type(error).__name__
        return row,None
    finally:
        row["extract_seconds"]=round(perf_counter()-start,4)


def score_replayed(case, dest):
    actual=json.loads((dest/"results.json").read_text(encoding="utf-8"))
    if case["expected"] is not None:
        return score_field(case,dest,actual)
    if case["id"] not in {"G06","G09"}:
        return {"result":"not_scored","reason":"No matched refined reference for this case in this rerun."}
    extra=EXTRA_SCOPE[case["id"]]
    count=math.prod(extra["numerics"][key] for key in ("nx","ny","nz") if key in extra["numerics"])
    root=dest/"case"
    p=read_field(root/"0/C",3,count)
    u=read_field(root/actual["acceptance"]["target_directory"]/"U",3,count)
    v=read_field(root/"0/V",1,count)[:,0]
    if case["id"]=="G06":
        exact=np.column_stack((.4*p[:,1],np.zeros((count,2))))
    else:
        x,y,z=(2*np.pi*p/extra["side"]).T
        factor=.5*np.exp(-.03*(2*np.pi/extra["side"])**2*extra["end_time"])
        exact=factor*np.column_stack((np.sin(z)+np.cos(y),np.sin(x)+np.cos(z),np.sin(y)+np.cos(x)))
    error=relative(u,exact,v)
    np.savez_compressed(dest/"terminal_comparison.npz",points=p,computed=u,reference=exact,weights=v)
    return {"result":"passed" if error<=.03 else "failed","reference":"analytic",
            "relative_l2":error,"threshold":.03}


def score_generated(case, dest):
    if case["id"]!="G08":
        return {"result":"not_scored","reason":"No independent benchmark reference for this generated solve."}
    with np.load(dest/"fields.npz",allow_pickle=False) as archive:
        x,y=archive["x"],archive["y"]
        final=archive["field"][-1]
        t=float(archive["time"][-1])
    if final.shape!=(20,24) or not math.isclose(t,.24,abs_tol=1e-12):
        raise ValueError("The saved G08 grid or end time differs from the frozen question.")
    exact=np.sin(np.pi*x)*np.sin(np.pi*y)*math.exp(-.07*2*np.pi**2*.24)
    weights=np.full(final.size,2/final.size)
    error=relative(final.ravel(),exact.ravel(),weights)
    np.savez_compressed(dest/"terminal_comparison.npz",points=np.column_stack((x.ravel(),y.ravel())),
                        computed=final.ravel(),reference=exact.ravel(),weights=weights)
    return {"reference":"analytic","relative_l2":error,"threshold":.03,
            "result":"passed" if error<=.03 else "failed"}


def main(dataset,out,saved_replies=None,generated_fallback=False):
    if out.exists():
        raise ValueError("Use a fresh report directory.")
    raw=dataset.read_bytes()
    if saved_replies is not None and raw!=(saved_replies/"dataset.json").read_bytes():
        raise ValueError("Saved replies are tied to the exact same original questions.")
    cases=json.loads(raw)
    assert len(cases)==20 and sum(c["track"]=="gold" for c in cases)==10
    out.mkdir(parents=True)
    (out/"dataset.json").write_bytes(raw)
    root=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    index={c["id"]:c for c in cases}
    rows,plans={},{}
    started=perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(extract_one,c,out,saved_replies) for c in cases]
        for i,job in enumerate(as_completed(tasks),1):
            row,plan=job.result()
            rows[row["id"]]=row
            if plan:
                plans[row["id"]]=plan
            print(f"[read {i}/20] {row['id']}: {row['status']}",flush=True)
    # Load and use the original local Qwen/FAISS retrieval exactly once per query.
    for i,name in enumerate(sorted(rows),1):
        row=rows[name]
        if name not in plans:
            continue
        plan=plans[name]
        if plan.route in {"walls","abc"} and plan.suggested_solver not in {"icoFoam",None}:
            row["model_solver_hint"]=plan.suggested_solver
            plan=plan.model_copy(update={"suggested_solver":"icoFoam"})
            plans[name]=plan
        try:
            row["reference"]=find_reference(plan,root)
        except (OSError,ValueError,RuntimeError,TypeError,KeyError) as error:
            row["reference"]={"status":"error","reason":str(error)}
        try:
            row["review_differences"]=fidelity(plan,index[name])
            dam=closed_dam_from_source(index[name]["question"])
            if (dam and plan.suggested_solver=="interFoam" and
                    row["reference"].get("case")=="damBreak" and row["reference"].get("status")=="selected"):
                row["verified_closed_dam"]=dam
                row["source_normalizations"].append({"field":"closed_dam",
                    "before":"reference_only","after":"verified_vof_box",
                    "source":"Explicit wall, water box, material constants, time and geometry in the original."})
                row["review_differences"]=[]
        except (ValueError,TypeError,KeyError) as error:
            row["review_differences"]=[str(error)]
        print(f"[retrieve {i}/20] {name}: {row['reference']['status']}, "
              f"{len(row['review_differences'])} review issues",flush=True)

    approved=[]
    generated={}
    for name in sorted(rows):
        row=rows[name]
        if name not in plans:
            continue
        if row["review_differences"]:
            row["status"]="blocked_before_solver"
            if generated_fallback:
                question=index[name]["question"]
                before=perf_counter()
                try:
                    row["fallback_call_attempted"]=True
                    fallback=draft_algorithm_fallback(question,row["reference"])
                    key=next((key for key in ("generated_algorithm","flow_algorithm") if key in fallback),None)
                    if key is not None:
                        generated[name]=(key,fallback[key])
                        row["fallback_usage"]=fallback[key]["usage"]
                        save(out/(name+".generated-plan.json"),fallback[key])
                        approved.append(name)
                        print(f"[fallback] {name}: verified generated plan",flush=True)
                    else:
                        design=fallback["algorithm_design"]
                        row["fallback_reason"]=fallback.get("generated_algorithm_unavailable") or design.get("reason")
                        row["fallback_usage"]=design.get("usage")
                        row["design_status"]=design["status"]
                        row["design_artifact"]=name+".algorithm-design.json"
                        save(out/row["design_artifact"],design)
                        print(f"[fallback] {name}: {design['status']} (no solve)",flush=True)
                except (ValueError,TypeError,RuntimeError) as error:
                    row["fallback_reason"]=str(error)
                finally:
                    row["fallback_seconds"]=round(perf_counter()-before,4)
        else:
            approved.append(name)

    def run(name):
        row=rows[name]
        before=perf_counter()
        dest=out/name
        try:
            if name in generated:
                key,proposal=generated[name]
                if key=="flow_algorithm":
                    proof=run_flow_algorithm(index[name]["question"],proposal,dest)
                    row.update(status=proof["status"],backend=proof["solver_backend"],
                               numerical_settings_copied=proof["native_tutorial_files_used"],
                               report=f"{name}/research_report.pdf")
                    ref=proof["comparison"]
                    row["accuracy"]=({"result":ref["assessment"],"reference":"analytic",
                                      "relative_l2":ref["relative_l2"]["velocity"],"threshold":ref["threshold"]}
                                     if ref["kind"]=="analytic" else
                                     {"result":"not_scored","reason":"No independently matched relative error reference."})
                else:
                    proof=run_reviewed(index[name]["question"],proposal,dest)
                    row.update(status=proof["status"],backend="generated_algorithm",
                               numerical_settings_copied=proof["provenance"]["native_tutorial_files_used"],
                               report=f"{name}/research_report.pdf")
                    row["accuracy"]=score_generated(index[name],dest)
            elif "verified_closed_dam" in row:
                path=(root/row["reference"]["native_path"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Retrieved reference path is outside the native tutorials.")
                proof=run_closed_dam(dest,path,row["verified_closed_dam"])
                save(dest/"vof_report.json",proof|{"reference":row["reference"],"proposal":row["verified_closed_dam"]})
                (dest/"question_source.txt").write_text(index[name]["question"],encoding="utf-8")
                row.update(status="delivered",backend="interFoam",
                           numerical_settings_copied=proof["reference_files_copied_unchanged"],
                           report=f"{name}/vof_report.json",vof_delivery=proof,
                           accuracy={"result":"not_scored","reason":"No independently refined reference for this dam break."})
            else:
                proof=execute_verified(plans[name],row["reference"],root,index[name]["question"],dest)
                row.update(status="delivered" if proof["status"]=="passed" else "solver_failed",
                           numerical_settings_copied=proof["tutorial_files_used"],backend=proof["solver_backend"],
                           report=f"{name}/research_report.pdf")
                if row["status"]=="delivered":
                    row["accuracy"]=score_replayed(index[name],dest)
        except (ValueError,RuntimeError,OSError,KeyError,TypeError) as error:
            if row["status"]=="drafted":
                row["status"]=("solver_failed" if any((dest/"case"/filename).is_file()
                              for filename in ("log.interFoam","log.icoFoam")) else "blocked_before_solver")
            row["execution_note"]=str(error)
        row["execution_seconds"]=round(perf_counter()-before,4)
        return row

    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run,name) for name in approved]
        for i,job in enumerate(as_completed(tasks),1):
            row=job.result()
            print(f"[run {i}/{len(tasks)}] {row['id']}: {row['status']}",flush=True)
    ordered=[rows[c["id"]] for c in cases]
    save(out/"results.json",{"dataset_sha256":sha256(raw).hexdigest(),
                             "total_seconds":round(perf_counter()-started,3),
                             "saved_replies":str(saved_replies) if saved_replies else None,
                             "generated_fallback_enabled":generated_fallback,
                             "scope":"One initial draft per question; with fallback, one more model request for a blocked "
                                     "problem. Advisory designs never count as solves.",
                             "cases":ordered})
    lines=["# Tutorial-assisted rerun: frozen 10 + 10 questions","",
           "The source questions and reference labels were unchanged. A retrieval hit is not an execution pass.","",
           "| Case | Retrieved tutorial | Delivery | Accuracy | Reason |",
           "|---|---|---|---|---|"]
    for row in ordered:
        ref=row.get("reference",{})
        tutorial=ref.get("case","-")+"/"+ref["solver"] if ref.get("status")=="selected" else "-"
        accuracy=row.get("accuracy",{})
        why=row.get("execution_note") or row.get("reason") or "; ".join(row.get("review_differences",[]))
        result=accuracy.get("result","not_scored")
        if "relative_l2" in accuracy:
            result+=f" ({accuracy['relative_l2']:.4%})"
        lines.append(f"| {row['id']} | {tutorial} | {row['status']} | {result} | {why.replace('|','/')} |")
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--saved-replies",type=Path)
    parser.add_argument("--generated-fallback",action="store_true")
    config=parser.parse_args()
    main(config.dataset.resolve(),config.output.resolve(),
         config.saved_replies.resolve() if config.saved_replies else None,config.generated_fallback)
