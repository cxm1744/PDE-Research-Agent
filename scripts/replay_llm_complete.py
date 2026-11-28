"""Execute only verified corrections to captured, supported model drafts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from benchmark_llm_drafts import ROOT, edits_needed, save
from benchmark_pde_fields import relative, spectral_reference
from services.research_case import read_field


def gold_field(name, xy, lx, ly, t):
    x,y=xy[:,:2].T
    k,j=2*np.pi/lx,2*np.pi/ly
    zero=np.zeros_like(x)
    if name=="G01":
        return (0.3+0.5*np.exp(-.02*(k*k+j*j)*t)*np.cos(k*(x-.4*t)+j*y))[:,None]
    if name=="G02":
        return (.2*np.exp(-.2*t)+.8*np.exp(-(.025*k*k+.01*(2*j)**2+.2)*t)*np.sin(k*x)*np.cos(2*j*y))[:,None]
    if name=="G03":
        return np.column_stack((zero,.38*np.exp(-.021*k*k*t)*np.cos(k*x),zero))
    if name=="G04":
        u=.36*np.exp(-.013*j*j*t)*np.sin(j*y)-.07*np.exp(-.013*(2*j)**2*t)*np.cos(2*j*y)
        return np.column_stack((u,zero,zero))
    if name=="G05":
        a=.6*np.exp(-.03*(k*k+j*j)*t)
        return np.column_stack((a*np.sin(k*x)*np.cos(j*y),-a*np.cos(k*x)*np.sin(j*y),zero))
    raise ValueError("No authored analytic solution for this case.")


def score_field(case,dest,result):
    reference="analytic" if case["track"]=="gold" else "independent_fourier_vorticity"
    lx,ly=case["box"]
    t=case["t"]
    if result.get("backend")=="periodic_scalar_fd":
        with np.load(dest/"baseline/fields.npz",allow_pickle=False) as array:
            p=np.column_stack((array["x"].ravel(),array["y"].ravel()))
            final=array["field"][-1].reshape(-1,1)
        weights=np.full(len(p),lx*ly/len(p))
    else:
        num=math.prod(case["grid"])
        native=dest/"case"
        p=read_field(native/"0/C",3,num)
        weights=read_field(native/"0/V",1,num)[:,0]
        final=read_field(native/result["acceptance"]["target_directory"]/"U",3,num)
    gap=None
    reference_checks=None
    if case["track"]=="gold":
        compare=gold_field(case["id"],p,lx,ly,t)
    else:
        modes={
            "C01":[[1,1,.05,"sin"],[2,0,.02,"cos"]],
            "C02":[[2,-1,.03,"cos"],[0,1,.06,"sin"]],
            "C03":[[0,2,-.2*ly/(4*np.pi),"cos"],[1,0,-.35*lx/(2*np.pi),"sin"]],
            "C04":[[1,0,.12,"sin"],[1,1,.035,"cos"],[0,1,.07,"sin"]],
        }[case["id"]]
        physical={"box":case["box"],"t":t,"nu":case["parameters"]["nu"],"psi":modes}
        levels=[spectral_reference(physical,p,n,steps) for n,steps in [(48,400),(72,400),(72,800)]]
        compare=levels[2]
        reference_checks={"spatial_gap":relative(levels[0],levels[1],weights),
                          "temporal_gap":relative(levels[1],levels[2],weights)}
        gap=max(reference_checks.values())
    np.savez_compressed(dest/"terminal_comparison.npz",points=p,computed=final,reference=compare,weights=weights)
    error=relative(final,compare,weights)
    limit=.03 if gap is None else .08
    return {"reference":reference,"reference_refinement_checks":reference_checks,"relative_l2":error,
            "threshold":limit,"result":"inconclusive" if gap is not None and gap>.01 else "passed" if error<=limit else "failed"}


def run_case(root,out,case,row):
    name=case["id"]
    expect=case["expected"]
    dto=json.loads((root/(name+".draft.json")).read_text(encoding="utf-8"))
    asked=case["question"].encode("utf-8")
    assert dto["source_sha256"]==sha256(asked).hexdigest()
    corrections=edits_needed(expect,dto["submission"])
    editable={"boundary","bounds","parameters.Lx","parameters.Ly"}
    if not set(corrections)<=editable:
        raise ValueError(f"Refusing to overwrite a non-format difference for {name}: {corrections}")
    submission=dto["submission"]
    if "bounds" in corrections:
        bounds=submission["bounds"]
        if isinstance(bounds,dict):
            original=[bounds["x"],bounds["y"]]
        elif isinstance(bounds,list) and len(bounds)==2 and all(isinstance(a,dict) for a in bounds):
            original=[[a["lower"],a["upper"]] for a in bounds]
        else:
            raise ValueError(f"Unrecognized bounds representation for {name}.")
        if original!=expect["bounds"]:
            raise ValueError(f"Not a format-only rewrite of bounds for {name}.")
        submission["bounds"]=expect["bounds"]
    if "boundary" in corrections:
        boundary=submission["boundary"]
        if isinstance(boundary,dict):
            if not boundary or any(str(value).casefold() not in ("periodic","cyclic") for value in boundary.values()):
                raise ValueError(f"Not a format-only rewrite of boundary for {name}.")
        elif not isinstance(boundary,str) or "periodic" not in boundary.casefold() or "non" in boundary.casefold():
            raise ValueError(f"Not a format-only rewrite of boundary for {name}.")
        submission["boundary"]="periodic"
    for index,var in enumerate(("Lx","Ly")):
        if "parameters."+var in corrections:
            if float(submission["parameters"][var])!=case["box"][index]:
                raise ValueError(f"Unexpected side length parameter for {name}.")
            del submission["parameters"][var]
    if edits_needed(expect,submission):
        raise ValueError(f"Revised {name} no longer matches the authored conditions.")
    question=out/(name+".txt")
    question.write_bytes(asked)
    review=out/(name+".review.json")
    save(review,dto)
    dest=out/name
    cmd=[sys.executable,str(ROOT/"src/research_cli.py"),"--question-file",str(question),
         "--review-plan",str(review),"--accept-review","--output",str(dest)]
    run=subprocess.run(cmd,cwd=ROOT,capture_output=True,encoding="utf-8",timeout=120)
    (out/(name+".stdout.txt")).write_text(run.stdout,encoding="utf-8")
    (out/(name+".stderr.txt")).write_text(run.stderr,encoding="utf-8")
    if run.returncode:
        raise ValueError(f"Reviewed solver run failed for {name}.")
    result=json.loads((dest/"results.json").read_text(encoding="utf-8"))
    verified=json.loads((dest/"equation_audit.json").read_text(encoding="utf-8"))
    if verified["structure_to_native"]["status"]!="matched" or result["acceptance"]["status"]!="passed" or result["llm"]["calls"]:
        raise ValueError(f"Did not verify solver inputs and terminal output for {name}.")
    if abs(result["acceptance"]["latest_saved_time"]-case["t"])>1e-12:
        raise ValueError(f"Wrong terminal time for {name}.")
    return {"id":name,"track":case["track"],"format_changes":corrections,"review_rounds":1,
            "new_model_calls":0,"native_match":True,"report":f"{name}/research_report.pdf",
            **score_field(case,dest,result)}


def main(root):
    dataset=json.loads((root/"dataset.json").read_text(encoding="utf-8"))
    results=json.loads((root/"results.json").read_text(encoding="utf-8"))
    rows={row["id"]:row for row in results["cases"]}
    out=root/"reviewed_replay"
    out.mkdir(exist_ok=False)
    selected=[case for case in dataset if case["scope"]=="supported"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(run_case,root,out,case,rows[case["id"]]):case["id"] for case in selected}
        scores=[]
        for index,job in enumerate(as_completed(tasks),1):
            try:
                score=job.result()
            except (ValueError,OSError,KeyError,subprocess.TimeoutExpired) as error:
                score={"id":tasks[job],"result":"not_verified","reason":str(error)}
            scores.append(score)
            print(f"[{index}/{len(tasks)}] {score['id']}: {score['result']}",flush=True)
    save(out/"results.json",{"scope":"Offline confirmed replay of supported captured drafts; no OpenFOAM tutorial retrieval.",
                             "scores":sorted(scores,key=lambda row:row["id"])})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    main(args.run.resolve())
