"""Live tutorial/algorithm benchmark on 20 unseen, fully specified problems."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_llm_complete import make_question
from benchmark_llm_drafts import ROOT, edits_needed, save
from benchmark_pde_fields import analytical, relative, spectral_reference
from run_reviewed_flow_designs import relative as grid_relative, restrict
from verify_tutorial_replay import contains_expected, extract_one
from research_tutorial_cli import closed_dam_plan, execute_fallback, needs_algorithm_fallback
from services.research_algorithm_design import draft_algorithm_fallback
from services.research_case import read_field
from services.research_flow_fallback import parse_flow_source
from services.research_generated_algorithm import extract_explicit_problem
from services.research_reviewed_flow import compressible, incompressible
from services.research_tutorial_execution import execute_verified, periodic_payload
from services.research_tutorial_plan import find_reference
from services.research_vof_box import closed_dam_from_source, run_closed_dam


def read(path):
    return json.loads(path.read_bytes())


def cases_from(catalog):
    cases=[]
    for track in ("gold","challenge"):
        if len(catalog[track])!=10:
            raise ValueError("Need exactly ten per track.")
        for i,item in enumerate(catalog[track]):
            question,expected=make_question(item,i)
            cases.append(item|{"track":track,"question":question,"expected":expected,"family":item["name"]})
    if len({c["id"] for c in cases})!=20 or len({c["question"] for c in cases})!=20:
        raise ValueError("Duplicate id or question.")
    for c in cases:
        oracle=c["oracle"]
        if oracle in {"forced","channel","self_flow"}:
            inp=parse_flow_source(c["question"])
        elif oracle=="heat":
            p=extract_explicit_problem(c["question"])
            inp={"size":[p.lx,p.ly],"grid":[p.nx,p.ny],"dt":p.dt,"end":p.end}
        elif oracle=="self_vof":
            p=closed_dam_from_source(c["question"])
            if not p:
                raise ValueError("VOF input not fully specified.")
            inp={"size":[p["lx"],p["ly"]],"grid":[p["nx"],p["ny"]],"dt":p["dt"],"end":p["end"]}
        else:
            continue
        if inp["size"]!=c["box"] or inp["grid"]!=c["grid"] or inp["dt"]!=c["dt"] or inp["end"]!=c["t"]:
            raise ValueError(f"Benchmark source metadata differs for {c['id']}.")
    return cases


def check_native(case, plan):
    if plan.unresolved:
        return list(plan.unresolved)
    if case["expected"] is not None:
        return edits_needed(case["expected"],periodic_payload(plan)) if plan.route=="periodic" else ["route"]
    review=case.get("review")
    if not review or plan.route!=review["route"]:
        return ["route"]
    block=plan.wall if plan.route=="walls" else plan.abc
    return contains_expected({k:v for k,v in review.items() if k!="route"},
                             block.model_dump(mode="json",exclude_none=True) if block else {})


def native_arrays(dest, terminal, count, name="U", width=3):
    root=dest/"case"
    return (read_field(root/"0/C",3,count),read_field(root/terminal/name,width,count),
            read_field(root/"0/V",1,count)[:,0])


def execution_field(case,dest,backend):
    if backend=="icoFoam":
        result=read(dest/"results.json")
        a=result["acceptance"]
        return a["latest_saved_time"],native_arrays(dest,a["target_directory"],math.prod(case["grid"]))
    if backend=="generated_flow_algorithm":
        with np.load(dest/"terminal.npz",allow_pickle=False) as z:
            x,y=np.meshgrid(z["x"],z["y"])
            mask=z["mask"]
            p=np.column_stack((x[mask],y[mask]))
            w=np.full(len(p),math.prod(case["box"])/math.prod(case["grid"]))
            return float(z["t"]),(p,z["velocity"][:,mask].T,w)
    path=dest/("fields.npz" if backend=="generated_algorithm" else "baseline/fields.npz")
    with np.load(path,allow_pickle=False) as z:
        p=np.column_stack((z["x"].ravel(),z["y"].ravel()))
        return float(z["time"][-1]),(p,z["field"][-1].reshape(-1,1),
                                   np.full(len(p),math.prod(case["box"])/len(p)))


def exact(case,p,width):
    oracle=case["oracle"]
    x,y=p[:,:2].T
    t=case["t"]
    lx,ly=case["box"][:2]
    if oracle=="forced":
        return np.broadcast_to(np.asarray(case["u0"])+t*np.asarray(case["force"]),(len(p),width))
    if oracle=="channel":
        amp,nu=case["amp"],case["nu"]
        steady=case["fx"]/(2*nu)
        n=np.arange(1,202,2)
        sine=np.sin(np.outer(np.pi*y/ly,n))
        terms=8*ly**2*(amp-steady)/np.pi**3/n**3*np.exp(-nu*t*(n*np.pi/ly)**2)
        field=np.zeros((len(p),width))
        field[:,0]=steady*y*(ly-y)+sine@terms
        return field
    if oracle=="heat":
        (f,n),(g,m)=case["modes"]
        a,b=2*np.pi*n/lx,2*np.pi*m/ly
        return (case["amp"]*getattr(np,f)(a*x)*getattr(np,g)(b*y)*
                np.exp(-case["kappa"]*t*(a*a+b*b)))[:,None]
    if oracle=="scalar_fourier":
        return analytical(case,p)
    if oracle=="taylor":
        return analytical(case|{"side":lx,"family":"taylor_green_2d"},p)
    if oracle=="abc":
        return analytical(case|{"side":lx},p)
    z=np.zeros((len(p),width))
    if oracle=="shear":
        k=case["k"]*2*np.pi/lx
        z[:,1]=case["amp"]*np.cos(k*x)*np.exp(-t*case["nu"]*k*k)
    elif oracle=="couette":
        z[:,0]=case["gradient"]*y
    else:
        raise ValueError(f"Unknown analytic oracle {oracle}.")
    return z


def lattice(points, field, box, grid):
    nx,ny=grid
    i,j=np.rint(points[:,:2]/np.asarray(box)*np.asarray(grid)-.5).astype(int).T
    flat=j*nx+i
    if len(np.unique(flat))!=nx*ny or min(flat)<0 or max(flat)>=nx*ny:
        raise ValueError("Reference does not match a nested uniform grid.")
    arr=np.empty((nx*ny,field.shape[1]))
    arr[flat]=field
    return arr.T.reshape(field.shape[1],ny,nx)


def volume_average(fine, coarse_grid):
    """Conservative restriction also for a fractional refinement ratio."""
    nx,ny=coarse_grid
    def weights(coarse, fine):
        c=np.linspace(0,1,coarse+1)
        f=np.linspace(0,1,fine+1)
        return coarse*np.maximum(0.,np.minimum(c[1:,None],f[None,1:])-
                                 np.maximum(c[:-1,None],f[None,:-1]))
    wy=weights(ny,fine.shape[-2])
    wx=weights(nx,fine.shape[-1])
    return wy@fine@wx.T


def evaluate(case,dest,backend,plan,ref,root,vof=None):
    oracle=case["oracle"]
    if oracle in {"self_walls","self_vof"}:
        # VOF uses a 64-cell directional ceiling and the box edges stay aligned.
        # A 3:2 grid also fits; use volume overlap rather than index averaging.
        ratio=1.5 if vof is not None and max(case["grid"])>32 else 2
        fine_grid=[round(ratio*n) for n in case["grid"]]
        fine=dest/f"refinement-{fine_grid[0]}x{fine_grid[1]}"
        if vof is None:
            wall=plan.wall
            numerics=wall.numerics.model_copy(update=dict(nx=fine_grid[0],ny=fine_grid[1],dt=case["dt"]/2))
            fine_plan=plan.model_copy(update={"wall":wall.model_copy(update={"numerics":numerics})})
            proof=execute_verified(fine_plan,ref,root,case["question"],fine)
            if proof["status"]!="passed":
                raise ValueError("Finer wall run did not pass delivery checks.")
            terminal=lambda d:read(d/"results.json")["acceptance"]["target_directory"]
            fields=[("velocity","U",3)]
        else:
            native=root/ref["native_path"]
            proof=run_closed_dam(fine,native,vof|dict(nx=fine_grid[0],ny=fine_grid[1],dt=case["dt"]/2))
            save(fine/"vof_report.json",proof)
            terminal=lambda d:read(d/"vof_report.json")["terminal_directory"]
            fields=[("velocity","U",3),("water_fraction","alpha.water",1)]
        diffs={}
        for key,field,width in fields:
            a,u,_=native_arrays(dest,terminal(dest),math.prod(case["grid"]),field,width)
            b,v,_=native_arrays(fine,terminal(fine),math.prod(fine_grid),field,width)
            baseline=lattice(a,u,case["box"],case["grid"])
            reference=volume_average(lattice(b,v,case["box"],fine_grid),case["grid"])
            diffs[key]=grid_relative(baseline,reference,np.ones(baseline.shape[-2:],bool))
        return {"kind":"self_refinement","relative_l2":diffs,"reference_grid":fine_grid,
                "reference_dt":case["dt"]/2,"note":"Same method; space and time were refined together."}
    if oracle=="self_flow":
        c=read(dest/"results.json")["configuration"]
        solve=compressible if c["family"]=="compressible" else incompressible
        time_ratio=2 if c["family"]=="backward_step" else 4
        coarser_dt=solve(c,2,time_ratio)
        fine=solve(c,2,2*time_ratio)
        with np.load(dest/"terminal.npz",allow_pickle=False) as z:
            m=z["mask"]
            diffs={k:grid_relative(z[k],restrict(v,*m.shape),m)
                   for k,v in fine["fields"].items() if k!="pressure"}
            fine_gap={k:grid_relative(coarser_dt["fields"][k],fine["fields"][k],fine["mask"]) for k in diffs}
        np.savez_compressed(dest/"fine_reference.npz",x=fine["x"],y=fine["y"],**fine["fields"])
        return {"kind":"self_refinement","relative_l2":diffs,"fine_grid_time_gap":fine_gap,
                "reference_grid":[2*n for n in case["grid"]],"reference_dt":case["dt"]/(2*time_ratio)}
    t,(p,u,w)=execution_field(case,dest,backend)
    if not math.isclose(t,case["t"],rel_tol=0,abs_tol=1e-10):
        raise ValueError("Incorrect end time.")
    if oracle=="spectral":
        refs=[spectral_reference(case,p,n,steps) for n,steps in ((48,280),(72,280),(72,560))]
        ref_gap={"space":relative(refs[0],refs[1],w),"time":relative(refs[1],refs[2],w)}
        reference=refs[2]
        kind,threshold="independent_spectral",.08
    else:
        reference=exact(case,p,u.shape[1])
        kind,threshold="analytic",.03
        ref_gap={}
    err=relative(u,reference,w)
    np.savez_compressed(dest/"terminal_comparison.npz",points=p,computed=u,reference=reference,weights=w)
    return {"kind":kind,"relative_l2":{"field":err},"reference_gap":ref_gap,"threshold":threshold,
            "assessment":"inconclusive" if max(ref_gap.values(),default=0)>.01 else
                         ("passed" if err<=threshold else "failed")}


def route_case(case,row,plan,ref,root,out,allow_model=True):
    if plan is None:
        return
    before=perf_counter()
    name=case["id"]
    dest=out/name
    question=case["question"]
    try:
        dam=closed_dam_plan(plan,ref,question)
        issue=[] if dam else check_native(case,plan)
        row["native_review_differences"]=issue
        if dam:
            receipt=run_closed_dam(dest,root/ref["native_path"],dam)
            save(dest/"vof_report.json",receipt)
            (dest/"question_source.txt").write_bytes(question.encode())
            row.update(backend="interFoam",report=f"{name}/vof_report.json")
        elif not issue and not needs_algorithm_fallback(plan,ref,question):
            receipt=execute_verified(plan,ref,root,question,dest)
            if receipt["status"]!="passed":
                raise ValueError("OpenFOAM or local scalar run did not deliver.")
            row.update(backend=receipt["solver_backend"],report=f"{name}/research_report.pdf")
        elif allow_model:
            fallback=draft_algorithm_fallback(question,ref)
            key=next((q for q in ("generated_algorithm","flow_algorithm") if q in fallback),None)
            trace=fallback[key] if key else fallback["algorithm_design"]
            row["fallback_usage"]=trace.get("usage")
            save(out/(name+".fallback.json"),fallback)
            if not key:
                row.update(status="blocked_before_solver",reason=trace.get("reason") or
                           fallback.get("generated_algorithm_unavailable"),design_status=trace["status"])
                return
            execute_fallback(question,fallback,dest)
            row.update(backend="generated_flow_algorithm" if key=="flow_algorithm" else key,
                       report=f"{name}/research_report.pdf")
        else:
            return
        row.update(status="delivered",execution_seconds=perf_counter()-before)
        score_started=perf_counter()
        try:
            row["accuracy"]=evaluate(case,dest,row["backend"],plan,ref,root,dam)
        except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
            row["accuracy"]={"kind":"reference_unavailable","reason":str(error)}
        row["score_seconds"]=perf_counter()-score_started
    except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
        row.update(status="execution_failed" if dest.exists() else "blocked_before_solver",
                   reason=str(error))
    finally:
        row["execution_seconds"]=row.get("execution_seconds",perf_counter()-before)


def main(catalog,out,old):
    cases=cases_from(read(catalog))
    if old:
        previous={c["question"] for c in read(old)}
        assert not previous & {c["question"] for c in cases}
    out.mkdir(parents=True,exist_ok=False)
    save(out/"dataset.json",cases)
    started=perf_counter()
    plans={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks=[pool.submit(extract_one,c,out) for c in cases]
        for i,job in enumerate(as_completed(tasks),1):
            row,plan=job.result()
            plans[row["id"]]=(row,plan)
            print(f"[读题 {i}/20] {row['id']} {row['status']}",flush=True)
    root=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    for i,c in enumerate(cases,1):
        row,plan=plans[c["id"]]
        if plan:
            try:
                row["reference"]=find_reference(plan,root)
            except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
                row["reference"]={"status":"error","reason":str(error)}
        print(f"[检索 {i}/20] {c['id']} {row.get('reference',{}).get('status','no_plan')}",flush=True)
    results=[]
    for i,c in enumerate(cases,1):
        row,plan=plans[c["id"]]
        print(f"[实算与验收 {i}/20] {c['id']} {c['name']}",flush=True)
        route_case(c,row,plan,row.get("reference",{}),root,out)
        results.append(row)
        save(out/"progress.json",results)
        print(f"  {c['id']}: {row['status']}, {row.get('backend','—')}, {row.get('accuracy',{}).get('kind','—')}",
              flush=True)
    save(out/"results.json",{"dataset_sha256":sha256((out/"dataset.json").read_bytes()).hexdigest(),
                             "seconds":perf_counter()-started,"cases":results})


def resume_without_model(out):
    """Repeat only saved plans accepted by the corrected evaluator or refiner."""
    from services.research_tutorial_plan import TutorialPlan
    data=read(out/"results.json")
    checkpoint=out/"first-pass.json"
    if checkpoint.exists():
        raise ValueError("A continuation is already archived.")
    save(checkpoint,data)
    raw=(out/"dataset.json").read_bytes()
    if sha256(raw).hexdigest()!=data["dataset_sha256"]:
        raise ValueError("Dataset no longer matches the saved run.")
    index={c["id"]:c for c in json.loads(raw)}
    root=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    count=0
    start=perf_counter()
    for row in data["cases"]:
        name=row["id"]
        case=index[name]
        dest=out/name
        ref=row.get("reference",{})
        if row["status"]=="blocked_before_solver" and (out/(name+".plan.json")).is_file():
            plan=TutorialPlan.model_validate(read(out/(name+".plan.json")))
            if check_native(case,plan) or needs_algorithm_fallback(plan,ref,case["question"]):
                continue
            row["first_pass_status"]=row["status"]
            row["first_pass_reason"]=row.pop("reason",None)
            row.pop("design_status",None)
            print(f"[补验] {name} 使用原阅题与检索记录。",flush=True)
            route_case(case,row,plan,ref,root,out,allow_model=False)
            count+=1
        elif row["status"]=="delivered" and row.get("accuracy",{}).get("kind")=="reference_unavailable":
            plan=TutorialPlan.model_validate(read(out/(name+".plan.json")))
            old=row["accuracy"]
            timer=perf_counter()
            try:
                row["accuracy"]=evaluate(case,dest,row["backend"],plan,ref,root,
                                         closed_dam_plan(plan,ref,case["question"]))
            except (RuntimeError,ValueError,OSError,KeyError,TypeError) as error:
                row["accuracy"]={"kind":"reference_unavailable","reason":str(error)}
            row["first_pass_accuracy"]=old
            row["score_seconds"]+=perf_counter()-timer
            count+=1
        else:
            continue
        print(f"  {name}: {row['status']}, {row.get('accuracy',{}).get('kind','—')}",flush=True)
    elapsed=perf_counter()-start
    data.update(seconds=data["seconds"]+elapsed,initial_seconds=data["seconds"],
                continuation_seconds=elapsed,continued_cases=count)
    save(out/"results.json",data)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog",type=Path,default=ROOT/"benchmarks/research/complete_v2.json")
    parser.add_argument("--old",type=Path)
    parser.add_argument("--resume-without-model",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    cli=parser.parse_args()
    if cli.resume_without_model:
        resume_without_model(cli.output)
    else:
        main(cli.catalog,cli.output,cli.old)
