"""Compare mesh/time/temporal-scheme refinements on five native OpenFOAM tutorials."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmark_tutorial_followups import QUESTIONS, dump, prepare, read_field, relative, simulate


SPATIAL={"R01","R04","R05"}
CAPS={1:1,2:3,3:5,4:7,5:10}


def blocks(path):
    txt=re.sub(r"/\*.*?\*/|//[^\n]*","",path.read_text(encoding="ascii"),flags=re.S)
    v=re.search(r"\bvertices\s*\((.*?)\)\s*;",txt,re.S)
    if not v:
        raise ValueError("未识别原始网格顶点。")
    values=np.array([[float(x) for x in s.split()] for s in re.findall(r"\(([^()]*)\)",v[1])])
    factor=re.search(r"\b(?:convertToMeters|scale)\s+([0-9.eE+-]+)\s*;",txt)
    values*=float(factor[1]) if factor else 1.
    result=[]
    for points,n in re.findall(r"\bhex\s*\(([^)]+)\)\s*\(([^)]+)\)",txt):
        corners=values[[int(a) for a in points.split()]]
        result.append((corners.min(axis=0),corners.max(axis=0),np.array([int(a) for a in n.split()])))
    if not result:
        raise ValueError("未识别原始块结构。")
    return result


def indexes(coords, geometry, factor):
    keys=np.full((len(coords),4),-1)
    for i,(lo,hi,original) in enumerate(geometry):
        counts=np.where(original>1,original*factor,original)
        grid=(coords-lo)/(hi-lo)*counts
        inside=np.all((grid>=0)&(grid<counts),axis=1)
        idcs=np.floor(grid[inside]).astype(int)
        if np.any(keys[inside,0]!=-1) or not np.allclose(grid[inside],idcs+.5,rtol=0,atol=1e-6):
            raise ValueError("单元中心无法对应到正交嵌套网格。")
        keys[inside,0]=i
        keys[inside,1:]=idcs
    if np.any(keys<0) or len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError("单元没有唯一的共同网格地址。")
    return keys


def prolongation(coarse,fine,cvol,fvol,geometry,factor,ref_factor):
    kc=indexes(coarse,geometry,factor)
    kf=indexes(fine,geometry,ref_factor)
    if ref_factor%factor:
        raise ValueError("细网格不能按整数倍映射。")
    ratio=ref_factor//factor
    expected=np.array([np.prod(np.where(n>1,ratio,1)) for _,_,n in geometry])
    for i,(_,_,dims) in enumerate(geometry):
        kf[kf[:,0]==i,1:]//=np.where(dims>1,ratio,1)
    by_cell={tuple(item):i for i,item in enumerate(kc)}
    ids=np.array([by_cell[tuple(item)] for item in kf])
    if (not np.array_equal(np.bincount(ids,minlength=len(cvol)),expected[kc[:,0]])
            or not np.allclose(np.bincount(ids,weights=fvol,minlength=len(cvol)),cvol,rtol=5e-8,atol=1e-15)):
        raise ValueError("跨网格映射没有保持原区域体积。")
    return ids


def save(path,data):
    path.write_text(dump(data),encoding="utf-8")


def state(steps,grid=1,scheme="Euler"):
    return {"steps":steps,"grid_factor":grid,"scheme":scheme}


def recommendation(q,row,round_no,gap,probe):
    if round_no==5:
        return None
    # Different numerical error scales lead to different time-step changes.
    # Reserve the final round for the user-requested decade reduction.
    old=row["configuration"]
    base=q["base_steps"]
    error=row["relative_l2"]
    cap=base*CAPS[round_no+1]
    gain_factor=3 if error>max(.012,4*gap) else 1.7
    n=cap if round_no==4 else min(cap,max(old["steps"]+1,math.ceil(old["steps"]*gain_factor)))
    time=old|{"steps":n}
    other=None
    if round_no<3 and q["id"] in SPATIAL and old["grid_factor"]==1:
        other=("mesh_refinement",old|{"grid_factor":2,"steps":max(old["steps"],2*base)})
    elif round_no<3 and q["id"] not in SPATIAL and old["scheme"]=="Euler":
        other=("time_scheme",old|{"scheme":"backward"})
    trials=[]
    key=other[0] if other else None
    if other:
        # Controlled probes are kept separate from the actual five rounds.
        for label,proposal in (other,("time_step",time)):
            phase=probe(label,proposal)
            trials.append(phase)
        alt,timing=trials
        # 2% 是相对当前轮的改善门槛。该策略优先考虑已证实有效的
        # 网格/格式改变，不等同于在所有候选中取最小差异。
        if alt.get("relative_l2",math.inf)<.98*error:
            choice,action=other[1],key
            reason=("候选验算支持优先处理空间离散或时间格式；后续轮次继续缩小时间步。"
                    "如果网格加密需要限步，同时执行稳定性限步。")
        else:
            choice,action=time,"time_step"
            reason=("另一策略的试跑没有达到本轮 2% 改善门槛；保留原网格或格式，继续控制时间误差。"
                    if timing.get("relative_l2",math.inf)<error else
                    "两项试验均未确认改善；下一轮保留原网格和格式，缩短时间步作对照。")
    else:
        choice,action=time,"time_step"
        if round_no==4:
            reason="完成约定的十倍步长跨度，原题不变。"
        else:
            reason=("差异高于参考差异，增大时间分辨率。" if error>gap else
                    "已接近参考差异，以更细步长检验数值敏感性，不能预先承诺继续改善。")
    return {"action":action,"parent_round":round_no,"configuration":choice,"reason":reason,
            "trials":trials,"previous_relative_l2":error}


def perform(root,q,tutorials):
    tick=perf_counter()
    dest=root/q["id"]
    dest.mkdir()
    spatial=q["id"] in SPATIAL
    prepared={}
    for g in ((1,2,4) if spatial else (1,)):
        directory=dest/f"prepared-g{g}"
        points,vol,lock=prepare(q,tutorials,directory,grid_factor=g)
        prepared[g]=(directory,points,vol,lock)
    gref=4 if spatial else 1
    _,points,weights,_=prepared[gref]
    remap={}
    if spatial:
        geom=blocks(prepared[1][0]/"system/blockMeshDict")
        for g in (1,2):
            file,xy,vol,_=prepared[g]
            remap[g]=prolongation(xy,points,vol,weights,geom,g,gref)
    offset=read_field(prepared[gref][0]/"0/T",1,len(weights)) if q["id"]=="R02" else None
    cost={"solve_seconds":0.,"reference_solver_seconds":0.,"probe_solver_seconds":0.,"probes":0}
    def solve(path,cfg,key):
        src,xy,vol,lock=prepared[cfg["grid_factor"]]
        f,m=simulate(src,lock,path,q,cfg["steps"],len(xy),scheme=cfg["scheme"])
        cost[key]+=m["seconds"]
        return (f[remap[cfg["grid_factor"]]] if cfg["grid_factor"] in remap else f),m
    ref_scheme="Euler" if spatial else "backward"
    multiples=(12,22) if spatial else (32,64)
    print(f"[{q['id']}] 建立共同参考：网格 ×{gref}；参考步数 {q['base_steps']*multiples[0]} / {q['base_steps']*multiples[1]}",flush=True)
    refs=[]
    for i,mult in enumerate(multiples,1):
        f,m=solve(dest/f"reference-{i}",state(q["base_steps"]*mult,gref,ref_scheme),"reference_solver_seconds")
        save(dest/f"reference-{i}"/"meta.json",m)
        refs.append(f)
    gap=relative(refs[0],refs[1],weights,offset)
    rows=[]
    for r in range(1,6):
        if r==1:
            parent=None
            cfg=state(q["base_steps"])
        else:
            last=json.loads((dest/f"round-{r-1}"/"report.json").read_bytes())
            parent=last["recommendation"]
            if parent["parent_round"]!=r-1:
                raise ValueError("下一轮没有连接到正确的上一轮。")
            cfg=parent["configuration"]
        output=dest/f"round-{r}"
        field,meta=solve(output,cfg,"solve_seconds")
        e=relative(field,refs[1],weights,offset)
        alternate=relative(field,refs[0],weights,offset)
        data=meta|{"round":r,"relative_l2":e,"relative_l2_alternate":alternate,
                   "configuration":cfg,"cells":len(prepared[cfg["grid_factor"]][1]),"parent":parent}
        def probe(kind, proposal):
            d=output/("probe-"+kind)
            cost["probes"]+=1
            try:
                u,p=solve(d,proposal,"probe_solver_seconds")
                measurement={"configuration":proposal,"relative_l2":relative(u,refs[1],weights,offset),
                             "seconds":p["seconds"],"status":"done"}
            except (ValueError,OSError,RuntimeError) as error:
                measurement={"configuration":proposal,"status":"rejected","reason":str(error)}
            save(d/"measurement.json",measurement)
            return measurement
        data["recommendation"]=recommendation(q,data,r,gap,probe)
        save(output/"report.json",data)
        print(f"[{q['id']} · {r}/5] 网格×{cfg['grid_factor']} {cfg['scheme']} dt={meta['dt']:.8g} "
              f"差异={e:.5%} 下一步={(data['recommendation'] or {}).get('action','结束')}",flush=True)
        rows.append(data)
    return {"question":q,"status":"complete","rounds":rows,"reference_gap":gap,"reference_grid_factor":gref,
            "reference_steps":[q["base_steps"]*m for m in multiples],"reference_scheme":ref_scheme,
            "reference_dt":float(Fraction(q["end"])/(q["base_steps"]*multiples[-1])),
            "cost":cost,"wall_seconds":round(perf_counter()-tick,3),"model_calls":0,"tokens":0}


def main(out,workers,ids):
    root=out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    base=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    chosen=[q for q in QUESTIONS if not ids or q["id"] in ids]
    tick=perf_counter()
    result={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(perform,root,q,base):q for q in chosen}
        for index,task in enumerate(as_completed(tasks),1):
            q=tasks[task]
            try:
                row=task.result()
            except (ValueError,OSError,RuntimeError,KeyError,TypeError) as reason:
                found=[json.loads(f.read_bytes()) for f in sorted((root/q["id"]).glob("round-*/report.json"))]
                row={"question":q,"status":"failed","reason":str(reason),"rounds":found}
            result[q["id"]]=row
            save(root/"progress.json",result)
            print(f"[算例 {index}/{len(chosen)}] {q['id']} {row['status']} {row.get('reason','')}",flush=True)
    save(root/"results.json",{"cases":[result[q["id"]] for q in chosen],"seconds":round(perf_counter()-tick,3),
                             "model_calls":0,"tokens":0})


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--workers",type=int,choices=range(1,5),default=3)
    cli.add_argument("--cases",nargs="+",choices=[q["id"] for q in QUESTIONS])
    args=cli.parse_args()
    main(args.output,args.workers,args.cases)
