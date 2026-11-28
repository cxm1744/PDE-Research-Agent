"""Five actual Foundation v10 tutorials, five source-locked time-refinement rounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from services.research_case import _put, read_field, time_directories
from services.research_openfoam_library import _process, dump


QUESTIONS = (
    {"id":"R01","name":"启动方腔流","tutorial":"incompressible/icoFoam/cavity/cavity",
     "solver":"icoFoam","field":"U","width":3,"end":"0.072","base_steps":24},
    {"id":"R02","name":"法兰瞬态热扩散","tutorial":"basic/laplacianFoam/flange",
     "solver":"laplacianFoam","field":"T","width":1,"end":"0.12","base_steps":20},
    {"id":"R03","name":"pitzDaily 台阶通道标量输运","tutorial":"basic/scalarTransportFoam/pitzDaily",
     "solver":"scalarTransportFoam","field":"T","width":1,"end":"0.006","base_steps":20},
    {"id":"R04","name":"激波管密度演化","tutorial":"compressible/rhoCentralFoam/shockTube",
     "solver":"rhoCentralFoam","field":"rho","width":1,"end":"0.00012","base_steps":30},
    {"id":"R05","name":"带障碍物的溃坝","tutorial":"multiphase/interFoam/laminar/damBreak/damBreak",
     "solver":"interFoam","field":"U","width":3,"end":"0.036","base_steps":24},
)


def locked_hash(case):
    """Check exactly what both revisions share; only the time controls may change."""
    h=sha256()
    for folder in ("0","constant","system"):
        for p in sorted((case/folder).rglob("*")):
            if p.is_file() and p!=case/"system/controlDict":
                h.update(p.relative_to(case).as_posix().encode()+b"\0")
                h.update(sha256(p.read_bytes()).digest())
    return h.hexdigest()


def write_control(case, q, steps):
    dt=Fraction(q["end"])/steps
    _put(case,"system/controlDict",f"""application {q['solver']};
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {q['end']};
deltaT {float(dt):.16g};
adjustTimeStep no;
maxCo 1;
maxAlphaCo 1;
writeControl timeStep;
writeInterval {steps};
writeFormat ascii;
writePrecision 15;
timeFormat general;
timePrecision 12;
runTimeModifiable false;""")
    return float(dt)


def prepare(q, tutorials, case, *, grid_factor=1):
    source=(tutorials/q["tutorial"]).resolve()
    if not source.is_relative_to(tutorials):
        raise ValueError("教程路径不在 OpenFOAM 安装目录内。")
    case.mkdir()
    for folder in ("0","constant","system"):
        shutil.copytree(source/folder,case/folder)
    for inp in (case/"0").glob("*.orig"):
        shutil.copyfile(inp,inp.with_suffix(""))
    write_control(case,q,q["base_steps"])
    if grid_factor!=1:
        if q["solver"] not in {"icoFoam","rhoCentralFoam","interFoam"}:
            raise ValueError("这个教程的本轮策略不接受改网格。")
        path=case/"system/blockMeshDict"
        raw=path.read_text(encoding="ascii")
        pattern=r"(hex\s*\([^)]*\)\s*\()(\d+)\s+(\d+)\s+(\d+)(\)\s+simpleGrading\s*\(\s*1\s+1\s+1\s*\))"
        def finer(m):
            n=[int(x) for x in m.group(2,3,4)]
            return m[1]+" ".join(str(v*grid_factor if v>1 else v) for v in n)+m[5]
        text,k=re.subn(pattern,finer,raw)
        if k!=len(re.findall(r"\bhex\s*\(",raw)) or k==0:
            raise ValueError("只允许核验过的正交均匀网格块加密。")
        path.write_text(text,encoding="ascii",newline="\n")
    if q["solver"]=="laplacianFoam":
        shutil.copyfile(source/"flange.ans",case/"flange.ans")
        _process(case,["ansysToFoam","flange.ans","-scale","0.001"])
    elif q["solver"]=="scalarTransportFoam":
        _process(case,["blockMesh","-dict",str(tutorials/"resources/blockMesh/pitzDaily")])
    else:
        _process(case,["blockMesh"])
    if q["solver"] in {"rhoCentralFoam","interFoam"}:
        _process(case,["setFields"])
    for fun in ("writeCellCentres","writeCellVolumes"):
        _process(case,["postProcess","-func",fun,"-time","0"])
    points=read_field(case/"0/C",3)
    volumes=read_field(case/"0/V",1,len(points))[:,0]
    if not np.isfinite(volumes).all() or (volumes<=0).any():
        raise ValueError("教程网格未能校验正体积单元。")
    return points,volumes,locked_hash(case)


def simulate(pristine, signature, dest, q, steps, size, *, scheme="Euler"):
    dest.mkdir()
    case=dest/"case"
    case.mkdir()
    for folder in ("0","constant","system"):
        shutil.copytree(pristine/folder,case/folder)
    if locked_hash(case)!=signature:
        raise ValueError("本轮意外修改了教程初边值、网格或离散格式。")
    dt=write_control(case,q,steps)
    if scheme!="Euler":
        if scheme!="backward" or q["solver"] not in {"laplacianFoam","scalarTransportFoam"}:
            raise ValueError("这道题没有核验过该时间离散格式。")
        path=case/"system/fvSchemes"
        text,k=re.subn(r"(\bddtSchemes\s*\{\s*default\s+)Euler(\s*;)",r"\g<1>backward\2",
                       path.read_text(encoding="ascii"),count=1)
        if k!=1:
            raise ValueError("无法确认教程 Euler 时间格式。")
        path.write_text(text,encoding="ascii",newline="\n")
    tick=perf_counter()
    log=_process(case,[q["solver"]],timeout=250)
    text=log.read_text(encoding="utf-8",errors="replace")
    if not re.search(r"(?m)^End\s*$",text):
        raise ValueError("原生求解器没有正常结束。")
    # Do not infer completion from the exit code or a previously used time directory.
    dirs=[p for t,p in time_directories(case) if math.isclose(t,float(q["end"]),rel_tol=0,abs_tol=1e-10)]
    if len(dirs)!=1 or not (dirs[0]/q["field"]).is_file():
        raise ValueError("没有在原题终时刻写出目标场。")
    field=read_field(dirs[0]/q["field"],q["width"],size)
    if not np.isfinite(field).all():
        raise ValueError("原生求解结果出现非有限值。")
    cos=[float(s) for s in re.findall(r"(?m)^.*Courant Number.*?max:\s*([0-9.eE+-]+)",text)]
    meta={"steps":steps,"dt":dt,"end":float(q["end"]),"seconds":round(perf_counter()-tick,3),
          "max_reported_courant":max(cos) if cos else None,
          "fixed_inputs_sha256":signature,"solver":q["solver"],"terminal_field":q["field"],"time_scheme":scheme}
    np.save(dest/"terminal.npy",field,allow_pickle=False)
    return field,meta


def relative(a,b,vol,offset=None):
    target=b if offset is None else b-offset
    norm=float(np.sqrt(np.sum(target**2*vol[:,None])))
    if norm<=1e-14:
        raise ValueError("参考场尺度近零，不能给相对误差。")
    return float(np.sqrt(np.sum((a-b)**2*vol[:,None]))/norm)


def recommendation(meta,error,gap,round_number):
    if round_number==5:
        return None
    rationale=("终态差异仍高于两组参考的差异，继续缩小时间步以减少瞬态离散影响。" if error>gap else
               "已接近参考差异；下一轮仅作为稳健性对照，不能预先承诺误差继续下降。")
    return {"action":"halve_time_step","parent_round":round_number,"steps":2*meta["steps"],
            "dt":meta["dt"]/2,"reason":rationale,
            "text":f"保持网格、初边值、物理参数和终止时间；将时间步减半到 {meta['dt']/2:.8g}。{rationale}"}


def perform(root,q,tutorials):
    main=root/q["id"]
    main.mkdir()
    pristine=main/"prepared"
    points,vol,signature=prepare(q,tutorials,pristine)
    # References stay on the same spatial mesh: the test isolates temporal error.
    # Distinct steps keep the fifth round separate from its reference.
    refs=[]
    for factor in (32,64):
        field,meta=simulate(pristine,signature,main/f"reference-{factor}",q,
                            q["base_steps"]*factor,len(points))
        (main/f"reference-{factor}"/"meta.json").write_text(dump(meta),encoding="utf-8")
        refs.append(field)
    ref=refs[-1]
    offset=read_field(pristine/"0/T",1,len(points)) if q["solver"]=="laplacianFoam" else None
    gap=relative(refs[0],ref,vol,offset)
    history=[]
    for r in range(1,6):
        if r==1:
            steps=q["base_steps"]
            parent=None
        else:
            path=main/f"round-{r-1}"/"report.json"
            prior=json.loads(path.read_bytes())
            parent=prior["recommendation"]
            assert parent["parent_round"]==r-1 and parent["action"]=="halve_time_step"
            assert parent["steps"]==2*prior["steps"] and prior["fixed_inputs_sha256"]==signature
            steps=parent["steps"]
        dest=main/f"round-{r}"
        f,meta=simulate(pristine,signature,dest,q,steps,len(points))
        e=relative(f,ref,vol,offset)
        advice=recommendation(meta,e,gap,r)
        row=meta|{"round":r,"relative_l2_to_time_reference":e,"reference_gap":gap,
                  "parent_advice":parent,"recommendation":advice,"model_calls":0,"tokens":0}
        (dest/"report.json").write_text(dump(row),encoding="utf-8")
        lines=[f"# {q['name']} · 第 {r} 轮","",
               f"求解器：{q['solver']}。原生教程：{q['tutorial']}。",
               f"已算至 {q['end']}，实际时间步 {meta['dt']:.8g}，共 {steps} 步。网格与原题不变。",
               f"目标场：{q['field']}。同网格细步长参考的相对 L² 差异 {e:.5%}。",
               f"两组参考之间的相对差异：{gap:.5%}；这不是严格误差界。"]
        if parent:
            lines += ["","**执行上轮建议：** "+parent["text"]]
        if advice:
            lines += ["","**下一轮建议：** "+advice["text"]]
        else:
            lines += ["","本轮达到约定的第 5 轮。"]
        (dest/"report-zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        history.append(row)
        print(f"[{q['id']} · {r}/5] dt={meta['dt']:.7g}, 相对细步长差异={e:.5%}",flush=True)
    return {"question":q,"status":"complete","cells":len(points),"reference_gap":gap,
            "reference_dt":float(Fraction(q["end"])/(q["base_steps"]*64)),"rounds":history}


def broken(q,root,error):
    d=root/q["id"]
    completed=[json.loads(p.read_bytes()) for p in sorted(d.glob("round-*/report.json"))]
    return {"question":q,"status":"failed","reason":str(error),"rounds":completed}


def main(out,workers):
    root=out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    tutorials=Path(os.environ["FOAM_TUTORIALS"]).resolve()
    t=perf_counter()
    (root/"questions.json").write_text(dump(QUESTIONS),encoding="utf-8")
    answers={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(perform,root,q,tutorials):q for q in QUESTIONS}
        for idx,f in enumerate(as_completed(pending),1):
            q=pending[f]
            try:
                data=f.result()
            except (ValueError,OSError,RuntimeError,KeyError,TypeError) as error:
                data=broken(q,root,error)
            answers[q["id"]]=data
            print(f"[算例 {idx}/5] {q['id']}：{data['status']} {data.get('reason','')}",flush=True)
    rows=[answers[q["id"]] for q in QUESTIONS]
    (root/"results.json").write_text(dump({"seconds":round(perf_counter()-t,3),"model_calls":0,
                                         "tokens":0,"cases":rows}),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,choices=range(1,5),default=3)
    args=parser.parse_args()
    main(args.output,args.workers)
