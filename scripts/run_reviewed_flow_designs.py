"""Execute five reviewed benchmark designs bound to exact original questions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from services.research_reviewed_flow import incompressible, compressible
from services.research_reviewed_flow_report import comparison_line, report, PHYSICS, NEXT


def relative(current, reference, mask):
    denominator=np.linalg.norm(reference[...,mask])
    if denominator<=1e-14:
        raise ValueError("参考场的范数太小，无法计算相对误差。")
    return float(np.linalg.norm((current-reference)[...,mask])/denominator)


def restrict(array, ny, nx):
    return array.reshape(*array.shape[:-2],ny,2,nx,2).mean(axis=(-3,-1))


def compare(name,c,base,solve):
    mask=base["mask"]
    fields=base["fields"]
    if name in {"G07","G10"}:
        if name=="G07":
            y=base["y"][:,None]
            exact=c["force"][0]/(2*c["viscosity"])*y*(c["size"][1]-y)
            formula="与体力和上下无滑移匹配的稳态 Poiseuille 抛物线。"
        else:
            exact=c["velocity_initial"][0]+c["force"][0]*c["end"]
            formula="全域均匀的解析速度随恒定体力线性增长；计算没有删去空间项。"
        ref=np.stack((np.broadcast_to(exact,mask.shape),np.zeros(mask.shape)))
        error=relative(fields["velocity"],ref,mask)
        if error>.03:
            raise ValueError(f"{name} 解析对照的相对误差 {error:.3%} 超过 3%。")
        return {"kind":"analytic","description":formula,"threshold":.03,"relative_l2":{"velocity":error}}, {"velocity":ref}
    # Coarse vs restricted finer result, plus a time-step check on the finer
    # mesh. The result is a same-method sensitivity measurement, not exact error.
    ratio=2 if name=="C07" else 4
    fine=solve(c,2,ratio)
    finer_time=solve(c,2,2*ratio)
    refs={k:restrict(v,*mask.shape) for k,v in finer_time["fields"].items()}
    diffs={name:relative(value,refs[name],mask) for name,value in fields.items()}
    dt_diff={key:relative(fine["fields"][key],value,finer_time["mask"])
             for key,value in finer_time["fields"].items()}
    return {"kind":"same_method_refinement","reference_grid":[2*n for n in c["grid"]],
            "reference_dt":c["dt"]/(2*ratio),"time_probe_dt":c["dt"]/ratio,
            "relative_l2":diffs,"fine_grid_time_step_difference":dt_diff}, refs


def run(designs, dest):
    setups=json.loads((ROOT/"benchmarks/research/reviewed_design_flows.json").read_bytes())
    provenance={r["id"]:r for r in json.loads(designs.read_bytes())["designs"]}
    if set(provenance)!=set(setups):
        raise ValueError("这份审核入口仅接受已登记的五道原题。")
    for name,c in setups.items():
        d=provenance[name]
        if (d["status"]!="design_only" or d["executable"] or
                hashlib.sha256(d["original_question"].encode()).hexdigest()!=c["question_sha256"] or
                d["question_sha256"]!=c["question_sha256"]):
            raise ValueError(f"{name} 的原题或草案与登记的审核版本不一致。")
    started=perf_counter()
    dest.mkdir(parents=True,exist_ok=False)
    output=[]; figures=[]
    for i,(name,c) in enumerate(setups.items(),1):
        case_dir=dest/name
        case_dir.mkdir()
        d=provenance[name]
        (case_dir/"original_question.txt").write_bytes(d["original_question"].encode())
        (case_dir/"algorithm_design.json").write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
        (case_dir/"configuration.json").write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"[{i}/5] {name} {c['title']}：开始实算。",flush=True)
        try:
            start=perf_counter()
            solve=compressible if name=="C10" else incompressible
            result=solve(c)
            terminal=result["history"][-1]["t"]
            if not np.isclose(terminal,c["end"],rtol=0,atol=1e-12):
                raise ValueError("未到达原题终止时刻。")
            diag=result["diagnostics"]
            if name=="C10":
                if max(diag["relative_mass_drift"],diag["relative_total_energy_drift"])>1e-10:
                    raise ValueError("激波管的质量或总能量守恒检查失败。")
            elif (diag["max_divergence"]>1e-8 or diag["max_net_boundary_flux"]>1e-8 or
                  diag["max_prescribed_normal_velocity_error"]>1e-10 or
                  (name!="C07" and abs(diag["pressure_mean"])>1e-10)):
                raise ValueError("不可压流的散度、边界通量或压力约束未通过检查。")
            if name=="C09" and (diag["temperature_min"]<0 or diag["temperature_max"]>1 or
                                result["history"][-1]["energy"]<=0):
                raise ValueError("自然对流未通过温度范围或浮力响应检查。")
            if name=="G10":
                expected=list(range(0,round(c["end"]/c["dt"])+1,c["write_every"]))
                if list(result["snapshots"])!=expected:
                    raise ValueError("周期流的保存间隔与原题不一致。")
                np.savez_compressed(case_dir/"snapshots.npz",steps=expected,times=np.asarray(expected)*c["dt"],
                                    **{key:np.stack([s[key] for s in result["snapshots"].values()])
                                       for key in result["fields"]})
            solver_seconds=perf_counter()-start
            comparison,reference=compare(name,c,result,solve)
            np.savez_compressed(case_dir/"terminal.npz",x=result["x"],y=result["y"],
                                mask=result["mask"],t=terminal,**result["fields"],
                                **{f"reference_{k}":v for k,v in reference.items()})
            (case_dir/"history.json").write_text(json.dumps(result["history"],indent=2),encoding="utf-8")
            row={"id":name,"status":"delivered","title":c["title"],"method":c["method"],"grid":c["grid"],
                 "dt":c["dt"],"time":terminal,"question_sha256":c["question_sha256"],
                 "solver_seconds":solver_seconds,"solver_and_checks_seconds":perf_counter()-start,
                 "comparison":comparison,"diagnostics":diag,"model_calls":0}
            figures.append((name,row,result))
            print(f"[{i}/5] {name}：已算至 {terminal:g}。{comparison_line(row)}",flush=True)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            row={"id":name,"status":"failed","title":c["title"],"reason":str(exc),"model_calls":0}
            print(f"[{i}/5] {name}：{exc}",flush=True)
        output.append(row)
    if figures:
        report(dest,figures)
    run_seconds=perf_counter()-started
    (dest/"results.json").write_text(json.dumps({"run_seconds":run_seconds,"new_model_calls":0,
        "cases":output},ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    lines=["# 五份算法草案实算结果","",
           f"已实算交付 {len(figures)}/5；本地批次耗时 {run_seconds:.2f} 秒；新增模型调用 0。",
           "采用原题固定的基准网格和时间步。设计转为审核配置后，由本地数值代码执行。",""]
    for row in output:
        name=row["id"]
        lines.extend([f"## {name} {row['title']}",""])
        if row["status"]!="delivered":
            lines.extend([row["reason"],""])
            continue
        lines.extend([row["method"],comparison_line(row),PHYSICS[name],"后续建议："+NEXT[name],""])
        info=row["comparison"]
        if info["kind"]=="same_method_refinement":
            lines.extend([f"参考计算网格 {info['reference_grid']}、时间步 {info['reference_dt']:g}。"
                          "这里测的是同一方法的加密差异，不能作为真解误差。",""])
    (dest/"report-zh.md").write_text("\n".join(lines),encoding="utf-8")
    return len(figures)==len(setups)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--designs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit(0 if run(args.designs,args.output) else 1)
