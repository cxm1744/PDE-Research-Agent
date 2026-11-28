"""Durable equation study archives; prior solver artifacts are kept intact."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from uuid import uuid4

import numpy as np


def _read(path):
    return json.loads(path.read_bytes())


def _json(obj):
    return json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n"


def _digest(path):
    with path.open("rb") as f:
        digest=sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def _suggestion(folder, data):
    for name in ("next","recommendation"):
        if isinstance(data.get(name),str) and data[name].strip():
            return data[name]
    if isinstance(data.get("recommendations"),list) and data["recommendations"]:
        return "；".join(str(s) for s in data["recommendations"])
    for fname in ("research_report.md","study_report.md","followup_report.md"):
        if not (folder/fname).is_file():
            continue
        armed=False
        for line in (folder/fname).read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                armed=any(s in line.lower() for s in ("下一步","next experiment","recommendation","next direction"))
            elif armed and line.strip():
                return line.removeprefix("- ").strip()
    return None


def _native(spec):
    if spec.get("backend") in {"periodic_scalar_fd","openfoam_periodic_scalar"}:
        kx=spec.get("diffusivity_x")
        ky=spec.get("diffusivity_y")
        kx=spec.get("diffusivity",0.) if kx is None else kx
        ky=spec.get("diffusivity",0.) if ky is None else ky
        pure=not any(spec.get(k,0.) for k in ("drift_x","drift_y","reaction")) and kx==ky
        family="heat_2d" if pure else "transport_2d"
        return family,dict(domain=[spec["length_x"],spec["length_y"]],
                           grid=[spec["nx"],spec["ny"]],dt=spec["delta_t"],end=spec["end_time"],
                           boundary=["periodic","periodic"],coefficients={"diffusivity":kx} if pure else
                           dict(diffusivity_x=kx,diffusivity_y=ky,drift_x=spec["drift_x"],
                                drift_y=spec["drift_y"],reaction=spec["reaction"]),
                           initial=spec["initial"],field=spec["field"],write_every=spec.get("write_every"))
    if spec.get("equation")!="incompressible_navier_stokes":
        raise ValueError("未识别归档结果的控制方程。")
    dim=spec["dimension"]
    if dim not in (2,3):
        raise ValueError("未识别归档结果的维数。")
    lx=spec["length"]
    nx=spec["cells_per_axis"]
    kind=spec["benchmark"]
    bc=(["periodic"]*dim if kind in {"abc_3d","periodic_2d","taylor_green_2d"} else
        dict(type=kind,periodic_x=spec.get("walls_periodic_x"),top_speed=spec.get("top_speed"),
             bottom_speed=spec.get("bottom_speed")))
    return f"incompressible_{dim}d",dict(
        domain=[lx]*3 if dim==3 else [lx,spec.get("length_y") or lx],
        grid=[nx]*3 if dim==3 else [nx,spec.get("cells_y") or nx],
        dt=spec["delta_t"],end=spec["end_time"],boundary=bc,
        coefficients=dict(viscosity=spec["viscosity"],force=[0,0] if dim==2 else [0,0,0]),
        initial=spec.get("initial_condition") or dict(benchmark=kind,amplitude=spec.get("amplitude"),
                                                    shear_gradient=spec.get("initial_shear_gradient")),
        write_every=spec.get("write_every"))


def _generated_flow(c):
    route=c["family"]
    coeff=dict(viscosity=c["viscosity"])
    if route=="boussinesq":
        family="boussinesq_2d"
        term=c["thermal"]
        coeff.update({key:term[key] for key in ("diffusivity","buoyancy","reference")})
        bc=dict(velocity="no_slip",temperature=[term["left"],term["right"],"adiabatic","adiabatic"])
        initial={"velocity":"rest","temperature":term["initial"]}
    elif route=="compressible":
        family="compressible_2d"
        coeff.update({key:c[key] for key in ("gamma","gas_constant","conductivity")})
        bc=["stationary_adiabatic_no_slip","periodic"]
        initial={key:c[key] for key in ("left","right","split")}
    else:
        family="incompressible_2d"
        coeff["force"]=c.get("force",[0,0])
        bc=dict(periodic=c["periodic"],walls="no_slip",step=c.get("step"),inlet=c.get("inlet"),
                outlet_pressure=0 if "step" in c else None)
        initial=dict(kind=c["initial"],velocity=c.get("velocity_initial"),parabolic_scale=c.get("parabolic_scale"))
    cfg=dict(domain=c["size"],grid=c["grid"],dt=c["dt"],end=c["end"],boundary=bc,
             coefficients=coeff,initial=initial,write_every=c.get("write_every"))
    return family,cfg


EQUATIONS={
    "heat_2d":"二维常系数热扩散方程",
    "transport_2d":"二维常系数标量对流、扩散与反应方程",
    "incompressible_2d":"二维不可压 Navier–Stokes 方程",
    "incompressible_3d":"三维不可压 Navier–Stokes 方程",
    "boussinesq_2d":"二维 Boussinesq 自然对流方程",
    "compressible_2d":"二维黏性导热可压缩 Navier–Stokes 方程",
    "burgers_2d":"二维双分量黏性 Burgers 方程",
    "allen_cahn_disk":"二维圆盘 Allen–Cahn 方程",
    "vof_2d":"二维不可压两相 VOF 方程",
}


def inspect_run(folder):
    """Read successful run metadata without using model prose to classify physics."""
    if (folder/"results.json").is_file():
        result_name,pdf_name="results.json","research_report.pdf"
        d=_read(folder/result_name)
        terminal=d.get("terminal",d.get("final_metrics",{})) or {}
        acceptance=d.get("acceptance",{})
        metrics={}
        if d.get("source") in {"native_openfoam_flow","native_openfoam_extra"} and d.get("status")=="delivered":
            f=d["configuration"]["flow"]
            if f["family"]=="burgers_2d":
                family="burgers_2d"
                c=dict(domain=f["size"],grid=f["grid"],dt=f["dt"],end=f["end"],
                       boundary="dirichlet_zero",coefficients={"viscosity":f["viscosity"]},initial=f["initial"])
            elif f["family"]=="allen_cahn_disk":
                family="allen_cahn_disk"
                c=dict(domain={"radius2":f["radius2"]},grid=d["shape"],dt=f["dt"],end=f["end"],
                       boundary="dirichlet_zero",coefficients={"diffusivity":f["diffusivity"],"rate":f["rate"]},
                       initial={"amplitude":f["amplitude"],"wave":f["wave"]})
            else:
                family,c=_generated_flow(f)
            solver="OpenFOAM "+d["backend"]
            t=terminal["time"]
            metrics=d.get("validation") or {}
        elif d.get("source")=="native_openfoam_scalar" and d.get("status")=="delivered":
            cfg=d["configuration"]
            if d["backend"]=="laplacianFoam":
                p=cfg["problem"]
                family="heat_2d"
                c=dict(domain=[p["lx"],p["ly"]],grid=[p["nx"],p["ny"]],dt=p["dt"],end=p["end"],
                       boundary=p["boundaries"],coefficients={"diffusivity":p["diffusivity"]},
                       initial=p["initial"],field=p["field"])
            else:
                family,c=_native(cfg["specification"])
            solver="OpenFOAM "+d["backend"]
            t=terminal["time"]
        elif d.get("source")=="generated_algorithm" and d.get("status")=="delivered":
            p=d["problem"]
            family="heat_2d"
            c=dict(domain=[p["lx"],p["ly"]],grid=[p["nx"],p["ny"]],dt=p["dt"],end=p["end"],
                   boundary=p["boundaries"],coefficients={"diffusivity":p["diffusivity"]},
                   initial=p["initial"],field=p["field"])
            solver="本地生成热扩散方案"
            t=terminal["time"]
        elif d.get("solver_backend")=="generated_flow_algorithm" and d.get("status")=="delivered":
            family,c=_generated_flow(d["configuration"])
            solver="本地生成流动方案"
            t=d["time"]
            metrics=d.get("comparison",{}) or {}
        elif acceptance.get("status")=="passed":
            family,c=_native(d["specification"])
            solver="本地标量求解器" if d.get("backend")=="periodic_scalar_fd" else "OpenFOAM"
            t=acceptance["latest_saved_time"]
            metrics=d.get("accuracy",{}) or {}
        else:
            raise ValueError("这次运行未通过交付验收。")
        if terminal.get("relative_l2_error") is not None:
            metrics={"kind":"analytic","relative_l2":{"field":terminal["relative_l2_error"]}}
    elif (folder/"study_results.json").is_file() or (folder/"followup_results.json").is_file():
        mode="study" if (folder/"study_results.json").is_file() else "followup"
        result_name,pdf_name=f"{mode}_results.json",f"{mode}_report.pdf"
        d=_read(folder/result_name)
        allowed={"complete"} if mode=="study" else {"observed","stopped"}
        if d.get("status") not in allowed:
            raise ValueError("未完成的对照实验不能作为实算结果归档。")
        family,c=_native(d.get("base_specification") or d["base"])
        subruns=d.get("extra_runs") if mode=="followup" else [
            {"name":name,**r} for name,r in d.get("runs",{}).items()
        ]
        c["subruns"]=[{k:r[k] for k in ("name","grid","delta_t","status") if k in r} for r in subruns or []]
        solver=("网格与时间步对照" if mode=="study" else
                "预算内追加实验" if d["status"]=="observed" else "预算决策，未追加求解")
        metrics={"kind":"study","details_link":result_name}
        t=c["end"]
    elif (folder/"vof_report.json").is_file():
        d=_read(folder/"vof_report.json")
        from .research_vof_box import closed_dam_from_source
        p=d.get("source_conditions")
        if not p and (folder/"question_source.txt").is_file():
            p=closed_dam_from_source((folder/"question_source.txt").read_text(encoding="utf-8"))
        if d.get("status")!="passed" or not p:
            raise ValueError("两相报告缺少已完成的原题运行记录。")
        family="vof_2d"
        c=dict(domain=[p["lx"],p["ly"]],grid=[p["nx"],p["ny"]],dt=p["dt"],end=p["end"],
               boundary="closed_no_slip",coefficients={key:p[key] for key in
                   ("rho_w","rho_a","mu_w","mu_a","sigma","gravity")},initial=[p["wx"],p["wy"]])
        t=d["terminal_time"]
        solver="OpenFOAM interFoam"
        metrics={"kind":"none"}
        result_name,pdf_name="vof_report.json",None
    else:
        raise ValueError("没有找到可归档的求解结果。")
    if not math.isclose(float(t),float(c["end"]),rel_tol=0,abs_tol=1e-10):
        raise ValueError("保存的时间不等于原题终止时间。")
    if pdf_name and not (folder/pdf_name).is_file():
        raise ValueError("原始报告 PDF 缺失。")
    source=next((f for f in ("original_question.txt","question_source.txt","original_problem.json",
                            "equation_submission.json") if (folder/f).is_file()),None)
    return dict(equation_key=family,settings=c,solver=solver,time=t,metrics=metrics,
                next=_suggestion(folder,d),source_file=source,source_sha256=_digest(folder/source) if source else None,
                result_file=result_name,result_sha256=_digest(folder/result_name),original_pdf=pdf_name,
                pdf_sha256=_digest(folder/pdf_name) if pdf_name else None)


def differences(old,new,prefix=""):
    if isinstance(old,dict) and isinstance(new,dict):
        out=[]
        for key in sorted(old.keys() | new.keys()):
            out+=differences(old.get(key),new.get(key),f"{prefix}.{key}" if prefix else key)
        return out
    return [] if old==new else [{"setting":prefix,"before":old,"after":new}]


@contextmanager
def _locked(root):
    lock=root/".update.lock"
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:
        raise ValueError("此研究档案正在更新，稍后可重试。") from None
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def study_parent(root, parent=None, following=False):
    manifest=root/"study.json"
    if not manifest.is_file():
        if parent or following:
            raise ValueError("需要先归档一轮结果，才能选择上一轮或跟进建议。")
        return None
    m=_read(manifest)
    selected=next((e for e in m["runs"] if e["id"]==(parent or m["runs"][-1]["id"])),None)
    if not selected:
        raise ValueError("找不到指定的父运行。")
    if following and not selected.get("next"):
        raise ValueError("选中的报告没有记录可跟进的下一步建议。")
    return selected


def prepare_study_run(root, parent=None, follow=False):
    """求解前固定父轮次，避免计算期间新归档的结果改变本轮来源。"""
    root=root.resolve()
    prior=study_parent(root,parent,follow)
    pending=root/".incoming"
    pending.mkdir(parents=True,exist_ok=True)
    return pending/uuid4().hex,prior["id"] if prior else None


def followup_parent(root, source, chosen=None):
    """Tie the numerical follow-up to the exact archived source experiment."""
    root,source=root.resolve(),source.resolve()
    manifest=_read(root/"study.json")
    digest=_digest(source/"study_results.json")
    candidates=[r for r in manifest["runs"] if r["result_file"]=="study_results.json" and
                r["result_sha256"]==digest]
    matched=next((r for r in candidates if r["id"]==chosen),None) if chosen else (
        candidates[-1] if candidates else None
    )
    if not matched:
        raise ValueError("续算来源须先归档，父运行必须与所用对照报告一致。")
    return matched["id"]


def add_study_arguments(parser):
    """两个求解入口共用同一组归档参数。"""
    parser.add_argument("--study-dir", type=Path, help="Archive completed runs in a long-term equation study")
    parser.add_argument("--study-parent", help="Prior run ID (default: latest)")
    parser.add_argument("--study-note", default="", help="Purpose of this run")
    parser.add_argument("--follow-recommendation", action="store_true", help="Record the prior report suggestion")


def configure_study_archive(args, *, can_run, followup_source=None, error_stream=None):
    """实算先写待归档目录；返回的收尾函数只在求解成功后更新档案。"""
    if not args.study_dir:
        if args.study_parent or args.study_note or args.follow_recommendation:
            raise ValueError("续算参数需要 --study-dir。")
        return lambda code: code
    if args.output is not None or not can_run:
        raise ValueError("--study-dir 只用于实算，并代替 --output。")
    if followup_source:
        # 预算续算必须指向实际读到的对照报告，不能按“最新一轮”猜测来源。
        args.study_parent = followup_parent(args.study_dir, followup_source, args.study_parent)
        args.follow_recommendation = True
    args.output, parent = prepare_study_run(args.study_dir, args.study_parent, args.follow_recommendation)

    def finish(code):
        if code != 0:
            return code
        try:
            pdf = append_run(args.study_dir, args.output, parent=parent,
                             follow=args.follow_recommendation, note=args.study_note,
                             adopt=True, initial=parent is None)
        except (OSError, ValueError, RuntimeError, KeyError, ImportError) as error:
            print(f"求解已完成，档案未更新：{error}；计算目录：{args.output}", file=error_stream)
            return 2
        print(f"累计研究报告：{pdf}")
        return code

    return finish


def append_run(root, source, *, parent=None, follow=False, note="", adopt=False, initial=False):
    """校验方程和来源，保留原文件，再发布累计报告的新版本。"""
    from .research_history_report import write_revision

    root,source=root.resolve(),source.resolve()
    if root.is_relative_to(source) or (source.is_relative_to(root) and
                                      not (adopt and source.parent==root/".incoming")):
        raise ValueError("来源不能包含研究档案或是档案中已登记的记录。")
    if adopt and source.parent!=root/".incoming":
        raise ValueError("只能收录本档案待登记的计算目录。")
    entry=inspect_run(source)
    root.mkdir(parents=True,exist_ok=True)
    with _locked(root):
        mfile=root/"study.json"
        manifest=_read(mfile) if mfile.is_file() else {"version":1,"runs":[],"equation_key":entry["equation_key"]}
        if initial and manifest["runs"]:
            raise ValueError("本轮开始后档案已有其他基准，请指定父运行再追加。")
        if manifest["equation_key"]!=entry["equation_key"]:
            raise ValueError(f"本次是{EQUATIONS[entry['equation_key']]}，与档案的{EQUATIONS[manifest['equation_key']]}不同。")
        previous=study_parent(root,parent,follow)
        seq=len(manifest["runs"])+1
        name=f"R{seq:03d}"
        # 版本序号用于阅读；随机后缀避免一次未完成的写入挡住后续追加。
        suffix=f"{name}-{uuid4().hex[:8]}"
        archive=root/"runs"/suffix
        revision=root/"revisions"/suffix
        archive.parent.mkdir(exist_ok=True)
        if adopt:
            source.rename(archive)
        else:
            for item in source.rglob("*"):
                if item.is_symlink():
                    raise ValueError(f"计算目录含符号链接，不能直接归档：{item.name}")
            shutil.copytree(source,archive)
        entry.update(id=name,path=archive.relative_to(root).as_posix(),parent=previous["id"] if previous else None,
                     archived_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     kind="followup" if follow else "update" if previous else "baseline",
                     followed_recommendation=previous["next"] if follow else None,note=note.strip(),
                     changes=differences(previous["settings"],entry["settings"]) if previous else [])
        manifest["runs"].append(entry)
        manifest["latest_report"]=(revision/"study-report-zh.pdf").relative_to(root).as_posix()
        manifest["latest_summary"]=(revision/"study-report-zh.md").relative_to(root).as_posix()
        try:
            # 校验历轮原件并生成 PDF 后，再原子替换指向最新版本的清单。
            for run in manifest["runs"]:
                base=root/run["path"]
                if any(filename and _digest(base/filename)!=digest for filename,digest in (
                        (run["result_file"],run["result_sha256"]),
                        (run["source_file"],run["source_sha256"]),
                        (run["original_pdf"],run["pdf_sha256"]))):
                    raise ValueError(f"{run['id']} 的原题、结果或报告发生变化，未更新累计版本。")
            revision.mkdir(parents=True,exist_ok=False)
            write_revision(root,revision,manifest)
            (revision/"manifest.json").write_text(_json(manifest),encoding="utf-8")
            temp=root/f".study-{uuid4().hex}.tmp"
            temp.write_text(_json(manifest),encoding="utf-8")
            temp.replace(mfile)
        except Exception:
            if adopt:
                # 出报告失败时把求解结果退回待归档目录，旧版入口也不变。
                archive.rename(source)
            raise
    return root/manifest["latest_report"]


def history_curve(folder, entry):
    """Read compatible native diagnostics; never infer missing values."""
    if (folder/"history.json").is_file():
        history=_read(folder/"history.json")
        if isinstance(history,list) and history and all("t" in r and "energy" in r for r in history):
            return ("动能",[r["t"] for r in history],[r["energy"] for r in history])
    if entry["equation_key"]=="heat_2d" and (folder/"fields.npz").is_file():
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            t,f=data["time"],data["field"]
            area=math.prod(entry["settings"]["domain"])/math.prod(entry["settings"]["grid"])
            return ("标量 L² 范数",t,np.sqrt(area*np.sum(f*f,axis=(1,2))))
    if entry["solver"] in {"OpenFOAM icoFoam","OpenFOAM pdeBurgersFoam","OpenFOAM pdeForcedFoam",
                           "OpenFOAM pdeBuoyantFoam","OpenFOAM rhoCentralFoam","OpenFOAM pdeAllenCahnFoam"} and (
                               folder/"fields.npz").is_file():
        with np.load(folder/"fields.npz",allow_pickle=False) as data:
            identity="标量 L² 范数" if entry["equation_key"]=="allen_cahn_disk" else "速度 L² 范数"
            return (identity,data["times"],
                    np.sqrt(np.sum(np.sum(data["field"]**2,axis=-1)*data["volume"][None,:],axis=1)))
    if (folder/"metrics.csv").is_file():
        with (folder/"metrics.csv").open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        if rows and all("time" in r and "energy" in r for r in rows):
            return ("动能",[float(r["time"]) for r in rows],[float(r["energy"]) for r in rows])
    return None
