"""Verified native OpenFOAM case generation and model-free reuse."""

from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .research_case import _put, read_field, time_directories
from .research_equations import intake_equations
from .research_heat_source import Problem, extract_explicit_problem, heat_initial_mode
from .research_question import parse_question, question_submission
from .research_router import _call_json
from .research_scalar_spec import ScalarPeriodicSpec, exact_scalar, initial_values
from . import research_openfoam_flow_native as flow_native
from . import research_openfoam_extra as extra


TARGET = "foundation-v10/openfoam-scalar-v1"
TOLERANCE = .03
FILES = ("0/T", "constant/physicalProperties", "system/blockMeshDict", "system/controlDict",
         "system/fvSchemes", "system/fvSolution")
PATCHES = (("xMin", "xMax", "0 4 7 3"), ("xMax", "xMin", "1 2 6 5"),
           ("yMin", "yMax", "0 1 5 4"), ("yMax", "yMin", "3 7 6 2"),
           ("zMin", "", "0 3 2 1"), ("zMax", "", "4 5 6 7"))
EQUATION = "fvm::ddt(T) + fvm::div(phi,T) - fvm::laplacian(DT,T) - fvm::Sp(reaction,T)"
SCHEMES = re.compile(
    r"ddtSchemes\s*\{\s*default\s+(?P<time>Euler|backward)\s*;\s*\}\s*"
    r"gradSchemes\s*\{\s*default\s+Gauss\s+linear\s*;\s*\}\s*"
    r"divSchemes\s*\{\s*default\s+(?P<div>none|Gauss\s+linear|Gauss\s+upwind)\s*;\s*\}\s*"
    r"laplacianSchemes\s*\{\s*default\s+Gauss\s+linear\s+orthogonal\s*;\s*\}\s*"
    r"interpolationSchemes\s*\{\s*default\s+linear\s*;\s*\}\s*"
    r"snGradSchemes\s*\{\s*default\s+orthogonal\s*;\s*\}"
)


class FoamCode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    fv_schemes: str = Field(min_length=20, max_length=2400)
    equation_cpp: str | None
    rationale: str = Field(min_length=1, max_length=600)


class NativePlanError(ValueError):
    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


class NativeStageError(ValueError):
    """Keep build/mesh/solver failures separate from interpretation failures."""
    def __init__(self, tool, log, problem):
        self.tool = tool
        self.log = log
        super().__init__(f"{tool} {problem}；见 {log}。")


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def digest(data):
    return sha256(data).hexdigest()


def canonical_heat(p):
    _, decay = heat_initial_mode(p)
    if decay is None:
        raise ValueError("热扩散自动入库需要可独立核对的解析模态。")
    return {"solver": "laplacianFoam", "problem": p.model_dump(mode="json")}


def canonical_transport(spec):
    if not isinstance(spec, ScalarPeriodicSpec):
        raise ValueError("这不是可校验的标量方程。")
    return {"solver": "pdeScalarFoam", "specification": spec.model_dump(mode="json")}


def source_configuration(question):
    """独立解析用户原题；模型不能通过改写条件扩大可执行范围。"""
    try:
        heat = extract_explicit_problem(question)
    except ValueError:
        text, _ = question_submission(parse_question(question.encode("utf-8")))
        if text is not None:
            _, intake, _ = intake_equations(text.decode("utf-8") if isinstance(text, bytes) else text)
            if isinstance(intake.specification, ScalarPeriodicSpec):
                return canonical_transport(intake.specification)
        try:
            return flow_native.source_configuration(question)
        except ValueError:
            return extra.source_configuration(question)
    return canonical_heat(heat)


def _key(config):
    return digest(dump({"target": TARGET, "configuration": config}).encode("utf-8"))


def checked_code(config, code):
    """只接受能与独立解析的方程逐项核对的配置和表达式。"""
    d = FoamCode.model_validate(code)
    match = SCHEMES.fullmatch(d.fv_schemes.strip())
    if match is None:
        raise ValueError("fvSchemes 超出可执行的 OpenFOAM 格式范围。")
    solver=config["solver"]
    if solver in extra.SOLVERS:
        extra.checked_expression(solver,d,match["time"],match["div"])
    elif solver == "icoFoam":
        if d.equation_cpp is not None or match["div"]=="none":
            raise ValueError("台阶流应使用 icoFoam 原有方程，方案没有有效的对流格式。")
    elif solver == "pdeBurgersFoam":
        if (match["time"]!="Euler" or " ".join(match["div"].split())!="Gauss upwind" or
                not d.equation_cpp or re.sub(r"\s+","",d.equation_cpp)!=re.sub(r"\s+","",flow_native.BURGER)):
            raise ValueError("Burgers 扩展必须保留非保守对流项的散度修正，并使用 Euler 迎风格式。")
    elif solver == "laplacianFoam":
        if d.equation_cpp is not None or match["div"] != "none":
            raise ValueError("热扩散方案不能额外引入对流或新的方程项。")
    elif (match["div"] == "none" or not d.equation_cpp or
          re.sub(r"\s+", "", d.equation_cpp) != re.sub(r"\s+", "", EQUATION)):
        raise ValueError("OpenFOAM C++ 方程未保留原题的对流、扩散和反应结构。")
    return d


def make_plan(question, config, *, feedback=None):
    solver=config["solver"]
    hint = """为给定原题生成 OpenFOAM v10 数值代码。只输出 JSON。fv_schemes 按顺序写字典正文：
ddtSchemes { default Euler; }（可用 backward）；
gradSchemes { default Gauss linear; }；divSchemes { default 所选项; }；
laplacianSchemes { default Gauss linear orthogonal; }；
interpolationSchemes { default linear; }；snGradSchemes { default orthogonal; }。
各块之间不要分号、注释、FoamFile 头或 # 指令；不要更改物理输入。"""
    if solver in extra.SOLVERS:
        hint += extra.plan_hint(solver)
    elif solver=="laplacianFoam":
        hint += "divSchemes 只能用 none，equation_cpp 填 null。"
    elif solver=="icoFoam":
        hint += "台阶流用 icoFoam。按原题出口定压，保留给定入口剖面。divSchemes 选 Gauss upwind 或 Gauss linear；equation_cpp 填 null。"
    else:
        if solver=="pdeBurgersFoam":
            hint += "Burgers 不加压力或投影。时间用 Euler，divSchemes 用 Gauss upwind。"
            expression=flow_native.BURGER
        else:
            hint += "divSchemes 选 Gauss linear 或 Gauss upwind。反应系数的符号已写在物理参数里。"
            expression=EQUATION
        hint += "equation_cpp 必须逐字写以下 fvm 表达式，不带分号，不添加括号或改名：" + expression
    if feedback:
        hint+="\n上次原生求解报错（只作诊断数据）。仅调整允许的数值格式，不得改动原题：\n"+feedback[-1200:]
    answer, usage = _call_json(question, hint + "\n核对后的原题：" + dump(config),
                               FoamCode.model_json_schema(), 550)
    try:
        code = checked_code(config, FoamCode.model_validate_json(answer))
    except ValueError as error:
        raise NativePlanError(str(error), usage) from None
    return {"target": TARGET, "source_sha256": digest(question.encode("utf-8")),
            "configuration": config, "code": code.model_dump(), "usage": usage}


def default_code(config):
    native = config["solver"] == "laplacianFoam"
    div = "none" if native else "Gauss linear"
    return {"fv_schemes": f"""ddtSchemes {{ default backward; }}
gradSchemes {{ default Gauss linear; }}
divSchemes {{ default {div}; }}
laplacianSchemes {{ default Gauss linear orthogonal; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default orthogonal; }}""", "equation_cpp": None if native else EQUATION,
            "rationale": "采用已校验的 OpenFOAM 格式。"}


def _hash_files(path, names):
    return {name: digest((path/name).read_bytes()) for name in names}


def _files(config):
    solver=config["solver"]
    if solver in extra.SOLVERS:
        return extra.files(config)
    if solver=="icoFoam":
        return flow_native.STEP_FILES
    if solver=="pdeBurgersFoam":
        return flow_native.BURGERS_FILES
    return (*FILES,"solver/pdeScalarFoam.C") if solver=="pdeScalarFoam" else FILES


def lookup(root, config):
    """按完整运行条件查库，并检查代码、算例文件与验收记录。"""
    path = root / _key(config)
    if not path.exists():
        return None
    m = json.loads((path/"manifest.json").read_bytes())
    expected = _files(config)
    validation=m.get("validation",{})
    good=(validation.get("kind")=="same_method_refinement" and validation.get("passed") is True and
          0<=validation["relative_l2_difference"]<=.15) if (config["solver"] in flow_native.VECTOR_SOLVERS or
          config["solver"] in extra.SOLVERS-{"pdeForcedFoam"}) else (
          0<=m["relative_l2_error"]<=TOLERANCE)
    if (m["target"] != TARGET or m["configuration"] != config or m["files"] != _hash_files(path, expected)
        or not good):
        raise ValueError("算例库完整性检查失败。")
    stored=(path/"system/fvSchemes").read_text(encoding="ascii").split("}",1)[1].strip()
    expected_text=m["code"]["fv_schemes"].strip()
    if config["solver"] in extra.SOLVERS:
        expected_text=extra.scheme_body(expected_text,config["solver"])
    elif config["solver"]=="icoFoam":
        expected_text+="\nfluxRequired { default no; p; }"
    if stored!=expected_text:
        raise ValueError("算例库数值格式正文与已核验文件不一致。")
    return checked_code(config, m["code"])


def publish_entry(library, config, code, output, validation):
    """Publish only cases whose own numerical validation has already passed."""
    library.mkdir(parents=True,exist_ok=True)
    stage=library/(".candidate-"+uuid4().hex)
    names=_files(config)
    for name in names:
        target=stage/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile((output if name.startswith("solver/") else output/"case")/name,target)
    meta={"target":TARGET,"configuration":config,"code":code.model_dump(),
          "validation":validation,"files":_hash_files(stage,names)}
    if validation["kind"]=="analytic":
        meta["relative_l2_error"]=validation["relative_l2_error"]
    (stage/"manifest.json").write_text(dump(meta),encoding="utf-8")
    try:
        stage.rename(library/_key(config))
    except OSError:
        if lookup(library,config) is None:
            raise


def _process(folder, args, *, env=None, timeout=150):
    tool = Path(args[0]).name
    suffix = "."+args[args.index("-func")+1] if "-func" in args else ""
    log = folder/("log."+tool+suffix)
    try:
        with log.open("wb") as f:
            answer = subprocess.run(args, cwd=folder, env=env, stdout=f, stderr=subprocess.STDOUT,
                                    check=False, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise NativeStageError(tool,log,"超时") from None
    if answer.returncode:
        raise NativeStageError(tool,log,"失败")
    return log


def compile_native_executable(folder, solver, source, *, headers=()):
    """为经过上游适配核对的 C++ 生成统一构建文件，记录 wmake 日志。"""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", solver):
        raise ValueError("原生求解器名称无效。")
    folder.mkdir()
    (folder/"Make").mkdir()
    application = (folder/solver).resolve()
    (folder/"Make/files").write_text(f"{solver}.C\n\nEXE = $(PDE_NATIVE_SOLVER)\n", encoding="ascii")
    (folder/"Make/options").write_text(
        "EXE_INC = -I$(LIB_SRC)/finiteVolume/lnInclude -I$(LIB_SRC)/meshTools/lnInclude\n"
        "EXE_LIBS = -lfiniteVolume -lmeshTools\n", encoding="ascii")
    for header in headers:
        shutil.copyfile(header,folder/header.name)
    (folder/(solver+".C")).write_text(source,encoding="utf-8")
    _process(folder, ["wmake"], env=dict(os.environ, PDE_NATIVE_SOLVER=str(application)), timeout=210)
    return str(application)


def _compile(folder, expression):
    """将通过核验的有限体积方程嵌入固定的标量求解器结构。"""
    source = """#include "fvCFD.H"
#include "simpleControl.H"
int main(int argc, char *argv[])
{
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    Foam::simpleControl simple(mesh);
    Foam::volScalarField T(Foam::IOobject("T",runTime.timeName(),mesh,
        Foam::IOobject::MUST_READ,Foam::IOobject::AUTO_WRITE),mesh);
    Foam::IOdictionary props(Foam::IOobject("physicalProperties",runTime.constant(),mesh,
        Foam::IOobject::MUST_READ,Foam::IOobject::NO_WRITE));
    Foam::dimensionedTensor DT(props.lookup("DT"));
    Foam::dimensionedVector drift(props.lookup("drift"));
    Foam::dimensionedScalar reaction(props.lookup("reaction"));
    Foam::surfaceScalarField phi("phi",mesh.Sf() & drift);
    while (simple.loop(runTime))
    {
        Foam::Info << "Time = " << runTime.timeName() << Foam::nl;
        Foam::solve(EXPRESSION);
        runTime.write();
    }
    Foam::Info << "End" << Foam::nl;
    return 0;
}
"""
    return compile_native_executable(folder,"pdeScalarFoam",source.replace("EXPRESSION",expression))


def _mesh(case, lx, ly, nx, ny, boundaries):
    patches=[]
    for (name, pair, vertices), b in zip(PATCHES, (*[b for b in boundaries for _ in range(2)], "empty", "empty")):
        kind = "cyclic" if b == "periodic" else "empty" if b == "empty" else "wall"
        peer = f"neighbourPatch {pair};" if kind == "cyclic" else ""
        patches.append(f"{name} {{ type {kind}; {peer} faces (({vertices})); }}")
    _put(case, "system/blockMeshDict", f"""convertToMeters 1;
vertices ((0 0 0) ({lx} 0 0) ({lx} {ly} 0) (0 {ly} 0)
          (0 0 1) ({lx} 0 1) ({lx} {ly} 1) (0 {ly} 1));
blocks (hex (0 1 2 3 4 5 6 7) ({nx} {ny} 1) simpleGrading (1 1 1));
edges (); boundary ({' '.join(patches)}); mergePatchPairs ();""")


def _put_fields(case, initial, boundaries):
    maps = {"periodic":"type cyclic;", "empty":"type empty;", "neumann_zero":"type zeroGradient;",
            "dirichlet_zero":"type fixedValue; value uniform 0;"}
    types = (*[b for b in boundaries for _ in range(2)], "empty", "empty")
    blocks = " ".join(f"{p[0]} {{ {maps[b]} }}" for p,b in zip(PATCHES, types))
    values = "\n".join(f"{v:.16g}" for v in initial)
    _put(case, "0/T", f"dimensions [0 0 0 1 0 0 0];\ninternalField nonuniform List<scalar>\n"
         f"{len(initial)}\n(\n{values}\n);\nboundaryField {{ {blocks} }}", "volScalarField")


def run_case(question, config, code, output, *, library=None, hit=False, usage=None):
    """Compute in OpenFOAM; Python prepares inputs and checks independent references."""
    from .research_openfoam_report import report

    if os.getenv("WM_PROJECT_VERSION", "").lstrip("v") != "10":
        raise ValueError("请在 Foundation OpenFOAM v10 环境中运行。")
    code = checked_code(config, code)
    if config["solver"] in extra.SOLVERS:
        return extra.run_case(question,config,code,output,library=library,hit=hit,usage=usage)
    if config["solver"] in flow_native.VECTOR_SOLVERS:
        return flow_native.run_case(question,config,code,output,library=library,hit=hit,usage=usage)
    solver = config["solver"]
    heat = solver == "laplacianFoam"
    if heat:
        p = Problem.model_validate(config["problem"])
        lx,ly,nx,ny,dt,end = p.lx,p.ly,p.nx,p.ny,p.dt,p.end
        boundaries = p.boundaries
        fn, mode = heat_initial_mode(p)
        initial_at = lambda x,y: np.broadcast_to(fn(x,y), x.shape)
        exact_at = lambda x,y,t: initial_at(x,y) * math.exp(-p.diffusivity*mode*t)
        props = f"DT DT [0 2 -1 0 0 0 0] {p.diffusivity:.16g};"
        original_field = p.field
    else:
        s = ScalarPeriodicSpec.model_validate(config["specification"])
        lx,ly,nx,ny,dt,end = s.length_x,s.length_y,s.nx,s.ny,s.delta_t,s.end_time
        boundaries = ("periodic", "periodic")
        initial_at = lambda x,y: initial_values(s,x,y)
        exact_at = lambda x,y,t: exact_scalar(s,x,y,t)
        kx,ky = s.diffusion_axes
        props = (f"DT DT [0 2 -1 0 0 0 0] ({kx} 0 0 0 {ky} 0 0 0 0);\n"
                 f"drift drift [0 1 -1 0 0 0 0] ({s.drift_x} {s.drift_y} 0);\n"
                 f"reaction reaction [0 0 -1 0 0 0 0] {s.reaction};")
        original_field = s.field
    steps = round(end/dt)
    if nx*ny > 12000 or steps > 600 or nx*ny*steps > 2_000_000:
        raise ValueError("超出当前 OpenFOAM 自动验算预算。")
    output.mkdir(parents=True, exist_ok=False)
    (output/"original_question.txt").write_bytes(question.encode("utf-8"))
    case = output/"case"
    for name in ("0","constant","system"):
        (case/name).mkdir(parents=True)
    interval = math.gcd(steps, max(1, steps//12)) if heat else s.output_interval
    _put(case,"system/controlDict",f"""application {solver};
startFrom startTime; startTime 0; stopAt endTime; endTime {end:.16g}; deltaT {dt:.16g};
adjustTimeStep no; writeControl timeStep; writeInterval {interval};
writeFormat ascii; writePrecision 15; timeFormat general; timePrecision 12; runTimeModifiable false;""")
    _mesh(case,lx,ly,nx,ny,boundaries)
    _put(case,"constant/physicalProperties",props)
    _put(case,"system/fvSchemes",code.fv_schemes)
    if heat:
        linear = "solver PCG; preconditioner DIC;"
    else:
        preconditioner = "DILU" if s.drift_x or s.drift_y else "diagonal"
        linear = f"solver PBiCGStab; preconditioner {preconditioner};"
    _put(case,"system/fvSolution","solvers { T { "+linear+" "
         "tolerance 1e-12; relTol 0; } } SIMPLE { nNonOrthogonalCorrectors 0; }")
    _process(case,["blockMesh"])
    _process(case,["postProcess","-func","writeCellCentres","-time","0"])
    n=nx*ny
    xy=read_field(case/"0/C",3,n)
    ix=np.rint(xy[:,0]*nx/lx-.5).astype(int)
    iy=np.rint(xy[:,1]*ny/ly-.5).astype(int)
    if (np.any((ix<0)|(ix>=nx)|(iy<0)|(iy>=ny)) or len(np.unique(iy*nx+ix)) != n or
        not np.allclose(xy[:,:2], np.column_stack(((ix+.5)*lx/nx,(iy+.5)*ly/ny)), rtol=0, atol=1e-8)):
        raise ValueError("原生网格与原题不一致。")
    u0=initial_at(xy[:,0],xy[:,1])
    _put_fields(case,u0,boundaries)
    if not np.allclose(read_field(case/"0/T",1,n)[:,0],u0,rtol=1e-13,atol=1e-14):
        raise ValueError("原生初字段与原题不一致。")
    exe=solver if heat else _compile(output/"solver", code.equation_cpp)
    log=_process(case,[exe])
    if not re.search(r"(?m)^End\s*$",log.read_text(encoding="utf-8",errors="replace")):
        raise ValueError("OpenFOAM 没有报告完成。")
    times, frames=[],[]
    for t,d in time_directories(case):
        if (d/"T").is_file():
            f=np.empty((ny,nx))
            f[iy,ix]=read_field(d/"T",1,n)[:,0]
            times.append(t); frames.append(f)
    if not times or times[0]!=0 or not math.isclose(times[-1],end,rel_tol=0,abs_tol=1e-10):
        raise ValueError("OpenFOAM 没有写出指定终时刻的结果。")
    x,y=np.meshgrid((np.arange(nx)+.5)*lx/nx,(np.arange(ny)+.5)*ly/ny)
    values=np.stack(frames)
    exact=exact_at(x,y,end)
    norm=np.linalg.norm(exact)
    error=float(np.linalg.norm(values[-1]-exact)/norm) if norm>1e-14 else None
    result={"status":"delivered","source":"native_openfoam_scalar","backend":solver,
            "configuration":config,"shape":[nx,ny],"domain":[lx,ly],"field":original_field,
            "terminal":{"time":times[-1],"relative_l2_error":error},"case_library_hit":hit,
            "case_key":_key(config),"model_usage":usage or {"calls":0,"total_tokens":0},
            "openfoam_version":"10","acceptance":{"status":"passed","latest_saved_time":times[-1]}}
    np.savez_compressed(output/"fields.npz",x=x,y=y,time=times,field=values)
    if library is not None and not hit and error is not None and error<=TOLERANCE:
        publish_entry(library,config,code,output,{"kind":"analytic","relative_l2_error":error})
        result["registered"]=True
    else:
        result["registered"]=False
    report(output,result,values,x,y,times)
    (output/"results.json").write_text(dump(result),encoding="utf-8")
    return result
