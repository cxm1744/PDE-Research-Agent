"""Native backward-step adapter and checked vector Burgers extension."""

import math
from pathlib import Path
import re

import numpy as np
import sympy as sp

from .research_case import _put, read_field, time_directories
from .research_flow_source import parse_flow_source
from .research_initial import X, Y, _parse_expression


VECTOR_SOLVERS = {"icoFoam", "pdeBurgersFoam"}
BURGER = "fvm::ddt(U) + fvm::div(phi,U) - fvm::Sp(fvc::div(phi),U) - fvm::laplacian(nu,U)"
STEP_FILES = ("0/U", "0/p", "constant/physicalProperties", "system/blockMeshDict",
              "system/controlDict", "system/fvSchemes", "system/fvSolution")
BURGERS_FILES = tuple(x for x in STEP_FILES if x != "0/p") + (
    "solver/pdeBurgersFoam.C", "solver/Make/files", "solver/Make/options")
NUMBER = r"(?:\d+(?:\.\d+)?|\.\d+)"
BURGERS_SOURCE = re.compile(
    rf"二维区域\[0,({NUMBER})\]×\[0,({NUMBER})\]，方程为∂tU\+\(U·∇\)U=({NUMBER})ΔU，"
    r"U=\(u,v\)，没有压力方程或无散度约束，无外力。四边两分量均固定为零。"
    rf"初值u=([^，]+)，v=([^。]+)。([1-9]\d*)×([1-9]\d*)，dt=({NUMBER})，t=({NUMBER})输出两分量终态。"
)


def source_configuration(question):
    text=re.sub(r"\s+","",question)
    if m:=BURGERS_SOURCE.fullmatch(text):
        lx,ly,nu=map(float,m.group(1,2,3))
        nx,ny=map(int,m.group(6,7))
        dt,end=map(float,m.group(8,9))
        if not (.001<=min(lx,ly)<=max(lx,ly)<=100 and 0<nu<=10 and
                1e-8<=dt<=end<=20 and 4<=min(nx,ny) and nx*ny<=8000):
            raise ValueError("Burgers 系数、区域、网格或时间超出执行范围。")
        if not math.isclose(round(end/dt)*dt,end,rel_tol=1e-12) or end/dt>600:
            raise ValueError("Burgers 时间步无法在预算内到达终止时间。")
        cfg={"family":"burgers_2d","size":[lx,ly],"grid":[nx,ny],"dt":dt,"end":end,
             "viscosity":nu,"initial":list(m.group(4,5))}
        _initial_functions(cfg)
        return {"solver":"pdeBurgersFoam","flow":cfg}
    cfg=parse_flow_source(question)
    if cfg["family"]!="backward_step":
        raise ValueError("原题未匹配台阶流或双分量 Burgers 的执行核验。")
    return {"solver":"icoFoam","flow":cfg}


def _initial_functions(config):
    lx,ly=map(lambda x:sp.Rational(str(x)),config["size"])
    funcs=[]
    for src in config["initial"]:
        g=_parse_expression(src,lx,ly,reflected_axes=(True,True))
        if any(sp.simplify(g.subs(v,k)) != 0 for v, side in ((X,lx),(Y,ly)) for k in (0,side)):
            raise ValueError("Burgers 初值在固定为零的边界不为零。")
        funcs.append(sp.lambdify((X,Y),g,modules="numpy"))
    return funcs


def _block_mesh(case, flow, refined):
    lx,ly=flow["size"]
    nx,ny=(n*(2 if refined else 1) for n in flow["grid"])
    step=flow.get("step")
    if step:
        sx,sy=step
        xs,ys=[0,sx,lx],[0,sy,ly]
        ax,ay=round(sx/lx*nx),round(sy/ly*ny)
        tiles=[(0,1,ax,ny-ay),(1,1,nx-ax,ny-ay),(1,0,nx-ax,ay)]
    else:
        xs,ys=[0,lx],[0,ly]
        tiles=[(0,0,nx,ny)]
    occupied={(i,j) for i,j,_,_ in tiles}
    points={}
    blocks=[]
    patches={"inlet":[],"outlet":[],"walls":[],"frontAndBack":[]}
    directions=((-1,0,(0,4,7,3)),(1,0,(1,2,6,5)),(0,-1,(0,1,5,4)),(0,1,(3,7,6,2)))
    for i,j,hx,hy in tiles:
        corners=((i,j,0),(i+1,j,0),(i+1,j+1,0),(i,j+1,0),
                 (i,j,1),(i+1,j,1),(i+1,j+1,1),(i,j+1,1))
        v=[points.setdefault(p,len(points)) for p in corners]
        face=lambda ids:"("+" ".join(str(v[k]) for k in ids)+")"
        blocks.append(f"hex {face(range(8))} ({hx} {hy} 1) simpleGrading (1 1 1)")
        patches["frontAndBack"] += [face((0,3,2,1)),face((4,5,6,7))]
        for di,dj,indices in directions:
            if (i+di,j+dj) in occupied:
                continue
            key=("inlet" if step and di==-1 and i==0 else
                 "outlet" if step and di==1 and i==1 else "walls")
            patches[key].append(face(indices))
    point_data=" ".join(f"({xs[i]} {ys[j]} {z})" for i,j,z in points)
    types={"inlet":"patch","outlet":"patch","walls":"wall","frontAndBack":"empty"}
    boundary=" ".join(f"{name} {{ type {types[name]}; faces ({' '.join(faces)}); }}"
                      for name,faces in patches.items() if faces)
    _put(case,"system/blockMeshDict",f"""convertToMeters 1;
vertices ({point_data});
blocks ({' '.join(blocks)});
edges (); boundary ({boundary}); mergePatchPairs ();""")
    return nx,ny


def _write_input(case, flow, points, nx, ny):
    step=flow.get("step")
    if step:
        y0,y1,amplitude=flow["inlet"]
        count=ny-round(y0/flow["size"][1]*ny)
        faces=_patch_values(case/"0/C","inlet",count,width=3)
        ys=faces[:,1]
        wanted=y0+(np.arange(count)+.5)*flow["size"][1]/ny
        if not np.allclose(faces[:,0],0,atol=1e-10) or not np.allclose(np.sort(ys),wanted,atol=1e-10):
            raise ValueError("实际入口面中心与原题的区间不一致。")
        values=amplitude*(ys-y0)*(y1-ys)
        inlet="\n".join(f"({u:.16g} 0 0)" for u in values)
        vel=f"""inlet {{ type fixedValue; value nonuniform List<vector> {len(values)} ({inlet}); }}
outlet {{ type zeroGradient; }} walls {{ type fixedValue; value uniform (0 0 0); }}"""
        pressure="inlet { type zeroGradient; } outlet { type fixedValue; value uniform 0; } walls { type zeroGradient; }"
        _put(case,"0/p","dimensions [0 2 -2 0 0 0 0]; internalField uniform 0; boundaryField { "
             +pressure+" frontAndBack { type empty; } }","volScalarField")
        initial=np.zeros_like(points)
    else:
        uv=[np.broadcast_to(f(points[:,0],points[:,1]),(len(points),)) for f in _initial_functions(flow)]
        initial=np.column_stack((*uv,np.zeros(len(points))))
        vel="walls { type fixedValue; value uniform (0 0 0); }"
    values="\n".join(f"({u:.16g} {v:.16g} {w:.16g})" for u,v,w in initial)
    _put(case,"0/U",f"dimensions [0 1 -1 0 0 0 0];\ninternalField nonuniform List<vector> "
         f"{len(initial)}\n(\n{values}\n);\nboundaryField {{ {vel} frontAndBack {{ type empty; }} }}","volVectorField")
    return initial


def _patch_values(path, patch, count, width=1):
    text=path.read_text(encoding="utf-8")
    body=re.search(rf"(?ms)^\s*{patch}\s*\{{([^}}]+)\}}",text)
    if not body:
        raise ValueError(f"候选结果没有写出 {patch} 边界通量。")
    val=re.search(r"\bvalue\s+(uniform|nonuniform)\s+([^;]+);",body[1])
    if not val:
        raise ValueError(f"{patch} 边界通量不可验。")
    if val[1]=="uniform":
        vals=np.tile(np.fromstring(val[2].replace("("," ").replace(")"," "),sep=" "),count)
    else:
        values=val[2].split("(",1)[1].rsplit(")",1)[0]
        vals=np.fromstring(values.replace("("," ").replace(")"," "),sep=" ")
    if len(vals)!=count*width:
        raise ValueError(f"{patch} 边界通量面数与原题不符。")
    return vals if width==1 else vals.reshape(count,width)


def _compile(folder, expression):
    from .research_openfoam_library import compile_native_executable
    if re.sub(r"\s+","",expression)!=re.sub(r"\s+","",BURGER):
        raise ValueError("Burgers 原生方程包含无法核验的内容。")
    text="""#include "fvCFD.H"
#include "simpleControl.H"
using namespace Foam;
int main(int argc, char *argv[])
{
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    simpleControl simple(mesh);
    volVectorField U(IOobject("U",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    IOdictionary props(IOobject("physicalProperties",runTime.constant(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE));
    dimensionedScalar nu(props.lookup("nu"));
    surfaceScalarField phi("phi",fvc::flux(U));
    while (simple.loop(runTime))
    {
        phi = fvc::flux(U);
        solve(EXPRESSION);
        runTime.write();
    }
    Info << "End" << nl;
    return 0;
}
"""
    return compile_native_executable(folder,"pdeBurgersFoam",text.replace("EXPRESSION",expression))


def _single(case, flow, method, solver, refined=False):
    from .research_openfoam_library import _process

    for sub in ("0","constant","system"):
        (case/sub).mkdir(parents=True)
    nx,ny=_block_mesh(case,flow,refined)
    lx,ly=flow["size"]
    dt=flow["dt"]/(2 if refined else 1)
    end=flow["end"]
    interval=math.gcd(round(end/dt),max(1,round(end/dt)//10))
    application=Path(solver).name
    _put(case,"system/controlDict",f"""application {application}; startFrom startTime; startTime 0;
stopAt endTime; endTime {end:.16g}; deltaT {dt:.16g}; adjustTimeStep no;
writeControl timeStep; writeInterval {interval}; writeFormat ascii; writePrecision 15;
timeFormat general; timePrecision 12; runTimeModifiable false;""")
    _put(case,"system/fvSchemes",method.fv_schemes+
         ("\nfluxRequired { default no; p; }" if application=="icoFoam" else ""))
    _put(case,"system/fvSolution","solvers { p { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }"
         " pFinal { $p; relTol 0; }"
         " U { solver PBiCGStab; preconditioner DILU; tolerance 1e-11; relTol 0; } }"
         " PISO { nCorrectors 3; nNonOrthogonalCorrectors 0; } SIMPLE { nNonOrthogonalCorrectors 0; }")
    nu=flow["viscosity"]
    _put(case,"constant/physicalProperties",
         f"nu {'' if application=='icoFoam' else 'nu '}[0 2 -1 0 0 0 0] {nu:.16g};")
    _process(case,["blockMesh"])
    for func in ("writeCellCentres","writeCellVolumes"):
        _process(case,["postProcess","-func",func,"-time","0"])
    step=flow.get("step")
    removed=round(step[0]/lx*nx)*round(step[1]/ly*ny) if step else 0
    count=nx*ny-removed
    centres=read_field(case/"0/C",3,count)
    volumes=read_field(case/"0/V",1,count)[:,0]
    ix=np.rint(centres[:,0]*nx/lx-.5).astype(int)
    iy=np.rint(centres[:,1]*ny/ly-.5).astype(int)
    if (np.any((ix<0)|(ix>=nx)|(iy<0)|(iy>=ny)) or len(np.unique(iy*nx+ix))!=count or
        not np.allclose(centres[:,:2],np.column_stack(((ix+.5)*lx/nx,(iy+.5)*ly/ny)),rtol=0,atol=1e-8) or
        not np.allclose(volumes,lx*ly/(nx*ny),rtol=1e-8,atol=0) or
        (step and np.any((centres[:,0]<step[0])&(centres[:,1]<step[1])))):
        raise ValueError("OpenFOAM 网格与原题的区域或目标单元不符。")
    initial=_write_input(case,flow,centres,nx,ny)
    if not np.allclose(read_field(case/"0/U",3,count),initial,rtol=1e-12,atol=1e-14):
        raise ValueError("原生初速度与原题不符。")
    log=_process(case,[solver])
    if not re.search(r"(?m)^End\s*$",log.read_text(encoding="utf-8",errors="replace")):
        raise ValueError("OpenFOAM 未报告正常结束。")
    frames=[]
    times=[]
    terminal=None
    for t,folder in time_directories(case):
        if not (folder/"U").is_file():
            continue
        frames.append(read_field(folder/"U",3,count))
        times.append(t)
        terminal=folder
    if not times or times[0]!=0 or not math.isclose(times[-1],end,abs_tol=1e-10,rel_tol=0):
        raise ValueError("缺少用户要求的终时刻场。")
    field=np.stack(frames)
    if not np.isfinite(field).all():
        raise ValueError("求解结果含非有限数。")
    if step:
        inlet=_patch_values(terminal/"phi","inlet",ny-round(step[1]/ly*ny))
        outlet=_patch_values(terminal/"phi","outlet",ny)
        # A parabolic inlet is integrated with the same midpoint quadrature
        # as the face-value prescription. Its profile is symmetric in height.
        low,high,amp=flow["inlet"]
        centers=low+(np.arange(len(inlet))+.5)*ly/ny
        wanted=-amp*(centers-low)*(high-centers)*ly/ny
        if not np.allclose(np.sort(inlet),np.sort(wanted),rtol=5e-5,atol=1e-10):
            raise ValueError("终时刻入口通量与原题的速度曲线不一致。")
        check=abs(inlet.sum()+outlet.sum())/max(abs(inlet.sum()),1e-12)
        if check>1e-4:
            raise ValueError(f"入口与出口相对通量不平衡 {check:.4%}。")
        diagnostic={"relative_inlet_outlet_flux_imbalance":float(check)}
    else:
        # Upwind advects each component with the same velocity. No pressure
        # projection is imposed. Dirichlet data and viscosity limit the range.
        lo=np.minimum(initial.min(axis=0),0)
        hi=np.maximum(initial.max(axis=0),0)
        if np.any(field.min(axis=(0,1))<lo-2e-8) or np.any(field.max(axis=(0,1))>hi+2e-8):
            raise ValueError("Burgers 分量超过初值和齐次边界给出的范围。")
        diagnostic={"bounded_components":True}
    return {"x":centres[:,0],"y":centres[:,1],"ix":ix,"iy":iy,"times":np.asarray(times),
            "field":field,"volume":volumes,"diagnostic":diagnostic}


def run_case(question, config, method, output, *, library, hit, usage):
    from .research_openfoam_library import _key, dump, publish_entry
    from .research_openfoam_report import flow_report

    flow=config["flow"]
    nx,ny=flow["grid"]
    output.mkdir(parents=True,exist_ok=False)
    (output/"original_question.txt").write_bytes(question.encode("utf-8"))
    solver=config["solver"]
    if solver=="pdeBurgersFoam":
        solver=_compile(output/"solver",method.equation_cpp)
    actual=_single(output/"case",flow,method,solver)
    previous=None
    if not hit:
        fine=_single(output/"refined",flow,method,solver,refined=True)
        coarse_index=actual["iy"]*nx+actual["ix"]
        fine_index=(fine["iy"]//2)*nx+fine["ix"]//2
        n=np.bincount(fine_index,minlength=nx*ny)[coarse_index]
        if not np.all(n==4):
            raise ValueError("粗细网格的有效区域不能一一配对。")
        ref=np.stack([np.bincount(fine_index,weights=fine["field"][-1,:,i],minlength=nx*ny)
                      [coarse_index]/4 for i in range(3)],axis=1)
        error=float(np.linalg.norm(actual["field"][-1]-ref)/max(np.linalg.norm(ref),1e-14))
        previous={"kind":"same_method_refinement","relative_l2_difference":error,
                  "threshold":.15, "passed": math.isfinite(error) and error<=.15}
    result={"status":"delivered","source":"native_openfoam_flow","backend":config["solver"],
            "configuration":config,"domain":flow["size"],"shape":flow["grid"],
            "terminal":{"time":float(actual["times"][-1])},"case_library_hit":hit,"case_key":_key(config),
            "validation":previous,"diagnostics":actual["diagnostic"],
            "model_usage":usage or {"calls":0,"total_tokens":0},"registered":False}
    np.savez_compressed(output/"fields.npz", **{k:actual[k] for k in ("x","y","times","field","volume")})
    if library is not None and previous and previous["passed"]:
        publish_entry(library,config,method,output,previous)
        result["registered"]=True
    flow_report(output,result,actual)
    (output/"results.json").write_text(dump(result),encoding="utf-8")
    return result
