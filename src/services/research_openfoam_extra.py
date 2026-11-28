"""Native OpenFOAM adapters for forced flow, buoyancy, shock tubes and Allen–Cahn."""

import math
import os
from pathlib import Path
import re

import numpy as np

from .research_case import _put, read_field, time_directories
from .research_flow_source import parse_flow_source


SOLVERS={"pdeForcedFoam","pdeBuoyantFoam","rhoCentralFoam","pdeAllenCahnFoam"}
MOMENTUM="fvm::ddt(U) + fvm::div(phi,U) - fvm::laplacian(nu,U)"
EXPRESSIONS={
    "pdeForcedFoam":MOMENTUM+" == force",
    "pdeBuoyantFoam":"fvm::ddt(T) + fvm::div(phi,T) - fvm::laplacian(alpha,T); "+
        MOMENTUM+" == beta * (T - reference) * vector(0,1,0)",
    "rhoCentralFoam":None,
    "pdeAllenCahnFoam":"fvm::ddt(T) - fvm::laplacian(DT,T) == rate * T * (scalar(1) - sqr(T))",
}
D=r"(?:\d+(?:\.\d+)?|\.\d+)"
DISK=re.compile(
    rf"二维圆盘x²\+y²<({D})内求解∂tc=({D})Δc\+({D})\(c-c³\)。圆周固定c=0。"
    rf"初值c=({D})\*\(1-\(x²\+y²\)/({D})\)\*cos\(({D})\*x\)。"
    rf"由t=0算到t=({D})，dt=({D})；网格为贴合圆周的三角形，目标最大边长({D})。写出t=({D})标量场。"
)


def source_configuration(question):
    text=re.sub(r"\s+","",question)
    if m:=DISK.fullmatch(text):
        r2,diff,rate,amp,denom,wave,end,dt,h,output=map(float,m.groups())
        if (r2!=denom or end!=output or not .01<=r2<=100 or not 0<diff<=1 or not 0<rate<=10
                or not 0<amp<=1 or not 0<dt<=end<=8 or not .005<=h<=.5 or end/dt>600
                or not math.isclose(round(end/dt)*dt,end,rel_tol=1e-12)
                or r2/h**2>1500 or wave*h>.8):
            raise ValueError("圆盘反应扩散的原题条件超出已核验范围或计算预算。")
        return {"solver":"pdeAllenCahnFoam","flow":{"family":"allen_cahn_disk","radius2":r2,
                "diffusivity":diff,"rate":rate,"amplitude":amp,"wave":wave,"dt":dt,"end":end,"h":h}}
    f=parse_flow_source(question)
    solver={"forced_periodic":"pdeForcedFoam","boussinesq":"pdeBuoyantFoam",
            "compressible":"rhoCentralFoam"}.get(f["family"])
    if solver is None:
        raise ValueError("没有可独立核对的额外 OpenFOAM 方程路径。")
    return {"solver":solver,"flow":f}


def checked_expression(solver, method, time, div):
    expected=EXPRESSIONS[solver]
    if expected is None:
        if method.equation_cpp is not None or time!="Euler" or div!="none":
            raise ValueError("rhoCentralFoam 使用原生守恒方程、Euler 和自身的中心通量。")
    elif (not method.equation_cpp or
          re.sub(r"\s+","",method.equation_cpp)!=re.sub(r"\s+","",expected)):
        raise ValueError("生成的 C++ 片段未保留经核对的原题方程。")
    elif solver=="pdeAllenCahnFoam" and (time!="Euler" or div!="none"):
        raise ValueError("圆盘非线性扩散目前要求 Euler，且没有对流项。")
    elif solver in {"pdeForcedFoam","pdeBuoyantFoam"} and div=="none":
        raise ValueError("不可压动量及温度输运必须保留对流离散。")


def plan_hint(solver):
    if solver=="rhoCentralFoam":
        return ("使用原生 rhoCentralFoam 守恒方程，时间用 Euler，divSchemes default none，"
                "equation_cpp 填 null。保留黏性、热通量和全能量，不用无黏参考。")
    if solver=="pdeAllenCahnFoam":
        rule="时间用 Euler，divSchemes default none。反应项不能线性化或删除三次项。"
    else:
        rule="divSchemes 用 Gauss upwind 或 Gauss linear。体力和浮力的方向、系数均来自原题。"
    return rule+" equation_cpp 逐字写下面的 C++ 方程表达式（最后不加分号）：\n"+EXPRESSIONS[solver]


def files(config):
    solver=config["solver"]
    common=("system/controlDict","system/fvSchemes","system/fvSolution","constant/physicalProperties")
    if solver=="rhoCentralFoam":
        return (*common,"system/blockMeshDict","0/U","0/p","0/T","constant/momentumTransport")
    extension=(f"solver/{solver}.C","solver/Make/files","solver/Make/options")
    if solver=="pdeAllenCahnFoam":
        return (*common,*extension,"0/T","mesh.msh","constant/polyMesh/boundary")
    extras=("0/T",) if solver=="pdeBuoyantFoam" else ()
    return (*common,*extension,"solver/createFields.H","system/blockMeshDict","0/U","0/p",*extras)


def _compile(folder, solver, expression):
    from .research_openfoam_library import compile_native_executable

    headers=()
    if solver=="pdeAllenCahnFoam":
        code='''#include "fvCFD.H"
using namespace Foam;
int main(int argc,char *argv[])
{
    #include "setRootCaseLists.H"
    #include "createTime.H"
    #include "createMesh.H"
    volScalarField T(IOobject("T",runTime.timeName(),mesh,IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    IOdictionary props(IOobject("physicalProperties",runTime.constant(),mesh,IOobject::MUST_READ,IOobject::NO_WRITE));
    dimensionedScalar DT("DT",dimViscosity,props);
    dimensionedScalar rate("rate",dimless/dimTime,props);
    while (runTime.loop())
    {
        Info << "Time = " << runTime.timeName() << nl;
        solve(EXPRESSION);
        runTime.write();
    }
    Info << "End" << nl;
    return 0;
}
'''
        code=code.replace("EXPRESSION",expression)
    else:
        orig=Path(os.environ["FOAM_APP"])/"solvers/incompressible/icoFoam"
        code=(orig/"icoFoam.C").read_text(encoding="utf-8")
        # 保留已安装 v10 的字段和压力校正实现，只替换经核对的方程装配。
        headers=(orig/"createFields.H",)
        if solver=="pdeForcedFoam":
            declarations='dimensionedVector force("force",dimAcceleration,physicalProperties);'
            energy_step=""
            momentum=expression
        else:
            declarations='''volScalarField T(IOobject("T",runTime.timeName(),mesh,
          IOobject::MUST_READ,IOobject::AUTO_WRITE),mesh);
    dimensionedScalar alpha("alpha",dimViscosity,physicalProperties);
    dimensionedScalar beta("beta",dimAcceleration,physicalProperties);
    dimensionedScalar reference("reference",dimless,physicalProperties);'''
            heat,momentum=expression.split(";",1)
            energy_step="solve("+heat+");"
        code,n=re.subn(r'#include "createFields\.H"',lambda m:m[0]+"\n    "+declarations,code,count=1)
        if n!=1:
            raise ValueError("OpenFOAM v10 icoFoam 的字段构建点无法确认。")
        code,n=re.subn(r"fvVectorMatrix UEqn\s*\(.*?\);",
            lambda _:energy_step+"\n        fvVectorMatrix UEqn\n        (\n            "+momentum+"\n        );",
            code,count=1,flags=re.S)
        if n!=1 or code.count("runTime.write();")!=1:
            raise ValueError("OpenFOAM v10 icoFoam 的动量或写出步骤无法确认。")
        code=code.replace("runTime.write();","p -= p.weightedAverage(mesh.V());\n        runTime.write();")
    return compile_native_executable(folder,solver,code,headers=headers)


def _field(case, name, dims, data, patches):
    vector=data.ndim==2
    rows=("\n".join(f"({x:.16g} {y:.16g} {z:.16g})" for x,y,z in data)
          if vector else "\n".join(f"{x:.16g}" for x in data))
    tag="vector" if vector else "scalar"
    bc=" ".join(f"{p} {{ {b} }}" for p,b in patches.items())
    _put(case,"0/"+name,f"dimensions {dims};\ninternalField nonuniform List<{tag}> {len(data)}\n"
         f"(\n{rows}\n);\nboundaryField {{ {bc} }}","volVectorField" if vector else "volScalarField")


def _patches(x,y):
    return {"xMin":x,"xMax":x,"yMin":y,"yMax":y,"zMin":"type empty;","zMax":"type empty;"}


def _physical_and_fields(case, config, xy):
    solver=config["solver"]
    f=config["flow"]
    n=len(xy)
    if solver=="pdeAllenCahnFoam":
        init=f["amplitude"]*(1-np.sum(xy[:,:2]**2,axis=1)/f["radius2"])*np.cos(f["wave"]*xy[:,0])
        _field(case,"T","[0 0 0 0 0 0 0]",init,{"rim":"type fixedValue; value uniform 0;","endcaps":"type empty;"})
        _put(case,"constant/physicalProperties",f"DT [0 2 -1 0 0 0 0] {f['diffusivity']};\n"
             f"rate [0 0 -1 0 0 0 0] {f['rate']};")
        return {"T":init}
    cy="type cyclic;"
    fixed="type fixedValue; value uniform (0 0 0);"
    grad="type zeroGradient;"
    if solver=="rhoCentralFoam":
        state=np.array([f["left"],f["right"]])[(xy[:,0]>=f["split"]).astype(int)]
        rho,u,v,p=state.T
        split_index=f["split"]*f["grid"][0]/f["size"][0]
        if not math.isclose(split_index,round(split_index),rel_tol=0,abs_tol=1e-9):
            raise ValueError("激波间断面没有与单元面重合。")
        U=np.column_stack((u,v,np.zeros(n)))
        R,g=f["gas_constant"],f["gamma"]
        T=p/(rho*R)
        cp=g*R/(g-1)
        pr=f["viscosity"]*cp/f["conductivity"]
        mol=8314.46261815324/R
        _field(case,"U","[0 1 -1 0 0 0 0]",U,_patches(fixed,cy))
        _field(case,"p","[1 -1 -2 0 0 0 0]",p,_patches(grad,cy))
        _field(case,"T","[0 0 0 1 0 0 0]",T,_patches(grad,cy))
        _put(case,"constant/momentumTransport","simulationType laminar;")
        _put(case,"constant/physicalProperties",f"""thermoType {{
type hePsiThermo; mixture pureMixture; transport const; thermo hConst;
equationOfState perfectGas; specie specie; energy sensibleInternalEnergy;
}}
mixture {{
specie {{ molWeight {mol:.16g}; }}
thermodynamics {{ Cp {cp:.16g}; Hf 0; }}
transport {{ mu {f['viscosity']}; Pr {pr:.16g}; }}
}}""")
        return {"U":U,"T":T,"p":p,"rho":rho}
    props=f"nu [0 2 -1 0 0 0 0] {f['viscosity']};"
    U=np.zeros((n,3))
    pressure=np.zeros(n)
    extra={}
    if solver=="pdeForcedFoam":
        U[:,:2]=f["velocity_initial"]
        vel,press=_patches(cy,cy),_patches(cy,cy)
        fx,fy=f["force"]
        props+=f"\nforce [0 1 -2 0 0 0 0] ({fx} {fy} 0);"
    else:
        vel,press=_patches(fixed,fixed),_patches(grad,grad)
        t=f["thermal"]
        T=np.full(n,t["initial"])
        b=_patches(grad,grad)
        b.update(xMin=f"type fixedValue; value uniform {t['left']};",
                 xMax=f"type fixedValue; value uniform {t['right']};")
        _field(case,"T","[0 0 0 0 0 0 0]",T,b)
        props+=(f"\nalpha [0 2 -1 0 0 0 0] {t['diffusivity']};"
                f"\nbeta [0 1 -2 0 0 0 0] {t['buoyancy']};"
                f"\nreference [0 0 0 0 0 0 0] {t['reference']};")
        extra["T"]=T
    _field(case,"U","[0 1 -1 0 0 0 0]",U,vel)
    _field(case,"p","[0 2 -2 0 0 0 0]",pressure,press)
    _put(case,"constant/physicalProperties",props)
    return {"U":U,"p":pressure,**extra}


def _disk_mesh(case, cfg, refined):
    import gmsh
    from .research_openfoam_library import _process

    radius=math.sqrt(cfg["radius2"])
    h=cfg["h"]/(2 if refined else 1)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal",0)
        gmsh.option.setNumber("Mesh.MshFileVersion",2.2)
        gmsh.option.setNumber("Mesh.MeshSizeMin",.68*h)
        gmsh.option.setNumber("Mesh.MeshSizeMax",.68*h)
        gmsh.model.add("verified_disk")
        disk=gmsh.model.occ.addDisk(0,0,0,radius,radius)
        items=gmsh.model.occ.extrude([(2,disk)],0,0,1,numElements=[1],recombine=True)
        gmsh.model.occ.synchronize()
        vol=next(tag for dim,tag in items if dim==3)
        ends,rim=[],[]
        for _,tag in gmsh.model.getBoundary([(3,vol)],oriented=False):
            bb=gmsh.model.getBoundingBox(2,tag)
            (ends if bb[5]-bb[2]<1e-6 else rim).append(tag)
        if len(ends)!=2 or not rim:
            raise ValueError("圆盘网格未分出两平面和圆周。")
        gmsh.model.addPhysicalGroup(3,[vol],name="fluid")
        gmsh.model.addPhysicalGroup(2,ends,name="endcaps")
        gmsh.model.addPhysicalGroup(2,rim,name="rim")
        gmsh.model.mesh.generate(3)
        types,elements,_=gmsh.model.mesh.getElements(3,vol)
        if list(types)!=[6]:
            raise ValueError("二维圆盘未生成单层三角棱柱。")
        ids,coords,_=gmsh.model.mesh.getNodes()
        order=np.argsort(ids)
        pts=np.asarray(coords).reshape(-1,3)[order]
        body=gmsh.model.mesh.getElementsByType(2,ends[0])[1].reshape(-1,3)
        xyz=pts[np.searchsorted(np.asarray(ids)[order],body)][:,:,:2]
        longest=float(np.linalg.norm(xyz-np.roll(xyz,1,axis=1),axis=2).max())
        if longest>h*(1+1e-8):
            raise ValueError(f"圆盘网格最大边 {longest:g} 超过要求 {h:g}。")
        count=len(elements[0])
        if count>45000:
            raise ValueError("圆盘网格超出计算预算。")
        gmsh.write(str(case/"mesh.msh"))
    finally:
        gmsh.finalize()
    _process(case,["gmshToFoam","mesh.msh"])
    boundary=case/"constant/polyMesh/boundary"
    text=boundary.read_text(encoding="utf-8")
    for name,kind in (("endcaps","empty"),("rim","wall")):
        text,n=re.subn(rf"(\b{name}\s*\{{[^}}]*?\btype\s+)\w+(;)",rf"\g<1>{kind}\2",text,count=1)
        if n!=1:
            raise ValueError(f"导入的网格缺少圆盘边界 {name}。")
    boundary.write_text(text,encoding="utf-8",newline="\n")
    return count,longest


def scheme_body(text, solver):
    text=text.strip()
    if solver=="rhoCentralFoam":
        text=re.sub(r"(divSchemes\s*\{[^}]*)(\})",r"\1 div(tauMC) Gauss linear; \2",text,count=1)
        text=re.sub(r"(interpolationSchemes\s*\{[^}]*)(\})",
                    r"\1 reconstruct(rho) vanAlbada; reconstruct(U) vanAlbadaV; reconstruct(T) vanAlbada; \2",text,count=1)
        return "fluxScheme Kurganov;\n"+text
    if solver=="pdeAllenCahnFoam":
        return re.sub(r"\borthogonal\b","corrected",text)
    return text


def _native_schemes(case, method, solver):
    text=scheme_body(method.fv_schemes,solver)
    if solver=="rhoCentralFoam":
        body="""solvers {
 "(rho|rhoU|rhoE)" { solver diagonal; }
 U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-10; relTol 0; }
 e { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-10; relTol 0; }
}"""
    else:
        body="""solvers {
 p { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }
 pFinal { $p; relTol 0; }
 U { solver PBiCGStab; preconditioner diagonal; tolerance 1e-11; relTol 0; }
 T { solver PBiCGStab; preconditioner diagonal; tolerance 1e-12; relTol 0; }
}
PISO { pRefCell 0; pRefValue 0; nCorrectors 3; nNonOrthogonalCorrectors 0; }"""
    _put(case,"system/fvSchemes",text)
    _put(case,"system/fvSolution",body)


def _single(case, config, method, app, refined=False):
    from .research_openfoam_library import _mesh, _process

    solver=config["solver"]
    f=config["flow"]
    disk=solver=="pdeAllenCahnFoam"
    for p in ("0","constant","system"):
        (case/p).mkdir(parents=True)
    ratio=2 if refined else 1
    dt=f["dt"]/ratio
    end=f["end"]
    steps=round(end/dt)
    interval=f.get("write_every",math.gcd(steps,max(1,steps//12)))*(
        ratio if "write_every" in f else 1)
    if steps%interval:
        interval=math.gcd(steps,interval)
    _put(case,"system/controlDict",f"""application {solver}; startFrom startTime; startTime 0;
stopAt endTime; endTime {end:.16g}; deltaT {dt:.16g}; adjustTimeStep no; maxCo 0.5;
writeControl timeStep; writeInterval {interval}; writePrecision 15;
writeFormat ascii; timeFormat general; timePrecision 12; runTimeModifiable false;""")
    _native_schemes(case,method,solver)
    if disk:
        n,edge=_disk_mesh(case,f,refined)
    else:
        nx,ny=[ratio*a for a in f["grid"]]
        lx,ly=f["size"]
        conditions={"pdeForcedFoam":("periodic","periodic"),
                    "pdeBuoyantFoam":("dirichlet_zero","dirichlet_zero"),
                    "rhoCentralFoam":("dirichlet_zero","periodic")}[solver]
        _mesh(case,lx,ly,nx,ny,conditions)
        _process(case,["blockMesh"])
        n=nx*ny
    for fun in ("writeCellCentres","writeCellVolumes"):
        _process(case,["postProcess","-func",fun,"-time","0"])
    xy=read_field(case/"0/C",3,n)
    vol=read_field(case/"0/V",1,n)[:,0]
    if disk:
        area=math.pi*f["radius2"]
        if np.any(np.sum(xy[:,:2]**2,axis=1)>=f["radius2"]) or not math.isclose(vol.sum(),area,rel_tol=2e-3):
            raise ValueError("圆盘数值区域或面积超出核验范围。")
        evidence={"measured_max_edge":edge,"area_relative_difference":float(abs(vol.sum()/area-1))}
        ids=None
    else:
        ix=np.rint(xy[:,0]*nx/lx-.5).astype(int)
        iy=np.rint(xy[:,1]*ny/ly-.5).astype(int)
        if (np.any((ix<0)|(ix>=nx)|(iy<0)|(iy>=ny)) or len(np.unique(iy*nx+ix))!=n
                or not np.allclose(xy[:,:2],np.column_stack(((ix+.5)*lx/nx,(iy+.5)*ly/ny)),rtol=0,atol=1e-8)
                or not np.allclose(vol,lx*ly/n,rtol=1e-8)):
            raise ValueError("原生计算区域、网格或体积与原题不一致。")
        ids=(ix,iy,nx,ny)
        evidence={}
    start=_physical_and_fields(case,config,xy)
    for field,expected in start.items():
        if field=="rho":
            continue
        width=3 if expected.ndim==2 else 1
        measured=read_field(case/"0"/field,width,n)
        if width==1:
            measured=measured[:,0]
        if not np.allclose(measured,expected,rtol=1e-12,atol=1e-14):
            raise ValueError("写出的 OpenFOAM 初值与原题不一致："+field)
    log=_process(case,[app])
    if not re.search(r"(?m)^End\s*$",log.read_text(encoding="utf-8",errors="replace")):
        raise ValueError("OpenFOAM 未正常结束。")
    ts=[]
    values={field:[] for field in start}
    main="T" if disk else "U"
    for t,path in time_directories(case):
        if not (path/main).is_file():
            continue
        ts.append(t)
        for field,expected in start.items():
            width=3 if expected.ndim==2 else 1
            if t==0 and field=="rho":
                read=expected
            else:
                read=read_field(path/field,width,n)
                if width==1:
                    read=read[:,0]
            values[field].append(read)
    if not ts or ts[0]!=0 or not math.isclose(ts[-1],end,rel_tol=0,abs_tol=1e-10):
        raise ValueError("未写出用户指定的原生终时刻。")
    values={k:np.stack(v) for k,v in values.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("OpenFOAM 输出含非有限值。")
    if solver=="pdeForcedFoam":
        expected=np.asarray(f["velocity_initial"])+end*np.asarray(f["force"])
        error=np.linalg.norm(values["U"][-1,:,:2]-expected)/max(np.linalg.norm(np.tile(expected,(n,1))),1e-14)
        pmean=float(np.dot(vol,values["p"][-1])/vol.sum())
        if abs(pmean)>1e-9:
            raise ValueError("终态压力没有满足零均值约束。")
        evidence.update(relative_analytic_error=float(error),mean_velocity=values["U"][-1].mean(axis=0).tolist(),
                        expected_velocity=expected.tolist(),mean_pressure=pmean)
    elif solver=="pdeBuoyantFoam":
        t=f["thermal"]
        limits=(min(t["left"],t["right"],t["initial"]),max(t["left"],t["right"],t["initial"]))
        if values["T"].min()<limits[0]-1e-6 or values["T"].max()>limits[1]+1e-6:
            raise ValueError("自然对流温度超出原题初边值范围。")
        speed=float(np.max(np.linalg.norm(values["U"][-1],axis=1)))
        pmean=float(np.dot(vol,values["p"][-1])/vol.sum())
        if speed<=1e-9 or abs(pmean)>1e-9:
            raise ValueError("未形成可检出的浮力运动或压力没有满足零均值。")
        evidence.update(terminal_peak_speed=speed,mean_pressure=pmean,
                        terminal_temperature_range=[float(values["T"][-1].min()),float(values["T"][-1].max())])
    elif solver=="rhoCentralFoam":
        if min(values[k].min() for k in ("T","p","rho"))<=0:
            raise ValueError("黏性导热激波管出现非正密度、压力或温度。")
        rho,T,U,p=(values[k] for k in ("rho","T","U","p"))
        gas_error=float(np.max(np.abs(p/(rho*T*f["gas_constant"])-1)))
        mass=rho@vol
        cv=f["gas_constant"]/(f["gamma"]-1)
        energy=(rho*(cv*T+np.sum(U**2,axis=2)/2))@vol
        mass_drift=float(np.max(np.abs(mass/mass[0]-1)))
        energy_drift=float(np.max(np.abs(energy/energy[0]-1)))
        evidence.update(ideal_gas_relative_error=gas_error,mass_drift=mass_drift,energy_drift=energy_drift,
                        viscosity=f["viscosity"],conductivity=f["conductivity"])
        if gas_error>1e-6 or max(mass_drift,energy_drift)>1e-3:
            raise ValueError(f"激波管状态方程或守恒超过核验阈值：{evidence}")
    else:
        lo,hi=float(values["T"].min()),float(values["T"].max())
        if min(lo+1,1-hi)<-1e-6:
            raise ValueError("Allen–Cahn 数值结果超出 [-1,1] 区间。")
        evidence["solution_range"]=[lo,hi]
    return {"xy":xy,"vol":vol,"times":np.array(ts),"values":values,"index":ids,"diagnostics":evidence}


def _comparison(baseline, fine, config):
    fields=("T",) if config["solver"]=="pdeAllenCahnFoam" else (
        ("U","T","rho") if config["solver"]=="rhoCentralFoam" else ("U","T"))
    errors={}
    for name in fields:
        u=baseline["values"][name][-1]
        v=fine["values"][name][-1]
        if baseline["index"] is None:
            from scipy.interpolate import LinearNDInterpolator
            ref=LinearNDInterpolator(fine["xy"][:,:2],v)(baseline["xy"][:,:2])
            if not np.isfinite(ref).all():
                raise ValueError("粗圆盘单元未落入细网格插值覆盖范围。")
        else:
            cx,cy,nx,ny=baseline["index"]
            fx,fy,_,_=fine["index"]
            idx=(fy//2)*nx+fx//2
            dest=cy*nx+cx
            if not np.all(np.bincount(idx,minlength=nx*ny)[dest]==4):
                raise ValueError("粗细矩形网格没有一致覆盖。")
            ref=(np.bincount(idx,weights=v,minlength=nx*ny)[dest]/4 if v.ndim==1 else
                 np.column_stack([np.bincount(idx,weights=w,minlength=nx*ny)[dest]/4 for w in v.T]))
        weight=baseline["vol"][:,None] if u.ndim==2 else baseline["vol"]
        errors[name]=float(np.sqrt(np.sum((u-ref)**2*weight)/max(np.sum(ref**2*weight),1e-28)))
    e=max(errors.values())
    return {"kind":"same_method_refinement","relative_l2_difference":e,"field_differences":errors,
            "threshold":.15,"passed":math.isfinite(e) and e<=.15}


def run_case(question, config, method, output, *, library, hit, usage):
    from .research_openfoam_library import _key,dump,publish_entry
    from .research_openfoam_report import flow_report

    solver=config["solver"]
    f=config["flow"]
    output.mkdir(parents=True,exist_ok=False)
    (output/"original_question.txt").write_bytes(question.encode("utf-8"))
    exe=solver if solver=="rhoCentralFoam" else _compile(output/"solver",solver,method.equation_cpp)
    data=_single(output/"case",config,method,exe)
    validation=None
    if not hit:
        if solver=="pdeForcedFoam":
            err=data["diagnostics"]["relative_analytic_error"]
            validation={"kind":"analytic","relative_l2_error":err,"threshold":.03,"passed":err<=.03}
        else:
            try:
                validation=_comparison(data,_single(output/"refined",config,method,exe,refined=True),config)
            except (ValueError,OSError) as error:
                validation={"kind":"reference_unavailable","passed":False,"reason":str(error)}
    disk=solver=="pdeAllenCahnFoam"
    primary=data["values"]["T"][:,:,None] if disk else data["values"]["U"]
    result={"status":"delivered","source":"native_openfoam_extra","backend":solver,
            "configuration":config,"shape":[len(data["xy"])] if disk else f["grid"],
            "domain":{"radius":math.sqrt(f["radius2"])} if disk else f["size"],
            "terminal":{"time":f["end"]},"validation":validation,
            "diagnostics":data["diagnostics"],"case_library_hit":hit,"case_key":_key(config),
            "model_usage":usage or {"calls":0,"total_tokens":0},"registered":False}
    if disk:
        result["scalar_field"]="c"
    np.savez_compressed(output/"fields.npz",x=data["xy"][:,0],y=data["xy"][:,1],times=data["times"],
                        field=primary,volume=data["vol"],**data["values"])
    if library is not None and validation and validation["passed"]:
        publish_entry(library,config,method,output,validation)
        result["registered"]=True
    flow_report(output,result,{"x":data["xy"][:,0],"y":data["xy"][:,1],"times":data["times"],
                              "field":primary,"volume":data["vol"]})
    (output/"results.json").write_text(dump(result),encoding="utf-8")
    return result
