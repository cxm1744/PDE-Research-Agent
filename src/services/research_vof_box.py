"""Adapt a trusted interFoam tutorial to an explicitly prescribed closed 2D dam."""

from __future__ import annotations

import math
import re

import numpy as np

from .research_case import ResearchSpec, _put, create_case, read_field, time_directories


def closed_dam_from_source(question):
    """Accept explicit source notation only; other pressures or BCs require review."""
    s=re.sub(r"\s+","",question)
    pattern=("请算二维水气两相不可压NS的封闭溃坝，矩形[0,{lx}]×[0,{ly}]，四壁静止无滑移、体积分数零法向梯度。"
             "水和空气密度{rho_w}与{rho_a}，动力黏度{mu_w}与{mu_a}，表面张力{sigma}，重力(0,-{gravity})。"
             "初始[0,{wx}]×[0,{wy}]是水，其余空气，速度0，初始静水压、顶点表压为0。压力用对应固壁通量条件。"
             "网格{nx}×{ny}，dt={dt}，算到{end}秒。")
    regex=re.escape(pattern)
    for name in re.findall(r"{([^}]+)}",pattern):
        value=r"\d+" if name in {"nx","ny"} else r"(?:\d+(?:\.\d+)?)"
        regex=regex.replace(re.escape("{"+name+"}"),f"(?P<{name}>{value})")
    found=re.fullmatch(regex,s)
    if found is None:
        return None
    return {key:(int(value) if key in {"nx","ny"} else float(value)) for key,value in found.groupdict().items()}


def run_closed_dam(dest, native, data):
    """Use native interFoam with a documented per-column initial pressure."""
    import shutil
    from research_cli import _run_utility
    from .research_native_runner import require_foundation_v10, run_native_solver

    require_foundation_v10()
    dest.mkdir(parents=True)
    case=dest/"case"
    p=data
    if not p["rho_w"]>0 or not p["rho_a"]>0 or not (0<p["wx"]<=p["lx"] and 0<p["wy"]<=p["ly"]):
        raise ValueError("Invalid fluid densities or initial water box.")
    spec=ResearchSpec(benchmark="wall_box_2d",dimension=2,length=p["lx"],length_y=p["ly"],
                      cells_per_axis=p["nx"],cells_y=p["ny"],delta_t=p["dt"],end_time=p["end"],
                      viscosity=p["mu_w"]/p["rho_w"],top_speed=0,bottom_speed=0,walls_periodic_x=False)
    create_case(case,spec)
    references=("system/fvSchemes","system/fvSolution","constant/momentumTransport")
    for f in references:
        shutil.copyfile(native/f,case/f)
    solution=case/"system/fvSolution"
    previous=solution.read_text(encoding="ascii")
    old_pat=r"\bPIMPLE\s*\{\s*"
    reference_point=(p["lx"]*(1-.5/p["nx"]),p["ly"]*(1-.5/p["ny"]))
    fixed,n=re.subn(old_pat,"PIMPLE\n{\n    pRefPoint (%.12g %.12g 0.5);\n    pRefValue 0;\n    " % reference_point,
                    previous,count=1)
    if n!=1:
        raise ValueError("Unexpected native tutorial PIMPLE file.")
    solution.write_text(fixed,encoding="ascii")
    control=case/"system/controlDict"
    original_control=(native/"system/controlDict").read_text(encoding="ascii")
    vof_controls=[]
    for key in ("maxCo","maxAlphaCo","maxDeltaT"):
        value=re.search(rf"(?m)^\s*{key}\s+([0-9.eE+-]+)\s*;",original_control)
        if not value:
            raise ValueError(f"Native VOF tutorial does not specify {key}.")
        vof_controls.append(f"{key} {value[1]};")
    control.write_text(control.read_text(encoding="ascii").replace("application icoFoam;","application interFoam;")
                       +"\nadjustTimeStep no;\n"+"\n".join(vof_controls)+"\n",encoding="ascii")
    _put(case,"constant/phaseProperties",f"phases (water air);\nsigma {p['sigma']:.16g};")
    _put(case,"constant/g",f"dimensions [0 1 -2 0 0 0 0];\nvalue (0 {-p['gravity']:.16g} 0);","uniformDimensionedVectorField")
    for phase,short in (("water","w"),("air","a")):
        rho=p[f"rho_{short}"]
        nu=p[f"mu_{short}"]/rho
        _put(case,"constant/physicalProperties."+phase,f"viscosityModel constant;\nnu {nu:.16g};\nrho {rho:.16g};")
    _put(case,"system/setFieldsDict",
         "defaultFieldValues ( volScalarFieldValue alpha.water 0 );\n"
         f"regions ( boxToCell {{ box (0 0 -1) ({p['wx']:.16g} {p['wy']:.16g} 2); "
         "fieldValues ( volScalarFieldValue alpha.water 1 ); } );")
    walls=("xMin","xMax","yMin","yMax")
    def boundaries(wall):
        return "boundaryField\n{\n"+"".join(f"  {name} {{ {wall} }}\n" for name in walls)+(
            "  zMin {type empty;}\n  zMax {type empty;}\n}\n")
    _put(case,"0/alpha.water","dimensions [0 0 0 0 0 0 0];\ninternalField uniform 0;\n"
         +boundaries("type zeroGradient;"),"volScalarField")
    pressure_bc=boundaries("type fixedFluxPressure; value uniform 0;")
    _put(case,"0/p_rgh","dimensions [1 -1 -2 0 0 0 0];\ninternalField uniform 0;\n"+pressure_bc,"volScalarField")
    (case/"Allrun").write_text("#!/bin/bash\nset -e\ninterFoam > log.interFoam 2>&1\n",encoding="ascii")
    _run_utility(["blockMesh"],case,"log.blockMesh")
    _run_utility(["setFields"],case,"log.setFields")
    _run_utility(["postProcess","-func","writeCellCentres","-time","0"],case,"log.centres")
    _run_utility(["postProcess","-func","writeCellVolumes","-time","0"],case,"log.volumes")
    size=p["nx"]*p["ny"]
    xy=read_field(case/"0/C",3,size)
    expected=(xy[:,0]<p["wx"]) & (xy[:,1]<p["wy"])
    alpha=read_field(case/"0/alpha.water",1,size)[:,0]
    if not np.array_equal(alpha,expected.astype(float)):
        raise ValueError("The native setFields water box differs from the question.")
    volume=read_field(case/"0/V",1,size)[:,0]
    if not np.isclose(volume.sum(),p["lx"]*p["ly"],rtol=1e-8):
        raise ValueError("The native box volume does not match its declared dimensions.")
    y=xy[:,1]
    # Hydrostatic p is integrated down each initial column from the top of the box,
    # where gauge p is zero. interFoam stores p_rgh=p-rho*g.h with hRef=0.
    height=np.where(expected,p["wy"]-y,0.)
    absolute=p["gravity"]*(p["rho_a"]*(p["ly"]-y)+(p["rho_w"]-p["rho_a"])*height)
    rho=np.where(expected,p["rho_w"],p["rho_a"])
    reduced=absolute+rho*p["gravity"]*y
    cells="\n".join(f"{v:.16g}" for v in reduced)
    _put(case,"0/p_rgh",f"dimensions [1 -1 -2 0 0 0 0];\ninternalField nonuniform List<scalar>\n{size}\n(\n{cells}\n);\n"
         +pressure_bc,"volScalarField")
    errors, execution = run_native_solver(case, "interFoam")
    if errors:
        raise ValueError(f"{errors[0]['error_content']} See case/log.interFoam.")
    log=(case/"log.interFoam").read_text(errors="replace")
    terminal=[float(t) for t in re.findall(r"(?m)^Time\s*=\s*([0-9.eE+-]+)[^\r\n]*",log)]
    if not terminal or not math.isclose(terminal[-1],p["end"],rel_tol=1e-10):
        raise ValueError("interFoam did not reach the requested terminal time.")
    folder=next((d for time,d in time_directories(case) if math.isclose(time,p["end"],abs_tol=1e-10)),None)
    if folder is None:
        raise ValueError("No result directory at the requested terminal time.")
    for name,width in (("U",3),("alpha.water",1),("p_rgh",1)):
        read_field(folder/name,width,size)
    terminal_alpha=read_field(folder/"alpha.water",1,size)[:,0]
    water_volume_start=float(np.dot(alpha,volume))
    water_volume_end=float(np.dot(terminal_alpha,volume))
    return {"status":"passed","terminal_time":terminal[-1],"requested_time":p["end"],
            "native_evidence":execution,
            "terminal_directory":folder.name,"verified_fields":["U","alpha.water","p_rgh"],
            "water_volume_start_per_unit_depth":water_volume_start,"water_volume_end_per_unit_depth":water_volume_end,
            "pressure_initialization":"column-wise hydrostatic integration from zero gauge pressure at the top",
            "reference_time_controls":vof_controls,
            "reference_files_copied_unchanged":["system/fvSchemes","constant/momentumTransport"],
            "reference_files_adapted":["system/fvSolution"]}
