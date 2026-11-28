"""Run a verified tutorial plan and audit native files, without model shell commands."""

import hashlib
import json
from pathlib import Path
import re

from .research_case import ResearchSpec
from .research_equations import intake_equations
from .research_scalar_spec import ScalarPeriodicSpec
from .research_tutorial_plan import TutorialPlan


BASE_USAGE={"mode":"reviewed_tutorial_plan","calls":0,"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}


def _dump(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def periodic_payload(plan):
    if plan.periodic is None:
        raise ValueError("The model did not provide its periodic conditions.")
    doc=plan.periodic.model_dump(mode="json",exclude_none=True)
    doc["numerics"].pop("nz",None)
    return doc


def build_spec(plan: TutorialPlan):
    if plan.route=="periodic":
        _, intake, trace=intake_equations(json.dumps(periodic_payload(plan),ensure_ascii=False))
        if intake.status!="supported":
            raise ValueError(intake.detail)
        return intake.specification,trace
    if plan.route=="walls":
        w=plan.wall
        if w is None:
            raise ValueError("The model did not provide its wall conditions.")
        n=w.numerics
        return ResearchSpec(benchmark="wall_box_2d",dimension=2,length=w.box[0],length_y=w.box[1],
                            cells_per_axis=n.nx,cells_y=n.ny,delta_t=n.dt,end_time=w.end_time,
                            viscosity=w.viscosity,top_speed=w.top_speed,bottom_speed=w.bottom_speed,
                            walls_periodic_x=w.horizontal_boundary=="periodic_x",
                            initial_shear_gradient=w.initial_shear_gradient if w.initial_kind=="linear_shear" else None,
                            write_every=n.write_every or 20),None
    if plan.route=="abc":
        a=plan.abc
        if a is None or a.numerics.nz is None or len({a.numerics.nx,a.numerics.ny,a.numerics.nz})!=1:
            raise ValueError("The ABC adapter needs an explicit uniform cubic grid.")
        n=a.numerics
        return ResearchSpec(benchmark="abc_3d",dimension=3,length=a.side,amplitude=a.amplitude,viscosity=a.viscosity,
                            delta_t=n.dt,end_time=a.end_time,cells_per_axis=n.nx,write_every=n.write_every or 20),None
    raise ValueError("The retrieved tutorial has no verified adapter for the original requested physics.")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute_verified(plan, reference, tutorial_root: Path, question: str, dest: Path):
    """Caller must check the plan against the exact original before invoking."""
    from research_cli import run_experiment
    from .research_openfoam_library import canonical_transport, default_code, run_case

    spec,trace=build_spec(plan)
    template_used=[]
    if isinstance(spec,ScalarPeriodicSpec):
        native_config=canonical_transport(spec)
        run_case(question,native_config,default_code(native_config),dest)
        status="passed"
    else:
        if reference.get("status")!="selected" or reference.get("solver")!="icoFoam":
            raise ValueError("A matching installed icoFoam tutorial was not retrieved.")
        native=(tutorial_root/reference["native_path"]).resolve()
        if not native.is_relative_to(tutorial_root.resolve()):
            raise ValueError("The retrieved native path is outside the installed tutorials.")
        control=(native/"system/controlDict").read_text(encoding="ascii")
        if not re.search(r"(?m)^\s*application\s+icoFoam\s*;",control):
            raise ValueError("The native tutorial does not invoke the verified solver.")
        receipt=run_experiment(spec,dest,BASE_USAGE.copy(),template=native)
        status=receipt["status"]
        for name in ("fvSchemes","fvSolution"):
            src=native/"system"/name
            file=dest/"case/system"/name
            if file.is_file():
                digest=_hash(file)
                if digest!=_hash(src):
                    raise ValueError("A numerics file no longer matches the retrieved tutorial.")
                template_used.append({"file":"system/"+name,"sha256":digest})
    evidence={"status":status,"question_sha256":hashlib.sha256(question.encode()).hexdigest(),
              "reference":reference,"tutorial_files_used":template_used,"specification":spec.model_dump(),
              "generated_physical_input_files": ["system/blockMeshDict","0/U","0/p","constant/physicalProperties",
                                                  "system/controlDict"] if template_used else [],
              "solver_backend": "pdeScalarFoam" if isinstance(spec,ScalarPeriodicSpec) else "icoFoam"}
    _dump(dest/"tutorial_execution.json",evidence)
    (dest/"question_source.txt").write_text(question,encoding="utf-8")
    return evidence
