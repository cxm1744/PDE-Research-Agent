"""Historical Python diffusion benchmark; the research CLI uses native OpenFOAM."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .research_heat_source import Problem, extract_explicit_problem, heat_initial_mode as _initial
from .research_router import _call_json


HANDLER = {"periodic":"wrap", "dirichlet_zero":"odd_reflection", "neumann_zero":"even_reflection"}


class AxisRecipe(BaseModel):
    model_config=ConfigDict(extra="forbid")
    axis: Literal["x","y"]
    stencil: Literal["centered_second_derivative"]
    boundary_handler: Literal["wrap","odd_reflection","even_reflection"]


class AlgorithmRecipe(BaseModel):
    model_config=ConfigDict(extra="forbid")
    grid: Literal["cell_centered_cartesian"]
    axes: tuple[AxisRecipe,AxisRecipe]
    evolution: Literal["explicit_euler","rk4"]
    rationale: str=Field(min_length=1,max_length=300)


PLANNER_HINT="""Build a numerical algorithm as JSON, not executable code.
Take the verified diffusion problem exactly as specified. Compose one spatial term along each axis.
Allowed stencil centered_second_derivative, cell_centered_cartesian.
For periodic use wrap, for homogeneous Dirichlet use odd_reflection, for homogeneous Neumann use even_reflection.
Choose an implementable time method (explicit_euler or rk4) with the supplied fixed time step, and explain why.
Do not change the equation, diffusivity, boundary conditions, initial function, grid or times.
No code, shell commands, file writes, new sources, guessed tutorial names or replacement problems."""


def suggest_algorithm(problem):
    raw,usage=_call_json(problem.model_dump_json(),PLANNER_HINT,AlgorithmRecipe.model_json_schema(),350)
    return AlgorithmRecipe.model_validate_json(raw or ""),usage


def verify_recipe(problem, recipe):
    if len({a.axis for a in recipe.axes})!=2:
        raise ValueError("The generated recipe must compute one stencil on each axis.")
    for entry in recipe.axes:
        index=0 if entry.axis=="x" else 1
        if entry.boundary_handler!=HANDLER[problem.boundaries[index]]:
            raise ValueError(f"Generated {entry.axis} boundary handler changes the source problem.")
    # Bound on the negative semi-discrete diffusion spectrum, with periodic
    # or reflected ghosts. Both Euler and RK4 are stable along [-1,0].
    spectral=4*problem.diffusivity*problem.dt*sum(h**-2 for h in problem.h)
    if spectral>1:
        raise ValueError(f"Conservative explicit stability check failed: {spectral:g} > 1.")
    return spectral


def _second(field, index, h, handler):
    forward=np.roll(field,-1,axis=index)
    backward=np.roll(field,1,axis=index)
    if handler!="wrap":
        parity=-1 if handler=="odd_reflection" else 1
        first=[slice(None)]*field.ndim
        last=first.copy()
        first[index]=0
        last[index]=-1
        backward[tuple(first)]=parity*field[tuple(first)]
        forward[tuple(last)]=parity*field[tuple(last)]
    return (forward-2*field+backward)/(h*h)


def solve(problem, recipe):
    bound=verify_recipe(problem, recipe)
    initial,decay=_initial(problem)
    hx,hy=problem.h
    x,y=np.meshgrid((np.arange(problem.nx)+.5)*hx,(np.arange(problem.ny)+.5)*hy)
    f0=np.broadcast_to(initial(x,y),(problem.ny,problem.nx)).astype(float,copy=True)
    v=f0.copy()
    traces=[v.copy()]
    save_every=math.gcd(problem.steps,max(1,problem.steps//8))
    times=[0.]
    dt=problem.dt
    def derivative(u):
        total=np.zeros_like(u)
        for row in recipe.axes:
            index,h=(1,hx) if row.axis=="x" else (0,hy)
            total+=_second(u,index,h,row.boundary_handler)
        return problem.diffusivity*total
    start=perf_counter()
    for i in range(1,problem.steps+1):
        a=derivative(v)
        if recipe.evolution=="explicit_euler":
            v+=dt*a
        else:
            b=derivative(v+.5*dt*a)
            c=derivative(v+.5*dt*b)
            d=derivative(v+dt*c)
            v+=dt/6*(a+2*b+2*c+d)
        if not np.isfinite(v).all():
            raise ValueError("The assembled solver produced non-finite values.")
        if i%save_every==0:
            times.append(i*dt)
            traces.append(v.copy())
    seconds=perf_counter()-start
    history=[]
    for t,f in zip(times,traces):
        row={"time":t,"l2_norm":float(np.linalg.norm(f)*math.sqrt(hx*hy)),
             "analytic_l2_norm":None,"absolute_l2_error":None,"relative_l2_error":None}
        if decay is not None:
            exact=f0*math.exp(-problem.diffusivity*decay*t)
            distance=np.linalg.norm(f-exact)
            exact_norm=np.linalg.norm(exact)
            if exact_norm>1e-14:
                row.update(analytic_l2_norm=float(exact_norm*math.sqrt(hx*hy)),
                           absolute_l2_error=float(distance*math.sqrt(hx*hy)),relative_l2_error=float(distance/exact_norm))
        history.append(row)
    return {"x":x,"y":y,"time":np.array(times),"field":np.stack(traces),"history":history,
            "seconds":seconds,"stable_bound":bound,"eigenvalue":decay}


def package_plan(question,problem,algorithm,usage,reference):
    return {"status":"requires_review","question_sha256":hashlib.sha256(question.encode()).hexdigest(),
            "problem":problem.model_dump(),"algorithm":algorithm.model_dump(),"usage":usage,
            "tutorial_candidate":reference,
            "reason":"No verified tutorial adapter for these stated boundary combinations."}


def run_reviewed(question, plan, output: Path):
    from .research_generated_report import generate_report

    if plan.get("question_sha256")!=hashlib.sha256(question.encode()).hexdigest():
        raise ValueError("The recipe is for a different source question.")
    problem=extract_explicit_problem(question)
    if Problem.model_validate(plan["problem"])!=problem:
        raise ValueError("The reviewed problem differs from its independently parsed original.")
    recipe=AlgorithmRecipe.model_validate(plan["algorithm"])
    trial=solve(problem,recipe)
    output.mkdir(parents=True,exist_ok=False)
    (output/"original_question.txt").write_text(question,encoding="utf-8")
    (output/"recipe.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(output/"fields.npz",**{key:trial[key] for key in ["x","y","time","field"]})
    with np.load(output/"fields.npz",allow_pickle=False) as written:
        if (not math.isclose(float(written["time"][-1]),problem.end,rel_tol=1e-12)
                or written["field"].shape[1:]!=(problem.ny,problem.nx)
                or not np.array_equal(written["field"][-1],trial["field"][-1])):
            raise ValueError("Saved fields do not match the requested output.")
    result={"status":"delivered","source":"generated_algorithm","model_usage":plan.get("usage"),
            "provenance":{"tutorial_candidate":plan.get("tutorial_candidate"),"native_tutorial_files_used":[]},
            "boundaries":problem.boundaries,"problem":problem.model_dump(),"algorithm":recipe.model_dump(),
            "terminal":trial["history"][-1],"independent_continuous_eigenvalue":trial["eigenvalue"],
            "stable_bound":trial["stable_bound"],"verified_conservative_dt_limit":problem.dt/trial["stable_bound"],
            "model_rationale_verified":False,"solver_seconds":trial["seconds"],"solver_model_calls":0}
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    generate_report(output,result,trial)
    return result
