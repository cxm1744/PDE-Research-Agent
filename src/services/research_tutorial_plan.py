"""Typed tutorial-assisted research plans. Model plans never contain shell commands."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .research_initial import InitialCondition
from .research_router import DraftEvidence


class TypedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Controls(TypedModel):
    nx: int
    ny: int
    dt: float
    write_every: int | None = None
    nz: int | None = None


class PeriodicInput(TypedModel):
    equations: list[str] = Field(min_length=1, max_length=2)
    parameters: dict[str,float]
    dimension: Literal[2]
    bounds: list[tuple[float,float]] = Field(min_length=2,max_length=2)
    boundary: Literal["periodic"]
    initial: InitialCondition | dict
    final_time: float
    numerics: Controls
    forcing: Literal["none"] = "none"


class WallInput(TypedModel):
    box: tuple[float,float]
    viscosity: float
    end_time: float
    numerics: Controls
    horizontal_boundary: Literal["periodic_x","stationary_side_walls"]
    top_speed: float
    bottom_speed: float
    initial_kind: Literal["rest","linear_shear"]
    initial_shear_gradient: float | None = None


class ABCInput(TypedModel):
    side: float
    viscosity: float
    end_time: float
    numerics: Controls
    amplitude: float


class TutorialPlan(TypedModel):
    route: Literal["periodic","walls","abc","reference_only"]
    suggested_solver: str | None = Field(default=None,max_length=40)
    search_hint: str = Field(max_length=100)
    periodic: PeriodicInput | None = None
    wall: WallInput | None = None
    abc: ABCInput | None = None
    unresolved: list[str] = Field(default_factory=list,max_length=12)
    evidence: list[DraftEvidence] = Field(default_factory=list,max_length=16)


INSTRUCTIONS = """Extract a PDE question into a typed plan and provide a SHORT OpenFOAM tutorial search hint.
Only output the JSON object. Do not output scripts, file content or commands.
- periodic: two spatial dimensions, both axes periodic, no force/source, either constant-coefficient scalar
  evolution or incompressible NS with a provided initial field. Copy equation strings and initial functions
  literally (preserve operator signs). boundary must be the literal string "periodic", bounds MUST be pairs,
  e.g. [[0,2],[0,1]]. Only parameters appearing explicitly as coefficient assignments belong in parameters;
  Lx and Ly are built-in side lengths, never add their numerical values as parameters. For scalars initial
  is {"kind":"scalar","value":"..."}. For velocity use {"kind":"velocity","u":"...","v":"..."} or
  {"kind":"streamfunction","psi":"..."}. For vector flow suggest icoFoam (Foundation v10).
- walls: only unforced, incompressible laminar rectangular 2D flows with a moving top and/or bottom,
  motion purely horizontal, both sides fixed walls or periodic x, initial rest or exactly (gradient*y,0).
  All walls are no-slip. Supply the wall object and suggest icoFoam. Never use this route for other boundary types.
- abc: only unforced 3D periodic cube with equal coefficients using the ABC trigonometric initial field;
  supply the abc object and suggest icoFoam. Use the real side length (2*pi is 6.283185307179586).
- reference_only: anything outside those contracts. Supply a compatible Foundation v10 solver hint when
  known and a short search hint even though no reviewed executable adapter may exist. Do not simplify it.
Never choose conflicting values or make up missing physical constraints. Put real missing or contradictory
physical inputs in unresolved and avoid executable fields in that circumstance. Do NOT ask for pressure gauge,
discretization, output convention or wall speeds implied by clearly declared stationary walls as extra choices.
Include short verbatim source quotes for relevant conditions. Keep the response compact."""


def grounding(plan: TutorialPlan, question: str):
    """只记录在原题中逐字出现的引句；这一步不验证物理条件是否完整。"""
    matches = []
    for evidence in plan.evidence:
        start = question.find(evidence.quote)
        if start >= 0:
            matches.append(evidence.model_dump()|{"start":start,"end":start+len(evidence.quote)})
    return matches


def explicit_abc_input(question: str) -> ABCInput | None:
    """Recognize the existing exact ABC family without changing source terms."""
    decimal = r"\d+(?:\.\d+)?"
    formula = re.escape("*(sin(z)+cos(y),sin(x)+cos(z),sin(y)+cos(x))。")
    pattern = (
        rf"三维不可压Navier[–-]Stokes，立方体\[0,(?:2π|2\*pi)\]\^3，三方向周期，"
        rf"nu=(?P<nu>{decimal})，无外力，压力零均值。t=0时速度为"
        rf"(?P<amp>{decimal}){formula}"
        rf"(?P<nx>\d+)×(?P<ny>\d+)×(?P<nz>\d+)，dt=(?P<dt>{decimal})，"
        rf"(?:每(?P<write>\d+)步保存，)?算到(?P<end>{decimal})(?:s|秒)，要速度分布和能量。"
    )
    match = re.fullmatch(pattern, re.sub(r"\s+", "", question))
    if match is None:
        return None
    return ABCInput(side=2 * math.pi, viscosity=float(match["nu"]), amplitude=float(match["amp"]),
                    end_time=float(match["end"]),
                    numerics=Controls(nx=int(match["nx"]), ny=int(match["ny"]), nz=int(match["nz"]),
                                      dt=float(match["dt"]), write_every=int(match["write"]) if match["write"] else None))


def normalize_explicit_notation(raw: dict, question: str):
    """Rewrite only patterns whose complete numerical data can be checked against the source."""
    data=deepcopy(raw)
    edits=[]
    if data.get("route")=="walls" and isinstance(data.get("wall"),dict):
        box=data["wall"].get("box")
        number=r"(?:\d+(?:\.\d+)?)"
        rectangle=re.search(rf"\[0\s*[,，]\s*({number})\]\s*[×x]\s*\[0\s*[,，]\s*({number})\]",question)
        square=re.search(rf"\[0\s*[,，]\s*({number})\]\s*\^\s*2",question)
        if rectangle:
            lx,ly=map(float,rectangle.groups())
            if box==[0,lx,0,ly]:
                data["wall"]["box"]=[lx,ly]
                edits.append({"field":"wall.box","before":box,"after":[lx,ly],"source":rectangle[0]})
        elif square:
            side=float(square[1])
            if box==[0,side]:
                data["wall"]["box"]=[side,side]
                edits.append({"field":"wall.box","before":box,"after":[side,side],"source":square[0]})
    if data.get("route") == "reference_only":
        explicit = explicit_abc_input(question)
        if explicit is not None:
            data.update(route="abc", suggested_solver="icoFoam", unresolved=[],
                        abc=explicit.model_dump(exclude_none=True),
                        search_hint="icoFoam periodic incompressible laminar benchmark")
            edits.append({"field": "route", "before": "reference_only", "after": "abc",
                          "source": "The original states the periodic cube and all three exact ABC components."})
    return data,edits


def find_reference(plan: TutorialPlan, tutorial_root: Path):
    """按物理描述和求解器召回候选，并核对本地确实安装了对应教程。"""
    from .research_retrieval import search_tutorials

    solver = plan.suggested_solver
    if not solver:
        return {"status":"no_match","reason":"No compatible solver was proposed."}
    queries = [f"{plan.search_hint}\ncase solver: {solver}", f"case solver: {solver}"]
    exact_dam=solver=="interFoam" and bool(re.search(r"\bdamBreak\b",plan.search_hint,re.I))
    if exact_dam:
        queries.insert(0,"case name: damBreak\ncase domain: multiphase\ncase solver: interFoam")
    tried = []
    for q in queries:
        docs = search_tutorials(q, topk=22)
        ranked=list(enumerate(docs,1))
        if plan.search_hint:
            hint_tokens={token.casefold() for token in re.findall(r"[A-Za-z0-9_]+",plan.search_hint)}
            ranked.sort(key=lambda pair: (str(pair[1].get("case_name","")).casefold() not in hint_tokens,pair[0]))
        for rank, entry in ranked:
            if entry.get("case_solver")!=solver:
                continue
            name = entry.get("case_name","")
            if exact_dam and name!="damBreak":
                continue
            if not name or not name.replace("_","").replace("-","").isalnum():
                continue
            matches = sorted(p.parent.parent for p in tutorial_root.rglob("controlDict")
                             if p.parent.parent.name==name and solver in p.relative_to(tutorial_root).parts)
            if not matches:
                continue
            # Prefer a laminar variant when multiple native copies share case and solver metadata.
            choice = min(matches,key=lambda p: (("RAS" in p.parts or "LES" in p.parts),len(p.parts),str(p)))
            return {"status":"selected","case":name,"solver":solver,"rank":rank,
                    "relation":"reference for solver settings; physical inputs must come from the question",
                    "native_path":str(choice.relative_to(tutorial_root)),"query":q,
                    "previous_queries":tried,"index":"openfoam_tutorials_structure"}
        tried.append(q)
    return {"status":"no_match","solver":solver,"queries":tried,
            "reason":"No retrieved record matched a present tutorial with the proposed solver."}
