"""Parse source-locked heat problems and evaluate their analytic initial modes.

这里只负责核对原题和准备独立解析参考，不推进数值场。
"""

from functools import lru_cache
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import sympy as sp

from .research_initial import X, Y, _parse_expression


BC = Literal["periodic","dirichlet_zero","neumann_zero"]
FLOAT = r"(?:[0-9]+(?:\.[0-9]+)?)"


class Problem(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,frozen=True)
    field: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,19}$")
    diffusivity: float = Field(gt=0,le=10)
    lx: float = Field(ge=.001,le=100)
    ly: float = Field(ge=.001,le=100)
    boundaries: tuple[BC,BC]  # x then y, one verified rule on each pair
    initial: str = Field(min_length=1,max_length=180)
    nx: int = Field(ge=6,le=160)
    ny: int = Field(ge=6,le=160)
    dt: float = Field(ge=1e-8,le=.25)
    end: float = Field(ge=1e-8,le=20)

    @property
    def steps(self):
        return round(self.end/self.dt)

    @property
    def h(self):
        return self.lx/self.nx,self.ly/self.ny

    @model_validator(mode="after")
    def checked_duration(self):
        if not 1<=self.steps<=4000 or not math.isclose(self.steps*self.dt,self.end,rel_tol=1e-12):
            raise ValueError("The requested end must be reached in 1 to 4000 fixed steps.")
        return self


def extract_explicit_problem(question):
    """Read only fully covered source notation; refuse leftover physics."""
    raw=re.sub(r"\s+","",question.strip())
    match=re.fullmatch(
        rf"(?:我想在|我在|请在|在)二维\[0,({FLOAT})\]×\[0,({FLOAT})\](?:跑|求解|计算)(?:温度|标量)方程dt\(([A-Za-z][A-Za-z0-9_]{{0,19}})\)"
        rf"=({FLOAT})\*lap\(\3\)，无源。([^。]+)。初始\3=([^。]+)。"
        rf"([0-9]+)×([0-9]+)格，dt=({FLOAT})，(?:结束于|算到)({FLOAT})秒。",raw,
    )
    if match is None:
        raise ValueError("No independently verified extraction for this no-tutorial problem; do not drop undefined terms.")
    lx,ly,name,kappa,bc,expr,nx,ny,dt,end=match.groups()
    pairs=bc.split("；")
    rules={"左右周期":("x","periodic"),"上下周期":("y","periodic"),
           "上下采用齐次Dirichlet，温度始终为0":("y","dirichlet_zero"),
           "左右采用齐次Dirichlet，温度始终为0":("x","dirichlet_zero"),
           "上下零法向导数":("y","neumann_zero"),"左右零法向导数":("x","neumann_zero")}
    parsed={}
    for phrase in pairs:
        if phrase not in rules:
            raise ValueError(f"Unverified boundary condition: {phrase}")
        axis,value=rules[phrase]
        if axis in parsed:
            raise ValueError("Conflicting or duplicate boundary assignments.")
        parsed[axis]=value
    if set(parsed)!={"x","y"}:
        raise ValueError("Both boundary pairs must be specified.")
    return Problem(field=name,diffusivity=kappa,lx=lx,ly=ly,boundaries=(parsed["x"],parsed["y"]),
                   initial=expr,nx=nx,ny=ny,dt=dt,end=end)


@lru_cache(maxsize=20)
def heat_initial_mode(problem):
    lengths=(sp.Rational(str(problem.lx)),sp.Rational(str(problem.ly)))
    expr=_parse_expression(problem.initial,*lengths,reflected_axes=tuple(b!="periodic" for b in problem.boundaries))
    trig={atom:sp.Dummy() for atom in expr.atoms(sp.sin,sp.cos)}
    if expr.xreplace(trig).free_symbols.intersection({X,Y}):
        raise ValueError("Unsupported coordinates outside the finite trigonometric initial field.")
    for var,length,kind in zip((X,Y),lengths,problem.boundaries):
        if kind=="periodic":
            continue
        trace=expr if kind=="dirichlet_zero" else expr.diff(var)
        if any(sp.simplify(trace.subs(var,value))!=0 for value in (0,length)):
            raise ValueError("Initial field is incompatible with the declared homogeneous wall boundary.")
    if expr==0:
        raise ValueError("The zero field does not give a useful relative error benchmark.")
    eigenvalue=sp.simplify(-sum(expr.diff(var,2) for var in (X,Y))/expr)
    decay=float(eigenvalue) if eigenvalue.is_number and eigenvalue.is_nonnegative is True else None
    return sp.lambdify((X,Y),expr,modules="numpy"),decay
