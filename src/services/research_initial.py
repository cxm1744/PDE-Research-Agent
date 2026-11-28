"""Small symbolic input grammar for supported periodic initial data."""

from __future__ import annotations

import ast
import math
from functools import lru_cache
from typing import Annotated, Literal

import numpy as np
import sympy as sp
from pydantic import BaseModel, ConfigDict, Field


class StreamFunction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["streamfunction"]
    psi: str = Field(min_length=1, max_length=220)


class VelocityComponents(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["velocity"]
    u: str = Field(min_length=1, max_length=220)
    v: str = Field(min_length=1, max_length=220)


InitialCondition = Annotated[StreamFunction | VelocityComponents, Field(discriminator="kind")]
X, Y = sp.symbols("x y", real=True)
COORDINATES = {X, Y}
TRIG = {"sin": sp.sin, "cos": sp.cos}


def _parse_expression(source: str, lx: sp.Rational, ly: sp.Rational, *,
                      reflected_axes: tuple[bool,bool]=(False,False)) -> sp.Expr:
    # Build SymPy expressions from a restricted AST, never evaluate input strings.
    names = {"x": X, "y": Y, "Lx": lx, "Ly": ly, "pi": sp.pi}
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError("Invalid initial expression; use explicit multiplication and sin/cos.") from error
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Initial expression is too complex for the local verifier.")

    def build(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) > 1e6 or not math.isfinite(node.value):
                raise ValueError("Numeric literals must be finite and at most 1e6 in magnitude.")
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            item = visit(node.operand)
            return item if isinstance(node.op, ast.UAdd) else -item
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in TRIG
                and len(node.args) == 1 and not node.keywords):
            arg = visit(node.args[0])
            if arg.has(sp.sin, sp.cos):
                raise ValueError("Nested trigonometric functions are not supported in this verifier.")
            for coordinate, length, extend in zip((X,Y),(lx,ly),reflected_axes):
                # Reflect about both walls of a nonperiodic axis. The parser
                # preserves the original Lx/Ly constants and tests period 2L.
                length *= 2 if extend else 1
                turns = sp.cancel(arg.diff(coordinate) * length / (2 * sp.pi))
                if turns.is_Integer is not True or abs(turns) > 32:
                    raise ValueError("Use periodic affine phases with integer modes, such as 2*pi*x/Lx.")
            return TRIG[node.func.id](arg)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            if isinstance(node.op, ast.Pow) and not (
                isinstance(node.right, ast.Constant) and type(node.right.value) is int
                and 0 <= node.right.value <= 4
            ):
                raise ValueError("Use literal integer powers from 0 through 4.")
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.Div):
                if b.free_symbols or b.is_zero is not False:
                    raise ValueError("Only division by a nonzero constant or box dimension is supported.")
                return a / b
            return a ** b
        raise ValueError("Use only x, y, Lx, Ly, pi, numbers, arithmetic, sin and cos.")

    def visit(node):
        value = build(node)
        if value.is_number and (value.is_real is not True or abs(float(value)) > 1e12):
            raise ValueError("An intermediate constant is outside the verifier's finite numeric range.")
        if any(power.exp.is_Integer is True and abs(power.exp) > 12 for power in value.atoms(sp.Pow)):
            raise ValueError("Combined powers exceed the verifier's expression limit.")
        return value

    result = visit(tree.body)
    if result.is_real is False or result.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        raise ValueError("The initial expression must define a finite real field.")
    return result


@lru_cache(maxsize=24)
def _compile(kind: str, first: str, second: str, length_x: float, length_y: float):
    lx, ly = sp.Rational(str(length_x)), sp.Rational(str(length_y))
    a = _parse_expression(first, lx, ly)
    if kind == "streamfunction":
        u, v = a.diff(Y), -a.diff(X)
    else:
        u, v = a, _parse_expression(second, lx, ly)

    # Each trig atom already has an exact period certificate in both directions.
    # Replacing them with independent symbols exposes any remaining nonperiodic coordinates.
    for expr in (u, v):
        atoms = {atom: sp.Dummy() for atom in expr.atoms(sp.sin, sp.cos)}
        if expr.xreplace(atoms).free_symbols & COORDINATES:
            raise ValueError("Velocity contains a nonperiodic coordinate outside a periodic trig term.")

    if kind == "velocity":
        divergence = u.diff(X) + v.diff(Y)
        if divergence != 0:
            if sp.count_ops(divergence) > 120 or sp.factor_terms(divergence) != 0:
                raise ValueError("Could not establish zero divergence; supply a streamfunction or simplify U0.")
    return sp.lambdify((X, Y), (u, v), modules="numpy")


def compile_initial(initial: InitialCondition, length_x: float, length_y: float):
    if isinstance(initial, StreamFunction):
        return _compile("streamfunction", initial.psi, "", length_x, length_y)
    return _compile("velocity", initial.u, initial.v, length_x, length_y)


def initial_math(initial: InitialCondition, length_x: float, length_y: float) -> list[str]:
    lx, ly = sp.Rational(str(length_x)), sp.Rational(str(length_y))
    dumped = initial.model_dump()
    labels = {"psi": r"\psi_0", "u": "u_0", "v": "v_0"}
    return [f"{labels[name]} = " + sp.latex(_parse_expression(dumped[name], lx, ly))
            for name in labels if name in dumped]


def sample_initial(initial: InitialCondition, length_x: float, length_y: float, centres: np.ndarray):
    field = compile_initial(initial, length_x, length_y)
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        try:
            u, v = field(centres[:, 0], centres[:, 1])
            shape = (len(centres),)
            velocity = np.column_stack((np.broadcast_to(u, shape), np.broadcast_to(v, shape), np.zeros(shape)))
        except (FloatingPointError, OverflowError) as error:
            raise ValueError("Initial velocity evaluation overflowed on the mesh.") from error
    if not np.isfinite(velocity).all():
        raise ValueError("Initial velocity contains non-finite values.")
    return velocity
