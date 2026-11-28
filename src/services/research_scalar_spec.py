"""A capability contract and independent periodic Fourier reference."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
import sympy as sp

from .research_initial import X, Y, _parse_expression


class ScalarInitial(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["scalar"]
    value: str = Field(min_length=1, max_length=220)


class ScalarPeriodicSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    backend: Literal["openfoam_periodic_scalar", "periodic_scalar_fd"] = "openfoam_periodic_scalar"
    field: str
    length_x: float = Field(ge=1e-3, le=100)
    length_y: float = Field(ge=1e-3, le=100)
    nx: int = Field(ge=6, le=64)
    ny: int = Field(ge=6, le=64)
    drift_x: float = Field(ge=-100, le=100)
    drift_y: float = Field(ge=-100, le=100)
    diffusivity: float = Field(ge=0, le=10)
    diffusivity_x: float | None = Field(default=None, ge=0, le=10)
    diffusivity_y: float | None = Field(default=None, ge=0, le=10)
    reaction: float = Field(ge=-100, le=100)
    initial: ScalarInitial
    end_time: float = Field(ge=1e-8, le=20)
    delta_t: float = Field(ge=1e-8, le=.25)
    write_every: int = Field(ge=1, le=2000)

    @property
    def dx(self):
        return self.length_x / self.nx

    @property
    def dy(self):
        return self.length_y / self.ny

    @property
    def steps(self):
        return round(self.end_time / self.delta_t)

    @property
    def output_interval(self):
        return math.gcd(self.steps, self.write_every)

    @property
    def diffusion_axes(self) -> tuple[float, float]:
        if self.diffusivity_x is None or self.diffusivity_y is None:
            return self.diffusivity, self.diffusivity
        return self.diffusivity_x, self.diffusivity_y

    @model_validator(mode="after")
    def bounded_controls(self):
        axes_given = (self.diffusivity_x is not None, self.diffusivity_y is not None)
        if axes_given[0] != axes_given[1] or (all(axes_given) and self.diffusivity != 0):
            raise ValueError("Set a single isotropic diffusivity or two effective directional values.")
        quotient = self.end_time / self.delta_t
        if not 1 <= self.steps <= 4000 or not math.isclose(quotient, self.steps, rel_tol=1e-12):
            raise ValueError("Use at most 4000 equal steps ending exactly at final_time.")
        if self.steps // self.output_interval > 120:
            raise ValueError("Use at most 120 saved time intervals.")
        diff_x, diff_y = self.diffusion_axes
        bound = self.delta_t * (abs(self.drift_x) / self.dx + abs(self.drift_y) / self.dy
                               + 4 * (diff_x * self.dx**-2 + diff_y * self.dy**-2) + abs(self.reaction))
        if bound > 1:
            raise ValueError("Reduce dt to meet the scalar backend's conservative RK4 step bound.")
        if abs(self.reaction) * self.end_time > 20:
            raise ValueError("The reaction and terminal time exceed the supported exponential range.")
        _, coefficients = scalar_reference(self.initial.value, self.length_x, self.length_y)
        if any(2 * abs(kx) >= self.nx or 2 * abs(ky) >= self.ny for kx, ky in coefficients):
            raise ValueError("The grid does not resolve all declared initial Fourier modes.")
        return self


@lru_cache(maxsize=24)
def scalar_reference(expression: str, length_x: float, length_y: float):
    """Compile direct evaluation and independent analytic Fourier coefficients."""
    lx, ly = sp.Rational(str(length_x)), sp.Rational(str(length_y))
    initial = _parse_expression(expression, lx, ly)

    def plus(a, b):
        merged = a.copy()
        for key, value in b.items():
            merged[key] = merged.get(key, 0j) + value
        return {k: v for k, v in merged.items() if v != 0}

    def times(a, b):
        if len(a) * len(b) > 50000:
            raise ValueError("Initial Fourier expansion exceeds the supported size.")
        merged = {}
        for (ax, ay), av in a.items():
            for (bx, by), bv in b.items():
                key = (ax + bx, ay + by)
                merged[key] = merged.get(key, 0j) + av * bv
        if len(merged) > 1200:
            raise ValueError("Initial Fourier expansion has too many modes.")
        return {k: v for k, v in merged.items() if v != 0}

    def expand(node):
        if not node.free_symbols:
            return {(0, 0): complex(float(node))}
        if node.func in (sp.sin, sp.cos):
            phase = node.args[0]
            kx = int(sp.cancel(phase.diff(X) * lx / (2 * sp.pi)))
            ky = int(sp.cancel(phase.diff(Y) * ly / (2 * sp.pi)))
            shift = np.exp(1j * float(phase.subs({X: 0, Y: 0})))
            sign = .5 if node.func == sp.cos else -.5j
            if kx == ky == 0:
                return {(0, 0): complex(float(node.subs({X: 0, Y: 0})))}
            return {(kx, ky): sign * shift, (-kx, -ky): (sign * shift).conjugate()}
        if node.is_Add:
            result = {}
            for arg in node.args:
                result = plus(result, expand(arg))
            return result
        if node.is_Mul:
            result = {(0, 0): 1+0j}
            for arg in node.args:
                result = times(result, expand(arg))
            return result
        if node.is_Pow and node.exp.is_Integer is True and 0 <= node.exp <= 12:
            part = expand(node.base)
            out = {(0, 0): 1+0j}
            for _ in range(int(node.exp)):
                out = times(out, part)
            return out
        raise ValueError("Scalar initial data must be a finite periodic Fourier expression.")

    modes = expand(initial)
    if not all(np.isfinite(value) for value in modes.values()) or sum(map(abs, modes.values())) > 1e10:
        raise ValueError("Initial Fourier coefficients are outside the supported magnitude.")
    return sp.lambdify((X, Y), initial, modules="numpy"), modes


def cell_centres(spec: ScalarPeriodicSpec):
    return np.meshgrid((np.arange(spec.nx) + .5) * spec.dx, (np.arange(spec.ny) + .5) * spec.dy)


def initial_values(spec: ScalarPeriodicSpec, x, y):
    fn, _ = scalar_reference(spec.initial.value, spec.length_x, spec.length_y)
    return np.broadcast_to(np.asarray(fn(x, y), dtype=float), x.shape).copy()


def exact_scalar(spec: ScalarPeriodicSpec, x, y, time):
    _, modes = scalar_reference(spec.initial.value, spec.length_x, spec.length_y)
    total = np.zeros(x.shape, dtype=complex)
    diff_x, diff_y = spec.diffusion_axes
    for (mode_x, mode_y), amplitude in modes.items():
        kx = 2 * math.pi * mode_x / spec.length_x
        ky = 2 * math.pi * mode_y / spec.length_y
        rate = spec.reaction - diff_x*kx*kx - diff_y*ky*ky - 1j * (spec.drift_x*kx + spec.drift_y*ky)
        total += amplitude * np.exp(rate * time + 1j * (kx*x + ky*y))
    return total.real
