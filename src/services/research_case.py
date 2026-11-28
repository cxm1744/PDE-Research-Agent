"""Validated, deterministic Foundation v10 research benchmarks."""

from __future__ import annotations

import math
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .research_initial import InitialCondition, compile_initial, sample_initial

Benchmark = Literal["taylor_green_2d", "cavity_2d", "abc_3d", "periodic_2d", "wall_box_2d"]
DISPLAY = {
    "taylor_green_2d": "2D decaying Taylor-Green vortex",
    "cavity_2d": "2D lid-driven cavity",
    "abc_3d": "3D decaying ABC Beltrami flow",
    "periodic_2d": "Custom 2D periodic flow",
    "wall_box_2d": "Custom 2D wall-driven flow",
}


class ResearchSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    benchmark: Benchmark
    dimension: Literal[2, 3] | None = None
    equation: Literal["incompressible_navier_stokes"] = "incompressible_navier_stokes"
    end_time: float = Field(ge=1e-8, le=20)
    viscosity: float = Field(default=0.01, ge=1e-8, le=10)
    amplitude: float = Field(default=1.0, ge=1e-6, le=10)
    length: float | None = Field(default=None, ge=1e-3, le=100)
    length_y: float | None = Field(default=None, ge=1e-3, le=100)
    cells_per_axis: int = Field(default=20, ge=6, le=64)
    cells_y: int | None = Field(default=None, ge=6, le=64)
    initial_condition: InitialCondition | None = None
    walls_periodic_x: bool | None = None
    top_speed: float | None = Field(default=None,ge=-10,le=10)
    bottom_speed: float | None = Field(default=None,ge=-10,le=10)
    initial_shear_gradient: float | None = Field(default=None,ge=-10000,le=10000)
    delta_t: float = Field(default=0.005, ge=1e-8, le=0.25)
    write_every: int = Field(default=20, ge=1, le=2000)

    @model_validator(mode="after")
    def check_grid_and_time(self):
        if self.dimension is not None and self.dimension != self.ndim:
            raise ValueError("The requested dimension does not match the benchmark.")
        if self.ndim == 3 and self.cells_per_axis > 32:
            raise ValueError("The first 3D workflow supports at most 32 cells per axis.")
        if self.benchmark == "periodic_2d":
            if self.initial_condition is None or self.length is None or self.length_y is None:
                raise ValueError("Custom periodic runs require length (Lx), length_y (Ly) and initial_condition.")
            if "viscosity" not in self.model_fields_set:
                raise ValueError("Supply viscosity explicitly for a custom periodic run.")
            if self.amplitude != 1.0:
                raise ValueError("Put the initial amplitude in the custom expression, not the amplitude field.")
            compile_initial(self.initial_condition, self.length, self.length_y)
        elif self.benchmark == "wall_box_2d":
            if any(value is None for value in (self.length,self.length_y,self.top_speed,
                                                self.bottom_speed,self.walls_periodic_x)):
                raise ValueError("Wall boxes require side lengths and explicitly verified wall speeds and topology.")
            if self.initial_condition is not None:
                raise ValueError("Wall boxes support rest or the declared linear shear only.")
            if self.initial_shear_gradient is not None and (
                not self.walls_periodic_x or self.bottom_speed!=0 or
                not math.isclose(self.initial_shear_gradient*self.length_y,self.top_speed,abs_tol=1e-12)
            ):
                raise ValueError("The linear initial shear and periodic wall speeds must agree.")
        elif any(value is not None for value in (self.length_y, self.cells_y, self.initial_condition)):
            raise ValueError("length_y, cells_y and initial_condition are reserved for periodic_2d.")
        if self.benchmark != "wall_box_2d" and any(
                value is not None for value in (self.top_speed,self.bottom_speed,self.walls_periodic_x,self.initial_shear_gradient)):
            raise ValueError("Wall controls are reserved for wall_box_2d.")
        ratio = self.end_time / self.delta_t
        if not math.isfinite(ratio) or ratio < 1 or ratio > 4000.0000001:
            raise ValueError("Use between 1 and 4000 time steps.")
        if not math.isclose(ratio, round(ratio), rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError("end_time must be an integer multiple of delta_t.")
        if self.steps // self.output_interval > 120:
            raise ValueError("This run would write too many snapshots; choose a compatible write_every.")
        if self.benchmark != "periodic_2d" and (not math.isfinite(self.nominal_cfl) or self.nominal_cfl > 1):
            raise ValueError("The estimated initial CFL is above 1; reduce delta_t.")
        return self

    @property
    def ndim(self) -> int:
        return 3 if self.benchmark == "abc_3d" else 2

    @property
    def domain_length(self) -> float:
        return self.length if self.length is not None else (0.1 if self.benchmark == "cavity_2d" else 2 * math.pi)

    @property
    def domain_sides(self) -> tuple[float, ...]:
        lx = self.domain_length
        return (lx, self.length_y or lx) if self.ndim == 2 else (lx, lx, lx)

    @property
    def cell_counts(self) -> tuple[int, ...]:
        nx = self.cells_per_axis
        return (nx, self.cells_y or nx) if self.ndim == 2 else (nx, nx, nx)

    @property
    def steps(self) -> int:
        return round(self.end_time / self.delta_t)

    @property
    def output_interval(self) -> int:
        # A divisor of steps guarantees a final write without changing endTime.
        return math.gcd(self.steps, self.write_every)

    @property
    def nominal_cfl(self) -> float:
        if self.benchmark=="wall_box_2d":
            return max(abs(self.top_speed),abs(self.bottom_speed))*self.delta_t*max(
                n/l for n,l in zip(self.cell_counts,self.domain_sides))
        factor = 6 if self.ndim == 3 else 1
        return factor * self.amplitude * self.delta_t * self.cells_per_axis / self.domain_length

    @property
    def has_exact(self) -> bool:
        return self.benchmark in {"taylor_green_2d", "abc_3d"}

    @property
    def periodic(self) -> bool:
        return self.benchmark not in {"cavity_2d","wall_box_2d"}


class ResearchRoute(BaseModel):
    """The model can only select inputs, not commands or an execution plan."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["supported", "needs_information", "unsupported"]
    specification: ResearchSpec | None = None
    message: str = Field(max_length=400)

    @model_validator(mode="after")
    def check_status(self):
        if (self.status == "supported") != (self.specification is not None):
            raise ValueError("Only a supported request can supply a specification.")
        return self


def exact_fields(spec: ResearchSpec, centres: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-unit-density pressure and point values at the cell centres."""
    k = 2 * math.pi / spec.domain_length
    x, y, z = (k * centres).T
    if spec.benchmark == "taylor_green_2d":
        a = spec.amplitude * math.exp(-2 * spec.viscosity * k * k * time)
        u = a * np.column_stack((np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y), np.zeros_like(x)))
        p = (a * a / 4) * (np.cos(2 * x) + np.cos(2 * y))
    elif spec.benchmark == "abc_3d":
        a = spec.amplitude * math.exp(-spec.viscosity * k * k * time)
        u = a * np.column_stack((np.sin(z) + np.cos(y), np.sin(x) + np.cos(z), np.sin(y) + np.cos(x)))
        p = -0.5 * np.sum(u * u, axis=1)
    else:
        raise ValueError("No exact reference is registered for this configuration.")
    return u, p


def exact_energy(spec: ResearchSpec, time: float) -> float:
    k2 = (2 * math.pi / spec.domain_length) ** 2
    if spec.benchmark == "taylor_green_2d":
        return spec.amplitude ** 2 * spec.domain_length ** 2 / 4 * math.exp(-4 * spec.viscosity * k2 * time)
    if spec.benchmark == "abc_3d":
        return 1.5 * spec.amplitude ** 2 * spec.domain_length ** 3 * math.exp(-2 * spec.viscosity * k2 * time)
    raise ValueError("No exact reference is registered for this configuration.")


def _header(name: str, field_class: str = "dictionary") -> str:
    return f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {field_class};\n    object {name};\n}}\n\n"


def _put(case: Path, relative: str, body: str, field_class: str = "dictionary") -> None:
    path = case / relative
    path.write_text(_header(path.name, field_class) + body + "\n", encoding="ascii", newline="\n")


def _patches(spec):
    faces = {
        "xMin": "(0 4 7 3)", "xMax": "(1 2 6 5)",
        "yMin": "(0 1 5 4)", "yMax": "(3 7 6 2)",
        "zMin": "(0 3 2 1)", "zMax": "(4 5 6 7)",
    }
    pairs = {"xMin": "xMax", "xMax": "xMin", "yMin": "yMax", "yMax": "yMin", "zMin": "zMax", "zMax": "zMin"}
    output = []
    for name, face in faces.items():
        if spec.ndim == 2 and name.startswith("z"):
            output.append((name, face, "empty", ""))
        elif spec.periodic or (spec.walls_periodic_x and name.startswith("x")):
            output.append((name, face, "cyclic", f"neighbourPatch {pairs[name]};"))
        else:
            output.append((name, face, "wall", ""))
    return output


def write_fields(case: Path, spec: ResearchSpec, centres: np.ndarray | None = None) -> None:
    if spec.periodic and centres is not None:
        if spec.has_exact:
            u, p = exact_fields(spec, centres, 0.0)
            p_rows = "\n".join(f"{q:.16g}" for q in p)
            p0 = f"nonuniform List<scalar>\n{len(p)}\n(\n{p_rows}\n)"
        else:
            u = sample_initial(spec.initial_condition, *spec.domain_sides, centres)
            widths = np.asarray(spec.domain_sides) / spec.cell_counts
            sampled_cfl = spec.delta_t * np.sum(np.abs(u[:, :2]) / widths, axis=1).max()
            if not np.isfinite(sampled_cfl) or sampled_cfl > 1:
                raise ValueError("The initial mesh-sampled CFL is above 1; reduce delta_t.")
            p0 = "uniform 0"
        u_rows = "\n".join(f"({a:.16g} {b:.16g} {c:.16g})" for a, b, c in u)
        u0 = f"nonuniform List<vector>\n{len(u)}\n(\n{u_rows}\n)"
    else:
        u0, p0 = "uniform (0 0 0)", "uniform 0"
        if centres is not None and spec.initial_shear_gradient is not None:
            u_rows = "\n".join(f"({spec.initial_shear_gradient*y:.16g} 0 0)" for y in centres[:,1])
            u0 = f"nonuniform List<vector>\n{len(centres)}\n(\n{u_rows}\n)"
    u_patches, p_patches = [], []
    for name, _, kind, _ in _patches(spec):
        if kind == "wall":
            speed = spec.amplitude if name == "yMax" else 0.0
            if spec.benchmark == "wall_box_2d":
                speed = {"yMax":spec.top_speed,"yMin":spec.bottom_speed}.get(name,0.)
            ub = f"type fixedValue; value uniform ({speed:.16g} 0 0);"
            pb = "type zeroGradient;"
        else:
            ub = pb = f"type {kind};"
        u_patches.append(f"    {name} {{ {ub} }}")
        p_patches.append(f"    {name} {{ {pb} }}")
    _put(case, "0/U", "dimensions [0 1 -1 0 0 0 0];\ninternalField " + u0 + ";\nboundaryField\n{\n" + "\n".join(u_patches) + "\n}", "volVectorField")
    _put(case, "0/p", "dimensions [0 2 -2 0 0 0 0];\ninternalField " + p0 + ";\nboundaryField\n{\n" + "\n".join(p_patches) + "\n}", "volScalarField")


def create_case(case: Path, spec: ResearchSpec, template: Path | None = None) -> None:
    case.mkdir()
    for directory in ("0", "constant", "system"):
        (case / directory).mkdir()
    lx, ly = spec.domain_sides[:2]
    nx, ny = spec.cell_counts[:2]
    depth = spec.domain_sides[2] if spec.ndim == 3 else 1.0
    nz = spec.cell_counts[2] if spec.ndim == 3 else 1
    vertices = "\n".join(f"    ({x:.16g} {y:.16g} {z:.16g})" for z in (0, depth)
                         for x, y in ((0, 0), (lx, 0), (lx, ly), (0, ly)))
    patches = "\n".join(f"    {name} {{ type {kind}; {other} faces ({face}); }}" for name, face, kind, other in _patches(spec))
    _put(case, "system/blockMeshDict",
         f"convertToMeters 1;\nvertices\n(\n{vertices}\n);\nblocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );\nedges ();\nboundary\n(\n{patches}\n);\nmergePatchPairs ();")
    _put(case, "system/controlDict", f"""application icoFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {spec.end_time:.16g};
deltaT {spec.delta_t:.16g};
writeControl timeStep;
writeInterval {spec.output_interval};
purgeWrite 0;
writeFormat ascii;
writePrecision 12;
writeCompression off;
timeFormat general;
timePrecision 12;
runTimeModifiable false;""")
    _put(case, "system/fvSchemes", """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear orthogonal; }
interpolationSchemes { default linear; }
snGradSchemes { default orthogonal; }""")
    _put(case, "system/fvSolution", """solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-10; relTol 0; }
    pFinal { $p; relTol 0; }
    U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0; }
}
PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }""")
    _put(case, "constant/physicalProperties", f"nu [0 2 -1 0 0 0 0] {spec.viscosity:.16g};")
    write_fields(case, spec)
    if template is not None:
        # These trusted shipped dictionaries set numerical schemes only.
        # Mesh, boundary conditions, transport properties and times are
        # always reconstructed from the verified request.
        for name in ("fvSchemes","fvSolution"):
            shutil.copyfile(template/"system"/name,case/"system"/name)
    (case / "Allrun").write_text("#!/bin/bash\nset -e\nicoFoam > log.icoFoam 2>&1\n", encoding="ascii", newline="\n")


def _field_numbers(body: str, width: int) -> np.ndarray:
    if width == 3:
        blocks = re.findall(r"\(([^()]*)\)", body)
        if re.sub(r"\([^()]*\)", "", body).strip() or any(len(block.split()) != 3 for block in blocks):
            raise ValueError("Malformed vector field.")
        parts = [part for block in blocks for part in block.split()]
    else:
        parts = body.split()
    vals = np.array([float(part) for part in parts], dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Field contains non-finite values.")
    return vals.reshape(-1, width)


def read_field(path: Path, width: int, expected_size: int | None = None) -> np.ndarray:
    if path.is_symlink():
        raise ValueError(f"{path.name}: linked fields are not accepted.")
    text = path.read_text(encoding="ascii")
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    field_class = "volVectorField" if width == 3 else "volScalarField"
    if not re.search(rf"\bFoamFile\s*\{{[^}}]*\bclass\s+{field_class}\s*;", text, re.S):
        raise ValueError(f"{path.name}: expected a native {field_class} header.")
    match = re.search(r"\binternalField\s+uniform\s+([^;]+);", text)
    if match:
        vals = _field_numbers(match.group(1), width)
        if len(vals) != 1 or expected_size is None:
            raise ValueError(f"{path.name}: uniform fields require a known cell count.")
        return np.repeat(vals, expected_size, axis=0)
    kind = "vector" if width == 3 else "scalar"
    match = re.search(rf"\binternalField\s+nonuniform\s+List<{kind}>\s+(\d+)\s+\((.*?)\)\s*;", text, re.S)
    if not match:
        raise ValueError(f"{path.name}: missing ASCII {kind} field.")
    vals = _field_numbers(match.group(2), width)
    declared_count = int(match.group(1))
    if len(vals) != declared_count or (expected_size is not None and len(vals) != expected_size):
        raise ValueError(f"{path.name}: unexpected field length.")
    return vals


def time_directories(case: Path):
    dirs = []
    for path in case.iterdir():
        if path.is_symlink() or not path.is_dir() or not re.fullmatch(r"[0-9.eE+-]+", path.name):
            continue
        try:
            time = float(path.name)
        except ValueError:
            continue
        if math.isfinite(time):
            dirs.append((time, path))
    return sorted(dirs, key=lambda item: (item[0], item[1].name))


def check_delivery(case: Path, target_time: float, count: int, solver_errors: list) -> dict:
    saved = time_directories(case)
    target = next((directory for t, directory in saved if math.isclose(t, target_time, rel_tol=1e-10, abs_tol=0.0)), None)
    log = case / "log.icoFoam"
    times = []
    if log.is_file():
        times = [float(time) for time in re.findall(r"^Time\s*=\s*([0-9.eE+-]+)\s*s?\s*$", log.read_text(errors="replace"), re.M)]
        times = [time for time in times if math.isfinite(time)]
    actual_time = times[-1] if times else None
    evidence = {"status": "passed", "requested_time": target_time, "solver_last_time": actual_time,
                "latest_saved_time": saved[-1][0] if saved else None, "target_directory": target.name if target else None,
                "required_fields": ["U", "p"], "verified_fields": [], "errors": [], "solver_passed": not solver_errors}
    if solver_errors:
        evidence["errors"].append("Solver execution did not pass native OpenFOAM checks; see the attempt logs.")
    if actual_time is None or not math.isclose(actual_time, target_time, rel_tol=1e-10, abs_tol=0.0):
        evidence["errors"].append("The solver log does not show completion at the requested time.")
    if target is None:
        evidence["errors"].append("No output directory matches the requested time.")
    else:
        for field, width in (("U", 3), ("p", 1)):
            try:
                read_field(target / field, width, count)
            except (OSError, ValueError) as error:
                evidence["errors"].append(f"{field}: {error}")
            else:
                evidence["verified_fields"].append(field)
    if evidence["errors"]:
        evidence["status"] = "failed"
    return evidence


def compute_history(case: Path, spec: ResearchSpec, centres: np.ndarray, weights: np.ndarray) -> list[dict]:
    observed = []
    for time, directory in time_directories(case):
        if not (directory / "U").is_file():
            continue
        u = read_field(directory / "U", 3, len(centres))
        norm2 = float(np.dot(weights, np.sum(u * u, axis=1)))
        row = {"time": time, "velocity_l2": math.sqrt(norm2), "energy": 0.5 * norm2,
               "exact_energy": None, "relative_l2_error": None, "relative_fine_grid_difference": None}
        if spec.has_exact:
            ref, _ = exact_fields(spec, centres, time)
            ref2 = float(np.dot(weights, np.sum(ref * ref, axis=1)))
            err2 = float(np.dot(weights, np.sum((u - ref) ** 2, axis=1)))
            row["exact_energy"] = exact_energy(spec, time)
            row["relative_l2_error"] = math.sqrt(err2 / ref2) if ref2 > 1e-30 else None
        observed.append(row)
    return observed


@dataclass
class FineCavityReference:
    run_name: str
    cells_per_axis: int
    values: np.ndarray  # fine-grid velocity restricted to coarse control volumes
    volumes: np.ndarray


def _cavity_cell_ids(centres: np.ndarray, spec: ResearchSpec) -> np.ndarray:
    n = spec.cells_per_axis
    ix, iy = np.floor(centres[:, :2] / spec.domain_length * n).astype(int).T
    if np.any(ix < 0) or np.any(ix >= n) or np.any(iy < 0) or np.any(iy >= n):
        raise ValueError("Reference or working cell centers lie outside the cavity.")
    return ix + n * iy


def load_fine_cavity_reference(root: Path, coarse: ResearchSpec) -> FineCavityReference:
    if coarse.benchmark != "cavity_2d":
        raise ValueError("An explicit fine-grid reference is supported for cavity_2d; the periodic cases use exact references.")
    data = json.loads((root / "results.json").read_text(encoding="utf-8"))
    fine = ResearchSpec.model_validate(data["specification"])
    n, nf = coarse.cells_per_axis, fine.cells_per_axis
    if fine.benchmark != coarse.benchmark or nf <= n or nf % n:
        raise ValueError("The reference must be a finer cavity run with an integer grid refinement ratio.")
    for attr in ("domain_length", "end_time", "delta_t", "viscosity", "amplitude"):
        if not math.isclose(getattr(fine, attr), getattr(coarse, attr), rel_tol=1e-12, abs_tol=0):
            raise ValueError(f"Fine reference must have matching {attr}.")
    if data["acceptance"]["status"] != "passed":
        raise ValueError("The fine reference did not pass delivery verification.")
    case = root / "case"
    delivery = check_delivery(case, coarse.end_time, nf * nf, [])
    if delivery["status"] != "passed":
        raise ValueError("The fine reference no longer has a verified final output.")
    fine_centres = read_field(case / "0" / "C", 3, nf * nf)
    weights = read_field(case / "0" / "V", 1, nf * nf)[:, 0]
    if np.any(weights <= 0):
        raise ValueError("The fine reference has nonpositive cell volumes.")
    velocity = read_field(case / delivery["target_directory"] / "U", 3, nf * nf)
    ids = _cavity_cell_ids(fine_centres, coarse)
    if not np.all(np.bincount(ids, minlength=n*n) == (nf // n)**2):
        raise ValueError("Fine mesh is not a nested uniform refinement of this cavity.")
    volumes = np.bincount(ids, weights=weights, minlength=n*n)
    values = np.column_stack([np.bincount(ids, weights=weights * velocity[:, c], minlength=n*n)
                              for c in range(3)]) / volumes[:, None]
    return FineCavityReference(root.name, nf, values, volumes)


def fine_cavity_difference(ref: FineCavityReference, spec: ResearchSpec, centres: np.ndarray,
                           weights: np.ndarray, velocity: np.ndarray) -> float | None:
    ids = _cavity_cell_ids(centres, spec)
    if len(np.unique(ids)) != spec.cells_per_axis**2 or not np.allclose(weights, ref.volumes[ids], rtol=1e-8, atol=0):
        raise ValueError("Fine reference control volumes do not match this mesh.")
    values = ref.values[ids]
    ref2 = float(np.dot(weights, np.sum(values**2, axis=1)))
    err2 = float(np.dot(weights, np.sum((velocity-values)**2, axis=1)))
    return math.sqrt(err2/ref2) if ref2 > 1e-30 else None
