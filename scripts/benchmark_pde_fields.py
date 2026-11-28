"""Run frozen PDE problems, score terminal fields, and audit local tutorials."""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def phase(i, j, box):
    terms = []
    for k, coord, length in ((i, "x", "Lx"), (j, "y", "Ly")):
        if k:
            sign = "-" if k < 0 else "+" if terms else ""
            factor = f"{abs(k)}*" if abs(k) != 1 else ""
            terms.append(f"{sign}{factor}{coord}/{length}")
    symbolic = "2*pi*("+"".join(terms)+")" if terms else "0"
    rates = [Fraction(2*k)/Fraction(str(length)) for k,length in zip((i,j),box)]
    denominator = math.lcm(*(q.denominator for q in rates))
    parts = []
    for q,coord in zip(rates,("x","y")):
        k = int(q*denominator)
        if k:
            sign = "-" if k < 0 else "+" if parts else ""
            parts.append(f"{sign}{abs(k)}*{coord}" if abs(k)!=1 else sign+coord)
    bound = "pi*("+"".join(parts)+")" if parts else "0"
    if denominator != 1:
        bound += f"/{denominator}"
    return min((symbolic,bound),key=lambda text:sum(1 for _ in ast.walk(ast.parse(text,mode="eval"))))


def expression(modes, box, mean=0.):
    parts = [str(mean)] if mean else []
    for i,j,amp,kind in modes:
        sign = "-" if amp < 0 else "+" if parts else ""
        parts.append(f"{sign}{abs(amp)}*{kind}({phase(i,j,box)})")
    return "".join(parts) or "0"


def input_for(case):
    dt = case["t"] / case["steps"]
    if "box" not in case:
        return "--config", {
            "benchmark": case["family"], "length": case["side"], "end_time": case["t"],
            "cells_per_axis": case["n"], "viscosity": case["nu"], "amplitude": case["amp"],
            "delta_t": dt, "write_every": case["steps"] // 5,
        }
    lx, ly = case["box"]
    nx, ny = case["grid"]
    if "psi" in case:
        equations = ["dt(u) + advect(u,u) + grad(p) = nu*lap(u)", "div(u) = 0"]
        params = {"nu": case["nu"]}
        initial = {"kind":"streamfunction", "psi":expression(case["psi"],case["box"])}
    else:
        keys = ["ax", "ay", "kx", "ky", "r"]
        params = {key: value for key, value in zip(keys, case["terms"]) if value}
        ops = dict(zip(keys, ("dx", "dy", "dxx", "dyy", "value")))
        signs = dict(zip(keys, ("-", "-", "+", "+", "+")))
        rhs = "0" + "".join(f" {signs[key]} {key}*{ops[key]}(s)" for key in params)
        equations = ["dt(s) = " + rhs]
        initial = {"kind":"scalar", "value":expression(case["modes"], case["box"], case["mean"])}
    return "--equations-file", {
        "equations": equations, "parameters": params, "initial": initial,
        "dimension": 2, "bounds": [[0,lx],[0,ly]], "boundary":"periodic",
        "final_time":case["t"], "numerics":{"nx":nx,"ny":ny,"dt":dt,"write_every":case["steps"]//5},
    }


def run_agent(directory, case):
    directory.mkdir()
    flag, config = input_for(case)
    source = directory/"input.json"
    save(source, config)
    dest = directory/"run"
    cmd = [sys.executable, str(ROOT/"src/research_cli.py"), flag, str(source), "--output", str(dest)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=220)
    (directory/"stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (directory/"stderr.txt").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise ValueError(f"Agent exit {proc.returncode}; see {directory.name}/stdout.txt and stderr.txt.")
    result = read(dest/"results.json")
    if result["acceptance"]["status"] != "passed" or result["llm"]["calls"] != 0:
        raise ValueError("Output delivery failed or used a generation model.")
    if flag == "--equations-file":
        audit = read(dest/"equation_audit.json")
        if (audit["structure_to_native"]["status"] != "matched"
                or (dest/"equation_submission.json").read_bytes() != source.read_bytes()):
            raise ValueError("The equation or executed configuration did not match the original input.")
    if "terms" in case:
        with np.load(dest/"baseline/fields.npz", allow_pickle=False) as data:
            p = np.column_stack((data["x"].ravel(), data["y"].ravel()))
            field = data["field"][-1].reshape(-1,1)
            time = float(data["time"][-1])
        return p, field, np.full(len(p), math.prod(case["box"])/len(p)), time
    from services.research_case import read_field
    native = dest/"case"
    count = math.prod(case["grid"]) if "grid" in case else case["n"]**(3 if case["family"] == "abc_3d" else 2)
    target = result["acceptance"]["target_directory"]
    return (read_field(native/"0/C",3,count), read_field(native/target/"U",3,count),
            read_field(native/"0/V",1,count)[:,0], float(target))


def relative(field, reference, weights):
    den = float(np.sum(weights[:,None]*reference**2))
    if den <= 1e-24:
        raise ValueError("Relative L2 is undefined for a near-zero reference.")
    error = math.sqrt(float(np.sum(weights[:,None]*(field-reference)**2))/den)
    if not math.isfinite(error):
        raise ValueError("Non-finite field error.")
    return error


def analytical(case, points):
    t = case["t"]
    if "terms" in case:
        lx,ly = case["box"]
        a,b,kx,ky,r = case["terms"]
        out = np.full(len(points),case["mean"]*math.exp(r*t))
        for i,j,amp,kind in case["modes"]:
            px,py = 2*np.pi*i/lx, 2*np.pi*j/ly
            fn = np.sin if kind=="sin" else np.cos
            out += amp*math.exp((r-kx*px**2-ky*py**2)*t)*fn(px*(points[:,0]-a*t)+py*(points[:,1]-b*t))
        return out[:,None]
    k = 2*np.pi/case["side"]
    x,y,z = (k*points).T
    if case["family"] == "taylor_green_2d":
        v = np.column_stack((np.sin(x)*np.cos(y), -np.cos(x)*np.sin(y), np.zeros(len(x))))
        return case["amp"]*math.exp(-2*case["nu"]*k*k*t)*v
    v = np.column_stack((np.sin(z)+np.cos(y), np.sin(x)+np.cos(z), np.sin(y)+np.cos(x)))
    return case["amp"]*math.exp(-case["nu"]*k*k*t)*v


def spectral_reference(case, points, n, steps):
    """Independent 2D Fourier vorticity solver; no OpenFOAM or Agent internals."""
    lx,ly = case["box"]
    mx = np.fft.fftfreq(n)*n
    kx,ky = 2*np.pi*mx/lx, 2*np.pi*mx/ly
    k2 = kx[None,:]**2 + ky[:,None]**2
    inverse = np.divide(1.,k2,out=np.zeros_like(k2),where=(k2>0))
    keep = (np.abs(mx[:,None]) < n/3) & (np.abs(mx[None,:]) < n/3)
    x,y = np.meshgrid(np.arange(n)*lx/n,np.arange(n)*ly/n)
    initial = np.zeros_like(x)
    for i,j,amp,kind in case["psi"]:
        px,py = 2*np.pi*i/lx, 2*np.pi*j/ly
        initial += (px**2+py**2)*amp*(np.sin if kind=="sin" else np.cos)(px*x+py*y)
    omega = np.fft.fft2(initial)*keep
    u_symbol = 1j*ky[:,None]*inverse
    v_symbol = -1j*kx[None,:]*inverse

    def slope(w):
        u = np.fft.ifft2(u_symbol*w).real
        v = np.fft.ifft2(v_symbol*w).real
        wx = np.fft.ifft2(1j*kx[None,:]*w).real
        wy = np.fft.ifft2(1j*ky[:,None]*w).real
        return -case["nu"]*k2*w - keep*np.fft.fft2(u*wx+v*wy)

    dt = case["t"]/steps
    bound = dt*(case["nu"]*float(k2[keep].max())
                + float(np.max(np.abs(np.fft.ifft2(u_symbol*omega).real)))*float(abs(kx).max())
                + float(np.max(np.abs(np.fft.ifft2(v_symbol*omega).real)))*float(abs(ky).max()))
    # Conservative initial bound, based on retained rather than discarded modes.
    if bound > 1.6:
        raise ValueError("Spectral reference requires a smaller time step.")
    for _ in range(steps):
        a = slope(omega)
        b = slope(omega+dt*a/2)
        c = slope(omega+dt*b/2)
        d = slope(omega+dt*c)
        omega += dt*(a+2*b+2*c+d)/6
    xp, xi = np.unique(points[:,0],return_inverse=True)
    yp, yi = np.unique(points[:,1],return_inverse=True)
    ex,ey = np.exp(1j*np.outer(xp,kx)),np.exp(1j*np.outer(yp,ky))
    def evaluate(symbol):
        return ((ey @ (symbol*omega) @ ex.T).real/n**2)[yi,xi]
    return np.column_stack((evaluate(u_symbol),evaluate(v_symbol),np.zeros(len(points))))


def cavity_interpolate(source, velocity, target, n, side):
    dx = side/n
    slots = source[:,:2]/dx-0.5
    cells = np.rint(slots).astype(int)
    if not np.allclose(cells,slots,rtol=0,atol=1e-8) or np.any(cells<0) or np.any(cells>=n):
        raise ValueError("Reference centers do not match the declared uniform cavity grid.")
    ids = cells[:,1]*n+cells[:,0]
    order = np.argsort(ids)
    if not np.array_equal(ids[order],np.arange(n*n)):
        raise ValueError("Missing or duplicate cells in the cavity reference.")
    values = velocity[order].reshape(n,n,3)
    st = target[:,:2]/dx-.5
    if np.any(st < 0) or np.any(st >= n-1):
        raise ValueError("Reference does not cover all target points.")
    ix,iy = np.floor(st).astype(int).T
    wx,wy = (st-np.floor(st)).T[:, :, None]
    return ((1-wy)*((1-wx)*values[iy,ix]+wx*values[iy,ix+1])
            +wy*((1-wx)*values[iy+1,ix]+wx*values[iy+1,ix+1]))


def numerical_reference(directory, case, points, weights):
    if case["family"] == "nonlinear_periodic":
        levels = [(48,400),(72,400),(72,800)]
        approximations = [spectral_reference(case,points,*level) for level in levels]
        method = "independent dealiased Fourier vorticity; evaluated at the submitted cell centers"
    else:
        levels = [(48,2*case["steps"]),(64,2*case["steps"]),(64,4*case["steps"])]
        approximations = []
        for i,(n,steps) in enumerate(levels,1):
            print(f"     reference {i}/3: cavity grid {n}x{n}, steps {steps}",flush=True)
            positions,velocity,_,_ = run_agent(directory/f"reference-{i}",case | {"n":n,"steps":steps})
            approximations.append(cavity_interpolate(positions,velocity,points,n,case["side"]))
        method = "refined OpenFOAM on the same problem; bilinear interpolation to submitted cell centers"
    low,mid,ref = approximations
    return ref, {"method":method,"levels_cells_and_steps":levels,"spatial_gap":relative(low,mid,weights),
                 "temporal_gap":relative(mid,ref,weights),"measurement":"pairwise gaps, not rigorous error bounds"}


def knowledge_inventory():
    from config import Config
    from utils import _ensure_faiss_dbs_loaded

    cfg = Config()
    if cfg.openfoam_target != "foundation-v10" or cfg.embedding_provider != "huggingface":
        raise ValueError("Knowledge inventory expects Foundation v10 and the local Hugging Face embeddings.")
    databases = _ensure_faiss_dbs_loaded(cfg)
    return {name: int(value.index.ntotal) for name,value in sorted(databases.items())}


def main(out, data):
    from services.pde_field_benchmark_report import write_report

    if len(data["gold"]) != 10 or len(data["challenge"]) != 10:
        raise ValueError("The frozen benchmark expects ten problems per track.")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"dataset.json",data)
    rows = []
    count = 0
    for track in ("gold","challenge"):
        limit = data[f"{track}_limit"]
        for case in data[track]:
            count += 1
            print(f"[{count}/20] {track}: {case['id']} {case['family']}",flush=True)
            directory = out/case["id"]
            row = {"id":case["id"],"track":track,"family":case["family"],"limit":limit,
                   "domain_sides":case["box"] if "box" in case else [case["side"]]*(3 if case["family"]=="abc_3d" else 2),
                   "terminal_time":case["t"],"status":"execution_failed"}
            started = perf_counter()
            try:
                points,field,weights,time = run_agent(directory,case)
                if not math.isclose(time,case["t"],rel_tol=0,abs_tol=1e-11):
                    raise ValueError("Saved output is not at the requested terminal time.")
                if track == "gold":
                    reference = analytical(case,points)
                    evidence = {"method":"independent closed-form solution"}
                    trustworthy = True
                else:
                    reference,evidence = numerical_reference(directory,case,points,weights)
                    trustworthy = max(evidence["spatial_gap"],evidence["temporal_gap"]) <= data["challenge_reference_gap_limit"]
                error = relative(field,reference,weights)
                np.savez_compressed(directory/"terminal_comparison.npz",points=points,computed=field,reference=reference,weights=weights)
                row.update(relative_l2=error,reference=evidence,
                           status=("reference_inconclusive" if not trustworthy else "passed" if error<=limit else "failed"))
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
                row["error"] = str(error)
            row["elapsed_seconds"] = round(perf_counter()-started,4)
            rows.append(row)
            save(out/"partial_results.json",rows)
    try:
        inventory = knowledge_inventory()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        inventory = {"error":str(error)}
    results = {"dataset":data["id"],"knowledge_indices":inventory,"design":data,"cases":rows,"generation_model_calls":0}
    save(out/"benchmark_results.json",results)
    write_report(out,results)
    print(f"Finished {len(rows)} attempts: {sum(r['status']=='passed' for r in rows)} passed.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--dataset",type=Path,default=ROOT/"benchmarks/research/pde_fields_v1.json")
    args = parser.parse_args()
    main(args.output.resolve(),read(args.dataset))
