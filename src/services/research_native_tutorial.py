"""Source-locked OpenFOAM tutorial tools, independent of benchmark drivers."""
from fractions import Fraction
from hashlib import sha256
import math
import re
import shutil
from time import perf_counter
import numpy as np
from .research_case import _put, read_field, time_directories
from .research_openfoam_library import _process

TUTORIALS = (
    {"id":"R01","name":"启动方腔流","tutorial":"incompressible/icoFoam/cavity/cavity",
     "solver":"icoFoam","field":"U","width":3,"end":"0.072","base_steps":24},
    {"id":"R02","name":"法兰瞬态热扩散","tutorial":"basic/laplacianFoam/flange",
     "solver":"laplacianFoam","field":"T","width":1,"end":"0.12","base_steps":20},
    {"id":"R03","name":"pitzDaily 台阶通道标量输运","tutorial":"basic/scalarTransportFoam/pitzDaily",
     "solver":"scalarTransportFoam","field":"T","width":1,"end":"0.006","base_steps":20},
    {"id":"R04","name":"激波管密度演化","tutorial":"compressible/rhoCentralFoam/shockTube",
     "solver":"rhoCentralFoam","field":"rho","width":1,"end":"0.00012","base_steps":30},
    {"id":"R05","name":"带障碍物的溃坝","tutorial":"multiphase/interFoam/laminar/damBreak/damBreak",
     "solver":"interFoam","field":"U","width":3,"end":"0.036","base_steps":24},
)


def locked_hash(case, *, overrides=None):
    """Check exactly what both revisions share; only the time controls may change."""
    h=sha256()
    overrides = overrides or {}
    for folder in ("0","constant","system"):
        for p in sorted((case/folder).rglob("*")):
            if p.is_file() and p!=case/"system/controlDict":
                name = p.relative_to(case).as_posix()
                h.update(name.encode()+b"\0")
                h.update(sha256(overrides[name] if name in overrides else p.read_bytes()).digest())
    return h.hexdigest()


def write_control(case, q, steps):
    dt=Fraction(q["end"])/steps
    _put(case,"system/controlDict",f"""application {q['solver']};
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {q['end']};
deltaT {float(dt):.16g};
adjustTimeStep no;
maxCo 1;
maxAlphaCo 1;
writeControl timeStep;
writeInterval {steps};
writeFormat ascii;
writePrecision 15;
timeFormat general;
timePrecision 12;
runTimeModifiable false;""")
    return float(dt)


def prepare(q, tutorials, case, *, grid_factor=1):
    source=(tutorials/q["tutorial"]).resolve()
    if not source.is_relative_to(tutorials):
        raise ValueError("教程路径不在 OpenFOAM 安装目录内。")
    case.mkdir()
    for folder in ("0","constant","system"):
        shutil.copytree(source/folder,case/folder)
    for inp in (case/"0").glob("*.orig"):
        shutil.copyfile(inp,inp.with_suffix(""))
    write_control(case,q,q["base_steps"])
    if grid_factor!=1:
        if q["solver"] not in {"icoFoam","rhoCentralFoam","interFoam"}:
            raise ValueError("这个教程的本轮策略不接受改网格。")
        path=case/"system/blockMeshDict"
        raw=path.read_text(encoding="ascii")
        pattern=r"(hex\s*\([^)]*\)\s*\()(\d+)\s+(\d+)\s+(\d+)(\)\s+simpleGrading\s*\(\s*1\s+1\s+1\s*\))"
        def finer(m):
            n=[int(x) for x in m.group(2,3,4)]
            return m[1]+" ".join(str(v*grid_factor if v>1 else v) for v in n)+m[5]
        text,k=re.subn(pattern,finer,raw)
        if k!=len(re.findall(r"\bhex\s*\(",raw)) or k==0:
            raise ValueError("只允许核验过的正交均匀网格块加密。")
        path.write_text(text,encoding="ascii",newline="\n")
    if q["solver"]=="laplacianFoam":
        shutil.copyfile(source/"flange.ans",case/"flange.ans")
        _process(case,["ansysToFoam","flange.ans","-scale","0.001"])
    elif q["solver"]=="scalarTransportFoam":
        _process(case,["blockMesh","-dict",str(tutorials/"resources/blockMesh/pitzDaily")])
    else:
        _process(case,["blockMesh"])
    if q["solver"] in {"rhoCentralFoam","interFoam"}:
        _process(case,["setFields"])
    for fun in ("writeCellCentres","writeCellVolumes"):
        _process(case,["postProcess","-func",fun,"-time","0"])
    points=read_field(case/"0/C",3)
    volumes=read_field(case/"0/V",1,len(points))[:,0]
    if not np.isfinite(volumes).all() or (volumes<=0).any():
        raise ValueError("教程网格未能校验正体积单元。")
    return points,volumes,locked_hash(case)


def simulate(pristine, signature, dest, q, steps, size, *, scheme="Euler"):
    dest.mkdir()
    case=dest/"case"
    case.mkdir()
    for folder in ("0","constant","system"):
        shutil.copytree(pristine/folder,case/folder)
    if locked_hash(case)!=signature:
        raise ValueError("本轮意外修改了教程初边值、网格或离散格式。")
    dt=write_control(case,q,steps)
    if scheme!="Euler":
        if scheme!="backward" or q["solver"] not in {"laplacianFoam","scalarTransportFoam"}:
            raise ValueError("这道题没有核验过该时间离散格式。")
        path=case/"system/fvSchemes"
        text,k=re.subn(r"(\bddtSchemes\s*\{\s*default\s+)Euler(\s*;)",r"\g<1>backward\2",
                       path.read_text(encoding="ascii"),count=1)
        if k!=1:
            raise ValueError("无法确认教程 Euler 时间格式。")
        path.write_text(text,encoding="ascii",newline="\n")
    tick=perf_counter()
    log=_process(case,[q["solver"]],timeout=250)
    text=log.read_text(encoding="utf-8",errors="replace")
    if not re.search(r"(?m)^End\s*$",text):
        raise ValueError("原生求解器没有正常结束。")
    # Do not infer completion from the exit code or a previously used time directory.
    dirs=[p for t,p in time_directories(case) if math.isclose(t,float(q["end"]),rel_tol=0,abs_tol=1e-10)]
    if len(dirs)!=1 or not (dirs[0]/q["field"]).is_file():
        raise ValueError("没有在原题终时刻写出目标场。")
    field=read_field(dirs[0]/q["field"],q["width"],size)
    if not np.isfinite(field).all():
        raise ValueError("原生求解结果出现非有限值。")
    cos=[float(s) for s in re.findall(r"(?m)^.*Courant Number.*?max:\s*([0-9.eE+-]+)",text)]
    meta={"steps":steps,"dt":dt,"end":float(q["end"]),"seconds":round(perf_counter()-tick,3),
          "max_reported_courant":max(cos) if cos else None,
          "fixed_inputs_sha256":signature,"solver":q["solver"],"terminal_field":q["field"],"time_scheme":scheme}
    np.save(dest/"terminal.npy",field,allow_pickle=False)
    return field,meta


def relative(a,b,vol,offset=None):
    target=b if offset is None else b-offset
    norm=float(np.sqrt(np.sum(target**2*vol[:,None])))
    if norm<=1e-14:
        raise ValueError("参考场尺度近零，不能给相对误差。")
    return float(np.sqrt(np.sum((a-b)**2*vol[:,None]))/norm)


def blocks(path):
    txt=re.sub(r"/\*.*?\*/|//[^\n]*","",path.read_text(encoding="ascii"),flags=re.S)
    v=re.search(r"\bvertices\s*\((.*?)\)\s*;",txt,re.S)
    if not v:
        raise ValueError("未识别原始网格顶点。")
    values=np.array([[float(x) for x in s.split()] for s in re.findall(r"\(([^()]*)\)",v[1])])
    factor=re.search(r"\b(?:convertToMeters|scale)\s+([0-9.eE+-]+)\s*;",txt)
    values*=float(factor[1]) if factor else 1.
    result=[]
    for points,n in re.findall(r"\bhex\s*\(([^)]+)\)\s*\(([^)]+)\)",txt):
        corners=values[[int(a) for a in points.split()]]
        result.append((corners.min(axis=0),corners.max(axis=0),np.array([int(a) for a in n.split()])))
    if not result:
        raise ValueError("未识别原始块结构。")
    return result


def indexes(coords, geometry, factor):
    keys=np.full((len(coords),4),-1)
    for i,(lo,hi,original) in enumerate(geometry):
        counts=np.where(original>1,original*factor,original)
        grid=(coords-lo)/(hi-lo)*counts
        inside=np.all((grid>=0)&(grid<counts),axis=1)
        idcs=np.floor(grid[inside]).astype(int)
        if np.any(keys[inside,0]!=-1) or not np.allclose(grid[inside],idcs+.5,rtol=0,atol=1e-6):
            raise ValueError("单元中心无法对应到正交嵌套网格。")
        keys[inside,0]=i
        keys[inside,1:]=idcs
    if np.any(keys<0) or len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError("单元没有唯一的共同网格地址。")
    return keys


def prolongation(coarse,fine,cvol,fvol,geometry,factor,ref_factor):
    kc=indexes(coarse,geometry,factor)
    kf=indexes(fine,geometry,ref_factor)
    if ref_factor%factor:
        raise ValueError("细网格不能按整数倍映射。")
    ratio=ref_factor//factor
    expected=np.array([np.prod(np.where(n>1,ratio,1)) for _,_,n in geometry])
    for i,(_,_,dims) in enumerate(geometry):
        kf[kf[:,0]==i,1:]//=np.where(dims>1,ratio,1)
    by_cell={tuple(item):i for i,item in enumerate(kc)}
    ids=np.array([by_cell[tuple(item)] for item in kf])
    if (not np.array_equal(np.bincount(ids,minlength=len(cvol)),expected[kc[:,0]])
            or not np.allclose(np.bincount(ids,weights=fvol,minlength=len(cvol)),cvol,rtol=5e-8,atol=1e-15)):
        raise ValueError("跨网格映射没有保持原区域体积。")
    return ids
