"""Hybrid rank fusion with explicit compatibility gates for OpenFOAM tutorials."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import re

import numpy as np

from . import research_retrieval as dense

# Numerical templates and directly reviewed adapters are different capabilities.
COMPATIBILITY = {
    "periodic_incompressible": {"icoFoam": "reference_settings"},
    "wall_cavity": {"icoFoam": "reference_settings"},
    "closed_dam": {"interFoam": "closed_dam_only"},
    "heat_diffusion": {"laplacianFoam": "reference_settings"},
    "periodic_scalar": {"scalarTransportFoam": "reference_settings"},
}
ALIASES = {
    "周期": "periodic", "剪切": "shear", "不可压": "incompressible",
    "腔流": "cavity", "封闭溃坝": "closed dam break", "溃坝": "dam break",
    "两相": "multiphase", "对流": "convection", "扩散": "diffusion",
    "热": "heat", "波": "wave", "初值": "initial",
}
TAGS = {"icoFoam": "incompressible laminar velocity pressure", "laplacianFoam": "heat diffusion temperature",
        "interFoam": "multiphase liquid water volume fraction", "scalarTransportFoam": "scalar passive transport"}


def tokens(s: str):
    for word in sorted(ALIASES, key=len, reverse=True):
        s = s.replace(word, " " + ALIASES[word] + " ")
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", dense._tokenize(s))


def bm25(query: str, documents: list[str], *, k: float = 1.2, b: float = .75):
    docs = [Counter(tokens(d)) for d in documents]
    length = [sum(d.values()) for d in docs]
    avg = sum(length) / max(1, len(length))
    keys = set(tokens(query))
    scores = [0.] * len(docs)
    for key in keys:
        df = sum(key in d for d in docs)
        idf = math.log1p((len(docs) - df + .5) / (df + .5))
        for i, row in enumerate(docs):
            if n := row[key]:
                scores[i] += idf * n * (k + 1) / (n + k * (1 - b + b * length[i] / max(avg, 1)))
    return sorted((i for i, score in enumerate(scores) if score > 0), key=lambda i: (-scores[i], i))


def row_text(row):
    return " ".join(str(row[k]) for k in ("case_name", "case_solver", "case_domain", "case_category")) + (
        " " + TAGS.get(row["case_solver"], ""))


@lru_cache(maxsize=4)
def installed(root: Path):
    found = {}
    for path in sorted(root.rglob("controlDict")):
        if path.parent.name != "system" or not path.is_file():
            continue
        case = path.parent.parent
        rel = case.relative_to(root)
        if case.resolve().is_relative_to(root) and (path.parent / "fvSchemes").is_file() and (path.parent / "fvSolution").is_file():
            found.setdefault(case.name, []).append(rel)
    return found


def compatibility(row, profile, paths, *, root=None):
    solver, name = row["case_solver"], row["case_name"]
    present = [p for p in paths.get(name, ()) if solver in p.parts]
    if not present:
        return "unavailable", None
    capability = COMPATIBILITY.get(profile, {}).get(solver)
    if capability is None:
        return "incompatible", None
    if profile == "closed_dam":
        if name != "damBreak":
            return "incompatible", None
        return "adapter_candidate", str(min(present, key=lambda p: ("laminar" not in p.parts, len(p.parts), str(p))))
    if profile in {"periodic_incompressible", "wall_cavity"}:
        if root is not None:
            present = [path for path in present if closed_velocity_template(root / path)]
            if not present:
                return "incompatible", None
        return "reference_settings", str(min(present, key=lambda p: ("RAS" in p.parts or "LES" in p.parts, len(p.parts), str(p))))
    # No reviewed tutorial adapter for the scalar paths.
    return "reference_only", str(present[0])


def closed_velocity_template(case: Path):
    """Templates for closed pressure fields need an in-domain reference.

    This deliberately admits only self-contained icoFoam dictionaries compatible
    with the smallest supported grid; borrowed outlet geometry does not count.
    """
    try:
        system = case / "system"
        solution = (system / "fvSolution").read_text(encoding="ascii")
        schemes = (system / "fvSchemes").read_text(encoding="ascii")
        control = (system / "controlDict").read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return False
    clean = lambda s: re.sub(r"/\*.*?\*/|//[^\n]*", "", s, flags=re.S)
    solution, schemes, control = map(clean, (solution, schemes, control))
    return (not any("#" in text for text in (solution, schemes)) and
            bool(re.search(r"(?m)^\s*application\s+icoFoam\s*;", control)) and
            bool(re.search(r"\bPISO\s*\{[^{}]*\bpRefCell\s+0\s*;", solution, re.S)) and
            bool(re.search(r"div\s*\(\s*phi\s*,\s*U\s*\)", schemes)))


def retrieve(query: str, profile: str, root: Path, *, mode="hybrid", topk=5, library=None):
    """RRF combines text and embedding ranks. Rank never authorizes execution."""
    if mode not in {"dense", "sparse", "hybrid", "hybrid-gated"} or not 1 <= topk <= 20:
        raise ValueError("Unsupported retrieval mode or top-k.")
    index, rows = dense._load_index()
    pool = min(32, len(rows))
    ranks = {}
    qvec = None
    if mode != "sparse" or library is not None:
        qvec = encode([query])[0]
    if mode != "sparse":
        if qvec.shape != (index.d,):
            raise ValueError("Embedding size does not match the tutorial index.")
        _, positions = index.search(np.ascontiguousarray(qvec[None, :]), pool)
        ranks["dense"] = [int(i) for i in positions[0] if i >= 0]
    if mode != "dense":
        ranks["bm25"] = bm25(query, [row_text(row) for row in rows])[:pool]
    ids = sorted(set().union(*map(set, ranks.values())))
    rrf = {i: sum(1 / (60 + r.index(i) + 1) for r in ranks.values() if i in r) for i in ids}
    root = root.resolve()
    paths = installed(root)
    output = []
    for i in ids:
        state, path = compatibility(rows[i], profile, paths, root=root)
        output.append(dict(rows[i], row_id=i, score=rrf[i], applicability=state, native_path=path,
                           ranks={name: rank.index(i) + 1 for name, rank in ranks.items() if i in rank}))
    group = {"adapter_candidate": 0, "reference_settings": 1, "reference_only": 2, "incompatible": 3, "unavailable": 4}
    output.sort(key=lambda r: (group[r["applicability"]] if mode == "hybrid-gated" else 0, -r["score"], r["row_id"]))
    return {"query": query, "profile": profile, "mode": mode, "candidates": output[:topk],
            "verified_case_candidates": library_search(library, query, profile, qvec, topk) if library else [],
            "auto_reuse_requires_exact_configuration": True}


def encode(texts):
    import os

    location = os.getenv("PDE_AGENT_EMBEDDING_MODEL_PATH") or os.getenv("FOAMAGENT_EMBEDDING_MODEL_PATH", "")
    x = np.ascontiguousarray(dense._load_model(location).encode([dense._tokenize(t) for t in texts]), dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid embedding.")
    return x


def library_search(library, query, profile, qvec, topk):
    """Only integrity-verified records are eligible; similar records remain suggestions."""
    import json
    from . import research_openfoam_library as foam

    records = []
    solvers = {"heat_diffusion": "laplacianFoam", "periodic_scalar": "pdeScalarFoam"}
    if profile not in solvers:
        return records
    for path in sorted(library.glob("*/manifest.json")):
        try:
            manifest = json.loads(path.read_bytes())
            cfg = manifest["configuration"]
            if (cfg["solver"] == solvers[profile] and path.parent.name == foam._key(cfg)
                    and foam.lookup(library, cfg) is not None):
                # Search data is derived from the verified case, never generated free text.
                if profile == "heat_diffusion":
                    physical = cfg["problem"]
                    description = "heat diffusion temperature laplacianFoam " + " ".join(physical["boundaries"])
                else:
                    p = cfg["specification"]
                    description = "periodic scalar transport pdeScalarFoam"
                    if p["drift_x"] or p["drift_y"]:
                        description += " advection"
                    if p["diffusivity_x"] or p["diffusivity_y"]:
                        description += " anisotropic diffusion"
                    if p["reaction"]:
                        description += " reaction"
                records.append((path.parent.name, description))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if not records:
        return []
    vectors = verified_vectors(library, profile, records, len(qvec))
    similarity = vectors @ qvec / np.maximum(np.linalg.norm(vectors, axis=1) * np.linalg.norm(qvec), 1e-12)
    order = np.argsort(-similarity, kind="stable")[:topk]
    return [{"key": records[i][0], "description": records[i][1], "similarity": float(similarity[i]),
             "applicability": "verified_candidate_not_exact_match"} for i in order]



def verified_vectors(library, profile, records, width):
    """Refresh the stored verified-case metadata vectors when published entries change."""
    import json
    import os
    from uuid import uuid4

    identity = {"model": dense.MODEL_ID, "revision": dense.MODEL_REVISION,
                "model_path": os.getenv("PDE_AGENT_EMBEDDING_MODEL_PATH") or
                os.getenv("FOAMAGENT_EMBEDDING_MODEL_PATH", ""),
                "records": [list(row) for row in records]}
    tag = {"heat_diffusion": "heat", "periodic_scalar": "periodic-scalar"}[profile]
    cache = library / f".research-{tag}-vectors.json"
    try:
        saved = json.loads(cache.read_bytes())
        vectors = np.ascontiguousarray(saved["vectors"], dtype=np.float32)
        if saved["identity"] == identity and vectors.shape == (len(records), width) and np.isfinite(vectors).all():
            return vectors
    except (OSError, ValueError, TypeError, KeyError):
        pass
    vectors = encode([row[1] for row in records])
    if vectors.shape != (len(records), width):
        raise ValueError("Verified-case vectors do not match the query embedding.")
    temp = library / (".vectors-" + uuid4().hex + ".tmp")
    try:
        with temp.open("x", encoding="utf-8") as stream:
            json.dump({"identity": identity, "vectors": vectors.tolist()}, stream, allow_nan=False)
        temp.replace(cache)
    except OSError:
        # Read-only libraries still support an in-memory search.
        if temp.is_file():
            temp.unlink(missing_ok=True)
    return vectors
