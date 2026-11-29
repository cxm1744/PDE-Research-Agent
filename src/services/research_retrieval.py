"""Foundation v10 tutorial recall using only Qwen, FAISS and bundled data."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INDEX_DIR = (Path(__file__).resolve().parents[2] / "database" / "foundation-v10" /
             "faiss" / "Qwen_Qwen3-Embedding-0.6B" / "openfoam_tutorials_structure")


def _tokenize(query: str) -> str:
    # Preserve the preprocessing used to build the bundled index.
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", query.replace("_", " ").replace("\n", " ")).lower()


@lru_cache(maxsize=1)
def _load_index():
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError("Install requirements-research-rag.txt to search OpenFOAM tutorials.") from error

    metadata = json.loads((INDEX_DIR / "research-rows.json").read_text(encoding="utf-8"))
    index_bytes = (INDEX_DIR / "index.faiss").read_bytes()
    if (metadata.get("embedding_model") != MODEL_ID or
            metadata.get("index_sha256") != sha256(index_bytes).hexdigest()):
        raise ValueError("The bundled tutorial index and ordered metadata do not match.")
    index = faiss.deserialize_index(np.frombuffer(index_bytes, dtype=np.uint8))
    rows = metadata["rows"]
    if index.ntotal != len(rows):
        raise ValueError("The bundled tutorial index and metadata have different row counts.")
    return index, rows


@lru_cache(maxsize=1)
def _load_model(path: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("Install requirements-research-rag.txt to compute Qwen query embeddings.") from error
    if path:
        return SentenceTransformer(path, device="cpu", local_files_only=True)
    return SentenceTransformer(MODEL_ID, revision=MODEL_REVISION, device="cpu")


def search_tutorials(query: str, *, topk: int) -> list[dict]:
    """Use the original vector order with plain JSON metadata, without deserializing pickle."""
    index, rows = _load_index()
    if topk <= 0:
        return []
    path = os.getenv("PDE_AGENT_EMBEDDING_MODEL_PATH") or os.getenv("FOAMAGENT_EMBEDDING_MODEL_PATH", "")
    model = _load_model(path)
    vector = np.ascontiguousarray(model.encode([_tokenize(query)]), dtype=np.float32)
    if vector.shape != (1, index.d) or not np.isfinite(vector).all():
        raise ValueError("The Qwen query vector does not match the bundled tutorial index.")
    distances, positions = index.search(vector, min(topk, len(rows)))
    return [dict(rows[int(position)], score=float(distance))
            for position, distance in zip(positions[0], distances[0]) if position >= 0]
