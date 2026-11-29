"""Regressions for standalone lookup and native solver execution."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from services import research_native_runner as runner
from services import research_retrieval as retrieval


def test_runner_requires_native_exit_and_completion(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_PROJECT_VERSION", "10")

    def completed(argv, **kwargs):
        assert argv == ["icoFoam"]
        assert kwargs["cwd"] == tmp_path
        kwargs["stdout"].write(b"Time = 0.02s\n\nEnd\n")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(runner.subprocess, "run", completed)
    errors, proof = runner.run_native_solver(tmp_path, "icoFoam")
    assert not errors
    assert proof["returncode"] == 0 and proof["end_marker"]
    with pytest.raises(FileExistsError):
        runner.run_native_solver(tmp_path, "icoFoam")

    def early_exit(argv, **kwargs):
        kwargs["stdout"].write(b"Time = 0.02s\n")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(runner.subprocess, "run", early_exit)
    errors, proof = runner.run_native_solver(tmp_path, "interFoam")
    assert "without an OpenFOAM End marker" in errors[0]["error_content"]
    assert proof["status"] == "failed"


def test_solver_timeout_saves_log(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_PROJECT_VERSION", "v10")

    def timeout(argv, **kwargs):
        kwargs["stdout"].write(b"Time = 0.01s\n")
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(runner.subprocess, "run", timeout)
    errors, proof = runner.run_native_solver(tmp_path, "interFoam", timeout=1)
    assert errors and proof["timed_out"] and proof["status"] == "failed"
    assert (tmp_path / "log.interFoam").read_bytes() == b"Time = 0.01s\n"


def test_direct_faiss_uses_vector_order_and_original_query_preprocessing(monkeypatch):
    rows = [{"case_name": "one"}, {"case_name": "two"}]

    class Model:
        def encode(self, lines):
            assert lines == ["case solver: ico foam closed dam"]
            return np.array([[1, 3]], dtype=np.float64)

    class Index:
        d = 2

        def search(self, vector, k):
            assert k == 2 and vector.dtype == np.float32
            return np.array([[0.25, 0.5]]), np.array([[1, 0]])

    monkeypatch.setattr(retrieval, "_load_index", lambda: (Index(), rows))
    monkeypatch.setattr(retrieval, "_load_model", lambda _: Model())
    result = retrieval.search_tutorials("case solver: icoFoam\nclosed_dam", topk=3)
    assert [row["case_name"] for row in result] == ["two", "one"]
    assert result[0]["score"] == 0.25
    assert "score" not in rows[1]


def test_bundled_metadata_has_expected_row_count_and_matches_index():
    from hashlib import sha256
    root = retrieval.INDEX_DIR
    metadata = json.loads((root / "research-rows.json").read_bytes())
    assert len(metadata["rows"]) == 248
    assert metadata["index_sha256"] == sha256((root / "index.faiss").read_bytes()).hexdigest()
