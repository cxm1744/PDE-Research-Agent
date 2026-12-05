"""Contracts for model-authored diagnostic experiments."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from services import research_native_study as study


def test_two_changes_cannot_be_reported_as_isolated_grid_evidence():
    initial = [{"configuration": {"steps": 24, "grid_factor": 1, "scheme": "Euler"}}]
    plan = study.DiagnosticExperiment(
        action="run", compare_to_round=1, contrast="grid",
        configuration=study.Numerics(steps=48, grid_factor=2, scheme="Euler"),
        evidence="基准已经完成", missing_evidence="空间敏感性", hypothesis="网格变化影响终态",
        interpretation="比较同一终时的场差",
    )
    with pytest.raises(ValueError, match="joint"):
        study.validate_contrast(plan, initial)
    start, changes = study.validate_contrast(plan.model_copy(update={"contrast": "joint"}), initial)
    assert start.steps == 24 and set(changes) == {"grid", "time"}
    with pytest.raises(ValueError, match="实际运行"):
        study.validate_contrast(plan.model_copy(update={"compare_to_round": 2}), initial)


def test_early_stop_delivers_only_an_existing_verified_round(tmp_path, monkeypatch):
    launches = []
    requests = []

    def prepare(_q, _tutorials, folder, *, grid_factor):
        assert grid_factor == 1
        return np.zeros((2, 3)), np.ones(2), "fixed"

    def simulate(_src, signature, dest, _q, steps, _size, *, scheme):
        launches.append((signature, steps, scheme))
        return np.ones((2, 3)), {"steps": steps, "seconds": 0.1}

    monkeypatch.setattr(study, "prepare", prepare)
    monkeypatch.setattr(study, "simulate", simulate)
    monkeypatch.setattr(study, "diagnostics", lambda *_: {"field_rms": 1.7})

    def query(prompt, _instructions, _schema, _tokens):
        requests.append(json.loads(prompt))
        if "eligible_rounds" not in requests[-1]:
            value = {"action": "stop", "evidence": "no further experiment", "remaining_uncertainty": "grid untested"}
        elif len(requests) == 2:
            value = {"status": "recommend", "deliver_round": 2, "evidence_ids": [],
                     "rationale": "not yet computed", "remaining_uncertainty": "grid untested"}
        else:
            value = {"status": "insufficient_evidence", "deliver_round": None, "evidence_ids": [],
                     "rationale": "only the baseline is available", "remaining_uncertainty": "grid untested"}
        return json.dumps(value), {"calls": 1}

    out = tmp_path / "out"
    result = study.run_study("R01", tmp_path, out, rounds=5, cell_update_budget=500, call_model=query)
    assert result["status"] == "complete"
    assert result["selected_round"] is None and len(result["rounds"]) == 1
    assert launches == [("fixed", 24, "Euler")]
    assert len(requests) == 3 and "只能交付" in result["decision_attempts"][1]["error"]
    assert requests[0]["history"][0]["diagnostics"] == {"field_rms": 1.7}
    assert not any("allowed_candidates" in request for request in requests)


def test_model_schema_displays_the_active_solver_limits():
    cavity = study.diagnostic_schema({"solver": "icoFoam"})["$defs"]["Numerics"]["properties"]
    tracer = study.diagnostic_schema({"solver": "scalarTransportFoam"})["$defs"]["Numerics"]["properties"]
    assert cavity["scheme"]["enum"] == ["Euler"]
    assert tracer["grid_factor"]["enum"] == [1]
    assert tracer["scheme"]["enum"] == ["Euler", "backward"]


def test_delivery_pairs_same_step_across_non_adjacent_rounds_and_checks_citations():
    rows = [{"round": i, "configuration": {"steps": steps, "grid_factor": grid, "scheme": "Euler"}}
            for i, (steps, grid) in enumerate(((24, 1), (48, 2), (48, 1)), 1)]
    values = [np.array([[1.0]]), np.array([[1.1]]), np.array([[1.0]])]
    compare = lambda a, _, b, __: float(np.linalg.norm(a-b))
    memo, attempts = {}, []
    pairs = study.historical_pairs(rows, values, compare, memo)
    by_id = {row["id"]: row for row in pairs}
    assert by_id["R1-R2"]["kind"] == "joint"
    assert by_id["R2-R3"]["kind"] == "single_factor" and by_id["R2-R3"]["changed_settings"] == ["grid"]
    assert by_id["R2-R3"]["normalization_round"] == 3

    def query(prompt, *_):
        payload = json.loads(prompt)
        assert payload["eligible_rounds"] == [1, 2, 3]
        ids = ["R2-R3"] if payload["previous_rejected_attempt"] else ["R2-R9"]
        return json.dumps({"status": "recommend", "deliver_round": 2, "evidence_ids": ids,
                           "rationale": "controlled grid comparison", "remaining_uncertainty": "true error unknown"}), {"calls": 1}

    chosen = study.adjudicate_delivery({}, rows, pairs, {"evidence": "stop"}, [1, 2, 3], attempts, query)
    assert chosen["deliver_round"] == 2 and chosen["evidence_ids"] == ["R2-R3"]
    assert len(attempts) == 2 and "证据编号" in attempts[0]["error"] and attempts[1]["accepted"]



def test_repeated_proposal_is_blocked_and_keeps_verified_result_for_delivery(tmp_path, monkeypatch):
    runs, requests = [], []

    def prepare(*_args, **_kwargs):
        return np.zeros((2, 3)), np.ones(2), "fixed"

    def simulate(_source, _signature, _dest, _q, steps, _size, *, scheme):
        runs.append((steps, scheme))
        return np.full((2, 3), 1.0 + steps / 100), {"steps": steps, "seconds": .1}

    monkeypatch.setattr(study, "prepare", prepare)
    monkeypatch.setattr(study, "simulate", simulate)
    monkeypatch.setattr(study, "diagnostics", lambda *_: {"field_rms": 1.5})
    proposed = {"steps": 48, "grid_factor": 1, "scheme": "Euler"}

    def client(prompt, _instructions, schema, _limit):
        data = json.loads(prompt)
        requests.append(data)
        if "eligible_rounds" in data:
            assert data["stop"]["diagnosis_incomplete"]
            assert data["stop"]["failed_round"] == 3
            assert data["eligible_rounds"] == [1, 2]
            return json.dumps({"status": "recommend", "deliver_round": 2, "evidence_ids": ["R1-R2"],
                               "rationale": "已有时间对照", "remaining_uncertainty": "网格尚未测"}), {"calls": 1}
        if data["next_round"] == 3:
            assert proposed in data["attempted_configurations"]
            assert {"const": proposed} in schema["$defs"]["Numerics"]["not"]["anyOf"]
            if data["previous_rejected_attempt"]:
                assert data["previous_rejected_attempt"]["already_accepted_round"] == 2
                assert data["previous_rejected_attempt"]["do_not_resubmit"] is True
        return json.dumps({"action": "run", "compare_to_round": 1, "contrast": "time",
                           "configuration": proposed, "evidence": "基准已完成", "missing_evidence": "时步影响",
                           "hypothesis": "终态对步长敏感", "interpretation": "比较终态"}), {"calls": 1}

    out = tmp_path / "research"
    d = study.run_study("R01", tmp_path, out, rounds=5, cell_update_budget=500, call_model=client)
    assert d["status"] == "incomplete" and d["selected_round"] == 2
    assert d["delivery"]["status"] == "recommend"
    assert [r["round"] for r in d["rounds"]] == [1, 2]
    assert runs == [(24, "Euler"), (48, "Euler")]
    assert len([a for a in d["decision_attempts"] if "禁止重新求解" in a.get("error", "")]) == 2
    assert len(requests) == 4 and "诊断状态：未完成" in (out / "delivery.md").read_text(encoding="utf-8")
