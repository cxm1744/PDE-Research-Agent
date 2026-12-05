"""Acceptance tests for the v2 decision boundary and reusable case contract."""
import json
from pathlib import Path
from unittest.mock import Mock
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from services.research_adaptive_agent import Candidate, ExperimentPlan, ToolRegistry, SolveArgs, candidate, decide
from services.research_case import ResearchSpec
from services.research_case_synthesis import design, execute
from services.research_hybrid_retrieval import bm25, closed_velocity_template, compatibility
from services import research_openfoam_library as foam


def test_model_is_only_allowed_to_break_a_real_tie():
    possible = {"grid": 1, "time": 1}
    for gaps, budget, expected in [
        ({"grid": None, "time": .1}, 1, ("insufficient_independent_probes", "stop", False)),
        ({"grid": .09, "time": .01}, 1, ("one_sensitivity_dominates", "grid", False)),
        ({"grid": .09, "time": .08}, 0, ("deterministic_fallback", "grid", False)),
        ({"grid": .09, "time": .08}, 1, ("comparable_signals_multiple_feasible_actions", "grid", True)),
        ({"grid": .004, "time": .005}, 1, ("tested_sensitivities_below_threshold", "stop", False)),
    ]:
        assert decide(gaps, possible, .01, "model", budget) == expected
    with pytest.raises(ValueError):
        ExperimentPlan.model_validate({"action": "grid", "evidence": ["grid"], "rationale": "test", "viscosity": 3})


def test_registry_and_candidates_cannot_change_physics_or_dispatch_unregistered_actions():
    spec = ResearchSpec(benchmark="taylor_green_2d", end_time=.4, delta_t=.025, viscosity=.8)
    base = Candidate(spec, "Euler")
    later = candidate(base, "time")
    assert later.spec.delta_t == .0125 and later.spec.end_time == .4
    assert later.spec.viscosity == spec.viscosity
    assert later.cost == 2 * base.cost
    events = []
    registry = ToolRegistry(events)
    handler = Mock(return_value=({}, []))
    registry.register("solve", SolveArgs, handler)
    with pytest.raises(ValueError):
        registry.invoke("solve", name="../../other", item=base)
    with pytest.raises(KeyError):
        registry.invoke("shell")
    registry.invoke("solve", name="baseline", item=base)
    assert len(events) == 1 and events[0]["status"] == "passed"
    handler.assert_called_once()


def test_hybrid_compatibility_distinguishes_reference_from_adapter():
    p = Path("incompressible/icoFoam/cavity")
    q = Path("multiphase/interFoam/laminar/damBreak")
    index = {"cavity": [p], "damBreak": [q]}
    cavity = {"case_name": "cavity", "case_solver": "icoFoam"}
    dam = {"case_name": "damBreak", "case_solver": "interFoam"}
    assert compatibility(cavity, "periodic_incompressible", index)[0] == "reference_settings"
    assert compatibility(cavity, "closed_dam", index)[0] == "incompatible"
    assert compatibility(dam, "closed_dam", index) == ("adapter_candidate", str(q))
    assert bm25("封闭溃坝 damBreak", ["periodic cavity", "damBreak multiphase"])[0] == 1



def test_same_solver_without_pressure_reference_cannot_supply_periodic_numerics(tmp_path):
    system = tmp_path / "system"
    system.mkdir()
    (system / "controlDict").write_text("application icoFoam;")
    (system / "fvSchemes").write_text("divSchemes { div(phi,U) Gauss linear; }")
    solution = system / "fvSolution"
    solution.write_text("PISO { nCorrectors 2; // pRefCell 0;\n }")
    assert not closed_velocity_template(tmp_path)
    solution.write_text("PISO { nCorrectors 2; pRefCell 0; pRefValue 0; }")
    assert closed_velocity_template(tmp_path)


def test_complete_case_refuses_tampered_physics_and_source_before_running(tmp_path, monkeypatch):
    question = ("在二维 [0,1.42]×[0,0.94] 跑温度方程 dt(T)=0.031*lap(T)，无源。左右零法向导数；"
                "上下周期。初始 T=0.52*cos(pi*x/Lx)*sin(2*pi*y/Ly)。28×22 格，dt=0.0015，结束于0.12秒。")
    cfg = foam.source_configuration(question)
    response = {"configuration": cfg, "time_scheme": "backward", "convection": "none", "rationale": "test"}
    package = design(question, client=lambda *_: (json.dumps(response), {"calls": 1}))
    runner = Mock()
    monkeypatch.setattr(foam, "run_case", runner)
    with pytest.raises(ValueError, match="exact original question"):
        execute(question + "\n", package, tmp_path / "new", tmp_path / "library")
    package["proposal"]["configuration"]["problem"]["diffusivity"] = .4
    with pytest.raises(ValueError, match="does not preserve"):
        execute(question, package, tmp_path / "new", tmp_path / "library")
    runner.assert_not_called()


def test_model_led_consults_even_with_one_candidate_and_dominant_evidence():
    assert decide({"grid": .2, "time": .00001}, {"grid": 1}, .01, "model-led", 1) == (
        "deepseek_design", "stop", True)
    assert decide({}, {"scheme": 1}, .01, "model-led", 1) == ("deepseek_design", "stop", True)
    assert decide({}, {}, .01, "model-led", 1) == ("no_feasible_action", "stop", False)
