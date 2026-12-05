"""Pin unified intake outcomes independently of Docker, DeepSeek, and solver runtime."""
from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from research_workflow_cli import config_from, scalar_cost, workflow
from services import research_openfoam_library as foam


QUERY = ("请在二维 [0,1.54]×[0,0.96] 求解温度方程 dt(T)=0.029*lap(T)，无源。"
         "左右零法向导数；上下周期。初始 T=0.43*cos(pi*x/Lx)*sin(2*pi*y/Ly)。"
         "26×22 格，dt=0.002，算到0.14秒。")


def ticket(tmp):
    study = tmp / "study"
    job = study / ".workflow" / "test"
    job.mkdir(parents=True)
    (job / "question.txt").write_text(QUERY, encoding="utf-8")
    return job, Namespace(study=study, ticket=job, phase="check", cell_updates=60_000,
                          accept_tutorial=False, strategy="rules", rounds=1)


def test_paraphrase_keeps_the_reuse_key_but_a_new_time_step_does_not():
    equivalent = QUERY.replace("请在", "我想在").replace("求解", "计算").replace("算到", "结束于")
    first, second = config_from(QUERY), config_from(equivalent)
    assert foam._key(first) == foam._key(second)
    revised = config_from(equivalent.replace("dt=0.002", "dt=0.001"))
    assert scalar_cost(revised) == 2 * scalar_cost(first)
    assert foam._key(revised) != foam._key(first)


def test_insufficient_budget_blocks_before_library_or_model(tmp_path, monkeypatch):
    job, args = ticket(tmp_path)
    args.cell_updates = 1000
    monkeypatch.setattr(foam, "lookup", lambda *_: pytest.fail("must not try to reuse a case beyond the budget"))
    with pytest.raises(ValueError, match="budget"):
        workflow(args)
    assert not (job / "workflow.json").exists()


def test_unreviewed_plan_and_modified_ticket_cannot_reach_the_solver(tmp_path, monkeypatch):
    job, args = ticket(tmp_path)
    monkeypatch.setenv("FOAM_TUTORIALS", str(tmp_path))
    monkeypatch.setattr(foam, "lookup", lambda *_: None)
    monkeypatch.setattr(foam, "run_case", lambda *_a, **_k: pytest.fail("unreviewed work reached the solver"))
    assert workflow(args) == 0
    statefile = job / "workflow.json"
    state = json.loads(statefile.read_bytes())
    state["status"] = "review_required"
    statefile.write_text(json.dumps(state), encoding="utf-8")
    args.phase = "apply"
    with pytest.raises(ValueError, match="requires tutorial review"):
        workflow(args)
    args.accept_tutorial = True
    (job / "question.txt").write_text(QUERY+"\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        workflow(args)


def test_unified_plan_is_required_even_when_exact_library_entry_exists(tmp_path, monkeypatch):
    from services import research_case_synthesis as synthesis
    from services import research_hybrid_retrieval
    from unittest.mock import Mock

    job, args = ticket(tmp_path)
    monkeypatch.setenv("FOAM_TUTORIALS", str(tmp_path))
    prior = foam.default_code(config_from(QUERY))
    monkeypatch.setattr(foam, "lookup", Mock(return_value=prior))
    assert workflow(args) == 0
    assert json.loads((job / "workflow.json").read_bytes())["status"] == "needs_design"
    foam.lookup.assert_not_called()
    monkeypatch.setattr(research_hybrid_retrieval, "retrieve", lambda *_a, **_k: {})
    design = Mock(return_value={"usage": {"calls": 1}})
    monkeypatch.setattr(synthesis, "design", design)
    args.phase = "plan"
    assert workflow(args) == 0
    design.assert_called_once_with(QUERY, reference={}, verified_previous=prior)
    state = json.loads((job / "workflow.json").read_bytes())
    assert state["route"] == "synthesized_case" and state["plan"]["usage"]["calls"] == 1


def test_abc_requires_matching_source_conditions_and_counts_all_three_axes():
    from research_workflow_cli import checked_tutorial_spec, estimated_cost
    from services.research_tutorial_plan import TutorialPlan, explicit_abc_input

    question = (Path(__file__).resolve().parents[1] / "examples/research/question_abc_3d.txt").read_text(encoding="utf-8")
    values = explicit_abc_input(question)
    assert values is not None and values.numerics.write_every == 5
    draft = TutorialPlan(route="abc", suggested_solver="icoFoam", search_hint="ABC", abc=values)
    spec = checked_tutorial_spec(draft, question)
    assert spec.ndim == 3 and spec.cell_counts == (16, 16, 16)
    assert estimated_cost(None, spec) == 16**3 * 45
    for changed in (question.replace("nu=0.028", "nu=0.02"),
                    question.replace("每 5 步", "每 3 步"),
                    question.replace("无外力", "有恒定体力")):
        with pytest.raises(ValueError):
            checked_tutorial_spec(draft, changed)
    legacy_format = question.replace("，每 5 步保存", "")
    same = checked_tutorial_spec(draft, legacy_format)
    assert same.ndim == 3
