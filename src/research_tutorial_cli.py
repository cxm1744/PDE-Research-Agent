"""Draft, review and run a tutorial-assisted Foundation OpenFOAM v10 question."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

from services.research_algorithm_design import propose_algorithm_design
from services.research_flow_source import parse_flow_source
from services.research_history import add_study_arguments, configure_study_archive
from services import research_openfoam_library as native
from services.research_router import _call_json
from services.research_scalar_spec import ScalarPeriodicSpec
from services.research_tutorial_execution import build_spec, execute_verified
from services.research_tutorial_plan import (
    INSTRUCTIONS, TutorialPlan, find_reference, grounding, normalize_explicit_notation,
)
from services.research_vof_box import closed_dam_from_source, run_closed_dam


def text_json(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def closed_dam_plan(plan, reference, question):
    if ((reference.get("solver") or plan.suggested_solver)=="interFoam" and reference.get("status")=="selected" and
            reference.get("case")=="damBreak"):
        return closed_dam_from_source(question)
    return None


def needs_algorithm_fallback(plan, reference, question):
    """根据原题和现有适配能力判断是否走后备求解，而不只看检索是否命中。"""
    if closed_dam_plan(plan,reference,question):
        return False
    if plan.unresolved or plan.route=="reference_only":
        return True
    try:
        parse_flow_source(question)
    except ValueError:
        pass
    else:
        # 这些结构即使找到同名教程，现有适配器也不能保留全部原题条件。
        return True
    try:
        spec,_=build_spec(plan)
    except ValueError:
        return True
    # 周期标量改用 OpenFOAM 的自定义扩展；其他原生流动要求已安装对应教程。
    return isinstance(spec, ScalarPeriodicSpec) or (
        reference.get("status") != "selected" or reference.get("solver") != "icoFoam"
    )


def execute_fallback(text, package, output, library=None):
    """只执行原生 OpenFOAM 方案；旧 Python 计划不能沿用。"""
    if "openfoam_plan" in package:
        plan=package["openfoam_plan"]
        config=native.source_configuration(text)
        if plan["source_sha256"]!=native.digest(text.encode("utf-8")) or plan["target"]!=native.TARGET or (
            plan["configuration"]!=config
        ):
            raise ValueError("OpenFOAM 计划与原题不一致。")
        return native.run_case(text,config,plan["code"],output,library=library,usage=plan["usage"])
    detail=package.get("execution_gate",{}).get("reason") or package.get("algorithm_design",{}).get("reason")
    raise ValueError(detail or "没有通过原题核对的可执行后备算法。")


def automatic_fallback(text, package, output, library=None, *, allow_repair=False):
    attempts=[]
    try:
        try:
            result=execute_fallback(text,package,output,library)
        except native.NativeStageError as error:
            attempts.append({"tool":error.tool,"failure":str(error)})
            # Only adaptive solver schemes can change on retry. A failed mesh or
            # fixed Burgers method must retain its diagnostics, not change physics.
            if not allow_repair or error.tool not in {"icoFoam","laplacianFoam","pdeScalarFoam"}:
                raise
            old=package["openfoam_plan"]
            diagnostic=error.log.read_text(encoding="utf-8",errors="replace")
            try:
                repair=native.make_plan(text,old["configuration"],feedback=diagnostic)
            except native.NativePlanError as invalid:
                attempts[-1]["repair_usage"]=invalid.usage
                raise
            attempts[-1]["repair_usage"]=repair["usage"]
            if repair["code"]["fv_schemes"].strip()==old["code"]["fv_schemes"].strip():
                raise ValueError("复核未提出不同的可执行格式；已保留首次求解日志。") from None
            first=output.with_name(output.name+".attempt-"+uuid4().hex[:8])
            output.rename(first)
            attempts[-1]["saved_first_attempt"]=str(first)
            package=package|{"first_openfoam_plan":old,"openfoam_plan":repair}
            result=execute_fallback(text,package,output,library)
    except (ValueError,TypeError,RuntimeError,KeyError,OSError) as error:
        output.mkdir(parents=True,exist_ok=True)
        outcome={"status":"stopped","reason":str(error)}
        if isinstance(error,native.NativeStageError):
            outcome["stage"]=error.tool
            outcome["log"]=str(error.log)
        elif "execution_gate" in package:
            outcome["stage"]="source_verification"
        code=2
        print(f"自动后备未交付实算结果：{error}")
    else:
        outcome={"status":"delivered","comparison":result.get("comparison")}
        code=0
        print(f"自动后备实算完成：{output/'research_report.pdf'}")
    # 停机和实算都保存规划记录，便于区分失败发生在哪一步。
    (output / "intake_plan.json").write_text(
        text_json(package | {"automatic_outcome": outcome, "attempts":attempts}), encoding="utf-8"
    )
    return code


def route_reference(plan, question, tutorial_root, retrieval):
    if retrieval == "legacy":
        return find_reference(plan, tutorial_root)
    if retrieval != "hybrid":
        raise ValueError("Unsupported retrieval mode.")
    from services.research_hybrid_retrieval import retrieve

    if closed_dam_from_source(question):
        profile, query, required = "closed_dam", "damBreak closed dam multiphase", "adapter_candidate"
    elif plan.route in {"periodic", "abc", "walls"}:
        try:
            spec, _ = build_spec(plan)
        except ValueError:
            return {"status": "no_match", "reason": "No reviewed tutorial adapter for this structured plan."}
        if isinstance(spec, ScalarPeriodicSpec):
            return {"status": "no_match", "reason": "Periodic scalar uses a verified native fallback."}
        profile = "wall_cavity" if plan.route == "walls" else "periodic_incompressible"
        query, required = plan.search_hint, "reference_settings"
        if spec.ndim == 3:
            query += " icoFoam pressure reference closed periodic cavity numerical settings"
    else:
        return {"status": "no_match", "reason": "No reviewed tutorial adapter for this source."}
    evidence = retrieve(query, profile, tutorial_root, mode="hybrid-gated")
    for rank, candidate in enumerate(evidence["candidates"], 1):
        if candidate["applicability"] == required:
            return {"status": "selected", "case": candidate["case_name"], "solver": candidate["case_solver"],
                    "native_path": candidate["native_path"], "rank": rank, "query": query,
                    "relation": required, "retrieval_trace": evidence}
    return {"status": "no_match", "reason": "Hybrid candidates did not pass the compatibility gate.",
            "retrieval_trace": evidence}


def draft_tutorial_plan(question, digest, tutorial_root, *, retrieval="legacy"):
    """模型读题、检索候选，必要时补一个数值方案；此阶段不启动求解器。"""
    reply, usage = _call_json(question, INSTRUCTIONS, TutorialPlan.model_json_schema(), 950)
    normalized, edits = normalize_explicit_notation(json.loads(reply), question)
    plan = TutorialPlan.model_validate(normalized)
    reference = route_reference(plan, question, tutorial_root, retrieval)
    package = {
        "status": "requires_user_review",
        "source_sha256": digest,
        "plan": plan.model_dump(),
        "retrieval_mode": retrieval,
        "reference": reference,
        "source_quotes": grounding(plan, question),
        "source_normalizations": edits,
        "usage": usage,
    }
    try:
        config=native.source_configuration(question)
    except ValueError as error:
        if needs_algorithm_fallback(plan, reference, question):
            package["algorithm_design"]=propose_algorithm_design(question, openfoam=True)
            package["execution_gate"]={"reason":str(error),"stage":"source_verification"}
    else:
        package["openfoam_plan"]=native.make_plan(question,config)
    return package


def run_confirmed_plan(question, raw, digest, plan_path, output, tutorial_root, library):
    """审核凭证必须匹配当前题目；执行时仍检查后端和安装的教程。"""
    approved = json.loads(plan_path.read_text(encoding="utf-8"))
    if approved.get("source_sha256") != digest:
        raise ValueError("The reviewed plan applies to a different input file.")
    if "algorithm_design" in approved:
        raise ValueError("This design is advisory and has no verified execution path.")
    if "generated_algorithm" in approved or "flow_algorithm" in approved:
        raise ValueError("此计划使用旧的 Python 求解路径，请以原题重新生成 OpenFOAM 计划。")
    if "openfoam_plan" in approved:
        return automatic_fallback(question,approved,output,library)

    plan = TutorialPlan.model_validate(approved["plan"])
    reference = route_reference(plan, question, tutorial_root, approved.get("retrieval_mode", "legacy"))
    explicit = closed_dam_plan(plan, reference, question)
    if explicit:
        native = (tutorial_root / reference["native_path"]).resolve()
        if not native.is_relative_to(tutorial_root):
            raise ValueError("Unexpected retrieved path.")
        result = run_closed_dam(output, native, explicit) | {"reference": reference, "source_conditions": explicit}
        (output / "vof_report.json").write_text(text_json(result), encoding="utf-8")
        (output / "question_source.txt").write_bytes(raw)
        return 0

    if plan.unresolved or plan.route == "reference_only":
        raise ValueError("This plan still has unresolved items or lacks a verified executable adapter.")
    evidence = execute_verified(plan, reference, tutorial_root, question, output)
    print(f"Verified tutorial execution: {output / 'tutorial_execution.json'}")
    return 0 if evidence["status"] == "passed" else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--question",type=Path,required=True)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--draft",type=Path,help="Write a tutorial plan and an algorithm fallback if needed")
    modes.add_argument("--algorithm-design",type=Path,help="Ask DeepSeek for a design only; do not retrieve or solve")
    modes.add_argument("--confirmed-plan",type=Path,help="Apply a plan you have reviewed against the original question")
    modes.add_argument("--auto-run",action="store_true",help="Design and run a source-checked fallback if no tutorial fits")
    p.add_argument("--output",type=Path,help="New result directory for an automatic or confirmed run")
    p.add_argument("--case-library",type=Path,help="Persistent verified custom OpenFOAM cases")
    add_study_arguments(p)
    a=p.parse_args()
    try:
        finish = configure_study_archive(a, can_run=bool(a.auto_run or a.confirmed_plan))
        raw=a.question.read_bytes()
        text=raw.decode("utf-8")
        digest=sha256(raw).hexdigest()
        library=a.case_library or (a.study_dir / "openfoam-cases" if a.study_dir else
                                   a.output.parent / "openfoam-cases" if a.output else None)
        if a.algorithm_design:
            if a.output is not None or a.algorithm_design.exists() or a.algorithm_design.is_symlink():
                raise ValueError("Choose a fresh --algorithm-design path and omit --output.")
            design=propose_algorithm_design(text, openfoam=True)
            with a.algorithm_design.open("x",encoding="utf-8") as stream:
                stream.write(text_json({"source_sha256":digest,"algorithm_design":design}))
            print(f"Algorithm design: {design['status']}; {a.algorithm_design}. No solver started.")
            return 0 if design["status"]=="design_only" else 2
        root=Path(os.environ["FOAM_TUTORIALS"]).resolve()
        if a.draft or a.auto_run:
            if a.draft and (a.output is not None or a.draft.exists() or a.draft.is_symlink()):
                raise ValueError("Choose a fresh --draft path, and do not pass --output to draft mode.")
            if a.auto_run and (not a.output or a.output.exists() or a.output.is_symlink()):
                raise ValueError("Choose a fresh --output directory for --auto-run.")
            if a.auto_run:
                try:
                    config=native.source_configuration(text)
                except ValueError:
                    config=None
                if config is not None and (cached:=native.lookup(library,config)) is not None:
                    native.run_case(text,config,cached,a.output,library=library,hit=True)
                    print(f"复用 OpenFOAM 算例完成：{a.output/'research_report.pdf'}")
                    return finish(0)
            package = (draft_tutorial_plan(text, digest, root) if a.retrieval == "legacy" else
                       draft_tutorial_plan(text, digest, root, retrieval=a.retrieval))
            if a.auto_run:
                return finish(automatic_fallback(text,package,a.output,library,allow_repair=True))
            with a.draft.open("x",encoding="utf-8") as stream:
                stream.write(text_json(package))
            print(f"Draft ready for review: {a.draft}. No solver started.")
            return 0
        if not a.output or a.output.exists() or a.output.is_symlink():
            raise ValueError("Choose a fresh --output directory.")
        return finish(run_confirmed_plan(text, raw, digest, a.confirmed_plan, a.output, root, library))
    except (KeyError,TypeError,ValueError,OSError,RuntimeError) as error:
        print(f"Tutorial workflow stopped: {error}")
        return 2


if __name__=="__main__":
    raise SystemExit(main())
