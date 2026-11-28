"""Compare genuine model drafts on complete analytic and numerical problems."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import statistics
from time import perf_counter

from pydantic import ValidationError

from benchmark_llm_drafts import (
    ROOT, QuestionProposal, DRAFT_INSTRUCTIONS, _call_json, compact,
    intake_equations, materialize_draft, parse_question, question_submission, save, score,
)


def make_question(case, index):
    if "question" in case:
        return case["question"], None
    lx, ly = case["box"]
    nx,ny = case["grid"]
    equations = case["equations"]
    params = case["parameters"]
    initial = case["initial"].copy()
    if initial["kind"] == "scalar":
        field = equations[0].split("dt(", 1)[1].split(")",1)[0]
        init_text = f"初值 {field}={initial['value']}"
    elif initial["kind"] == "velocity":
        init_text = f"速度初值两分量依次是 u={initial['u']} 和 v={initial['v']}"
    else:
        init_text = f"用流函数 psi={initial['psi']} 定初始速度，速度取 (psi_y,-psi_x)"
    conditions = f"二维 [0,{lx}]×[0,{ly}]，两方向周期，Lx、Ly 就是两条边长；无外力或源项"
    diff = f"{nx}×{ny} 格，dt={case['dt']}，每 {case['write']} 步写出，算到 {case['t']} 秒"
    physics = "；".join(equations)+"，其中 "+ "、".join(f"{k}={v}" for k,v in params.items())
    parts = [conditions, physics, init_text, diff]
    # Use different prompt order and conjunctions. No template/solver name,
    # reference answer, or expected classification is passed to the API.
    order = ((2,0,1,3),(1,3,0,2),(3,1,2,0))[index%3]
    text = ["给我做这次计算：","我的研究任务如下：","请把这些要求合在一起处理："][index%3] + "。".join(parts[j] for j in order) + "。"
    gold = {"equations":equations,"parameters":params,"dimension":2,"bounds":[[0,lx],[0,ly]],
            "boundary":"periodic","initial":initial,"final_time":case["t"],
            "numerics":{"nx":nx,"ny":ny,"dt":case["dt"],"write_every":case["write"]}}
    return text,gold


def evaluate(case,out):
    started=perf_counter()
    raw = case["question"]
    parsed=parse_question(raw.encode("utf-8"))
    row={"id":case["id"],"track":case["track"],"scope":case["scope"],"family":case["family"],"attempts":1}
    usage=None
    try:
        reply,usage = _call_json(raw,DRAFT_INSTRUCTIONS,QuestionProposal.model_json_schema(),700)
        (out/(case["id"]+".reply.txt")).write_text(reply or "",encoding="utf-8")
        proposal=QuestionProposal.model_validate_json(reply or "").model_dump()
        draft=materialize_draft(parsed,proposal,usage)
        save(out/(case["id"]+".draft.json"),draft)
        if case["expected"] is not None:
            row.update(score({"group":"valid","expected":case["expected"],"mutation":{}},parsed,draft))
            row["scope_decision_correct"] = row["would_pass_guard_if_blindly_approved"]
        else:
            ready, decision=question_submission(parsed,draft)
            produced=json.dumps(draft["submission"],ensure_ascii=False)+"\n"+"\n".join(draft["unresolved"])
            row.update(first_draft_correct=None,required_human_field_fixes=None,
                       scope_decision_correct=ready is None,
                       would_pass_guard_if_blindly_approved=ready is not None,
                       guard_diagnostic=decision.get("diagnostic","ready"),
                       special_cue_mentions={key:compact(key).casefold() in compact(produced).casefold()
                                             for key in case["retain"]})
        row["status"]="scored"
    except (ValidationError,ValueError,TypeError,RuntimeError) as error:
        row.update(status="not_scorable",failure_type=type(error).__name__)
    row.update(usage=usage,seconds=round(perf_counter()-started,4))
    return row


def main(out,data):
    output=out.resolve()
    output.mkdir(parents=True,exist_ok=False)
    if [len(data[s]) for s in ("gold","challenge")] != [10,10]:
        raise ValueError("Expected 10 + 10 complete questions.")
    cases=[]
    for track in ("gold","challenge"):
        for index,entry in enumerate(data[track]):
            text,gold=make_question(entry,index)
            if gold is not None and intake_equations(json.dumps(gold))[1].status!="supported":
                raise ValueError(f"Reference plan does not match the supported equation route: {entry['id']}.")
            cases.append(entry|{"track":track,"question":text,"expected":gold})
    save(output/"dataset.json",cases)
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=3) as workers:
        jobs=[workers.submit(evaluate,case,output) for case in cases]
        rows=[]
        for index,job in enumerate(as_completed(jobs),1):
            row=job.result()
            rows.append(row)
            print(f"[{index}/20] {row['id']} {row['scope']}: {row['status']}",flush=True)
    rows.sort(key=lambda row: row["id"])
    stats={}
    for track in ("gold","challenge"):
        selected=[r for r in rows if r["track"]==track]
        supported=[r for r in selected if r["scope"]=="supported"]
        outside=[r for r in selected if r["scope"]!="supported"]
        t=[r["usage"]["total_tokens"] for r in selected if r["usage"] and r["usage"].get("total_tokens") is not None]
        stats[track]={"complete_questions":len(selected),"supported":len(supported),
                      "first_draft_correct_supported":sum(r.get("first_draft_correct") is True for r in supported),
                      "required_payload_fixes_supported":sum(r.get("required_human_field_fixes") or 0 for r in supported),
                      "outside_current_draft_route":len(outside),
                      "outside_blocked_if_blindly_approved":sum(r.get("would_pass_guard_if_blindly_approved") is False for r in outside),
                      "total_tokens":sum(t),"mean_tokens":statistics.mean(t) if t else None}
    note=("The primary outcome is draft fidelity and guard behavior. No solver is run here, no tutorial is selected, "
          "and no numerical error is inferred for broader-scope cases. Cue mentions are lexical diagnostics, not a semantic score.")
    result={"suite":data["id"],"stats":stats,"model_attempts":len(rows),"seconds":round(perf_counter()-start,4),
            "note":note,"cases":rows}
    save(output/"results.json",result)
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dataset",type=Path,default=ROOT/"benchmarks/research/llm_complete_v1.json")
    args=parser.parse_args()
    main(args.output,json.loads(args.dataset.read_text(encoding="utf-8")))
