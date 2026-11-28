"""Regrade saved model responses and run manually specified format corrections offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

from benchmark_llm_drafts import ROOT, edits_needed, parse_question, save, score, summarize


def run_one(out, directory, case, draft, row):
    correction = {
        "valid-moving_scalar": {"bounds": [[0, 3], [0, 2]], "boundary": "periodic",
                                "remove_parameters": ["Lx", "Ly"]},
        "valid-viscous_flow": {"bounds": [[0, 2], [0, 1]], "boundary": "periodic",
                              "remove_parameters": ["Lx", "Ly"]},
        "valid-two_axis_diffusion": {"bounds": [[0, 2.5], [0, 1.5]], "boundary": "periodic",
                                    "remove_parameters": ["Lx", "Ly"]},
        "valid-drift_and_reaction": {"bounds": [[0, 1.5], [0, 2.5]], "boundary": "periodic",
                                    "remove_parameters": []},
    }[case["id"]]
    labels = ["bounds","boundary"] + ["parameters."+k for k in correction["remove_parameters"]]
    if sorted(labels) != sorted(row["field_edits_against_gold"]):
        raise ValueError("Manually prescribed corrections do not match this saved response.")
    reviewed = deepcopy(draft)
    reviewed["submission"]["bounds"] = correction["bounds"]
    reviewed["submission"]["boundary"] = correction["boundary"]
    for key in correction["remove_parameters"]:
        del reviewed["submission"]["parameters"][key]
    if edits_needed(case["expected"], reviewed["submission"]):
        raise ValueError("Corrected submission differs from the authored original conditions.")
    name=case["id"]
    question=directory/(name+".txt")
    question.write_bytes(case["question"].encode("utf-8"))
    review=directory/(name+".review.json")
    save(review,reviewed)
    run=directory/name
    cmd=[sys.executable,str(ROOT/"src/research_cli.py"),"--question-file",str(question),
         "--review-plan",str(review),"--accept-review","--output",str(run)]
    actual=subprocess.run(cmd,cwd=ROOT,capture_output=True,encoding="utf-8",timeout=90)
    (directory/(name+".stdout.txt")).write_text(actual.stdout,encoding="utf-8")
    (directory/(name+".stderr.txt")).write_text(actual.stderr,encoding="utf-8")
    evidence={"id":name,"corrected_fields":labels,"review_rounds_in_this_replay":1,"return_code":actual.returncode}
    if not actual.returncode:
        result=json.loads((run/"results.json").read_text(encoding="utf-8"))
        actual_time=result["acceptance"]["latest_saved_time"]
        audit=json.loads((run/"equation_audit.json").read_text(encoding="utf-8"))
        evidence.update(acceptance=result["acceptance"]["status"],actual_time=actual_time,
                        native_match=audit["structure_to_native"]["status"],new_model_calls=result["llm"]["calls"])
        if evidence["acceptance"]!="passed" or evidence["native_match"]!="matched" or evidence["new_model_calls"]!=0:
            raise ValueError("Execution did not pass the expected verification.")
        if abs(actual_time-case["expected"]["final_time"])>1e-12:
            raise ValueError("Incorrect final time after review.")
    return evidence


def main(out):
    dataset=json.loads((out/"dataset.json").read_text(encoding="utf-8"))
    live=json.loads((out/"results.json").read_text(encoding="utf-8"))
    old={row["id"]:row for row in live["cases"]}
    graded, plans = [], []
    directory=out/"review_replay"
    directory.mkdir(exist_ok=False)
    for case in dataset:
        row=old[case["id"]]
        if row["status"]=="scored":
            draft=json.loads((out/(case["id"]+".draft.json")).read_text(encoding="utf-8"))
            row.update(score(case,parse_question(case["question"].encode("utf-8")),draft))
            if case["group"]=="valid":
                plans.append((case,draft,row))
        graded.append(row)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(run_one,out,directory,*item) for item in plans]
        checked=[]
        for i,job in enumerate(tasks,1):
            replay=job.result()
            print(f"[{i}/{len(tasks)}] Reviewed replay: {replay['id']} exit {replay['return_code']}",flush=True)
            checked.append(replay)
    result=summarize(graded,live["suite"],live["elapsed_seconds"])
    result["review_replay"]=checked
    result["review_replay_scope"]="Prescribed manual field fixes on the four captured drafts, then one explicit confirmation per synthetic benchmark question. Not a measured user study."
    save(out/"results_verified.json",result)
    return 0 if len(checked)==4 and all(item["return_code"]==0 for item in checked) else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    sys.exit(main(args.run.resolve()))
