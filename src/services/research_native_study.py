"""Native tutorial studies with model-designed numerical settings."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from .research_native_tutorial import (
    TUTORIALS, blocks, locked_hash, prepare, prolongation, read_field, relative, simulate, time_directories,
)
from .research_openfoam_library import dump


class Numerics(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    steps: int = Field(ge=1, le=4000)
    grid_factor: int = Field(ge=1, le=2)
    scheme: Literal["Euler", "backward"]


class Proposal(Numerics):
    rationale: str = Field(min_length=1, max_length=2000)


class DiagnosticExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["run"]
    compare_to_round: int = Field(ge=1, le=5)
    contrast: Literal["grid", "time", "scheme", "joint"]
    configuration: Numerics
    evidence: str = Field(min_length=1, max_length=350)
    missing_evidence: str = Field(min_length=1, max_length=250)
    hypothesis: str = Field(min_length=1, max_length=350)
    interpretation: str = Field(min_length=1, max_length=350)


class DiagnosticStop(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action: Literal["stop"]
    evidence: str = Field(min_length=1, max_length=350)
    remaining_uncertainty: str = Field(min_length=1, max_length=350)


class DeliveryDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["recommend", "insufficient_evidence"]
    deliver_round: int | None = Field(ge=1, le=5)
    evidence_ids: list[str] = Field(max_length=5)
    rationale: str = Field(min_length=1, max_length=460)
    remaining_uncertainty: str = Field(min_length=1, max_length=350)


DECISION = TypeAdapter(Annotated[DiagnosticExperiment | DiagnosticStop, Field(discriminator="action")])
KNOBS = {"grid_factor": "grid", "steps": "time", "scheme": "scheme"}


def experiment_changes(config, anchor):
    return {label: {"earlier": getattr(anchor, name), "proposed": getattr(config, name)}
            for name, label in KNOBS.items() if getattr(config, name) != getattr(anchor, name)}


def validate_contrast(plan, history):
    if not 1 <= plan.compare_to_round <= len(history):
        raise ValueError("对照轮次必须是已通过交付检查的实际运行。")
    previous = Numerics.model_validate(history[plan.compare_to_round - 1]["configuration"])
    changes = experiment_changes(plan.configuration, previous)
    if not changes or (plan.contrast == "joint" and len(changes) < 2) or (
        plan.contrast != "joint" and set(changes) != {plan.contrast}
    ):
        raise ValueError(f"对照标签与实际差异不符：{sorted(changes)}；多项变化必须标为 joint。")
    return previous, changes


EVIDENCE_INSTRUCTIONS = (
    "Design a useful numerical diagnostic for the exact unchanged OpenFOAM problem. First explain evidence, "
    "what is missing, a falsifiable hypothesis, and how the result would be interpreted. Write these briefly in Chinese. "
    "Return one JSON object: either run with an actual configuration you choose, or stop with your reason "
    "and remaining uncertainty. Delivery is a separate decision after stopping. An experiment must select its comparison round from the actual history and correctly "
    "label which knob changes: grid, time (steps), scheme or joint when two or more change. Prefer controls that change "
    "only one knob. If repeated time refinement changes the field only slightly, spending another round on time alone "
    "needs a specific justification; consider measuring a different untested effect if supported. A small change under "
    "time refinement does not show that the grid is adequate. Residual/Courant diagnostics and aligned field differences "
    "are not true errors. Do not invent diagnostics or promise a decrease. Respect the capabilities, budget, and any "
    "explicit final step count. Do not repeat already attempted configurations. Stop if no further experiment is "
    "worth the budget; this is a maximum number of rounds, not a quota. No preset action menu is supplied."
)


def capabilities(q):
    return ({"grid_factors": [1, 2] if q["solver"] in {"icoFoam", "rhoCentralFoam", "interFoam"} else [1],
             "time_schemes": ["Euler", "backward"] if q["solver"] in {"laplacianFoam", "scalarTransportFoam"}
             else ["Euler"]})


def diagnostic_schema(q, attempted=()):
    """Publish solver-specific limits without enumerating experiment configurations."""
    schema = DECISION.json_schema()
    numerics = schema["$defs"]["Numerics"]
    fields = numerics["properties"]
    cap = capabilities(q)
    fields["grid_factor"]["enum"] = cap["grid_factors"]
    fields["scheme"]["enum"] = cap["time_schemes"]
    if attempted:
        numerics["not"] = {"anyOf": [{"const": config.model_dump()} for config in attempted]}
    return schema


def validate_proposal(plan, q, previous, seen, number, rounds, final_time_factor, max_steps):
    config = Numerics.model_validate(plan.model_dump(exclude={"rationale"}))
    cap = capabilities(q)
    if config.grid_factor not in cap["grid_factors"] or config.scheme not in cap["time_schemes"]:
        raise ValueError(f"本教程不支持 grid_factor={config.grid_factor}, scheme={config.scheme}；"
                         f"仅接受 grid_factor={cap['grid_factors']}，scheme={cap['time_schemes']}。")
    if config.steps < previous.steps or config.steps > max_steps:
        raise ValueError("步数不能低于当前值或超过请求上限。")
    if config in seen:
        raise ValueError(f"已试过相同设置，禁止重新求解：{config.model_dump_json()}。"
                         "请引用已有对照，选择不同的合法配置，或说明为什么应停止。")
    if final_time_factor is not None and number == rounds and config.steps != q["base_steps"] * final_time_factor:
        raise ValueError("末轮步数未满足用户指定的步长倍率。")
    if final_time_factor is not None and number < rounds and config.steps >= q["base_steps"] * final_time_factor:
        raise ValueError("为末轮保留指定的更细步长；当前轮的步数必须小于末轮。")
    return config


def diagnostics(path, q, field, volumes, meta):
    log = (path / "case" / ("log." + q["solver"])).read_text(encoding="utf-8", errors="replace")
    residuals = {}
    for var, value in re.findall(r"Solving for ([^,]+), Initial residual = ([0-9.eE+-]+)", log):
        try: v = float(value)
        except ValueError: continue
        if math.isfinite(v):
            residuals[var] = v
    return {
        "max_reported_courant": meta["max_reported_courant"], "last_initial_residual": residuals,
        "field_min": float(field.min()), "field_max": float(field.max()),
        "field_rms": float(np.sqrt(np.sum(field**2 * volumes[:, None]) / np.sum(volumes))),
        "solver_seconds": meta["seconds"],
    }


def make_field_comparator(q, mesh):
    """Compare physical fields on the common control volumes. Does not launch tools itself."""
    remap = {}

    def compare(field, config, base_field, base_config):
        factor = max(config.grid_factor, base_config.grid_factor)
        folder, _, volumes, _ = mesh(factor)

        def align(values, grid_factor):
            if grid_factor == factor:
                return values
            key = (grid_factor, factor)
            if key not in remap:
                old, x, v, _ = mesh(grid_factor)
                _, y, w, _ = mesh(factor)
                remap[key] = prolongation(x, y, v, w, blocks(old / "system/blockMeshDict"), grid_factor, factor)
            return values[remap[key]]

        offset = read_field(folder / "0/T", 1, len(volumes)) if q["solver"] == "laplacianFoam" else None
        return relative(align(field, config.grid_factor), align(base_field, base_config.grid_factor), volumes, offset)
    return compare


def historical_pairs(rows, fields, compare, memo):
    """Generate stable IDs for all actual pairs, separating controlled from mixed changes."""
    for i, base in enumerate(rows):
        before = Numerics.model_validate(base["configuration"])
        for j in range(i+1, len(rows)):
            current = rows[j]
            key = f"R{base['round']}-R{current['round']}"
            if key in memo:
                continue
            after = Numerics.model_validate(current["configuration"])
            changes = experiment_changes(after, before)
            pair = {"id": key, "rounds": [base["round"], current["round"]], "changed_settings": list(changes),
                    "kind": "single_factor" if len(changes) == 1 else "joint" if changes else "replicate",
                    "normalization_round": current["round"]}
            try:
                value = compare(fields[i], before, fields[j], after)
                if not math.isfinite(value):
                    raise ValueError("场差不是有限数。")
                pair["relative_field_difference"] = value
            except (OSError, ValueError, KeyError) as error:
                pair["unavailable"] = str(error)
            memo[key] = pair
    return list(memo.values())


def adjudicate_delivery(q, rows, pairs, stop, eligible_rounds, attempts, client):
    """Select from verified records only; the model is never given scoring references."""
    if not eligible_rounds:
        return {"status": "insufficient_evidence", "deliver_round": None, "evidence_ids": [],
                "rationale": "没有符合本次交付约束的已验收轮次；已有结果仍保留为对照。",
                "remaining_uncertainty": "用户指定的计算设置没有在已验收的轮次中实现。"}
    history = [{k: r[k] for k in ("round", "configuration", "diagnostics") if k in r} for r in rows]
    actual = {p["id"]: p for p in pairs if "relative_field_difference" in p}
    instructions = (
        "Recommend which existing accepted OpenFOAM run to deliver, separately from deciding whether to stop. "
        "Pick only from eligible_rounds. The latest diagnostic does not automatically win. Prefer the most defensible "
        "result for the unchanged physical problem: use actual matched contrasts to explain the tradeoff between numerical "
        "sensitivity and stability. Consider earlier runs too. A paired field difference is a sensitivity, not a true "
        "error or convergence proof. Do not assume fine is always better, or claim a lower true error. "
        "Cite actual evidence_ids, including one usable comparison with the selected round. If evidence is genuinely "
        "insufficient return insufficient_evidence and null deliver_round; explain in Chinese. No solver will run in this stage."
    )
    feedback = None
    for retry in range(1, 3):
        payload = {"original_case": q, "stop": stop, "accepted_rounds": history, "comparisons": pairs,
                   "eligible_rounds": eligible_rounds, "previous_rejected_attempt": feedback}
        attempt = {"phase": "delivery", "attempt": retry, "input": payload}
        attempts.append(attempt)
        tick = perf_counter()
        try:
            raw, usage = client(json.dumps(payload, ensure_ascii=False, allow_nan=False), instructions,
                                DeliveryDecision.model_json_schema(), 650)
            attempt.update(response=raw, usage=usage)
            decision = DeliveryDecision.model_validate_json(raw)
            ids = decision.evidence_ids
            if len(set(ids)) != len(ids) or any(key not in actual for key in ids):
                raise ValueError("交付意见引用了重复、不存在或未成功比较的证据编号。")
            if decision.status == "recommend":
                if decision.deliver_round not in eligible_rounds:
                    raise ValueError("只能交付已经通过验收并满足用户约束的轮次。")
                if not any(decision.deliver_round in actual[key]["rounds"] for key in ids):
                    raise ValueError("必须引用至少一组包含交付轮次的已测对照；证据不足时请明确说明。")
            elif decision.deliver_round is not None:
                raise ValueError("证据不足时不能指定主结果。")
            attempt["accepted"] = True
            return decision.model_dump()
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            feedback = str(error)[:500]
            attempt["error"] = feedback
        finally:
            attempt["decision_seconds"] = perf_counter() - tick
    return {"status": "review_needed", "deliver_round": None, "evidence_ids": [],
            "rationale": "模型未能提供可核验的交付建议；全部已验收轮次仍保留。",
            "remaining_uncertainty": feedback}


def write_delivery_report(out, rows, pairs, stop, delivery, archive=None):
    main = delivery["deliver_round"]
    diagnosis = "未完成；主结果仅来自已验收的轮次" if stop.get("diagnosis_incomplete") else "本轮流程已结束"
    lines = ["# 主结果交付与诊断记录", "", f"诊断状态：{diagnosis}。", f"停止原因：{stop['evidence']}",
             f"主结果：{'第 '+str(main)+' 轮' if main is not None else '未指定'}。{delivery['rationale']}",
             f"仍需确认：{delivery['remaining_uncertainty']}", "",
             "以下场差只衡量在共同网格上的数值敏感性，不是真解误差。", "", "## 已验收轮次", ""]
    if archive is not None:
        lines += [f"已有结果来源：{archive}", ""]
    for r in rows:
        config = r["configuration"]
        role = "主结果" if r["round"] == main else "保留对照"
        lines.append(f"- 第 {r['round']} 轮（{role}）：{config['steps']} 步，网格倍率 {config['grid_factor']}，"
                     f"{config['scheme']}；结果目录 {r['path']}。")
    lines += ["", "## 实际比较", ""]
    for p in pairs:
        kind = {"single_factor": "单因素", "joint": "联合调整", "replicate": "相同设置复跑"}[p["kind"]]
        val = f"{p['relative_field_difference']:.4%}" if "relative_field_difference" in p else "不可比较"
        used = "（模型引用）" if p["id"] in delivery["evidence_ids"] else ""
        lines.append(f"- {p['id']} {used}：{kind}，变动项 {', '.join(p['changed_settings']) or '无'}，场差 {val}。")
    (out / "delivery.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def replay_delivery(archive, output, *, allow_earlier_steps=False, client=None):
    """Read saved, terminal-checked fields and replay selection. Never prepare or solve a case."""
    source = archive.resolve()
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError("复核输出必须另存，不能写入原研究目录。")
    saved = json.loads((source / "study.json").read_bytes())
    q = next((x for x in TUTORIALS if x == saved["question"]), None)
    rows = saved["rounds"]
    if q is None or saved["status"] not in {"complete", "incomplete"} or not rows:
        raise ValueError("本入口需要与登记教程匹配且包含已验收轮次的研究记录。")
    if [r["round"] for r in rows] != list(range(1, len(rows)+1)) or len(rows) > 5:
        raise ValueError("历史轮次编号不完整或重复。")
    fields, meshes = [], {}

    def mesh(factor):
        if factor not in meshes:
            folder = (source / f"prepared-g{factor}").resolve()
            if not folder.is_relative_to(source):
                raise ValueError("历史网格超出研究目录。")
            x = read_field(folder / "0/C", 3)
            w = read_field(folder / "0/V", 1, len(x)).ravel()
            if not np.isfinite(x).all() or not np.isfinite(w).all() or np.any(w <= 0):
                raise ValueError("历史网格数据无效。")
            meshes[factor] = (folder, x, w, locked_hash(folder))
        return meshes[factor]

    for row in rows:
        config = Numerics.model_validate(row["configuration"])
        if config.grid_factor not in capabilities(q)["grid_factors"] or config.scheme not in capabilities(q)["time_schemes"]:
            raise ValueError("历史配置超出该方程的执行范围。")
        run = (source / row["path"]).resolve()
        if not run.is_relative_to(source) or run == source:
            raise ValueError("历史轮次路径不在研究目录内。")
        folder, positions, volumes, signature = mesh(config.grid_factor)
        case = run / "case"
        meta = row["solver"]
        expected_time = float(q["end"])
        if (meta["fixed_inputs_sha256"] != signature or meta["solver"] != q["solver"]
                or meta["terminal_field"] != q["field"] or meta["steps"] != config.steps
                or meta["time_scheme"] != config.scheme or meta["end"] != expected_time
                or not math.isclose(meta["dt"], expected_time/config.steps, rel_tol=1e-12)):
            raise ValueError("历史运行记录与配置或原题不一致。")
        schemes = case / "system/fvSchemes"
        if config.scheme == "backward":
            # Verify the only physical-input-tree difference is the supported solver time scheme.
            original = (folder / "system/fvSchemes").read_text(encoding="ascii")
            patched, replacements = re.subn(r"(\bddtSchemes\s*\{\s*default\s+)Euler(\s*;)",
                                            r"\g<1>backward\2", original, count=1)
            if replacements != 1 or schemes.read_text(encoding="ascii") != patched:
                raise ValueError("历史时间格式文件与已核验模板不一致。")
        overrides = {"system/fvSchemes": (folder/"system/fvSchemes").read_bytes()} if config.scheme == "backward" else None
        if locked_hash(case, overrides=overrides) != signature:
            raise ValueError("历史运行原始条件或网格被修改。")
        control = (case/"system/controlDict").read_text(encoding="ascii")
        for name, value in (("endTime", expected_time), ("deltaT", meta["dt"])):
            match = re.search(rf"(?m)^\s*{name}\s+([^;]+);", control)
            if match is None or not math.isclose(float(match[1]), value, rel_tol=1e-12):
                raise ValueError("历史运行的时间控制文件不匹配。")
        log = (case / ("log." + q["solver"])).read_text(encoding="utf-8", errors="replace")
        times = [entry for time,entry in time_directories(case) if math.isclose(time, expected_time, abs_tol=1e-10, rel_tol=0)]
        if len(times) != 1 or not re.search(r"(?m)^End\s*$", log):
            raise ValueError("历史运行缺少成功日志或终时刻场。")
        field = read_field(times[0]/q["field"], q["width"], len(positions))
        archived = np.load(run/"terminal.npy", allow_pickle=False)
        if not np.isfinite(field).all() or not np.array_equal(field, archived):
            raise ValueError("历史终态场与归档不一致。")
        # Re-observe runtime diagnostics from saved artifacts instead of sending the old planner output.
        row["diagnostics"] = diagnostics(run, q, field, volumes, meta)
        fields.append(field)

    pairs = historical_pairs(rows, fields, make_field_comparator(q, mesh), {})
    target = saved.get("final_time_factor")
    eligible = [r["round"] for r in rows if allow_earlier_steps or target is None
                or r["configuration"]["steps"] == q["base_steps"] * target]
    stop = {"action": "stop", "evidence": "复核原有停止节点；本次仅选择主结果，禁止追加求解。",
            "diagnosis_incomplete": saved["status"] == "incomplete"}
    if stop["diagnosis_incomplete"]:
        reason = (saved.get("stop") or {}).get("evidence") or next(
            (a["error"] for a in reversed(saved.get("decision_attempts", [])) if "error" in a), "")
        stop["evidence"] = ("原诊断未完成，仅复核已有合格轮次。原停止原因：" + reason
                            if reason else "原诊断未完成，仅复核已有合格轮次。")
    attempts = []
    if client is None:
        from .research_router import _call_json as client
    output.mkdir(parents=True, exist_ok=False)
    delivery = adjudicate_delivery(q, rows, pairs, stop, eligible, attempts, client)
    result = {"question": q, "status": delivery["status"], "source_archive": str(source), "solver_runs": 0,
              "rounds": rows, "comparisons": pairs, "delivery": delivery, "decision_attempts": attempts,
              "source_study_status": saved["status"], "stop": stop,
              "historical_final_time_factor": target, "allow_earlier_steps": allow_earlier_steps,
              "eligible_rounds": eligible}
    (output / "review.json").write_text(dump(result), encoding="utf-8")
    write_delivery_report(output, rows, pairs, stop, delivery, archive=source)
    return result


def run_study(case_id, tutorial_root, out, *, rounds, cell_update_budget, max_step_factor=10,
              final_time_factor=None, planning="evidence", call_model=None):
    q = next((item for item in TUTORIALS if item["id"] == case_id), None)
    if (q is None or planning not in {"evidence", "config-only"}
            or not 2 <= rounds <= 5 or not 1 <= cell_update_budget <= 100_000_000):
        raise ValueError("无效的教程或运行预算。")
    if not 1 <= max_step_factor <= 20 or (final_time_factor is not None
                                         and not 1 <= final_time_factor <= max_step_factor):
        raise ValueError("无效的时间步长倍率。")
    if call_model is None:
        from .research_router import _call_json as call_model
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    rows, attempts, fields = [], [], []
    meshes, memo, seen = {}, {}, []
    spent = 0
    status, stop, delivery = "incomplete", None, None

    def checkpoint():
        state = {"question": q, "status": status, "planning": planning, "round_limit": rounds,
                 "requested_rounds": rounds, "rounds": rows, "stop": stop,
                 "comparisons": list(memo.values()), "delivery": delivery,
                 "selected_round": (delivery["deliver_round"] if delivery else
                                    rows[-1]["round"] if rows and planning == "config-only" else None),
                 "decision_attempts": attempts, "cell_updates": spent, "cell_update_budget": cell_update_budget,
                 "final_time_factor": final_time_factor, "elapsed_seconds": perf_counter() - started}
        p = out / "study.json"
        temp = out / ".study.tmp"
        temp.write_text(dump(state), encoding="utf-8")
        temp.replace(p)
        return state

    def mesh(factor):
        if factor not in meshes:
            folder = out / f"prepared-g{factor}"
            meshes[factor] = (folder, *prepare(q, tutorial_root, folder, grid_factor=factor))
        return meshes[factor]

    def solve(path, config):
        nonlocal spent
        folder, points, volumes, signature = mesh(config.grid_factor)
        required = len(points) * config.steps
        if required > cell_update_budget - spent:
            raise ValueError("该配置超过剩余计算预算。")
        spent += required
        field, meta = simulate(folder, signature, path, q, config.steps, len(points), scheme=config.scheme)
        return field, meta, diagnostics(path, q, field, volumes, meta)

    step_difference = make_field_comparator(q, mesh)

    def finish(reason):
        nonlocal status, stop, delivery
        stop = reason
        pairs = historical_pairs(rows, fields, step_difference, memo)
        eligible = [r["round"] for r in rows if final_time_factor is None or
                    r["configuration"]["steps"] == q["base_steps"] * final_time_factor]
        delivery = adjudicate_delivery(q, rows, pairs, stop, eligible, attempts, call_model)
        write_delivery_report(out, rows, pairs, stop, delivery)
        status = "incomplete" if stop.get("diagnosis_incomplete") or delivery["status"] == "review_needed" else "complete"
        return checkpoint()

    try:
        config = Numerics(steps=q["base_steps"], grid_factor=1, scheme="Euler")
        field, meta, evidence = solve(out / "round-1", config)
        rows.append({"round": 1, "path": "round-1", "configuration": config.model_dump(), "solver": meta,
                     "diagnostics": evidence})
        fields.append(field)
        seen.append(config)
        checkpoint()
        print(f"[{case_id}] 1/{rounds}: baseline delivered", flush=True)
        for number in range(2, rounds + 1):
            tried = None
            for retry in range(1, 3):
                # Only expose real diagnostics and constraints; no candidate menu or scoring reference.
                # Provide the same measured diagnostic fields in both planners. Avoid resending long model prose.
                history = [{key: row[key] for key in ("round", "configuration", "diagnostics", "comparison") if key in row}
                           for row in rows]
                payload = {"original_case": q, "next_round": number, "requested_rounds": rounds,
                           "history": history, "supported_settings": capabilities(q),
                           "max_steps": q["base_steps"] * max_step_factor,
                           "final_round_required_steps": q["base_steps"] * final_time_factor if final_time_factor else None,
                           "remaining_cell_updates": cell_update_budget - spent,
                           "known_mesh_cell_counts": {k: len(v[1]) for k,v in meshes.items()},
                           "previous_rejected_attempt": tried,
                           "rounds_left_including_next": rounds - number + 1,
                           "attempted_configurations": [x.model_dump() for x in seen],
                           "already_solved": [{"round": r["round"], "configuration": r["configuration"]} for r in rows]}
                if planning == "evidence":
                    payload["verified_comparisons"] = historical_pairs(rows, fields, step_difference, memo)
                prompt = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                instructions = (
                    "Independently design the next OpenFOAM experiment. Output steps (integer for the unchanged end "
                    "time; dt=end/steps), grid_factor, and scheme as a new configuration, plus a brief Chinese rationale. "
                    "Keep the exact PDE, region, initial and boundary data, solver, and end time. Keep steps at least "
                    "as high as the previous accepted round, and below the final required steps until the final round. Respect max_steps, capabilities and the compute budget. "
                    "For the final round honor final_round_required_steps when non-null. The requested number of rounds "
                    "includes the baseline. Prefer changing one lever to gain evidence; if time and space effects are not "
                    "isolated, do not claim either source dominates. Residuals, Courant numbers and adjacent field "
                    "differences are diagnostics, not errors to an exact solution. Do not invent evidence or repeat a setting."
                )
                attempt = {"round": number, "attempt": retry, "input": payload}
                attempts.append(attempt)
                decision_start = perf_counter()
                proposed_config = None
                try:
                    if planning == "evidence":
                        schema = diagnostic_schema(q, seen)
                        bounds = capabilities(q)
                        system = (EVIDENCE_INSTRUCTIONS + f" For this solver the only permitted grid_factor values are "
                                  f"{bounds['grid_factors']} and the only permitted scheme values are "
                                  f"{bounds['time_schemes']}. Do not test an unsupported knob. "
                                  "If an important contrast cannot be run, acknowledge it rather than inventing an option; "
                                  "use a supported contrast or stop. A single comparison cannot demonstrate convergence. "
                                  "A configuration in attempted_configurations is forbidden as a new run, even against "
                                  "another comparison round. Cite existing results without rerunning. Do not repeat "
                                  "the exact configuration in previous_rejected_attempt.")
                    else:
                        schema, system = Proposal.model_json_schema(), instructions
                    raw, usage = call_model(prompt, system, schema, 650)
                    attempt.update(response=raw, usage=usage)
                    if planning == "evidence":
                        plan = DECISION.validate_json(raw)
                        if isinstance(plan, DiagnosticStop):
                            if final_time_factor is not None:
                                raise ValueError("存在显式末轮步长目标，尚不能提前停止。")
                            attempt.update(accepted=True, decision_seconds=perf_counter() - decision_start)
                            print(f"[{case_id}] DeepSeek stopped; reviewing existing rounds for delivery", flush=True)
                            return finish(plan.model_dump())
                        proposed_config = plan.configuration.model_dump()
                        previous, changes = validate_contrast(plan, rows)
                        anchor_number = plan.compare_to_round
                        # Numerical settings remain independently checked before execution.
                        new = validate_proposal(Proposal(**plan.configuration.model_dump(), rationale=plan.hypothesis),
                                                q, previous, seen, number, rounds, final_time_factor,
                                                q["base_steps"] * max_step_factor)
                        idea = plan.model_dump(exclude={"configuration"})
                    else:
                        plan = Proposal.model_validate_json(raw)
                        proposed_config = plan.model_dump(exclude={"rationale"})
                        new = validate_proposal(plan, q, config, seen, number, rounds, final_time_factor,
                                                q["base_steps"] * max_step_factor)
                        previous, changes = config, experiment_changes(new, config)
                        anchor_number, idea = rows[-1]["round"], plan.rationale
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    tried = {"reason": str(exc)[:500]}
                    if proposed_config is not None:
                        tried["configuration"] = proposed_config
                        already = next((r["round"] for r in rows if r["configuration"] == proposed_config), None)
                        if already is not None:
                            tried.update(already_accepted_round=already, do_not_resubmit=True)
                    attempt.update(error=tried["reason"], decision_seconds=perf_counter() - decision_start)
                    checkpoint()
                    continue
                attempt["decision_seconds"] = perf_counter() - decision_start
                path = out / f"round-{number}-attempt-{retry}"
                try:
                    v, meta, evidence = solve(path, new)
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    tried = {"configuration": new.model_dump(), "reason": str(exc)[:500]}
                    attempt.update(error=tried["reason"], failed_path=path.name)
                    seen.append(new)
                    checkpoint()
                    continue
                comparison = {"against_round": anchor_number, "changed_settings": changes,
                              "kind": "single_factor" if len(changes) == 1 else "joint"}
                try:
                    difference = step_difference(v, new, fields[anchor_number - 1], previous)
                    comparison["relative_field_difference"] = difference
                    if anchor_number == rows[-1]["round"]:
                        evidence["adjacent_field_difference"] = difference
                except ValueError as exc:
                    comparison["unavailable"] = str(exc)
                rows.append({"round": number, "path": path.name, "parent": rows[-1]["round"],
                             "configuration": new.model_dump(), "solver": meta, "diagnostics": evidence,
                             "comparison": comparison, "idea": idea})
                fields.append(v)
                field, config = v, new
                seen.append(config)
                attempt["accepted"] = True
                checkpoint()
                print(f"[{case_id}] {number}/{rounds}: {new.model_dump_json()}", flush=True)
                break
            else:
                if planning == "evidence":
                    reason = (tried or {}).get("reason", "两次计划或求解尝试均未通过。")
                    print(f"[{case_id}] {number}/{rounds}: continuation incomplete; reviewing existing rounds", flush=True)
                    return finish({"action": "stop", "diagnosis_incomplete": True,
                                   "reason_code": "continuation_attempts_exhausted", "failed_round": number,
                                   "evidence": f"第 {number} 轮重试后仍未通过：{reason} 已保留之前通过验收的轮次。"})
                return checkpoint()
        if planning == "evidence":
            return finish({"action": "stop", "evidence": "已达到请求的轮次上限。"})
        status = "complete"
        return checkpoint()
    except (OSError, RuntimeError, ValueError) as exc:
        attempts.append({"stage": "execution", "error": str(exc)})
        return checkpoint()
