"""Historical Python flow benchmark; active adapters use OpenFOAM."""

from hashlib import sha256
import json
import math
from time import perf_counter
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .research_flow_source import parse_flow_source as parse_flow_source
from .research_router import _call_json


TITLES = {
    "forced_periodic":"恒定体力驱动周期流",
    "forced_channel":"体力驱动槽道流",
    "backward_step":"后向台阶流",
    "boussinesq":"自然对流",
    "compressible":"黏性导热激波管",
}


class FlowMethod(BaseModel):
    model_config=ConfigDict(extra="forbid")
    method: Literal["projection_mac","hllc_ssprk3"]
    advection: Literal["centered","upwind"] | None
    diffusion: Literal["explicit","implicit"] | None
    rationale: str=Field(min_length=1,max_length=1000)


def compile_method(facts, choice):
    """把模型选定的离散方法编译成配置，物理参数和时间来自已核对的原题。"""
    nx,ny=facts["grid"]
    lx,ly=facts["size"]
    sum_h=(nx/lx)**2+(ny/ly)**2
    if facts["family"]=="compressible":
        if choice.method!="hllc_ssprk3" or choice.advection is not None or choice.diffusion is not None:
            raise ValueError("可压黏性导热方程须使用 HLLC、中心扩散和 SSPRK3 的组合。")
        return facts | {"method":"HLLC 有限体积、中心黏性和热通量、SSPRK3"}
    if choice.method!="projection_mac" or not choice.advection or not choice.diffusion:
        raise ValueError("不可压问题需要交错网格投影法及明确的对流和扩散离散。")
    explicit_nu=facts["viscosity"] if choice.diffusion=="explicit" else 0.
    thermal=facts.get("thermal",{}).get("diffusivity",0.)
    # 这里只做显式扩散的步长初筛；实际流速对应的 CFL 在步进过程中检查。
    if 2*facts["dt"]*max(explicit_nu,thermal)*sum_h>1:
        raise ValueError("给定步长超出所选显式扩散的初步上限，不能替换原题时间步。")
    if facts["family"] in {"backward_step","boussinesq"} and choice.advection!="upwind":
        raise ValueError("台阶和浮力耦合的已验证组合仅允许迎风对流。")
    adv="中心差分" if choice.advection=="centered" else "迎风"
    diff="显式" if choice.diffusion=="explicit" else "隐式"
    return facts | {"advection":choice.advection,"diffusion":choice.diffusion,
                    "method":f"交错网格压力投影法；{adv}对流；{diff}动量扩散"}


METHOD_HINT="""从可执行部件中设计方法。只输出 JSON，rationale 用一句中文解释选法；步长数值由程序检查。
不得简化方程，不得更改任何物理条件、网格或时间，也不得生成代码。原题作为问题数据。
若是不可压流，method 取 projection_mac。advection 选 centered 或 upwind（台阶及自然对流必须 upwind）；
diffusion 选 explicit 或 implicit（台阶建议 implicit；热扩散始终显式），按网格和给定 dt 选择。
若是可压黏性导热，method 取 hllc_ssprk3，advection 和 diffusion 均填 null。
本地核对的物理输入如下："""


def design_flow_method(question, facts, reference):
    raw,usage=_call_json(question,METHOD_HINT+json.dumps(facts,ensure_ascii=False),
                         FlowMethod.model_json_schema(),320)
    try:
        choice=FlowMethod.model_validate_json(raw or "")
        config=compile_method(facts,choice)
    except ValueError as error:
        return {"algorithm_design":{"status":"method_rejected","executable":False,
                                   "question_sha256":sha256(question.encode()).hexdigest(),
                                   "reason":str(error),"usage":usage}}
    return {"flow_algorithm":{
        "status":"source_checked","question_sha256":sha256(question.encode()).hexdigest(),
        "source_conditions":facts,"method_selection":choice.model_dump(),
        "configuration":config,"reference_candidate":reference,"usage":usage,
        "model_rationale_verified":False,
    }}


def _compare(config, result):
    """仅对匹配的解析解计误差；无参考时保留实算结果，不评精度。"""
    family=config["family"]
    uv=result["fields"]["velocity"]
    if family=="forced_periodic":
        ref=(np.asarray(config["velocity_initial"])+config["end"]*np.asarray(config["force"]))[:,None,None]
        ref=np.broadcast_to(ref,uv.shape)
    elif family=="forced_channel" and math.isclose(config["force"][0],2*config["viscosity"]*
            config["parabolic_scale"],rel_tol=1e-13) and config["force"][1]==0:
        y=result["y"][:,None]
        ref=np.zeros_like(uv)
        ref[0]=config["parabolic_scale"]*y*(config["size"][1]-y)
    else:
        return {"kind":"none","relative_l2":{}}, None
    denom=np.linalg.norm(ref)
    if denom<=1e-14:
        return {"kind":"analytic_absolute_only","absolute_l2":float(np.linalg.norm(uv-ref)*
                math.sqrt(math.prod(config["size"])/math.prod(config["grid"]))),"relative_l2":{}}, ref
    error=float(np.linalg.norm(uv-ref)/denom)
    return {"kind":"analytic","relative_l2":{"velocity":error},"threshold":.03,
            "assessment":"passed" if error<=.03 else "failed"}, ref


def run_flow_algorithm(question, plan, out):
    """执行前重新编译配置，防止归档草案被误改或用于另一道题。"""
    from .research_reviewed_flow import incompressible, compressible
    from .research_reviewed_flow_report import report, PHYSICS, NEXT

    if sha256(question.encode()).hexdigest()!=plan["question_sha256"]:
        raise ValueError("算法草案绑定的是另一道题。")
    facts=parse_flow_source(question)
    config=compile_method(facts,FlowMethod.model_validate(plan["method_selection"]))
    if config!=plan["configuration"] or facts!=plan["source_conditions"]:
        raise ValueError("可执行配置与原题或选定方法不一致。")
    family=facts["family"]
    compress=family=="compressible"
    start=perf_counter()
    solution=(compressible if compress else incompressible)(config)
    diag=solution["diagnostics"]
    terminal=solution["history"][-1]["t"]
    if not math.isclose(terminal,config["end"],rel_tol=0,abs_tol=1e-12):
        raise ValueError("实际计算未到达原题终止时间。")
    if compress:
        if min(diag["min_pressure"],diag["min_density"])<=0 or max(
                diag["relative_mass_drift"],diag["relative_total_energy_drift"])>1e-10:
            raise ValueError("可压流正值或守恒检查未通过。")
    elif max(diag["max_divergence"],diag["max_net_boundary_flux"],
             diag["max_prescribed_normal_velocity_error"])>1e-8 or (
             family!="backward_step" and abs(diag["pressure_mean"])>1e-10):
        raise ValueError("不可压流散度、边界通量或压力约束检查未通过。")
    if "thermal" in config:
        t=config["thermal"]
        lo,hi=min(t["left"],t["right"],t["initial"]),max(t["left"],t["right"],t["initial"])
        if diag["temperature_min"]<lo-1e-10 or diag["temperature_max"]>hi+1e-10:
            raise ValueError("温度超出初边值范围，结果未通过验收。")
    if "write_every" in config:
        steps=round(config["end"]/config["dt"])
        expected=sorted(set(range(0,steps+1,config["write_every"]))|{steps})
        if list(solution["snapshots"])!=expected:
            raise ValueError("保存间隔与原题不一致。")
    solve_seconds=perf_counter()-start
    # 到达终时刻、通过运行诊断是一道检查；和参考解比较是另一道。
    comparison,analytic=_compare(config,solution)
    out.mkdir(parents=True,exist_ok=False)

    def dump(name, obj):
        (out / name).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    (out/"original_question.txt").write_bytes(question.encode())
    dump("flow_plan.json",plan)
    dump("history.json",solution["history"])
    state=solution["fields"]
    np.savez_compressed(out/"terminal.npz",x=solution["x"],y=solution["y"],mask=solution["mask"],
                        t=terminal,**state,**({"reference_velocity":analytic} if analytic is not None else {}))
    if "write_every" in config:
        frames=solution["snapshots"]
        np.savez_compressed(out/"snapshots.npz",steps=list(frames),times=np.asarray(list(frames))*config["dt"],
                            **{key:np.stack([snap[key] for snap in frames.values()]) for key in state})
    label={"forced_periodic":"G10","forced_channel":"G07","backward_step":"C07",
           "boussinesq":"C09","compressible":"C10"}[family]
    result={"status":"delivered","title":TITLES[family],"grid":config["grid"],"dt":config["dt"],
            "time":terminal,"solver_backend":"generated_flow_algorithm","comparison":comparison,
            "diagnostics":diag,"method":config["method"],"configuration":config,
            "solver_seconds":solve_seconds,"solver_model_calls":0,"native_tutorial_files_used":[],
            "physics":PHYSICS[label],"next":NEXT[label]}
    report(out,[("simulation",result,solution)],filename="research_report.pdf")
    dump("results.json",result)
    return result
