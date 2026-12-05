"""Generate a complete declarative native case, then verify and materialize it offline."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import research_openfoam_library as foam


class CompleteCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    configuration: dict
    time_scheme: Literal["Euler", "backward"]
    convection: Literal["none", "Gauss upwind", "Gauss linear"]
    rationale: str = Field(min_length=1, max_length=500)


def _compile(config, plan: CompleteCase):
    # Canonical JSON comparison distinguishes booleans from numbers and blocks extra fields.
    if foam.dump(config) != foam.dump(plan.configuration):
        raise ValueError("The proposed complete case does not preserve the original configuration.")
    solver = config["solver"]
    if solver not in {"laplacianFoam", "pdeScalarFoam"}:
        raise ValueError("Complete-case synthesis currently covers verified heat and periodic scalar equations.")
    code = foam.default_code(config)
    scheme = code["fv_schemes"].replace("default backward;", f"default {plan.time_scheme};", 1)
    default_div = "none" if solver == "laplacianFoam" else "Gauss linear"
    scheme = scheme.replace(f"divSchemes {{ default {default_div}; }}",
                            f"divSchemes {{ default {plan.convection}; }}", 1)
    return foam.checked_code(config, code | {"fv_schemes": scheme, "rationale": plan.rationale})


def design(question: str, *, reference=None, client=None, verified_previous=None):
    config = foam.source_configuration(question)
    solver = config["solver"]
    if solver not in {"laplacianFoam", "pdeScalarFoam"}:
        raise ValueError("Complete-case synthesis currently covers verified heat and periodic scalar equations.")
    if client is None:
        from .research_router import _call_json as client
    context = {"question": question, "verified_configuration": config}
    if verified_previous is not None:
        checked = foam.checked_code(config, verified_previous)
        context["verified_previous_discretization"] = checked.fv_schemes
    prompt = json.dumps(context, ensure_ascii=False)
    raw, usage = client(prompt, "Design a complete OpenFOAM case as JSON. Copy verified_configuration exactly "
                        "to configuration without modifying field names, values or numeric types. Choose a time scheme "
                        "from Euler and backward. For laplacianFoam convection is none; for pdeScalarFoam choose "
                        "Gauss upwind or Gauss linear. The previously verified setting, if provided, is an option, "
                        "not a requirement. Explain the choice briefly. Never output shell or file paths.",
                        CompleteCase.model_json_schema(), 580)
    try:
        plan = CompleteCase.model_validate_json(raw)
        _compile(config, plan)
    except ValueError as exc:
        raise foam.NativePlanError(str(exc), usage) from exc
    return {"version": 1, "target": foam.TARGET, "question_sha256": sha256(question.encode()).hexdigest(),
            "proposal": plan.model_dump(mode="json"), "retrieval": reference, "usage": usage}


def execute(question: str, package: dict, output: Path, library: Path | None):
    if (package.get("version") != 1 or package.get("target") != foam.TARGET
            or package.get("question_sha256") != sha256(question.encode()).hexdigest()):
        raise ValueError("The plan does not match this exact original question and runtime version.")
    plan = CompleteCase.model_validate(package["proposal"])
    config = foam.source_configuration(question)
    code = _compile(config, plan)
    result = foam.run_case(question, config, code, output, library=library, usage=package["usage"])
    validation = {"kind": "analytic", "value": result["terminal"]["relative_l2_error"],
                  "threshold": foam.TOLERANCE, "registered": result["registered"]}
    (output / "complete_case_plan.json").write_text(foam.dump(package | {"admission": validation}), encoding="utf-8")
    return result
