"""One capped DeepSeek request for natural-language experiment routing."""

import json
import os

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .research_case import ResearchRoute


MODEL_INSTRUCTIONS = """Convert the user's research request to one JSON object matching the schema.
Supported unforced incompressible Navier-Stokes cases:
- periodic_2d: custom initial field on a doubly periodic rectangle [0,Lx] x [0,Ly].
  Set length=Lx, length_y=Ly, and initial_condition. Use kind=streamfunction and
  psi for u=partial_y psi, v=-partial_x psi; or kind=velocity with u and v.
  Expressions use x, y, Lx, Ly, pi, sin, cos and explicit arithmetic; use **
  for powers. Put any amplitude in the formulas. cells_per_axis is nx, cells_y
  is ny. If either length or the initial field is missing, request clarification.
- taylor_green_2d: periodic square [0,L]^2, U0=A*(sin(k*x)*cos(k*y),
  -cos(k*x)*sin(k*y)), k=2*pi/L; default L=2*pi.
- abc_3d: periodic cube [0,L]^3 with all three ABC coefficients equal to A;
  default L=2*pi.
- cavity_2d: square cavity initially at rest, no-slip walls except lid moving
  in +x at speed A; default L=0.1.
A named benchmark supplies geometry, initial and boundary data. Do not replace
explicitly supplied equations, boundary data, initial functions, or geometry.
If the actual problem is not supported, set status to unsupported. If ambiguous,
or missing final time or viscosity / Reynolds number, set needs_information.
For cavity convert Re to nu=A*L/Re if scales are known or benchmark defaults apply.
Runs start at time zero. Use defaults for unspecified numerical settings; choose a
time step that divides the final time and keeps CFL <= 1. The report includes final
velocity and energy plots. Output JSON only. Use the user's language for message."""


def _call_json(prompt: str, instructions: str, schema: dict, max_tokens: int):
    from openai import APIError, OpenAI

    if not prompt.strip() or len(prompt) > 8000:
        raise ValueError('Use a research prompt between 1 and 8000 characters.')
    key = os.getenv('DEEPSEEK_API_KEY', '').strip()
    if not key:
        raise ValueError('Natural-language input requires DEEPSEEK_API_KEY. --config uses no model.')
    if os.getenv('FOAMAGENT_MODEL_PROVIDER', 'deepseek') != 'deepseek':
        raise ValueError('The single-call research route currently supports DeepSeek.')
    model = os.getenv('FOAMAGENT_MODEL_VERSION', 'deepseek-flash').strip()
    encoded_schema = json.dumps(schema, separators=(',', ':'))
    with OpenAI(api_key=key, base_url='https://api.deepseek.com/v1', max_retries=0, timeout=40) as client:
        try:
            response = client.chat.completions.create(
                model=model, temperature=0, max_tokens=max_tokens, response_format={'type': 'json_object'},
                extra_body={'thinking': {'type': 'disabled'}},
                messages=[{'role': 'system', 'content': instructions + '\nJSON schema:\n' + encoded_schema},
                          {'role': 'user', 'content': prompt}],
            )
        except APIError as error:
            status = getattr(error, 'status_code', None)
            suffix = f' (HTTP {status})' if status else ''
            raise RuntimeError(f'DeepSeek planning failed after one attempt: {type(error).__name__}{suffix}.') from None
    usage = response.usage
    trace = {'mode': 'natural_language', 'calls': 1, 'model': model,
             'prompt_tokens': getattr(usage, 'prompt_tokens', None),
             'completion_tokens': getattr(usage, 'completion_tokens', None),
             'total_tokens': getattr(usage, 'total_tokens', None)}
    return response.choices[0].message.content if response.choices else "", trace


def resolve_prompt(prompt: str) -> tuple[ResearchRoute, dict]:
    if len(prompt) > 4000:
        raise ValueError('Use a research prompt between 1 and 4000 characters.')
    reply, trace = _call_json(prompt, MODEL_INSTRUCTIONS, ResearchRoute.model_json_schema(), 450)
    try:
        return ResearchRoute.model_validate_json(reply or ""), trace
    except ValidationError:
        raise RuntimeError('DeepSeek returned a plan outside the research schema; no solver was started.') from None


class DraftEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str = Field(max_length=60)
    quote: str = Field(min_length=1, max_length=420)


class QuestionProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    submission: dict
    evidence: list[DraftEvidence] = Field(max_length=24)
    unresolved: list[str] = Field(max_length=24)


DRAFT_INSTRUCTIONS = """Produce a review draft for a PDE research question, never an executable command.
Submission keys: equations (list of strings), parameters (name to number), dimension,
bounds (list of intervals), boundary, initial, final_time, optional forcing, optional numerics
{nx,ny,dt,write_every}. initial is {kind:scalar,value}, {kind:velocity,u,v}, or {kind:streamfunction,psi}.
Preserve all original equations literally where provided. Operators include dt, advect, grad,
lap, div, dx, dy, dxx, dyy, value. Never omit a force, boundary condition, or unsupported term.
Never guess missing physical values or replace the problem. List uncertain portions in unresolved.
For every emitted physical field include a verbatim quote. Quotes must appear exactly in the input.
Output JSON only. It will be reviewed by a person before a solver can run."""


def propose_question(prompt: str):
    reply, trace = _call_json(prompt, DRAFT_INSTRUCTIONS, QuestionProposal.model_json_schema(), 700)
    trace["mode"] = "unconfirmed_question_draft"
    try:
        return QuestionProposal.model_validate_json(reply or "").model_dump(), trace
    except ValidationError:
        raise RuntimeError("DeepSeek returned an invalid draft; no solver was started.") from None
