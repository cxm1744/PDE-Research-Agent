"""Ground a research question in text before producing an executable equation plan."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
import re

from .research_equations import intake_equations


NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?"
NAME = r"[A-Za-z][A-Za-z0-9_]{0,19}"
REGION = re.compile(rf"(?:区域(?:为|是|[:：])|在)\s*\[\s*({NUMBER})\s*[,，]\s*({NUMBER})\s*\]\s*[×x*]\s*"
                    rf"\[\s*({NUMBER})\s*[,，]\s*({NUMBER})\s*\](?:\s*上(?:计算|求解))?\Z")
TIME = re.compile(rf"(?:算到|计算到|终止时间(?:为|是|[:：]))\s*(?:t\s*=\s*)?({NUMBER})(?:\s*(?:秒|s))?\Z")
PARAM = re.compile(rf"({NAME})\s*=\s*({NUMBER})\Z", re.ASCII)
NUMERICS = re.compile(rf"网格(?:为|是|[:：])\s*(\d{{1,3}})\s*[×x*]\s*(\d{{1,3}})\s*[;,；，]\s*"
                      rf"时间步(?:长)?(?:为|是|[:：])\s*({NUMBER})\s*[;,；，]\s*每\s*(\d{{1,4}})\s*步保存\Z")
DIMENSIONS = {"一维": 1, "二维": 2, "三维": 3, "1D": 1, "2D": 2, "3D": 3}


@dataclass
class QuestionText:
    sha256: str
    text: str
    known: dict
    spans: dict
    unresolved: list
    conflicts: list
    scalar_name: str | None

    def audit(self):
        return {"source_sha256": self.sha256, "known_source_spans": self.spans,
                "unresolved_source_spans": self.unresolved, "conflicts": self.conflicts}


def _line_data(clean: str):
    match = re.fullmatch(r"(?:我想)?(?:研究|计算|求解)(?:一个)?(一维|二维|三维|1D|2D|3D)"
                         r"(?:(双周期|周期)(?:矩形|区域|问题)|问题)", clean)
    if match:
        return {"dimension": DIMENSIONS[match[1]]} | ({"boundary": "periodic"} if match[2] else {}), None
    match = REGION.fullmatch(clean)
    if match:
        return {"bounds": [[match[1], match[2]], [match[3], match[4]]]}, None
    match = re.fullmatch(r"(?:边界(?:条件)?(?:为|是|[:：])|两个方向(?:都用|都取)?)(周期边界|周期|无滑移边界|无滑移)", clean)
    if match:
        return {"boundary": "periodic" if match[1].startswith("周期") else "no_slip"}, None
    if clean in {"无外力", "无体力", "无源项"}:
        return {"forcing": "none"}, None
    match = re.fullmatch(r"(?:方程|动量方程|连续性方程)\s*\d*\s*[:：]\s*(.+)", clean)
    if match:
        return {"equations": [match[1]]}, None
    match = re.fullmatch(r"(?:参数|系数)(?:为|是|[:：])\s*(.+)", clean)
    if match:
        parts = [PARAM.fullmatch(item.strip()) for item in re.split(r"[,，;；]", match[1])]
        if not all(parts) or len({item[1] for item in parts}) != len(parts):
            return None, None
        return {"parameters": {item[1]: item[2] for item in parts}}, None
    match = re.fullmatch(rf"(?:标量初值|初始标量)(?:为|是|[:：])\s*({NAME})\s*=\s*(.+)", clean)
    if match:
        return {"initial": {"kind": "scalar", "value": match[2]}}, match[1]
    match = re.fullmatch(r"(?:初始流函数|流函数初值)(?:为|是|[:：])\s*(.+)", clean)
    if match:
        return {"initial": {"kind": "streamfunction", "psi": match[1]}}, None
    match = re.fullmatch(r"(?:速度初值|初始速度)(?:为|是|[:：])\s*u\s*=\s*(.+?)\s*[;；]\s*v\s*=\s*(.+)", clean)
    if match:
        return {"initial": {"kind": "velocity", "u": match[1], "v": match[2]}}, None
    match = TIME.fullmatch(clean)
    if match:
        return {"final_time": match[1]}, None
    match = NUMERICS.fullmatch(clean)
    if match:
        return {"numerics": {"nx": int(match[1]), "ny": int(match[2]), "dt": match[3], "write_every": int(match[4])}}, None
    return None, None


def parse_question(raw: bytes) -> QuestionText:
    text = raw.decode("utf-8")
    if not text.strip() or len(text) > 8000:
        raise ValueError("A question must contain 1 to 8000 characters.")
    parsed = QuestionText(hashlib.sha256(raw).hexdigest(), text, {}, {}, [], [], None)
    offset = 0
    for lineno, source_line in enumerate(text.splitlines(keepends=True), 1):
        line = source_line.strip()
        # Skip a file BOM, but keep exact character offsets and the original bytes.
        if lineno == 1:
            line = line.removeprefix("\ufeff").strip()
        if line:
            pos = offset + source_line.index(line)
            span = {"line": lineno, "start": pos, "end": pos + len(line), "quote": line}
            fields, scalar_name = _line_data(line.removesuffix("。").strip())
            if not fields:
                parsed.unresolved.append(span)
            else:
                for key, value in fields.items():
                    seen = parsed.spans.setdefault(key, [])
                    if key == "equations":
                        parsed.known.setdefault(key, []).extend(value)
                    elif key == "parameters":
                        current = parsed.known.setdefault(key, {})
                        for parameter in sorted(current.keys() & value.keys()):
                            parsed.conflicts.append({"field": f"parameters.{parameter}", "source": [*seen, span]})
                        current.update({k: v for k, v in value.items() if k not in current})
                    elif key in parsed.known:
                        parsed.conflicts.append({"field": key, "source": [*seen, span]})
                    else:
                        parsed.known[key] = value
                        if scalar_name:
                            parsed.scalar_name = scalar_name
                    seen.append(span)
        offset += len(source_line)
    return parsed


def _equivalent(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equivalent(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equivalent(a, b) for a, b in zip(left, right))
    if type(left) in (str, int, float) and type(right) in (str, int, float):
        a, b = str(left), str(right)
        if re.fullmatch(NUMBER, a) and re.fullmatch(NUMBER, b):
            return Decimal(a) == Decimal(b)
        return a.strip() == b.strip()
    return left == right and type(left) is type(right)


def known_changes(known: dict, candidate: dict) -> dict:
    changes = {}
    for key, value in known.items():
        proposed = candidate.get(key)
        if key == "equations" and isinstance(proposed, list):
            # An approved review can add an equation from unresolved prose,
            # but it cannot omit or rewrite a verbatim original equation.
            remaining = proposed.copy()
            for equation in value:
                index = next((i for i, item in enumerate(remaining) if _equivalent(equation, item)), None)
                if index is None:
                    changes[key] = {"original": value, "proposed": proposed}
                    break
                remaining.pop(index)
        elif key in {"parameters", "numerics"} and isinstance(proposed, dict):
            for sub, item in value.items():
                if not _equivalent(item, proposed.get(sub)):
                    changes[f"{key}.{sub}"] = {"original": item, "proposed": proposed.get(sub)}
        elif not _equivalent(value, proposed):
            changes[key] = {"original": value, "proposed": proposed}
    return changes


def question_submission(parsed: QuestionText, review: dict | None = None):
    audit = parsed.audit()
    if parsed.conflicts:
        return None, {"status": "needs_information", "diagnostic": "contradictory_conditions", "question_trace": audit}
    if review is None:
        if parsed.unresolved:
            return None, {"status": "needs_information", "diagnostic": "unconfirmed_original_text",
                          "detail": "Unrecognized text could contain physical conditions; no solver was started.",
                          "question_trace": audit}
        object_data = parsed.known
        audit["mode"] = "rules"
    else:
        if (type(review.get("version")) is not int or review.get("version") != 1 or review.get("source_sha256") != parsed.sha256 or
                not isinstance(review.get("submission"), dict)):
            raise ValueError("The review plan does not match the exact question file.")
        object_data = review["submission"]
        changes = known_changes(parsed.known, object_data)
        if changes:
            return None, {"status": "needs_information", "diagnostic": "review_changes_original_conditions",
                          "differences": changes, "question_trace": audit}
        audit.update(mode="user_review", draft_usage=review.get("draft_usage"),
                     review_evidence=_checked_evidence(parsed, review.get("evidence", [])))
    missing = [key for key in ("equations", "dimension", "bounds", "boundary", "initial", "final_time")
               if object_data.get(key) is None]
    if missing:
        return None, {"status": "needs_information", "diagnostic": "missing_conditions", "missing": missing,
                      "question_trace": audit}
    source = json.dumps(object_data, ensure_ascii=False, allow_nan=False)
    _, intake, trace = intake_equations(source)
    if intake.status != "supported":
        return None, intake.summary() | {"source_trace": trace, "question_trace": audit}
    field = trace.get("interpretation", {}).get("field")
    if parsed.scalar_name is not None and field != parsed.scalar_name:
        return None, {"status": "needs_information", "diagnostic": "contradictory_conditions",
                      "detail": "The scalar initial condition names a different field from the equation.",
                      "question_trace": audit}
    return source.encode("utf-8"), audit


def _checked_evidence(parsed, proposed):
    evidence = []
    if not isinstance(proposed, list):
        return evidence
    for item in proposed:
        if not isinstance(item, dict):
            continue
        quote, key = item.get("quote"), item.get("field")
        if isinstance(quote, str) and quote and isinstance(key, str):
            start = parsed.text.find(quote)
            if start >= 0:
                evidence.append({"field": key, "quote": quote, "start": start, "end": start + len(quote)})
    return evidence


def read_review_plan(text: str):
    def unique_object(pairs):
        out = {}
        for key, val in pairs:
            if key in out:
                raise ValueError(f"Duplicate field {key!r} in review plan.")
            out[key] = val
        return out
    value = json.loads(text, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("The review plan must be a JSON object.")
    return value


def materialize_draft(parsed: QuestionText, proposal: dict, usage: dict) -> dict:
    """Check quoted evidence; a draft still cannot launch unreviewed."""
    evidence = _checked_evidence(parsed, proposal.get("evidence", []))
    candidate = proposal.get("submission")
    candidate = candidate if isinstance(candidate, dict) else {}
    return {"version": 1, "source_sha256": parsed.sha256, "submission": candidate,
            "status": "draft_requires_user_review", "question_trace": parsed.audit(),
            "evidence": evidence, "unresolved": proposal.get("unresolved", []),
            "candidate_fields_without_quotes": sorted(candidate.keys() - {row["field"] for row in evidence}),
            "differences_from_known": known_changes(parsed.known, candidate), "draft_usage": usage}
