import json
import re
from dataclasses import dataclass, field

_TAG = re.compile(r"</?(?:think|tool_call|answer)>")
_TOOL_FORM = re.compile(
    r"\s*<think>(.*?)</think>\s*<tool_call>(.*?)</tool_call>\s*", re.S
)
_ANSWER_FORM = re.compile(
    r"\s*(?:<think>(.*?)</think>\s*)?<answer>(.*?)</answer>\s*", re.S
)


@dataclass(frozen=True)
class ParsedAgentStep:
    is_well_formed: bool
    think: str = ""
    mode: str = "malformed"
    tool_calls: list = field(default_factory=list)
    answer_text: str = ""
    error_code: str | None = None
    error_detail: str = ""


def _unique(pairs):
    result = {}
    for key, val in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = val
    return result


def _invalid_number(value):
    raise ValueError(value)


def strict_json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_number)


def _tag_error_detail(raw_text: str) -> str:
    has_think = "<think>" in raw_text and "</think>" in raw_text
    has_tool = "<tool_call>" in raw_text or "</tool_call>" in raw_text
    has_ans = "<answer>" in raw_text or "</answer>" in raw_text
    if has_tool and has_ans:
        return "Choose only ONE action per turn: either a single tool_call block OR a single answer block, never both in the same turn."
    if raw_text.count("<tool_call>") > 1:
        return "Put all tool calls inside ONE JSON array within a single tool_call block; never emit multiple tool_call blocks."
    if has_tool and not has_think:
        return "Start every tool call response with a brief think block before the tool_call block."
    return "Output exactly one valid think + tool_call block (single JSON array) or one valid answer block, with no text outside tags."


def parse_agent_step(raw_text: str) -> ParsedAgentStep:
    m_ans = _ANSWER_FORM.fullmatch(raw_text)
    if m_ans:
        think = m_ans[1] or ""
        body = m_ans[2]
        if "</think>" in think or _TAG.search(body):
            return ParsedAgentStep(
                False,
                error_code="TAG_PROTOCOL_ERROR",
                error_detail=_tag_error_detail(raw_text),
            )
        return ParsedAgentStep(True, think, "answer", answer_text=body.strip())
    m = _TOOL_FORM.fullmatch(raw_text)
    if not m or "</think>" in m[1] or _TAG.search(m[2]):
        return ParsedAgentStep(
            False,
            error_code="TAG_PROTOCOL_ERROR",
            error_detail=_tag_error_detail(raw_text),
        )
    think, body = m.groups()
    mode = "tool_call"
    try:
        calls = strict_json(body)
        calls = [calls] if isinstance(calls, dict) else calls
        if (
            not isinstance(calls, list)
            or not calls
            or not all(
                isinstance(c, dict)
                and set(c) == {"name", "arguments"}
                and isinstance(c["name"], str)
                and c["name"]
                and isinstance(c["arguments"], dict)
                for c in calls
            )
        ):
            raise ValueError("invalid call schema")
    except (ValueError, RecursionError):
        return ParsedAgentStep(
            False,
            think,
            error_code="JSON_PARSE_ERROR",
            error_detail='<tool_call> body must be a valid non-empty JSON array of {"name": str, "arguments": dict} objects without markdown fences',
        )
    return ParsedAgentStep(True, think, mode, calls)
