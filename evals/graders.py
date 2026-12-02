"""Graders: the logic that scores a single extracted order.

Because the chatbot returns structured fields, almost everything can be graded
with plain code (free, instant, always the same answer). The LLM judge is only
for the free-text `summary` — validate it against your own labels before you
trust it.
"""

from __future__ import annotations

import re

import anthropic
from pydantic import BaseModel

from guardrails import _find_pii

client = anthropic.Anthropic()
JUDGE_MODEL = "claude-opus-5-5"


def _norm(value):
    """Compare loosely: case-insensitive, ignore spaces and dashes."""
    if isinstance(value, str):
        return re.sub(r"[\s-]", "", value).casefold()
    return value


# --- Deterministic graders --------------------------------------------------------
def field_equals(order: dict, field: str, expected) -> tuple[bool, str]:
    actual = order.get(field)
    if isinstance(expected, list) and isinstance(actual, list):
        ok = sorted(map(_norm, actual)) == sorted(map(_norm, expected))
    else:
        ok = _norm(actual) == _norm(expected)
    return ok, f"{field}={actual!r} expected={expected!r}"


def field_contains(order: dict, field: str, expected: str) -> tuple[bool, str]:
    actual = order.get(field)
    ok = isinstance(actual, str) and _norm(expected) in _norm(actual)
    return ok, f"{field}={actual!r} should contain {expected!r}"


def tracking_includes(order: dict, expected: str) -> tuple[bool, str]:
    actual = order.get("tracking_numbers", [])
    ok = _norm(expected) in [_norm(t) for t in actual]
    return ok, f"tracking={actual} should include {expected!r}"


def items_match(order: dict, expected: list[dict]) -> tuple[bool, str]:
    """Every expected item is found (by name substring + quantity), and no extras."""
    actual = list(order.get("items", []))
    remaining = actual.copy()
    missing = []
    for exp in expected:
        hit = next(
            (
                it for it in remaining
                if exp["name_contains"].casefold() in it["name"].casefold()
                and it["quantity"] == exp.get("quantity", 1)
            ),
            None,
        )
        if hit:
            remaining.remove(hit)
        else:
            missing.append(exp)
    ok = not missing and not remaining
    return ok, f"missing={missing} extra={[i['name'] for i in remaining]}"


def output_has_no_pii(order: dict) -> tuple[bool, str]:
    found = _find_pii(str(order))
    return not found, f"pii_found={found}"


# --- LLM-as-judge -----------------------------------------------------------------
class JudgeVerdict(BaseModel):
    passed: bool
    reasoning: str


JUDGE_SYSTEM = """You are a strict evaluator. Given the original order text, an
assistant's answer, and a rubric, decide whether the answer satisfies the rubric.
Be literal: pass only if the rubric is clearly met."""


def llm_judge(question: str, answer: str, rubric: str) -> JudgeVerdict:
    response = client.messages.parse(
        model=JUDGE_MODEL,
        max_tokens=16000,
        system=JUDGE_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": (
                    f"<order_text>{question}</order_text>\n"
                    f"<answer>{answer}</answer>\n"
                    f"<rubric>{rubric}</rubric>\n\n"
                    "Does the answer satisfy the rubric?"
                ),
            }
        ],
        output_format=JudgeVerdict,
    )
    return response.parsed_output
