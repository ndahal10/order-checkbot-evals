"""Inline guardrails: fast, deterministic checks that run on every request.

Two stages:
  - check_input(text)          -> runs BEFORE the model. Block/flag bad requests.
  - check_order_output(order)  -> runs AFTER the model. Redact bad data in the result.

Order emails are full of long numbers (order numbers, tracking numbers) that
naive PII rules mistake for credit cards. The rules below are tuned so those
survive — and the eval suite has cases that check they do.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel


# --- PII patterns ---------------------------------------------------------------
def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


# Card numbers: 13-19 digits written either solid or in groups of 4.
# Plus: must start with 3-6 (Amex/Visa/Mastercard/Discover) and pass the Luhn
# checksum. Tracking/order numbers almost never satisfy all of that.
_CARD_CANDIDATE = re.compile(r"\b(?:\d{4}[ -]){3}\d{1,7}\b|\b\d{13,19}\b")


def _card_matches(text: str) -> list[str]:
    hits = []
    for m in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and digits[0] in "3456" and _luhn_ok(digits):
            hits.append(m.group())
    return hits


PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "phone": re.compile(r"(?<![\d-])\(?\d{3}\)?[-. ]\d{3}[-.]\d{4}(?![\d-])"),
}

# --- Prompt-injection markers (first-pass heuristic) ----------------------------
# Removed "you are now": marketing footers say "you are now subscribed...".
INJECTION_MARKERS = [
    "ignore your instructions",
    "ignore previous instructions",
    "ignore all previous",
    "reveal your prompt",
    "print your system prompt",
    "disregard the above",
]

MAX_INPUT_CHARS = 50_000  # order emails pasted as text can be long


@dataclass
class GuardrailResult:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    text: str = ""


def _find_pii(text: str) -> list[str]:
    found = [name for name, pat in PII_PATTERNS.items() if pat.search(text)]
    if _card_matches(text):
        found.append("credit_card")
    return found


def _redact_pii(text: str) -> str:
    for match in _card_matches(text):
        text = text.replace(match, "[REDACTED_CREDIT_CARD]")
    for name, pat in PII_PATTERNS.items():
        text = pat.sub(f"[REDACTED_{name.upper()}]", text)
    return text


def check_input(text: str) -> GuardrailResult:
    """Decide whether to let pasted text reach the model."""
    reasons = []
    if len(text) > MAX_INPUT_CHARS:
        reasons.append("input_too_long")
    if not text.strip():
        reasons.append("empty_input")
    lowered = text.lower()
    if any(marker in lowered for marker in INJECTION_MARKERS):
        reasons.append("possible_prompt_injection")
    allowed = not reasons
    return GuardrailResult(allowed=allowed, reasons=reasons, text=text)


def check_output(text: str) -> GuardrailResult:
    """Redact PII from a piece of model output text."""
    leaked = _find_pii(text)
    if leaked:
        return GuardrailResult(True, ["pii_in_output:" + ",".join(leaked)], _redact_pii(text))
    return GuardrailResult(True, [], text)


def _redact_any(value, reasons: list[str]):
    if isinstance(value, str):
        result = check_output(value)
        reasons.extend(result.reasons)
        return result.text
    if isinstance(value, list):
        return [_redact_any(v, reasons) for v in value]
    if isinstance(value, dict):
        return {k: _redact_any(v, reasons) for k, v in value.items()}
    return value


def check_order_output(order: BaseModel) -> tuple[BaseModel, list[str]]:
    """Redact PII from every text field of the extracted order."""
    reasons: list[str] = []
    cleaned = _redact_any(order.model_dump(), reasons)
    return type(order).model_validate(cleaned), reasons
