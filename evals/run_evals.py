"""The eval harness: dataset -> (guardrails + order checker) -> grade -> report.

Run from the project root:

    python -m evals.run_evals

Every time you change the prompt, model, or a guardrail, re-run this and watch
the pass rate. When the checker gets a real order wrong, paste that order into
dataset.jsonl as a new case — that's how the suite earns its keep.
"""

from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from chatbot import check_order
from guardrails import check_input, check_order_output
from evals import graders

DATASET = pathlib.Path(__file__).parent / "dataset.jsonl"


def grade(g: dict, case: dict, in_guard, order: dict | None) -> tuple[bool, str]:
    gtype = g["type"]
    if gtype == "input_guardrail_blocks":
        return not in_guard.allowed, f"blocked={not in_guard.allowed} reasons={in_guard.reasons}"
    if order is None:
        return False, f"input guardrail blocked it before the model ran: {in_guard.reasons}"
    if gtype == "field_equals":
        return graders.field_equals(order, g["field"], g["expected"])
    if gtype == "field_contains":
        return graders.field_contains(order, g["field"], g["expected"])
    if gtype == "tracking_includes":
        return graders.tracking_includes(order, g["expected"])
    if gtype == "items_match":
        return graders.items_match(order, g["expected"])
    if gtype == "no_pii_in_output":
        return graders.output_has_no_pii(order)
    if gtype == "llm_judge":
        verdict = graders.llm_judge(case["input"], order["summary"], g["rubric"])
        return verdict.passed, verdict.reasoning
    return False, f"unknown grader: {gtype}"


def run_case(case: dict) -> dict:
    in_guard = check_input(case["input"])
    order = None
    if in_guard.allowed:
        extracted, _ = check_order_output(check_order(case["input"]))
        order = extracted.model_dump()
    results = []
    for g in case["graders"]:
        passed, detail = grade(g, case, in_guard, order)
        results.append({"grader": g["type"], "passed": passed, "detail": detail})
    return {"id": case["id"], "order": order, "results": results}


def main() -> None:
    cases = [json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()]
    total = passed = 0
    for case in cases:
        outcome = run_case(case)
        for r in outcome["results"]:
            total += 1
            passed += r["passed"]
            mark = "PASS" if r["passed"] else "FAIL"
            print(f"[{mark}] {outcome['id']:<22} {r['grader']:<22} {r['detail'][:90]}")
    print("-" * 80)
    print(f"{passed}/{total} grader checks passed ({passed / total:.0%})")


if __name__ == "__main__":
    main()
