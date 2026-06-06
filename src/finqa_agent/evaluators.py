"""Three LangSmith evaluators for the FinQA pipeline."""

import json
import re

from .config import LLM_JUDGE

_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _first_number(s: str):
    if not s:
        return None
    m = _NUM_RE.search(s.replace(",", ""))
    return float(m.group()) if m else None


def numeric_match(run, example) -> dict:
    """Exact numeric match within 1 % tolerance."""
    pred = _first_number((run.outputs or {}).get("answer", ""))
    gold = _first_number((example.outputs or {}).get("answer", ""))
    if pred is None or gold is None:
        score = 0.0
    else:
        denom = max(abs(gold), 1e-9)
        score = 1.0 if abs(pred - gold) / denom <= 0.01 else 0.0
    return {"key": "numeric_match", "score": score}


def groundedness_judge(run, example) -> dict:
    """LLM-as-judge: is the answer grounded in the provided context?"""
    answer = (run.outputs or {}).get("answer", "")
    context = (example.inputs or {}).get("context", "")
    prompt = (
        "You are scoring whether a financial answer is grounded in its source "
        "context. Reply with a single JSON object: "
        '{"grounded": 0 or 1, "why": "<one sentence>"}.\n\n'
        f"CONTEXT (truncated):\n{context[:2000]}\n\n"
        f"ANSWER:\n{answer}\n"
    )
    raw = LLM_JUDGE.invoke(prompt).content
    try:
        parsed = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        score = float(parsed.get("grounded", 0))
        comment = parsed.get("why", "")
    except Exception:
        score, comment = 0.0, f"judge-parse-failed: {raw[:120]}"
    return {"key": "groundedness", "score": score, "comment": comment}


def tool_efficiency(run, example) -> dict:
    """Score based on number of tool calls: 2-4 is optimal."""
    tool_calls = 0

    def _walk(r):
        nonlocal tool_calls
        if getattr(r, "run_type", "") == "tool":
            tool_calls += 1
        for c in getattr(r, "child_runs", []) or []:
            _walk(c)

    _walk(run)

    if 2 <= tool_calls <= 4:
        score = 1.0
    elif tool_calls <= 1:
        score = 0.3
    else:
        score = max(0.0, 1.0 - 0.15 * (tool_calls - 4))

    return {
        "key": "tool_efficiency",
        "score": score,
        "comment": f"{tool_calls} tool calls",
    }
