"""Three deterministic financial tools exposed to agents via @tool."""

import re

from langchain_core.tools import tool


@tool
def extract_table_values(context: str, target_terms: list[str]) -> dict[str, list[str]]:
    """Scan a financial-report context for lines containing target terms and
    return any numeric tokens found on those lines.

    Args:
        context: The raw financial report excerpt.
        target_terms: Phrases to look for, e.g. ['net revenue', 'operating income'].

    Returns:
        A mapping of target_term -> list of numeric strings.
    """
    found: dict[str, list[str]] = {t: [] for t in target_terms}
    num_re = re.compile(r"-?\$?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?|-?\d+(?:\.\d+)?%?")
    for line in context.splitlines():
        for term in target_terms:
            if term.lower() in line.lower():
                found[term].extend(num_re.findall(line))
    return found


@tool
def safe_arithmetic(expression: str) -> str:
    """Evaluate a restricted arithmetic expression. Supports digits, decimals,
    parens, and + - * / only. Rejects anything else.

    Args:
        expression: e.g. '(189.0 - 152.4) / 152.4 * 100'
    """
    if not re.match(r"^[\d\s\.\+\-\*\/\(\)]+$", expression):
        return f"ERROR: disallowed characters in {expression!r}"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"


@tool
def percent_change(old_value: float, new_value: float) -> str:
    """Compute percentage change (new - old) / old * 100, rounded to 2 dp."""
    if old_value == 0:
        return "ERROR: division by zero"
    return f"{((new_value - old_value) / old_value) * 100:.2f}"
