"""Five agent node functions wired into the LangGraph supervisor topology."""

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import LLM_FAST, LLM_SMART
from .state import AgentState
from .tools import extract_table_values, percent_change, safe_arithmetic

# Bind tools to their respective LLMs once at import time
_RESEARCHER_LLM = LLM_FAST.bind_tools([extract_table_values])
_CALCULATOR_LLM = LLM_FAST.bind_tools([safe_arithmetic, percent_change])


def supervisor_node(state: AgentState) -> dict:
    """Deterministic router — decides which agent runs next, no LLM needed."""
    if not state.get("extracted"):
        nxt = "researcher"
    elif not state.get("calculation"):
        nxt = "calculator"
    elif not state.get("critique"):
        nxt = "critic"
    elif (
        state["critique"].strip().lower().startswith("revise")
        and state.get("revision_count", 0) < 2
    ):
        nxt = "calculator"
    else:
        nxt = "writer"
    log = f"[supervisor] routing -> {nxt}"
    print(log)
    return {"next_agent": nxt, "messages": [AIMessage(content=log, name="supervisor")]}


def researcher_node(state: AgentState) -> dict:
    """Call extract_table_values to pull figures from the financial context."""
    system = SystemMessage(
        content=(
            "You are a financial research agent. Identify which figures from the "
            "context are needed to answer the question. Use the extract_table_values "
            "tool to pull numbers — do not transcribe them by eye. Pick 2-4 most "
            "relevant phrases as target_terms."
        )
    )
    user = HumanMessage(
        content=f"QUESTION: {state['question']}\n\nCONTEXT:\n{state['context']}"
    )
    ai_msg = _RESEARCHER_LLM.invoke([system, user])

    extracted: dict = {}
    if ai_msg.tool_calls:
        for tc in ai_msg.tool_calls:
            if tc["name"] == "extract_table_values":
                extracted.update(extract_table_values.invoke(tc["args"]))
    if not extracted:
        try:
            spec = json.loads(re.search(r"\{.*\}", ai_msg.content, re.S).group())
            extracted = extract_table_values.invoke(
                {
                    "context": state["context"],
                    "target_terms": spec.get("target_terms", []),
                }
            )
        except Exception:
            extracted = {"_raw_response": ai_msg.content[:300]}

    print(f"[researcher] extracted: {extracted}")
    return {
        "extracted": extracted,
        "messages": [AIMessage(content=f"Extracted: {extracted}", name="researcher")],
    }


def calculator_node(state: AgentState) -> dict:
    """Decide arithmetic and execute it via a tool call."""
    system = SystemMessage(
        content=(
            "You are a financial calculation agent. Given extracted numbers, decide "
            "what arithmetic answers the user question and invoke ONE of: "
            "safe_arithmetic (expressions like (189-152)/152*100) or percent_change "
            "(old, new). Strip commas, dollar signs, percent signs before passing values."
        )
    )
    prior_critique = (
        f"PRIOR CRITIQUE: {state['critique']}" if state.get("critique") else ""
    )
    user = HumanMessage(
        content=(
            f"QUESTION: {state['question']}\n"
            f"EXTRACTED FIGURES: {json.dumps(state['extracted'])}\n"
            f"{prior_critique}\n"
            "Call exactly one tool."
        )
    )
    ai_msg = _CALCULATOR_LLM.invoke([system, user])
    result = "n/a"
    if ai_msg.tool_calls:
        tc = ai_msg.tool_calls[0]
        if tc["name"] == "safe_arithmetic":
            result = safe_arithmetic.invoke(tc["args"])
        elif tc["name"] == "percent_change":
            result = percent_change.invoke(tc["args"])

    print(f"[calculator] result: {result}")
    return {
        "calculation": result,
        "revision_count": state.get("revision_count", 0)
        + (1 if state.get("critique") else 0),
        "messages": [AIMessage(content=f"Calculation: {result}", name="calculator")],
    }


def critic_node(state: AgentState) -> dict:
    """Sanity-check the calculation. Returns PASS or REVISE: <reason>."""
    system = SystemMessage(
        content=(
            "You are a numerical critic. Given a question, extracted figures and a "
            'calculation, respond in ONE line: "PASS" if plausibly correct, else '
            '"REVISE: <one-line reason>".'
        )
    )
    user = HumanMessage(
        content=(
            f"QUESTION: {state['question']}\n"
            f"EXTRACTED: {json.dumps(state['extracted'])}\n"
            f"CALCULATION: {state['calculation']}"
        )
    )
    out = LLM_FAST.invoke([system, user]).content.strip()
    print(f"[critic] {out}")
    return {"critique": out, "messages": [AIMessage(content=out, name="critic")]}


def writer_node(state: AgentState) -> dict:
    """Compose the final user-facing answer using the larger model."""
    system = SystemMessage(
        content=(
            "You are a financial answer writer. Produce a short, precise answer. "
            "Lead with the numeric result, then one sentence justification citing "
            "the extracted figures. Be conservative — do not invent."
        )
    )
    user = HumanMessage(
        content=(
            f"QUESTION: {state['question']}\n"
            f"EXTRACTED: {json.dumps(state['extracted'])}\n"
            f"CALCULATION: {state['calculation']}"
        )
    )
    answer = LLM_SMART.invoke([system, user]).content.strip()
    print(f"[writer] {answer}\n")
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer, name="writer")],
    }
