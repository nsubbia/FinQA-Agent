"""Top-level @traceable pipeline entry point."""

from langchain_core.messages import HumanMessage
from langsmith import traceable

from .graph import build_graph
from .state import AgentState

_graph = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


@traceable(name="finqa_pipeline_run", run_type="chain")
def run_pipeline(question: str, context: str) -> dict:
    """Run the full multi-agent pipeline for one QA example.

    The @traceable decorator wraps the entire call as one parent span in
    LangSmith; every nested node and tool call becomes a child span.
    """
    initial: AgentState = {
        "question": question,
        "context": context,
        "messages": [HumanMessage(content=question)],
        "extracted": {},
        "calculation": "",
        "critique": "",
        "final_answer": "",
        "next_agent": "",
        "revision_count": 0,
    }
    final = _get_graph().invoke(initial, {"recursion_limit": 25})
    return {
        "answer": final["final_answer"],
        "calculation": final["calculation"],
        "extracted": final["extracted"],
        "critique": final["critique"],
    }
