"""Build and compile the LangGraph supervisor topology."""

from langgraph.graph import END, START, StateGraph

from .agents import (
    calculator_node,
    critic_node,
    researcher_node,
    supervisor_node,
    writer_node,
)
from .state import AgentState


def build_graph():
    """Return a compiled LangGraph with the Supervisor→Researcher→Calculator→Critic→Writer topology."""
    g = StateGraph(AgentState)

    g.add_node("supervisor", supervisor_node)
    g.add_node("researcher", researcher_node)
    g.add_node("calculator", calculator_node)
    g.add_node("critic", critic_node)
    g.add_node("writer", writer_node)

    g.add_edge(START, "supervisor")
    g.add_edge("researcher", "supervisor")
    g.add_edge("calculator", "supervisor")
    g.add_edge("critic", "supervisor")
    g.add_edge("writer", END)

    g.add_conditional_edges(
        "supervisor",
        lambda s: s["next_agent"],
        {
            "researcher": "researcher",
            "calculator": "calculator",
            "critic": "critic",
            "writer": "writer",
        },
    )
    return g.compile()
