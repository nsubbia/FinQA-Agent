from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    question: str
    context: str
    messages: Annotated[list[BaseMessage], add_messages]
    extracted: dict[str, Any]
    calculation: str
    critique: str
    final_answer: str
    next_agent: str
    revision_count: int
