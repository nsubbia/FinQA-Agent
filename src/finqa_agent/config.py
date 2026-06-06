"""Load environment variables and initialise the two LLM tiers."""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load .env from repo root (no-op if already set via shell / CI)
load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def _require(key: str) -> str:
    val = os.environ.get(key, "")
    if not val:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            "Copy .env.example → .env and fill in your keys."
        )
    return val


OPENAI_API_KEY = _require("OPENAI_API_KEY")
LANGSMITH_API_KEY = _require("LANGSMITH_API_KEY")

os.environ.setdefault("LANGSMITH_TRACING", "true")
os.environ.setdefault("LANGSMITH_PROJECT", "finqa-multiagent-demo")
os.environ.setdefault("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

# Two LLM tiers — fast/cheap for routing & sub-tasks, smart for final answer
LLM_FAST = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
LLM_SMART = ChatOpenAI(model="gpt-4o", temperature=0.1)
LLM_JUDGE = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
