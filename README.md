# FinQA Multi-Agent

A multi-agent financial QA system built with **LangGraph** and traced end-to-end via **LangSmith**.

```
Supervisor (router)
    ├─► Researcher   — extract_table_values tool
    ├─► Calculator   — safe_arithmetic / percent_change tools
    ├─► Critic       — sanity-checks the calculation
    └─► Writer       — composes the final natural-language answer
```

Dataset: [`Aiera/finqa-verified`](https://huggingface.co/datasets/Aiera/finqa-verified) — 91 manually-verified financial QA pairs.

---

## Quickstart

### 1. Clone and set up a virtual environment

```bash
git clone <repo-url>
cd finqa-agent
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # install the src/ package in editable mode
```

### 2. Configure secrets

```bash
cp .env.example .env
```

Open `.env` and fill in:

| Variable | Where to get it |
|---|---|
| `OPENAI_API_KEY` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) |
| `LANGSMITH_API_KEY` | [smith.langchain.com](https://smith.langchain.com) → Settings → API Keys |

### 3. Run a single example

```bash
python scripts/run_single.py
python scripts/run_single.py --index 3   # try a different row
```

### 4. Run the full evaluation suite

```bash
python scripts/run_eval.py
python scripts/run_eval.py --rows 10
```

Evaluation results appear in **LangSmith → Datasets & Experiments → `finqa-verified-tiny`**.

---

## Project structure

```
finqa-agent/
├── .env.example              # template — copy to .env and fill in keys
├── .gitignore
├── README.md
├── requirements.txt
│
├── src/
│   └── finqa_agent/
│       ├── __init__.py       # re-exports build_graph, run_pipeline, AgentState
│       ├── config.py         # loads .env, initialises LLM_FAST / LLM_SMART
│       ├── state.py          # AgentState TypedDict
│       ├── tools.py          # extract_table_values, safe_arithmetic, percent_change
│       ├── agents.py         # 5 node functions (supervisor, researcher, …)
│       ├── graph.py          # build_graph() — wires nodes into a StateGraph
│       ├── pipeline.py       # @traceable run_pipeline() entry point
│       └── evaluators.py     # numeric_match, groundedness_judge, tool_efficiency
│
├── scripts/
│   ├── run_single.py         # CLI: run one example
│   └── run_eval.py           # CLI: full LangSmith evaluation suite
│
└── notebooks/
    └── finqa_multiagent_langsmith_colab.ipynb   # original Colab notebook
```

---

## Architecture

### Agent topology

```
START → supervisor
supervisor → researcher  (when no extracted figures yet)
supervisor → calculator  (when figures present, no calculation yet)
supervisor → critic      (when calculation present, no critique yet)
supervisor → calculator  (when critique says REVISE, up to 2 retries)
supervisor → writer      (otherwise)
writer → END
```

### LLM tiers

| Role | Model | Why |
|---|---|---|
| Supervisor, Researcher, Calculator, Critic, Judge | `gpt-4o-mini` | fast, cheap for narrow tasks |
| Writer | `gpt-4o` | final answer quality matters |

### Tools

| Tool | What it does |
|---|---|
| `extract_table_values` | Regex scan of financial text for numeric tokens near key phrases |
| `safe_arithmetic` | Sandboxed eval of +−×÷ expressions (no arbitrary code) |
| `percent_change` | `(new − old) / old × 100` with zero-division guard |

### Evaluation metrics

| Metric | Type | Description |
|---|---|---|
| `numeric_match` | Deterministic | First number in answer vs. gold, ≤1 % tolerance |
| `groundedness` | LLM-as-judge | Is the answer supported by the retrieved context? |
| `tool_efficiency` | Heuristic | Score is 1.0 for 2–4 tool calls, penalised outside that range |

---

## LangSmith traces

After running any script you'll find traces at [smith.langchain.com](https://smith.langchain.com):

- **Projects → `finqa-multiagent-demo`** — one trace per `run_pipeline` call with the full agent tree
- **Datasets & Experiments → `finqa-verified-tiny`** — evaluation runs with per-row metric scores

---

## Using the notebook

`notebooks/finqa_multiagent_langsmith_colab.ipynb` is the original self-contained Colab version. To run it locally:

```bash
pip install jupyter
jupyter notebook notebooks/finqa_multiagent_langsmith_colab.ipynb
```

Set your keys via Option B (`getpass`) or Option C (Colab Secrets) — **do not hardcode keys** and commit the file.

---

## Known limitations

- `extract_table_values` uses simple regex and line-matching; dense tables with no clear row labels will produce noisy results (see the `revision_count` retry in the supervisor).
- `numeric_match` tolerance is fixed at 1 %; some FinQA answers require rounding to match.
- The dataset is loaded fresh each run; for production use, cache the Parquet locally.

---

## License

MIT
