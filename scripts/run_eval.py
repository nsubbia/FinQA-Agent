"""Run the full LangSmith evaluation suite over the finqa-verified-tiny dataset.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --rows 10   # evaluate more rows
"""

import argparse
import time

import pandas as pd
from datasets import load_dataset
from langsmith import Client
from langsmith.evaluation import evaluate

from finqa_agent.evaluators import groundedness_judge, numeric_match, tool_efficiency
from finqa_agent.pipeline import run_pipeline

DATASET_NAME = "finqa-verified-tiny"


def ensure_dataset(client: Client, df: pd.DataFrame) -> None:
    try:
        existing = client.read_dataset(dataset_name=DATASET_NAME)
        print(f"[langsmith] dataset '{DATASET_NAME}' already exists ({existing.id})")
    except Exception:
        ds_obj = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Tiny verified slice of Aiera/finqa-verified for the tutorial.",
        )
        for _, row in df.iterrows():
            client.create_example(
                inputs={"question": row["question"], "context": row["context"]},
                outputs={"answer": str(row["answer"])},
                dataset_id=ds_obj.id,
            )
        print(f"[langsmith] created dataset '{DATASET_NAME}' with {len(df)} examples")


def main():
    parser = argparse.ArgumentParser(description="Run LangSmith eval on FinQA agent.")
    parser.add_argument(
        "--rows", type=int, default=5, help="Number of dataset rows to evaluate (default: 5)"
    )
    args = parser.parse_args()

    ds = load_dataset("Aiera/finqa-verified", split="test")
    df = ds.to_pandas().head(args.rows).copy()
    df["answer"] = df["answer"].astype(str)
    print(f"[data] loaded {len(df)} examples")

    client = Client()
    ensure_dataset(client, df)

    def _target(inputs: dict) -> dict:
        return run_pipeline(question=inputs["question"], context=inputs["context"])

    results = evaluate(
        _target,
        data=DATASET_NAME,
        evaluators=[numeric_match, groundedness_judge, tool_efficiency],
        experiment_prefix="finqa-multiagent",
        max_concurrency=2,
        metadata={
            "graph_version": "v1.0",
            "supervisor_model": "gpt-4o-mini",
            "writer_model": "gpt-4o",
        },
    )

    time.sleep(5)  # let LangSmith ingest writes

    rows = []
    for r in results:
        out_ans = (r.get("run").outputs or {}).get("answer", "") if r.get("run") else ""
        ref_ans = (r.get("example").outputs or {}).get("answer", "") if r.get("example") else ""
        scores = {
            er.key: er.score
            for er in r.get("evaluation_results", {}).get("results", [])
        }
        rows.append(
            {
                "question": ((r.get("example").inputs or {}).get("question", ""))[:80],
                "predicted": str(out_ans)[:60],
                "reference": str(ref_ans)[:20],
                "numeric_match": scores.get("numeric_match"),
                "groundedness": scores.get("groundedness"),
                "tool_efficiency": scores.get("tool_efficiency"),
            }
        )

    summary = pd.DataFrame(rows)
    print("\n=== EVAL SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== AGGREGATE ===")
    print(summary[["numeric_match", "groundedness", "tool_efficiency"]].mean().round(3))
    print("\n→ Full results: LangSmith → Datasets & Experiments →", DATASET_NAME)


if __name__ == "__main__":
    main()
