"""Run one FinQA example end-to-end and print the result.

Usage:
    python scripts/run_single.py
    python scripts/run_single.py --index 2   # pick a different dataset row
"""

import argparse

from datasets import load_dataset

from finqa_agent.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run a single FinQA pipeline example.")
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Row index into the Aiera/finqa-verified test split (default: 0)",
    )
    args = parser.parse_args()

    ds = load_dataset("Aiera/finqa-verified", split="test")
    row = ds[args.index]

    print("=" * 70)
    print("QUESTION :", row["question"])
    print("=" * 70)
    out = run_pipeline(question=row["question"], context=row["context"])
    print("=" * 70)
    print("FINAL ANSWER :", out["answer"])
    print("REFERENCE    :", row["answer"])
    print("CALCULATION  :", out["calculation"])
    print("CRITIQUE     :", out["critique"])
    print("=" * 70)
    print("\n→ Trace in LangSmith: Projects → finqa-multiagent-demo")


if __name__ == "__main__":
    main()
