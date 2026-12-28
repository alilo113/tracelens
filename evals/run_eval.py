"""Run one or both independent TraceLens evaluation steps."""

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.eval_answer import run_evaluation as run_answer_evaluation
from evals.eval_ingestion import run_evaluation as run_ingestion_evaluation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TraceLens evaluation checks.")
    parser.add_argument(
        "--step",
        choices=("ingestion", "answer", "all"),
        default="all",
        help="Evaluation step to run (default: all).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Retrieval cutoff used by the ingestion evaluation.",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    return args


def run_selected_steps(step: str, top_k: int) -> list[dict[str, Any]]:
    if step == "ingestion":
        return [run_ingestion_evaluation(top_k=top_k)]
    if step == "answer":
        return [run_answer_evaluation()]
    return [
        run_ingestion_evaluation(top_k=top_k),
        run_answer_evaluation(),
    ]


def format_metric(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}"


def print_summary(summaries: list[dict[str, Any]]) -> None:
    headers = (
        "step",
        "pass",
        "fail",
        "dups",
        "recall_at_k",
        "hallucinated_citations",
        "abstention_accuracy",
    )
    rows = [
        (
            summary["step"],
            str(summary["passed"]),
            str(summary["failed"]),
            str(summary["dups"]),
            format_metric(summary["recall_at_k"]),
            str(summary["hallucinated_citations"]),
            format_metric(summary["abstention_accuracy"]),
        )
        for summary in summaries
    ]
    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]
    print(" | ".join(name.ljust(widths[index]) for index, name in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))

    failures = [
        (result["case_id"], stage)
        for summary in summaries
        for result in summary["results"]
        for stage in result["failures"]
    ]
    if failures:
        print("\nFailing cases:")
        for case_id, stage in failures:
            print(f"  {case_id}: {stage}")
    else:
        print("\nNo failing cases.")


def has_hard_gate_failure(summaries: list[dict[str, Any]]) -> bool:
    for summary in summaries:
        if summary["dups"] > 0 or summary["hallucinated_citations"] > 0:
            return True
        if any(
            "abstention_validation" in failure
            for result in summary["results"]
            for failure in result["failures"]
        ):
            return True
    return False


def main() -> int:
    args = parse_args()
    try:
        summaries = run_selected_steps(args.step, args.top_k)
    except Exception as error:
        print(f"Evaluation could not run: {type(error).__name__}: {error}")
        return 1

    print_summary(summaries)
    any_failures = any(summary["failed"] for summary in summaries)
    return 1 if any_failures or has_hard_gate_failure(summaries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
