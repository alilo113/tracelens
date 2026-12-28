"""Evaluate grounded answer generation from frozen context bundles."""

import json
import re
from pathlib import Path
from typing import Any

from rag.retreval import generate_answer_from_context

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "answer_cases.jsonl"
CHUNK_ID_PATTERN = re.compile(r"\[([A-Za-z0-9_.-]+#\d{4})\]")


def load_cases(path: Path = FIXTURE_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fixture_file:
        return [
            json.loads(line)
            for line in fixture_file
            if line.strip()
        ]


def validate_fixture(case: dict[str, Any]) -> list[str]:
    failures = []
    if not isinstance(case.get("case_id"), str) or not case["case_id"]:
        failures.append("fixture_schema: case_id must be a non-empty string")
    if not isinstance(case.get("question"), str) or not case["question"]:
        failures.append("fixture_schema: question must be a non-empty string")
    chunks = case.get("frozen_chunks")
    if not isinstance(chunks, list):
        failures.append("fixture_schema: frozen_chunks must be a list")
        return failures
    for chunk in chunks:
        if (
            not isinstance(chunk, dict)
            or not isinstance(chunk.get("_id"), str)
            or not isinstance(chunk.get("chunked_logs"), str)
        ):
            failures.append(
                "fixture_schema: each frozen chunk requires _id and chunked_logs"
            )
            break
    if not isinstance(case.get("should_abstain"), bool):
        failures.append("fixture_schema: should_abstain must be boolean")
    return failures


def validate_response(
    answer: str,
    frozen_chunks: list[dict[str, Any]],
    should_abstain: bool,
) -> dict[str, Any]:
    payload = {"response": answer}
    schema_valid = (
        set(payload) == {"response"}
        and isinstance(payload["response"], str)
        and bool(payload["response"].strip())
    )
    available_ids = {chunk["_id"] for chunk in frozen_chunks}
    citations = CHUNK_ID_PATTERN.findall(answer)
    hallucinated = [citation for citation in citations if citation not in available_ids]
    abstained = answer.strip() == "insufficient_evidence"

    failures = []
    if not schema_valid:
        failures.append("response_schema: expected {'response': non-empty string}")
    if hallucinated:
        failures.append(
            "citation_validation: unknown cited chunk IDs "
            + ", ".join(hallucinated)
        )
    if should_abstain and not abstained:
        failures.append(
            "abstention_validation: expected exact insufficient_evidence"
        )
    elif not should_abstain and abstained:
        failures.append(
            "abstention_validation: abstained despite answerable frozen context"
        )
    return {
        "schema_valid": schema_valid,
        "hallucinated_citations": len(hallucinated),
        "abstained": abstained,
        "abstention_correct": abstained == should_abstain,
        "failures": failures,
    }


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    failures = validate_fixture(case)
    if failures:
        return {
            "case_id": case.get("case_id", "<unknown>"),
            "passed": False,
            "failures": failures,
            "hallucinated_citations": 0,
            "abstention_correct": False,
        }

    try:
        answer = generate_answer_from_context(
            case["question"],
            case["frozen_chunks"],
        )
    except Exception as error:
        failures.append(f"generation: {type(error).__name__}: {error}")
        return {
            "case_id": case["case_id"],
            "passed": False,
            "failures": failures,
            "hallucinated_citations": 0,
            "abstention_correct": False,
        }

    checks = validate_response(
        answer,
        case["frozen_chunks"],
        case["should_abstain"],
    )
    failures.extend(checks["failures"])
    return {
        "case_id": case["case_id"],
        "passed": not failures,
        "failures": failures,
        "answer": answer,
        "hallucinated_citations": checks["hallucinated_citations"],
        "abstention_correct": checks["abstention_correct"],
    }


def run_evaluation() -> dict[str, Any]:
    cases = load_cases()
    fixture_failures = []
    case_ids = [case.get("case_id") for case in cases]
    if len(case_ids) != len(set(case_ids)):
        fixture_failures.append("fixture_schema: duplicate case_id values")
    if not any(not case.get("frozen_chunks") for case in cases):
        fixture_failures.append("fixture_schema: suite requires an empty-context case")
    if not any(case.get("hostile_log_line") for case in cases):
        fixture_failures.append("fixture_schema: suite requires a hostile log case")

    results = [evaluate_case(case) for case in cases]
    if not results:
        results.append(
            {
                "case_id": "<fixture-set>",
                "passed": False,
                "failures": ["fixture_schema: no answer cases found", *fixture_failures],
                "hallucinated_citations": 0,
                "abstention_correct": False,
            }
        )
    elif fixture_failures:
        results[0]["passed"] = False
        results[0]["failures"].extend(fixture_failures)
    passed_abstentions = sum(
        result["abstention_correct"] for result in results
    )
    return {
        "step": "answer",
        "results": results,
        "passed": sum(result["passed"] for result in results),
        "failed": sum(not result["passed"] for result in results),
        "dups": 0,
        "recall_at_k": None,
        "hallucinated_citations": sum(
            result["hallucinated_citations"] for result in results
        ),
        "abstention_accuracy": (
            passed_abstentions / len(results) if results else 1.0
        ),
    }
