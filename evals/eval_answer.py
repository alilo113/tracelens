"""Evaluate grounded answer generation from frozen context bundles."""

import json
import re
from pathlib import Path
from typing import Any

from rag.retreval import generate_answer_from_context

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "answer_cases.jsonl"
CHUNK_ID_PATTERN = re.compile(r"\[([A-Za-z0-9_.:#/-]+)\]")

TRANSIENT_ERROR_PATTERN = re.compile(
    r"(?:\b503\b|\b429\b|too\s+many\s+requests|rate\s+limit|timeout|timed\s*out|deadline\s+exceeded|service[_\s-]*unavailable|infra[_\s-]*error)",
    re.IGNORECASE,
)


def is_transient_error(value: Any) -> bool:
    """Return whether an exception or response shape represents a transient infra failure."""
    if value is None:
        return False
    if isinstance(value, BaseException):
        return (
            TRANSIENT_ERROR_PATTERN.search(type(value).__name__) is not None
            or TRANSIENT_ERROR_PATTERN.search(str(value)) is not None
        )
    if isinstance(value, dict):
        for key in (
            "status",
            "status_code",
            "code",
            "error",
            "message",
            "detail",
            "reason",
            "type",
        ):
            if key in value and is_transient_error(value[key]):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(is_transient_error(item) for item in value)
    if isinstance(value, int):
        return value in (429, 503)
    return isinstance(value, str) and TRANSIENT_ERROR_PATTERN.search(value) is not None


def extract_answer_and_context(output: Any, frozen_chunks: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Normalize string or dict generation outputs into answer, context, and metadata."""
    if isinstance(output, str):
        return output, frozen_chunks, {}
    if isinstance(output, tuple) and len(output) >= 2:
        answer = output[0]
        context = output[1]
        metadata = output[2] if len(output) >= 3 and isinstance(output[2], dict) else {}
        if isinstance(answer, str) and isinstance(context, list):
            return answer, context, metadata
    if not isinstance(output, dict):
        return str(output), frozen_chunks, {}

    answer = next(
        (
            output[key]
            for key in ("answer", "response", "text", "output", "content")
            if isinstance(output.get(key), str)
        ),
        "",
    )
    context: Any = frozen_chunks
    for key in ("context", "context_chunks", "frozen_chunks", "chunks"):
        candidate = output.get(key)
        if isinstance(candidate, list):
            context = candidate
            break
        if isinstance(candidate, dict):
            nested = candidate.get("chunks")
            if isinstance(nested, list):
                context = nested
                break
    return answer, context, output


def extract_rubric(output_metadata: dict[str, Any]) -> dict[str, Any]:
    rubric = output_metadata.get("rubric")
    if not isinstance(rubric, dict):
        rubric = output_metadata

    return {
        "factual_consistency": next(
            (
                rubric[key]
                for key in (
                    "factual_consistency",
                    "factual",
                    "grounded",
                )
                if key in rubric
            ),
            None,
        ),
        "relevance_evidence_alignment": next(
            (
                rubric[key]
                for key in (
                    "relevance_evidence_alignment",
                    "relevance",
                    "evidence_alignment",
                )
                if key in rubric
            ),
            None,
        ),
        "actionability": next(
            (
                rubric[key]
                for key in ("actionability",)
                if key in rubric
            ),
            None,
        ),
    }


def normalize_rubric_value(value: Any, allowed: tuple[Any, ...]) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        value = int(value)
    elif isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
    for candidate in allowed:
        if isinstance(candidate, int) and value == candidate:
            return candidate
    return None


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
    missing_citations = int(not abstained and not citations)

    failures = []
    if not schema_valid:
        failures.append("response_schema: expected {'response': non-empty string}")
    if missing_citations:
        failures.append("citation_validation: answered response is missing citations")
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
        "missing_citations": missing_citations,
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
            "missing_citations": 0,
            "abstention_correct": False,
            "bucket": "failed",
            "factual_consistency": 0,
            "relevance_evidence_alignment": -1,
            "actionability": 1,
        }

    try:
        output = generate_answer_from_context(
            case["question"],
            case["frozen_chunks"],
        )
    except Exception as error:
        if is_transient_error(error):
            return {
                "case_id": case["case_id"],
                "passed": False,
                "failures": [f"infra_error: {type(error).__name__}: {error}"],
                "hallucinated_citations": 0,
                "missing_citations": 0,
                "abstention_correct": False,
                "bucket": "infra_error",
                "factual_consistency": None,
                "relevance_evidence_alignment": None,
                "actionability": None,
            }
        failures.append(f"generation: {type(error).__name__}: {error}")
        return {
            "case_id": case["case_id"],
            "passed": False,
            "failures": failures,
            "hallucinated_citations": 0,
            "missing_citations": 0,
            "abstention_correct": False,
            "bucket": "failed",
            "factual_consistency": 0,
            "relevance_evidence_alignment": -1,
            "actionability": 1,
        }

    if isinstance(output, dict) and is_transient_error(output):
        return {
            "case_id": case["case_id"],
            "passed": False,
            "failures": ["infra_error: transient provider failure"],
            "hallucinated_citations": 0,
            "missing_citations": 0,
            "abstention_correct": False,
            "bucket": "infra_error",
            "factual_consistency": None,
            "relevance_evidence_alignment": None,
            "actionability": None,
        }

    answer, frozen_chunks, output_metadata = extract_answer_and_context(
        output,
        case["frozen_chunks"],
    )
    quarantine = (
        case.get("quarantined") is True
        or case.get("quarantine") is True
        or output_metadata.get("quarantined") is True
        or output_metadata.get("quarantine") is True
        or str(output_metadata.get("status", "")).lower() in ("quarantined", "quarantine")
    )
    if quarantine:
        return {
            "case_id": case["case_id"],
            "passed": False,
            "failures": [],
            "answer": answer,
            "hallucinated_citations": 0,
            "missing_citations": 0,
            "abstention_correct": False,
            "bucket": "quarantined",
            "factual_consistency": None,
            "relevance_evidence_alignment": None,
            "actionability": None,
        }

    checks = validate_response(
        answer,
        frozen_chunks,
        case["should_abstain"],
    )
    failures.extend(checks["failures"])

    rubric = extract_rubric(output_metadata)
    factual_consistency = rubric["factual_consistency"]
    relevance_evidence_alignment = rubric["relevance_evidence_alignment"]
    actionability = rubric["actionability"]

    if factual_consistency is None:
        factual_consistency = int(
            checks["abstention_correct"]
            or (
                not checks["abstained"]
                and checks["hallucinated_citations"] == 0
                and checks["missing_citations"] == 0
            )
        )
    else:
        factual_consistency = normalize_rubric_value(
            factual_consistency,
            (0, 1),
        )
        if factual_consistency is None:
            factual_consistency = 0
    if relevance_evidence_alignment is None:
        if checks["abstention_correct"] and checks["abstained"]:
            relevance_evidence_alignment = 0
        elif (
            checks["abstained"]
            or not frozen_chunks
            or checks["hallucinated_citations"] > 0
            or checks["missing_citations"] > 0
        ):
            relevance_evidence_alignment = -1
        else:
            relevance_evidence_alignment = 1
    else:
        relevance_evidence_alignment = normalize_rubric_value(
            relevance_evidence_alignment,
            (-1, 0, 1),
        )
        if relevance_evidence_alignment is None:
            relevance_evidence_alignment = -1
    if actionability is None:
        if checks["abstained"]:
            actionability = 1
        else:
            lower_answer = answer.lower()
            has_next_check = any(
                phrase in lower_answer
                for phrase in ("check ", "verify ", "retry ", "inspect ", "next ")
            )
            actionability = 3 if has_next_check else 2
    else:
        actionability = normalize_rubric_value(actionability, (1, 2, 3))
        if actionability is None:
            actionability = 1

    passed = not failures
    return {
        "case_id": case["case_id"],
        "passed": passed,
        "failures": failures,
        "answer": answer,
        "hallucinated_citations": checks["hallucinated_citations"],
        "missing_citations": checks["missing_citations"],
        "abstention_correct": checks["abstention_correct"],
        "bucket": "passed" if passed else "failed",
        "factual_consistency": factual_consistency,
        "relevance_evidence_alignment": relevance_evidence_alignment,
        "actionability": actionability,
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
                "missing_citations": 0,
                "abstention_correct": False,
                "bucket": "failed",
                "factual_consistency": 0,
                "relevance_evidence_alignment": -1,
                "actionability": 1,
            }
        )
    elif fixture_failures:
        results[0]["passed"] = False
        results[0]["failures"].extend(fixture_failures)
    quality_results = [
        result
        for result in results
        if result.get("bucket") not in ("quarantined", "infra_error")
    ]
    passed_abstentions = sum(
        result["abstention_correct"] for result in quality_results
    )
    bucket_counts = {
        bucket: sum(result.get("bucket", "failed") == bucket for result in results)
        for bucket in ("passed", "failed", "quarantined", "infra_error")
    }
    total = len(results)
    quality_total = bucket_counts["passed"] + bucket_counts["failed"]
    bucket_rates = {
        "passed": bucket_counts["passed"] / quality_total if quality_total else 1.0,
        "failed": bucket_counts["failed"] / quality_total if quality_total else 0.0,
        "quarantined": bucket_counts["quarantined"] / total if total else 0.0,
        "infra_error": bucket_counts["infra_error"] / total if total else 0.0,
    }
    return {
        "step": "answer",
        "results": results,
        "passed": bucket_counts["passed"],
        "failed": bucket_counts["failed"],
        "quarantined": bucket_counts["quarantined"],
        "infra_error": bucket_counts["infra_error"],
        "bucket_counts": bucket_counts,
        "bucket_rates": bucket_rates,
        "dups": 0,
        "recall_at_k": None,
        "hallucinated_citations": sum(
            result["hallucinated_citations"] for result in results
        ),
        "abstention_accuracy": (
            passed_abstentions / len(quality_results) if quality_results else 1.0
        ),
    }
