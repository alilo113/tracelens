"""Deterministic, offline checks for log ingestion and retrieval."""

import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from rag import folder_watcher, retreval, vector_storage

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "ingestion_cases.jsonl"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class InMemoryIndex:
    """Small deterministic substitute for Pinecone used by offline evaluation."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, str]] = {}
        self.duplicate_ids = 0

    def upsert_records(
        self,
        *,
        namespace: str,
        records: list[dict[str, str]],
    ) -> None:
        del namespace
        for record in records:
            record_id = record["_id"]
            if record_id in self.records:
                self.duplicate_ids += 1
            self.records[record_id] = dict(record)

    def search(
        self,
        *,
        namespace: str,
        top_k: int,
        inputs: dict[str, str],
        filter: dict[str, Any] | None = None,
    ) -> SimpleNamespace:
        del namespace
        query_tokens = set(TOKEN_PATTERN.findall(inputs["text"].lower()))
        ranked_records = []
        for record_id, record in self.records.items():
            if not self._matches_filter(record, filter):
                continue
            text = record.get("chunked_logs", "").lower()
            score = len(query_tokens & set(TOKEN_PATTERN.findall(text)))
            if score:
                ranked_records.append((score, record_id, record))
        ranked_records.sort(key=lambda result: (-result[0], result[1]))
        hits = [
            SimpleNamespace(
                id=record_id,
                score=float(score),
                fields={"chunked_logs": record["chunked_logs"], **record},
            )
            for score, record_id, record in ranked_records[:top_k]
        ]
        return SimpleNamespace(result=SimpleNamespace(hits=hits))

    @staticmethod
    def _matches_filter(
        record: dict[str, str],
        filters: dict[str, Any] | None,
    ) -> bool:
        if not filters:
            return True
        for key, condition in filters.items():
            if not isinstance(condition, dict) or "$eq" not in condition:
                return False
            if record.get(key) != condition["$eq"]:
                return False
        return True


class InMemoryPinecone:
    def __init__(self, index: InMemoryIndex) -> None:
        self._index = index

    def index(self, name: str) -> InMemoryIndex:
        del name
        return self._index


def load_cases(path: Path = FIXTURE_PATH) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fixture_file:
        return [
            json.loads(line)
            for line in fixture_file
            if line.strip()
        ]


def check_boundary_content(
    case: dict[str, Any],
    index: InMemoryIndex,
) -> list[str]:
    content = "\n".join(
        record["chunked_logs"] for record in index.records.values()
    )
    failures = []
    for line in case.get("expected_preserved_lines", []):
        if line not in content:
            failures.append(f"boundary_safety: lost log line {line!r}")
    return failures


def check_metadata(
    case: dict[str, Any],
    index: InMemoryIndex,
) -> list[str]:
    expected_metadata = case.get("expected_metadata", {})
    if not expected_metadata:
        return []
    if not index.records:
        return ["metadata: expected metadata but ingestion produced no chunks"]

    records = list(index.records.values())
    failures = []
    for key, expected_value in expected_metadata.items():
        if not any(record.get(key) == expected_value for record in records):
            failures.append(
                f"metadata: expected {key}={expected_value!r} on an indexed chunk"
            )
    return failures


def run_retrieval_cases(
    case: dict[str, Any],
    top_k: int,
) -> tuple[int, int, list[str]]:
    expected_total = 0
    recalled_total = 0
    failures = []
    for retrieval_case in case.get("retrieval", []):
        expected_ids = set(retrieval_case.get("expected_chunk_ids", []))
        expected_total += len(expected_ids)
        result = retreval.vector_search(
            retrieval_case["query"],
            top_k=top_k,
            filters=retrieval_case.get("filters"),
        )
        retrieved_ids = {
            hit.id for hit in result.result.hits
        }
        recalled_total += len(expected_ids & retrieved_ids)
        if expected_ids - retrieved_ids:
            failures.append(
                "retrieval_recall: missed expected chunk IDs "
                + ", ".join(sorted(expected_ids - retrieved_ids))
            )
        if retrieval_case.get("expect_empty") and retrieved_ids:
            failures.append(
                "empty_filter: expected no matches, got "
                + ", ".join(sorted(retrieved_ids))
            )
    return recalled_total, expected_total, failures


def evaluate_case(case: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
    case_failures: list[str] = []
    index = InMemoryIndex()
    with tempfile.TemporaryDirectory(prefix="tracelens-eval-") as directory:
        input_dir = Path(directory) / "logs"
        input_dir.mkdir()
        log_path = input_dir / case["filename"]
        log_path.write_text(case["raw_logs"], encoding="utf-8")
        state_file = Path(directory) / "watcher-state.json"
        pinecone = InMemoryPinecone(index)

        with (
            patch.object(vector_storage, "get_or_create_index", return_value=index),
            patch.object(retreval, "pc", pinecone),
        ):
            folder_watcher.process_cycle(
                input_dir, state_file, folder_watcher.upsert_file_chunks
            )
            first_ids = set(index.records)
            folder_watcher.process_cycle(
                input_dir, state_file, folder_watcher.upsert_file_chunks
            )

            if not first_ids and case["raw_logs"].strip():
                case_failures.append("indexing: non-empty log produced no chunks")
            if index.duplicate_ids:
                case_failures.append(
                    f"watcher_idempotency: {index.duplicate_ids} duplicate chunk IDs"
                )
            case_failures.extend(check_boundary_content(case, index))
            case_failures.extend(check_metadata(case, index))
            recalled, expected, retrieval_failures = run_retrieval_cases(
                case, top_k
            )
            case_failures.extend(retrieval_failures)

    recall_at_k = recalled / expected if expected else 1.0
    return {
        "case_id": case["case_id"],
        "passed": not case_failures,
        "failures": case_failures,
        "dups": index.duplicate_ids,
        "recall_at_k": recall_at_k,
        "recalled": recalled,
        "expected": expected,
    }


def run_evaluation(top_k: int = 3) -> dict[str, Any]:
    cases = load_cases()
    results = (
        [evaluate_case(case, top_k=top_k) for case in cases]
        if cases
        else [
            {
                "case_id": "<fixture-set>",
                "passed": False,
                "failures": ["fixture_schema: no ingestion cases found"],
                "dups": 0,
                "recall_at_k": 0.0,
                "recalled": 0,
                "expected": 0,
            }
        ]
    )
    duplicate_count = sum(result["dups"] for result in results)
    expected_total = sum(result["expected"] for result in results)
    recalled_total = sum(result["recalled"] for result in results)
    return {
        "step": "ingestion",
        "results": results,
        "passed": sum(result["passed"] for result in results),
        "failed": sum(not result["passed"] for result in results),
        "dups": duplicate_count,
        "recall_at_k": (
            recalled_total / expected_total if expected_total else 1.0
        ),
        "hallucinated_citations": 0,
        "abstention_accuracy": None,
    }
