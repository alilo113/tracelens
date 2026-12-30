import unittest
from types import SimpleNamespace

from rag.retreval import _bm25_search, _fetch_all_indexed_chunks


LOG_LINE = (
    "2026-12-09 14:02:11 ERROR checkout-api: "
    "timeout acquiring connection from pool"
)


class RetrievalTests(unittest.TestCase):
    def test_bm25_finds_matching_log_line_across_indexed_chunks(self) -> None:
        chunks = [
            {"_id": "incident_logs.log#0000", "chunked_logs": LOG_LINE},
            {
                "_id": "incident_logs.log#0001",
                "chunked_logs": (
                    "2026-12-09 14:03:00 INFO billing-api: request completed"
                ),
            },
            {
                "_id": "incident_logs.log#0002",
                "chunked_logs": "2026-12-10 09:00:00 ERROR auth-api: invalid token",
            },
        ]

        matches = _bm25_search(
            "Why did checkout-api time out acquiring a connection around "
            "14:02 on 2026-12-09?",
            chunks,
        )

        self.assertEqual(matches[0]["_id"], "incident_logs.log#0000")

    def test_fetch_all_indexed_chunks_reads_every_listed_page(self) -> None:
        class FakeIndex:
            def list(self, *, namespace: str) -> list[SimpleNamespace]:
                assert namespace == "tracelens-namespace"
                return [
                    SimpleNamespace(vectors=[SimpleNamespace(id="chunk-1")]),
                    SimpleNamespace(vectors=[SimpleNamespace(id="chunk-2")]),
                ]

            def fetch(
                self,
                *,
                ids: list[str],
                namespace: str,
            ) -> SimpleNamespace:
                assert namespace == "tracelens-namespace"
                return SimpleNamespace(
                    vectors={
                        chunk_id: SimpleNamespace(
                            metadata={
                                "chunked_logs": (
                                    LOG_LINE if chunk_id == "chunk-1" else "another log line"
                                )
                            }
                        )
                        for chunk_id in ids
                    }
                )

        chunks = _fetch_all_indexed_chunks(FakeIndex())  # type: ignore[arg-type]

        self.assertEqual(
            {chunk["_id"] for chunk in chunks},
            {"chunk-1", "chunk-2"},
        )
