import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Index, Pinecone

if __package__:
    from .chunker import chunk_logs
else:
    from chunker import chunk_logs

load_dotenv()

INDEX_NAME = "tracelens-index"
NAMESPACE = "tracelens-namespace"
FIELD_NAME = "chunked_logs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BATCH_SIZE = 96

logger = logging.getLogger(__name__)
_client: Pinecone | None = None
_index: Index | None = None


def get_pinecone_client() -> Pinecone:
    global _client
    if _client is None:
        api_key = os.environ.get("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is required for indexing")
        _client = Pinecone(api_key=api_key)
    return _client


def get_or_create_index(recreate_index: bool = False) -> Index:
    global _index
    if _index is not None and not recreate_index:
        return _index

    client = get_pinecone_client()
    existing = [index.name for index in client.list_indexes()]
    if recreate_index and INDEX_NAME in existing:
        client.delete_index(INDEX_NAME)
        existing.remove(INDEX_NAME)

    if INDEX_NAME not in existing:
        client.create_index_for_model(
            name=INDEX_NAME,
            cloud="aws",
            region="us-east-1",
            embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": FIELD_NAME},
            },
        )

    _index = client.Index(INDEX_NAME)
    return _index


def upsert_records(records: list[dict[str, str]]) -> int:
    if not records:
        return 0

    index = get_or_create_index()
    for batch_number, offset in enumerate(range(0, len(records), BATCH_SIZE), start=1):
        batch = records[offset : offset + BATCH_SIZE]
        index.upsert_records(namespace=NAMESPACE, records=batch)
        logger.info("Upserted batch %d: %d records", batch_number, len(batch))

    return len(records)


def initialize_and_upsert_vector_store(recreate_index: bool = False) -> str:
    get_or_create_index(recreate_index=recreate_index)
    records: list[dict[str, str]] = []
    for filename in ["incident_logs.log"]:
        path = DATA_DIR / filename
        for i, doc in enumerate(chunk_logs(path)):
            records.append({
                "_id": f"{path.name}#{i:04d}",
                FIELD_NAME: doc,
                "source": path.name,
                "source_type": "log",
            })

    upsert_records(records)

    return f"Successfully upserted {len(records)} records to Pinecone!"


if __name__ == "__main__":
    print(initialize_and_upsert_vector_store())