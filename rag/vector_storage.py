import os
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

from chunker import chunk_logs

load_dotenv()

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

INDEX_NAME = "tracelens-index"
NAMESPACE = "tracelens-namespace"
FIELD_NAME = "chunked_logs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def initialize_and_upsert_vector_store(recreate_index: bool = True):
    existing = [idx.name for idx in pc.list_indexes()]
    if recreate_index and INDEX_NAME in existing:
        pc.delete_index(INDEX_NAME)
        existing.remove(INDEX_NAME)

    if INDEX_NAME not in existing:
        pc.create_index_for_model(
            name=INDEX_NAME,
            cloud="aws",
            region="us-east-1",
            embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": FIELD_NAME},
            },
        )

    index = pc.Index(INDEX_NAME)

    records = []
    for filename in ["incident_logs.log"]:          # add your SSH log file here too if you want it
        path = DATA_DIR / filename
        for i, doc in enumerate(chunk_logs(path)):
            records.append({
                "_id": f"{path.stem}-{i}",           # unique per file, no collisions
                FIELD_NAME: doc,
                "source": path.name,
            })

    batch_size = 96
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        index.upsert_records(namespace=NAMESPACE, records=batch)
        print(f"Upserted batch {i // batch_size + 1}: {len(batch)} records")

    return f"Successfully upserted {len(records)} records to Pinecone!"


if __name__ == "__main__":
    print(initialize_and_upsert_vector_store())