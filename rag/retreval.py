import os
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
INDEX_NAME = "tracelens-index"
NAMESPACE = "tracelens-namespace"

def vector_search(query_text: str, top_k: int = 3):
    """Search the TraceLens Pinecone index for the most relevant log chunks."""
    index = pc.index(INDEX_NAME)
    return index.search(
        namespace=NAMESPACE,
        top_k=top_k,
        inputs={"text": query_text},
    )