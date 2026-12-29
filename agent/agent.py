import sys
from pathlib import Path

from langchain_core.tools import tool

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# @tool
def rag_tool(question: str) -> str:
    """Answer a question using the existing TraceLens RAG retrieval and generation pipeline."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    from rag.retreval import answer_question

    return answer_question(question.strip())

print(rag_tool("Why did checkout-api time out acquiring a connection around 14:02 on 2026-12-09?"))