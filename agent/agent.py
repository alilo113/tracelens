"""TraceLens agent: create_agent + Gemini, with the RAG pipeline as its only tool."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are TraceLens, an incident investigation assistant. "
    "For any question about incidents, errors, logs or system behavior, "
    "call rag_tool. Never answer those questions from your own knowledge. "
    "For greetings or questions about what you can do, reply briefly without the tool."
)


@tool(return_direct=True)  # the tool's answer goes straight back to the user, unchanged
def rag_tool(question: str) -> str:
    """Search the indexed incident logs and return a cited answer, or
    'insufficient_evidence' if the logs do not support one. Use this for any
    question about incidents, errors, or system behavior."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    from rag.retreval import answer_question

    return answer_question(question.strip())


def create_tracelens_agent():
    """Build the agent. Does not run anything."""
    model = ChatGoogleGenerativeAI(
        model=MODEL,
        temperature=0,
        google_api_key=os.environ["GEMINI_API_KEY"],
    )
    return create_agent(
        model=model,
        tools=[rag_tool],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=MemorySaver(),
    )


def _as_text(content) -> str:
    """Gemini can return a string or a list of content blocks; always give back text."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


def ask(agent, message: str, thread_id: str = "default") -> str:
    """Send one user message to the agent and return the final text."""
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        {"messages": [{"role": "user", "content": message}]},
        config=config,
    )
    return _as_text(response["messages"][-1].content)


if __name__ == "__main__":
    agent = create_tracelens_agent()
    for question in [
        "Why did checkout-api time out acquiring a connection around 14:02 on 2026-12-09?",
        "What happened to inventory-service on 2026-12-09?",
        "Hi, what can you do?",
    ]:
        print(f"> {question}")
        print(ask(agent, question), "\n")