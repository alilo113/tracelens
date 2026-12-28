"""Evaluate the TraceLens RAG pipeline with Ragas.

For every question in evals/questions.json this script:
  1. retrieves chunks from the index        (retrieve_chunks)
  2. generates an answer from those chunks  (generate_answer)
  3. scores the answer with Ragas           (score_question)

It then prints the average of each metric and saves every question, answer,
chunk list and score to evals/results/ so you can read what the model did.

Run from the project root:  python evals/eval.py
"""

import asyncio
import json
import os
import statistics
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI

try:
    from ragas.embeddings import GoogleEmbeddings  # type: ignore[import-not-found]
    from ragas.llms import llm_factory  # type: ignore[import-not-found]
    from ragas.metrics.collections import (  # type: ignore[import-not-found]
        AnswerRelevancy,
        ContextPrecisionWithoutReference,
        Faithfulness,
    )
except ImportError as exc:
    raise RuntimeError("Ragas is not installed. Run: pip install ragas") from exc

load_dotenv()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

QUESTIONS_FILE = Path("evals/questions.json")
RESULTS_DIR = Path("evals/results")

JUDGE_MODEL = "gemini-3.5-flash-lite"
GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
PAUSE_SECONDS = 1.5  # pause between judge calls to avoid rate limits


# ---------------------------------------------------------------------------
# The two functions you must connect to your own pipeline
# ---------------------------------------------------------------------------

def retrieve_chunks(question: str) -> list[str]:
    """Return the TEXT of the chunks your pipeline retrieves for `question`.

    Connect this to your existing retrieval code, for example:

        from rag.retrieval import retrieve
        return [hit.text for hit in retrieve(question)]

    It must search the same index and namespace the watcher writes to
    (tracelens-index / tracelens-namespace).
    """
    raise NotImplementedError("Connect retrieve_chunks() to your retrieval code.")


def generate_answer(question: str, chunks: list[str]) -> str:
    """Return the answer your pipeline generates from `question` and `chunks`.

    Connect this to your existing answer-generation code, for example:

        from rag.generation import answer
        return answer(question, chunks)
    """
    raise NotImplementedError("Connect generate_answer() to your generation code.")


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def load_questions() -> list[str]:
    """Read the list of questions from the JSON file."""
    with QUESTIONS_FILE.open(encoding="utf-8") as file:
        return json.load(file)["questions"]


def build_scorers() -> dict:
    """Create the three Ragas metrics, all judged by the same Gemini model."""
    api_key = os.environ.get("GEMINI_API_KEY")

    client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_OPENAI_URL)
    judge = llm_factory(JUDGE_MODEL, client=client, max_tokens=4096)
    embeddings = GoogleEmbeddings(client=genai.Client(api_key=api_key))

    return {
        "faithfulness": Faithfulness(llm=judge),
        "response_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": ContextPrecisionWithoutReference(llm=judge),
    }


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

async def score_question(scorers: dict, question: str, answer: str, chunks: list[str]) -> dict[str, float]:
    """Score one answer on all three metrics."""
    faithfulness = await scorers["faithfulness"].ascore(
        user_input=question, response=answer, retrieved_contexts=chunks
    )
    await asyncio.sleep(PAUSE_SECONDS)

    relevancy = await scorers["response_relevancy"].ascore(
        user_input=question, response=answer
    )
    await asyncio.sleep(PAUSE_SECONDS)

    precision = await scorers["context_precision"].ascore(
        user_input=question, response=answer, retrieved_contexts=chunks
    )
    await asyncio.sleep(PAUSE_SECONDS)

    return {
        "faithfulness": float(faithfulness.value),
        "response_relevancy": float(relevancy.value),
        "context_precision": float(precision.value),
    }


async def evaluate_question(scorers: dict, question: str) -> dict:
    """Run the full pipeline for one question and return a record of what happened.

    A failure on one question is recorded and does not stop the whole run.
    """
    try:
        chunks = retrieve_chunks(question)
        answer = generate_answer(question, chunks)
        scores = await score_question(scorers, question, answer, chunks)
        return {"question": question, "answer": answer, "chunks": chunks, "scores": scores}
    except NotImplementedError:
        raise  # a setup mistake: stop and tell the user
    except Exception as error:  # noqa: BLE001 - keep going on other questions
        print(f"  failed: {error}")
        return {"question": question, "error": str(error)}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def summarize(records: list[dict]) -> dict[str, dict]:
    """Average each metric over the questions that were scored successfully."""
    scored = [record["scores"] for record in records if "scores" in record]
    summary = {}

    for metric in ("faithfulness", "response_relevancy", "context_precision"):
        values = [scores[metric] for scores in scored]
        summary[metric] = {
            "mean": statistics.mean(values) if values else None,
            "stdev": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values),
        }
    return summary


def print_summary(summary: dict[str, dict], total_questions: int) -> None:
    """Print the averages in a small readable table."""
    print(f"\nResults ({total_questions} questions)")
    print("-" * 52)
    for metric, stats in summary.items():
        if stats["mean"] is None:
            print(f"{metric:<20} no scores")
            continue
        spread = f"  (std {stats['stdev']:.2f})" if stats["stdev"] is not None else ""
        print(f"{metric:<20} {stats['mean']:.2f}{spread}  n={stats['n']}")


def save_results(records: list[dict], summary: dict[str, dict]) -> Path:
    """Save everything to a timestamped JSON file and return its path."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"eval-{stamp}.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump({"summary": summary, "records": records}, file, indent=2, ensure_ascii=False)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    questions = load_questions()
    scorers = build_scorers()

    records = []
    for number, question in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {question}")
        records.append(await evaluate_question(scorers, question))

    summary = summarize(records)
    print_summary(summary, total_questions=len(questions))

    path = save_results(records, summary)
    print(f"\nSaved details to {path}")


if __name__ == "__main__":
    asyncio.run(main())
