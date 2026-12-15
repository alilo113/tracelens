import os
import asyncio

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


async def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

    llm = llm_factory("gemini-3.5-flash-lite", client=client, max_tokens=4096)
    embeddings = GoogleEmbeddings(client=genai.Client(api_key=api_key))
    faithfulness_scorer = Faithfulness(llm=llm)
    relevancy_scorer = AnswerRelevancy(llm=llm, embeddings=embeddings)
    precision_scorer = ContextPrecisionWithoutReference(llm=llm)

    context = [
        "Based on the provided logs, preceding the timeout error, `checkout-api` had a warning showing active connections at `49/50` at 2026-12-09 14:01:58 (`incident_logs-8`)."
    ]

    response = (
        "Based on the logs, the timeout acquiring connection from the pool happened around 14:02 because active connections had reached 49/50 just prior to the error [incident_logs-2]."
    )
    user_input = (
        "Why did checkout-api experience a timeout acquiring a connection from the pool around 14:02 on 2026-12-09?"
    )

    scores: dict[str, list[float]] = {
        "faithfulness": [],
        "response_relevancy": [],
        "context_precision": [],
    }

    for i in range(1):
        faithfulness_result = await faithfulness_scorer.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=context,
        )
        await asyncio.sleep(1.5)

        relevancy_result = await relevancy_scorer.ascore(
            user_input=user_input,
            response=response,
        )
        await asyncio.sleep(1.5)

        precision_result = await precision_scorer.ascore(
            user_input=user_input,
            response=response,
            retrieved_contexts=context,
        )
        await asyncio.sleep(1.5)

        scores["faithfulness"].append(faithfulness_result.value)
        scores["response_relevancy"].append(relevancy_result.value)
        scores["context_precision"].append(precision_result.value)

        return scores

if __name__ == "__main__":
    result = asyncio.run(main())
    for metric, values in result.items():
        print(f"{metric}: {values}")