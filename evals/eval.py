import os
import asyncio

from dotenv import load_dotenv
from openai import AsyncOpenAI

try:
    from ragas.llms import llm_factory  # type: ignore[import-not-found]
    from ragas.metrics.collections import Faithfulness  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError("Ragas is not installed. Run: pip install ragas") from exc

load_dotenv()

async def main():
    client = AsyncOpenAI(
        api_key= os.environ.get("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
    )

    llm = llm_factory("gemini-3.5-flash-lite", client=client, max_tokens=4096)
    scorer = Faithfulness(llm=llm)

    CONTEXT = [
        "2026-12-09 14:01:58 WARN checkout-api: active connections 49/50\n"
        "2026-12-09 14:02:07 INFO checkout-api: request completed status=200 latency=214ms\n"
        "2026-12-09 14:02:11 ERROR checkout-api: timeout acquiring connection from pool"
    ]

    RESPONSE = (
    "Based on the log evidence:\n\n"
    "- At `2026-12-09 14:01:58`, `checkout-api` logged a warning showing active "
    "connections at `49/50` [incident_logs-8].\n"
    "- At `2026-12-09 14:02:11`, `checkout-api` encountered an error: "
    "`timeout acquiring connection from pool` [incident_logs-8].\n\n"
    "**Likely Cause:** High confidence. The connection pool for `checkout-api` was "
    "nearly exhausted (reaching 49 out of 50 active connections just prior to the "
    "timeout), leading to connection acquisition failures when subsequent requests "
    "attempted to pull from a saturated pool [incident_logs-8].")

    scores = []
    for _ in range(3):
        result = await scorer.ascore(
            user_input="Why did checkout-api fail with a timeout acquiring a connection from the pool around 14:02 on 2026-12-09?",
            response=RESPONSE,
            retrieved_contexts=CONTEXT,
        )
        scores.append(result.value)
    return scores


if __name__ == "__main__":
    result = asyncio.run(main())
    print("faithfulness:", result.value)