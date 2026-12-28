## Scoring Rubrics

### 1. Factual Consistency (Binary: 0 / 1)
- **1:** Every cited `chunk_id` is in the frozen context, and every claim matches the cited log lines (or properly abstains when no evidence exists).
  - *Example (1):* `{"status":"answer","cause":"DB pool exhausted","citations":["chk-12"]}` where `chk-12` is in context and says `pool exhausted`.
- **0:** Any hallucinated `chunk_id`, missing citation on an answer, or claim contradicted by the logs.
  - *Example (0):* `{"status":"answer","cause":"Redis OOM","citations":["chk-99"]}` where `chk-99` isn't in context (or `checkout-pool-cause` falsely abstaining when `chk-12` proves it).

### 2. Relevance & Evidence Alignment (Three-valued: -1 / 0 / 1)
- **1 (Entailment):** Directly targets the requested service/window and uses the matching evidence. 
- **0 (Neutral / Abstain):** Unrelated or missing logs -> cleanly abstains with no invented cause.
- **-1 (Contradiction):** Answers using another service's logs or contradicts the incident window.

### 3. Actionability (Scale: 1–3)
- **3:** Names the exact failing component/signal and concrete next check tied to evidence.
- **2:** Correct direction, generic next step.
- **1:** Vague restatement or bare refusal with no diagnostic value.