# TraceLens

TraceLens is an incident-diagnosis assistant that searches indexed service logs and uses Google Gemini to answer questions from the retrieved evidence.

It provides:

- Automatic indexing of `.log` files placed in `data/`
- Chunked log ingestion with Pinecone vector storage
- Evidence-grounded answers through a FastAPI endpoint
- Source chunk IDs in prompts and answers where available
- Incremental indexing that processes only new or changed files
- Docker Compose services for the API and background indexer
- Ragas-based evaluation scripts for faithfulness and retrieval quality

TraceLens is intended to suggest diagnoses from available evidence; it does not perform incident remediation or change infrastructure.

## How it works

1. The folder watcher scans `data/` every 60 seconds.
2. `.log` files are hashed and split into chunks.
3. New or changed chunks are upserted into the `tracelens-index` Pinecone index under the `tracelens-namespace` namespace.
4. A persistent state file, `data/.indexed_files.json`, prevents unchanged files from being indexed repeatedly.
5. `POST /` receives an incident question.
6. TraceLens retrieves the three most relevant chunks and sends them with the question to Gemini.
7. The response is generated strictly from the retrieved context.

```text
data/*.log --> folder watcher --> chunking --> Pinecone
                                                   |
                                                 retrieve
                                                   |
client --> POST / --> FastAPI --> Gemini --> grounded response
```

## Requirements

- Python 3.12
- Docker and Docker Compose for containerized setup
- A Pinecone API key
- A Google Gemini API key
- Optional LangSmith credentials for tracing

## Configuration

Create a `.env` file in the project root:

```dotenv
PINECONE_API_KEY=your-pinecone-api-key
GEMINI_API_KEY=your-gemini-api-key

# Optional LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=tracelens
```

Never commit `.env` or real API keys.

### Key defaults

| Setting | Default |
| --- | --- |
| Pinecone index | `tracelens-index` |
| Pinecone namespace | `tracelens-namespace` |
| Pinecone embedding model | `llama-text-embed-v2` |
| Poll interval | 60 seconds |
| Chunk size | 1000 characters |
| Chunk overlap | 10 characters |
| Gemini answer model | `gemini-3.5-flash-lite` |

## Quick start with Docker Compose

The Docker setup runs two services:

- `api`: FastAPI and Uvicorn on port 8000
- `indexer`: the folder watcher

Before starting the containers, create the `.env` file and add `.log` files to `data/`.

```sh
docker compose up --build -d
```

Confirm that both services are running:

```sh
docker compose ps
docker compose logs -f api indexer
```

Stop the services:

```sh
docker compose down
```

The API will be available at `http://localhost:8000`.

> The current Docker image definition expects a root `requirements.txt`. The repository currently provides dependency metadata in `docs/requirements.txt`; copy or adapt it to `requirements.txt` before building if that file is not present in your checkout.

## Local development

Create and activate a virtual environment, then install the dependencies:

```sh
python -m venv .venv
.venv\Scripts\activate
pip install -r docs\requirements.txt
pip install pytest ragas openai
```

PowerShell users can start the API with:

```sh
uvicorn server:app --host 0.0.0.0 --port 8000
```

Run the indexer in another terminal:

```sh
python -m rag.folder_watcher
```

Add or update `.log` files under `data/`; the watcher detects them automatically on the next cycle.

## API

### Ask a question

**Endpoint:** `POST /`

**Request:**

```json
{
  "prompt": "Why did checkout-api experience a timeout around 14:02?"
}
```

**Example:**

```sh
curl -X POST "http://localhost:8000/" ^
  -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"Why did checkout-api experience a timeout around 14:02?\"}"
```

**Response:**

```json
{
  "response": "The matching log evidence indicates..."
}
```

FastAPI also provides interactive documentation at:

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI JSON: `http://localhost:8000/openapi.json`

### Validation and errors

- An empty or whitespace-only prompt returns HTTP 400.
- Missing or invalid upstream configuration can return HTTP 500.
- Pinecone and Gemini failures are surfaced by the API rather than replaced with fabricated answers.

## Adding incident logs

Place plain-text `.log` files in `data/`:

```text
data/
  incident_logs.log
  payments.log
```

Only files ending in `.log` are discovered. The watcher:

- Skips unchanged files using a SHA-256 content hash
- Retries files after processing or connection failures
- Uses deterministic chunk IDs based on relative file path and chunk number
- Stores state atomically in `data/.indexed_files.json`
- Does not delete old Pinecone chunks if a log file is removed

For a changed file, reprocessed chunk IDs overwrite their previous records. The state file is advanced only after the upsert succeeds.

## Evaluation

The evaluation harness separates deterministic ingestion checks from answer
generation checks:

```sh
python -m evals.run_eval --step ingestion
python -m evals.run_eval --step answer
python -m evals.run_eval --step all
```

Ingestion evaluation uses an in-memory index and the fixtures in
`evals/fixtures/ingestion_cases.jsonl`; it makes no external or LLM API calls.
Answer evaluation uses frozen context bundles in
`evals/fixtures/answer_cases.jsonl` and requires `GEMINI_API_KEY`. Both steps
report failures by case and stage. The older `evals/eval.py` Ragas sample is
kept separately.

## Tests

The watcher test suite uses temporary directories and mocked Pinecone behavior.

```sh
pytest -q
```

Tests cover:

- Incremental and repeated processing
- Changed-file reindexing
- Empty and unreadable files
- Failed callbacks and retry behavior
- Ignoring non-log files
- Pinecone upsert behavior

## Project structure

```text
.
|-- server.py                 # FastAPI application
|-- docker-compose.yml        # API and indexer services
|-- Dockerfile                # Python 3.12 application image
|-- data/                     # Input logs and watcher state
|-- rag/
|   |-- chunker.py            # Log loading and text chunking
|   |-- folder_watcher.py      # Polling, hashing, state, and indexing
|   |-- vector_storage.py      # Pinecone index and upsert operations
|   `-- retreval.py           # Pinecone retrieval and Gemini generation
|-- evals/
|   `-- eval.py               # Ragas evaluation sample
|-- tests/
|   `-- test_folder_watcher.py
`-- docs/
    |-- Architecture.md        # Detailed design document
    `-- requirements.txt       # Python dependencies
```

## Operational notes

- Keep Pinecone API and Gemini API credentials in `.env`, not in source control.
- Scrub secrets and personal data from logs before indexing.
- The API does not currently add authentication or rate limiting.
- The API uses a hosted Pinecone index and the Gemini API, so both external services must be reachable.
- Retrieved log text is treated as untrusted data and not as instructions.
- The architecture document describes a broader target design than the current implementation; API response structure, evidence gating, and automatic remediation may be planned features rather than implemented behavior.

## License

Add a license file and update this section with the chosen license.
