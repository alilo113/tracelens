# TraceLens

## Run the API and index logs with Docker Compose

Docker Compose starts the API in the background and runs the log indexer alongside it. The API listens on `http://localhost:8000`; the indexer exits when indexing finishes. The current indexer recreates its Pinecone index before each ingestion run.

1. Create a `.env` file in the project root with `PINECONE_API_KEY` and `GEMINI_API_KEY`. Add the `LANGSMITH_*` variables if you use LangSmith tracing.
2. Put `.log` files to index in `data/`. The current indexer reads `data/incident_logs.log`.
3. Start both services:

   ```sh
   docker compose up --build -d
   ```

Check service and indexing output with `docker compose ps` and `docker compose logs -f api indexer`. To index again after changing the logs, run `docker compose run --rm indexer`. Stop the API with `docker compose down`.

(.venv312) PS C:\Users\Alilou\Desktop\projects\tracelens> 