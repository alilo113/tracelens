# TraceLens

## Run the API and index logs with Docker Compose

Docker Compose starts the API and a background folder watcher. The API listens on `http://localhost:8000`; the watcher checks `data/` for new or changed `.log` files every 60 seconds and upserts their chunks to Pinecone. Its indexed-file state is stored in `data/.indexed_files.json` so it survives container restarts. The existing Pinecone index is reused rather than recreated.

1. Create a `.env` file in the project root with `PINECONE_API_KEY` and `GEMINI_API_KEY`. Add the `LANGSMITH_*` variables if you use LangSmith tracing.
2. Put `.log` files to index in `data/`.
3. Start both services:

   ```sh
   docker compose up --build -d
   ```

Check service and indexing output with `docker compose ps` and `docker compose logs -f api indexer`. New and changed logs are picked up automatically. Stop both services with `docker compose down`.

(.venv312) PS C:\Users\Alilou\Desktop\projects\tracelens> 