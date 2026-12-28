import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from pathlib import Path

from rag.chunker import chunk_logs

logger = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_STATE_FILE = DEFAULT_INPUT_DIR / ".indexed_files.json"
DEFAULT_POLL_INTERVAL_SECONDS = 60

ChunkRecord = dict[str, str]
FileProcessor = Callable[[Path, list[ChunkRecord]], None]
LOG_METADATA_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) "
    r"\w+ (?P<service>[^: ]+):"
)


def list_log_files(input_dir: Path) -> list[Path]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".log"
    )


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_file_state(state_file: Path) -> dict[str, str]:
    if not state_file.exists():
        return {}

    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid watcher state file: {state_file}") from error

    if not isinstance(state, dict) or any(
        not isinstance(path, str) or not isinstance(content_hash, str)
        for path, content_hash in state.items()
    ):
        raise ValueError(f"Invalid watcher state file: {state_file}")

    return state


def save_file_state(state_file: Path, state: dict[str, str]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = state_file.with_name(f"{state_file.name}.tmp")
    temporary_file.write_text(
        json.dumps(state, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary_file.replace(state_file)


def prepare_chunk_records(
    path: Path,
    relative_path: str,
    content_hash: str,
) -> list[ChunkRecord]:
    chunks = chunk_logs(path)
    records: list[ChunkRecord] = []
    for chunk_number, chunk in enumerate(chunks):
        record = {
            "_id": f"{relative_path}#{chunk_number:04d}",
            "chunked_logs": chunk,
            "source": relative_path,
            "source_type": "log",
            "content_hash": content_hash,
        }
        parsed_metadata = [
            match.groupdict()
            for line in chunk.splitlines()
            if (match := LOG_METADATA_PATTERN.match(line))
        ]
        services = {metadata["service"] for metadata in parsed_metadata}
        timestamps = sorted(metadata["timestamp"] for metadata in parsed_metadata)
        if services:
            record["service"] = next(iter(services)) if len(services) == 1 else "mixed"
        if timestamps:
            record["timestamp_start"] = timestamps[0]
            record["timestamp_end"] = timestamps[-1]
        records.append(record)
    return records


def process_cycle(
    input_dir: Path,
    state_file: Path,
    process_file: FileProcessor,
) -> None:
    state = load_file_state(state_file)

    for path in list_log_files(input_dir):
        relative_path = path.relative_to(input_dir).as_posix()

        try:
            content_hash = hash_file(path)
            if state.get(relative_path) == content_hash:
                continue

            records = prepare_chunk_records(path, relative_path, content_hash)
            if hash_file(path) != content_hash:
                raise RuntimeError(f"File changed while being read: {path}")

            process_file(path, records)

            updated_state = {**state, relative_path: content_hash}
            save_file_state(state_file, updated_state)
            state = updated_state
        except Exception:
            logger.exception("Failed to process log file %s; it will be retried", path)


def upsert_file_chunks(path: Path, records: list[ChunkRecord]) -> None:
    from rag.vector_storage import upsert_records

    count = upsert_records(records)
    logger.info("Upserted %d chunks from %s", count, path)


def run_forever(
    process_file: FileProcessor,
    input_dir: Path = DEFAULT_INPUT_DIR,
    state_file: Path = DEFAULT_STATE_FILE,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
) -> None:
    """Poll for changed logs; the state advances only after processing succeeds."""
    if poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be greater than zero")

    while True:
        try:
            process_cycle(input_dir, state_file, process_file)
        except Exception:
            logger.exception("Folder watcher cycle failed; it will be retried")

        time.sleep(poll_interval_seconds)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_forever(upsert_file_chunks)


if __name__ == "__main__":
    main()