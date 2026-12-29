import logging
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Index, Pinecone

if __package__:
    from .chunker import chunk_logs
else:
    from chunker import chunk_logs

load_dotenv()

INDEX_NAME = "tracelens-index"
NAMESPACE = "tracelens-namespace"
FIELD_NAME = "chunked_logs"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BATCH_SIZE = 96
PINECONE_MAX_ATTEMPTS = 3
PINECONE_INITIAL_BACKOFF_SECONDS = 0.5
PINECONE_MAX_BACKOFF_SECONDS = 4.0
PINECONE_DEFAULT_RETRY_AFTER_SECONDS = 30

RETRYABLE_PINECONE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})
RETRYABLE_PINECONE_STATUS_NAMES = frozenset(
    {"RATE_LIMITED", "RATE_LIMIT_EXCEEDED", "UNAVAILABLE", "DEADLINE_EXCEEDED",
     "TIMEOUT", "INTERNAL", "SERVICE_UNAVAILABLE", "TOO_MANY_REQUESTS"}
)

logger = logging.getLogger(__name__)
_client: Pinecone | None = None
_index: Index | None = None


class PineconeUnavailableError(RuntimeError):
    """Raised when Pinecone remains unavailable after transient-error retries."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: int = PINECONE_DEFAULT_RETRY_AFTER_SECONDS,
        attempts: int = 1,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.attempts = attempts
        self.status_code = status_code


def _load_retryable_exception_types() -> tuple[type[BaseException], ...]:
    exception_types: list[type[BaseException]] = [
        TimeoutError,
        ConnectionError,
    ]
    try:
        pinecone_module = __import__("pinecone")
        for name in (
            "PineconeConnectionError",
            "PineconeTimeoutError",
            "PineconeProtocolError",
            "PineconeApiException",
            "PineconeException",
            "RateLimitException",
            "ServiceException",
        ):
            exc_type = getattr(pinecone_module, name, None)
            if isinstance(exc_type, type) and issubclass(exc_type, BaseException):
                exception_types.append(exc_type)
    except (AttributeError, ImportError):
        pass
    return tuple(dict.fromkeys(exception_types))


_RETRYABLE_NETWORK_EXCEPTIONS = _load_retryable_exception_types()


def _exception_status_code(exc: Exception) -> int | None:
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            match = re.search(r"\b([345]\d{2})\b", value)
            if match:
                return int(match.group(1))
    return None


def _is_retryable_pinecone_error(exc: Exception) -> bool:
    if isinstance(exc, _RETRYABLE_NETWORK_EXCEPTIONS):
        status_code = _exception_status_code(exc)
        if status_code is not None:
            return status_code in RETRYABLE_PINECONE_STATUS_CODES
        name = type(exc).__name__.lower()
        if any(token in name for token in ("timeout", "connection", "protocol", "service", "rate")):
            return True
        if not isinstance(exc, (TimeoutError, ConnectionError)):
            return True

    status_code = _exception_status_code(exc)
    if status_code in RETRYABLE_PINECONE_STATUS_CODES:
        return True

    status = getattr(exc, "status", None)
    if isinstance(status, str) and status.upper() in RETRYABLE_PINECONE_STATUS_NAMES:
        return True

    return bool(re.search(
        r"\b(429|500|502|503|504|529)\b|too many requests|rate.?limit|"
        r"service unavailable|temporarily unavailable|timed ?out|timeout|"
        r"connection (?:reset|refused|error)|deadline exceeded",
        str(exc),
        re.IGNORECASE,
    ))


def _with_pinecone_retry(operation_name: str, operation):
    last_error: Exception | None = None
    for attempt in range(1, PINECONE_MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as exc:
            if not _is_retryable_pinecone_error(exc):
                raise
            last_error = exc
            if attempt == PINECONE_MAX_ATTEMPTS:
                break

            base_delay = min(
                PINECONE_MAX_BACKOFF_SECONDS,
                PINECONE_INITIAL_BACKOFF_SECONDS * (2 ** (attempt - 1)),
            )
            delay = base_delay + random.uniform(0, base_delay * 0.25)
            logger.warning(
                "Pinecone %s transient error on attempt %d/%d (%s: %s). Retrying in %.2fs.",
                operation_name,
                attempt,
                PINECONE_MAX_ATTEMPTS,
                type(exc).__name__,
                exc,
                delay,
            )
            time.sleep(delay)

    status_code = _exception_status_code(last_error) if last_error is not None else None
    reason = f"{type(last_error).__name__}: {last_error}" if last_error else "unknown error"
    logger.error(
        "Pinecone service unavailable during %s after %d attempts (%s); worker will retry.",
        operation_name,
        attempt,
        reason,
    )
    raise PineconeUnavailableError(
        f"Pinecone service unavailable while {operation_name}; please retry.",
        retry_after_seconds=PINECONE_DEFAULT_RETRY_AFTER_SECONDS,
        attempts=attempt,
        status_code=status_code,
    ) from last_error


def get_pinecone_client() -> Pinecone:
    global _client
    if _client is None:
        api_key = os.environ.get("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is required for indexing")
        _client = Pinecone(api_key=api_key)
    return _client


def get_or_create_index(recreate_index: bool = False) -> Index:
    global _index
    if _index is not None and not recreate_index:
        return _index

    def initialize_index() -> Index:
        global _index
        client = get_pinecone_client()
        existing = [index.name for index in client.list_indexes()]
        if recreate_index and INDEX_NAME in existing:
            client.delete_index(INDEX_NAME)
            existing.remove(INDEX_NAME)

        if INDEX_NAME not in existing:
            client.create_index_for_model(
                name=INDEX_NAME,
                cloud="aws",
                region="us-east-1",
                embed={
                    "model": "llama-text-embed-v2",
                    "field_map": {"text": FIELD_NAME},
                },
            )

        _index = client.Index(INDEX_NAME)
        return _index

    return _with_pinecone_retry("index initialization", initialize_index)


def upsert_records(records: list[dict[str, str]]) -> int:
    if not records:
        return 0

    index = get_or_create_index()
    for batch_number, offset in enumerate(range(0, len(records), BATCH_SIZE), start=1):
        batch = records[offset : offset + BATCH_SIZE]
        _with_pinecone_retry(
            f"upsert batch {batch_number}",
            lambda batch=batch: index.upsert_records(namespace=NAMESPACE, records=batch),
        )
        logger.info("Upserted batch %d: %d records", batch_number, len(batch))

    return len(records)


def initialize_and_upsert_vector_store(recreate_index: bool = False) -> str:
    get_or_create_index(recreate_index=recreate_index)
    records: list[dict[str, str]] = []
    for filename in ["incident_logs.log"]:
        path = DATA_DIR / filename
        for i, doc in enumerate(chunk_logs(path)):
            records.append({
                "_id": f"{path.name}#{i:04d}",
                FIELD_NAME: doc,
                "source": path.name,
                "source_type": "log",
            })

    upsert_records(records)

    return f"Successfully upserted {len(records)} records to Pinecone!"


if __name__ == "__main__":
    print(initialize_and_upsert_vector_store())