import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_logs(path: Path) -> list[str]:
    if path.suffix.lower() == ".log":
        text = path.read_text(encoding="utf-8", errors="replace")
        return [line for line in text.splitlines() if line.strip()]

    if path.suffix.lower() == ".json":
        raise ValueError(
            f"{path.name} is structured data, not a log stream. "
            "Generate a .log file and index that."
        )

    raise ValueError(f"Unsupported file format: {path.suffix or 'no extension'}")

def chunk_logs(path: Path) -> list[str]:
    logs = load_logs(path)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=10,
        length_function=len,
    )
    
    chunks = text_splitter.split_text("\n".join(logs))
    return chunks

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    chunks = chunk_logs(DATA_DIR / "sample_incident.log")
    print(len(chunks), "chunks")
    print(chunks[0][:300] if isinstance(chunks[0], str) else chunks[0]["chunked_logs"][:300])