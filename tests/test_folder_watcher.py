import logging
from pathlib import Path

import pytest

import rag.folder_watcher as folder_watcher


class FakeCallback:
    def __init__(self) -> None:
        self.calls: list[tuple[Path, list[folder_watcher.ChunkRecord]]] = []

    def __call__(
        self,
        path: Path,
        records: list[folder_watcher.ChunkRecord],
    ) -> None:
        self.calls.append((path, records))


@pytest.fixture
def watcher_paths(tmp_path: Path) -> tuple[Path, Path]:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    return input_dir, tmp_path / "state.json"


def write_log(input_dir: Path, content: str, name: str = "service.log") -> Path:
    path = input_dir / name
    path.write_text(content, encoding="utf-8")
    return path


def test_same_file_seen_twice_is_processed_once(
    watcher_paths: tuple[Path, Path],
) -> None:
    input_dir, state_file = watcher_paths
    log_path = write_log(input_dir, "service started")
    callback = FakeCallback()

    folder_watcher.process_cycle(input_dir, state_file, callback)
    folder_watcher.process_cycle(input_dir, state_file, callback)

    assert len(callback.calls) == 1
    assert callback.calls[0][0] == log_path


def test_changed_file_is_processed_again_with_updated_content_hash(
    watcher_paths: tuple[Path, Path],
) -> None:
    input_dir, state_file = watcher_paths
    log_path = write_log(input_dir, "service started")
    callback = FakeCallback()

    folder_watcher.process_cycle(input_dir, state_file, callback)
    original_record = callback.calls[0][1][0]

    log_path.write_text("service failed", encoding="utf-8")
    folder_watcher.process_cycle(input_dir, state_file, callback)

    changed_record = callback.calls[1][1][0]
    assert len(callback.calls) == 2
    assert changed_record["_id"] == original_record["_id"]
    assert changed_record["content_hash"] != original_record["content_hash"]
    assert "service failed" in changed_record["chunked_logs"]


def test_empty_file_produces_no_chunks_and_is_recorded_as_processed(
    watcher_paths: tuple[Path, Path],
) -> None:
    input_dir, state_file = watcher_paths
    write_log(input_dir, "")
    callback = FakeCallback()

    folder_watcher.process_cycle(input_dir, state_file, callback)

    assert len(callback.calls) == 1
    assert callback.calls[0][1] == []
    assert "service.log" in folder_watcher.load_file_state(state_file)


def test_unreadable_file_is_logged_and_retried(
    watcher_paths: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir, state_file = watcher_paths
    log_path = write_log(input_dir, "service started")
    callback = FakeCallback()
    original_hash_file = folder_watcher.hash_file

    def raise_permission_error(path: Path) -> str:
        if path == log_path:
            raise PermissionError("file is not readable")
        return original_hash_file(path)

    monkeypatch.setattr(folder_watcher, "hash_file", raise_permission_error)
    with caplog.at_level(logging.ERROR):
        folder_watcher.process_cycle(input_dir, state_file, callback)

    assert callback.calls == []
    assert not state_file.exists()
    assert "will be retried" in caplog.text

    monkeypatch.setattr(folder_watcher, "hash_file", original_hash_file)
    folder_watcher.process_cycle(input_dir, state_file, callback)

    assert len(callback.calls) == 1


def test_callback_error_does_not_save_hash_and_file_can_be_retried(
    watcher_paths: tuple[Path, Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    input_dir, state_file = watcher_paths
    write_log(input_dir, "service started")

    def raise_callback_error(
        path: Path,
        records: list[folder_watcher.ChunkRecord],
    ) -> None:
        raise RuntimeError("simulated processing failure")

    with caplog.at_level(logging.ERROR):
        folder_watcher.process_cycle(input_dir, state_file, raise_callback_error)

    assert not state_file.exists()
    assert "will be retried" in caplog.text

    callback = FakeCallback()
    folder_watcher.process_cycle(input_dir, state_file, callback)

    assert len(callback.calls) == 1
    assert "service.log" in folder_watcher.load_file_state(state_file)


def test_new_run_uses_existing_state_file_to_skip_indexed_file(
    watcher_paths: tuple[Path, Path],
) -> None:
    input_dir, state_file = watcher_paths
    write_log(input_dir, "service started")

    first_run_callback = FakeCallback()
    folder_watcher.process_cycle(input_dir, state_file, first_run_callback)

    restarted_callback = FakeCallback()
    folder_watcher.process_cycle(input_dir, state_file, restarted_callback)

    assert len(first_run_callback.calls) == 1
    assert restarted_callback.calls == []


def test_non_log_file_is_ignored(
    watcher_paths: tuple[Path, Path],
) -> None:
    input_dir, state_file = watcher_paths
    (input_dir / "notes.txt").write_text("not a log", encoding="utf-8")
    callback = FakeCallback()

    folder_watcher.process_cycle(input_dir, state_file, callback)

    assert callback.calls == []
    assert not state_file.exists()