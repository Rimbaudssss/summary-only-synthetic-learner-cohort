from __future__ import annotations

from pathlib import Path

import pytest

from scripts import manage_main_output as output_manager


def _sharing_error(winerror: int = 32) -> OSError:
    error = OSError(f"simulated WinError {winerror}")
    error.winerror = winerror
    return error


def _install_fake_clock(monkeypatch: pytest.MonkeyPatch, *, timeout: float = 0.25) -> None:
    clock = {"now": 0.0}
    monkeypatch.setattr(output_manager, "_monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        output_manager,
        "_sleep",
        lambda seconds: clock.__setitem__("now", clock["now"] + seconds),
    )
    monkeypatch.setattr(output_manager, "_RENAME_RETRY_TIMEOUT_SECONDS", timeout)


def _make_complete_staging(outputs_root: Path) -> Path:
    staging = outputs_root / output_manager.INCOMPLETE_NAME
    staging.mkdir()
    for child in output_manager.FULL_CHILDREN:
        (staging / child).mkdir()
    return staging


def test_rename_retries_transient_windows_sharing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    original_rename = Path.rename
    attempts = 0
    _install_fake_clock(monkeypatch)

    def flaky_rename(path: Path, destination: Path) -> Path:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise _sharing_error(32)
        return original_rename(path, destination)

    monkeypatch.setattr(Path, "rename", flaky_rename)

    assert output_manager._rename_with_windows_retry(source, target) == target
    assert attempts == 3
    assert target.is_dir()
    assert not source.exists()


def test_permanent_first_publish_rename_leaves_all_directories_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    canonical = outputs_root / output_manager.CANONICAL_NAME
    canonical.mkdir()
    (canonical / "old.txt").write_text("old", encoding="utf-8")
    staging = _make_complete_staging(outputs_root)
    original_rename = Path.rename
    attempts = 0
    _install_fake_clock(monkeypatch)

    def locked_first_rename(path: Path, destination: Path) -> Path:
        nonlocal attempts
        if path == canonical:
            attempts += 1
            raise _sharing_error(5)
        return original_rename(path, destination)

    monkeypatch.setattr(Path, "rename", locked_first_rename)

    with pytest.raises(OSError, match="WinError 5"):
        output_manager.publish(outputs_root)

    assert attempts > 1
    assert canonical.is_dir()
    assert (canonical / "old.txt").read_text(encoding="utf-8") == "old"
    assert staging.is_dir()
    assert not (outputs_root / output_manager.PREVIOUS_NAME).exists()


def test_second_publish_rename_failure_rolls_back_with_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs_root = tmp_path / "outputs"
    outputs_root.mkdir()
    canonical = outputs_root / output_manager.CANONICAL_NAME
    canonical.mkdir()
    (canonical / "old.txt").write_text("old", encoding="utf-8")
    staging = _make_complete_staging(outputs_root)
    previous = outputs_root / output_manager.PREVIOUS_NAME
    original_rename = Path.rename
    staging_attempts = 0
    rollback_attempts = 0
    _install_fake_clock(monkeypatch)

    def fail_second_then_rollback(path: Path, destination: Path) -> Path:
        nonlocal staging_attempts, rollback_attempts
        if path == staging and Path(destination) == canonical:
            staging_attempts += 1
            raise _sharing_error(32)
        if path == previous and Path(destination) == canonical:
            rollback_attempts += 1
            if rollback_attempts == 1:
                raise _sharing_error(5)
        return original_rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_second_then_rollback)

    with pytest.raises(OSError, match="WinError 32"):
        output_manager.publish(outputs_root)

    assert staging_attempts > 1
    assert rollback_attempts == 2
    assert canonical.is_dir()
    assert (canonical / "old.txt").read_text(encoding="utf-8") == "old"
    assert staging.is_dir()
    assert not previous.exists()


def test_non_sharing_rename_error_is_not_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    target = tmp_path / "target"
    source.mkdir()
    attempts = 0
    sleeps = 0

    def fail_immediately(path: Path, destination: Path) -> Path:
        nonlocal attempts
        attempts += 1
        raise _sharing_error(3)

    def record_sleep(seconds: float) -> None:
        nonlocal sleeps
        sleeps += 1

    monkeypatch.setattr(Path, "rename", fail_immediately)
    monkeypatch.setattr(output_manager, "_sleep", record_sleep)

    with pytest.raises(OSError, match="WinError 3"):
        output_manager._rename_with_windows_retry(source, target)

    assert attempts == 1
    assert sleeps == 0
    assert source.is_dir()
    assert not target.exists()
