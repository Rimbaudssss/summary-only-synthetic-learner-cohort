from __future__ import annotations

from pathlib import Path

import pytest

from scripts.manage_main_output import EXPECTED_CHILDREN, prepare, publish


def _complete(staging: Path) -> None:
    for name in EXPECTED_CHILDREN:
        (staging / name).mkdir()


def test_prepare_refuses_to_reuse_incomplete_output(tmp_path: Path) -> None:
    staging = prepare(tmp_path)
    (staging / "partial.csv").write_text("old", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Refusing to append or mix"):
        prepare(tmp_path)

    assert (staging / "partial.csv").read_text(encoding="utf-8") == "old"


def test_publish_replaces_canonical_only_after_complete_staging(tmp_path: Path) -> None:
    canonical = tmp_path / "main"
    canonical.mkdir()
    (canonical / "old.txt").write_text("old", encoding="utf-8")
    staging = prepare(tmp_path)

    with pytest.raises(RuntimeError, match="missing directories"):
        publish(tmp_path)
    assert (canonical / "old.txt").is_file()

    _complete(staging)
    published = publish(tmp_path)

    assert published == canonical
    assert not (canonical / "old.txt").exists()
    assert all((canonical / name).is_dir() for name in EXPECTED_CHILDREN)
    assert not (tmp_path / ".main.incomplete").exists()
    assert not (tmp_path / ".main.previous").exists()


def test_prepare_refuses_unresolved_publication_backup(tmp_path: Path) -> None:
    (tmp_path / ".main.previous").mkdir()

    with pytest.raises(RuntimeError, match="Interrupted publication state"):
        prepare(tmp_path)


def test_prepare_refuses_non_directory_canonical_output(tmp_path: Path) -> None:
    (tmp_path / "main").write_text("not a run", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Canonical output is not a directory"):
        prepare(tmp_path)
