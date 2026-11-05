from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from time import monotonic as _monotonic
from time import sleep as _sleep
from typing import Callable


CANONICAL_NAME = "main"
INCOMPLETE_NAME = ".main.incomplete"
PREVIOUS_NAME = ".main.previous"

_RETRYABLE_RENAME_WINERRORS = frozenset({5, 32})
_RENAME_RETRY_TIMEOUT_SECONDS = 30.0
_RENAME_RETRY_INITIAL_DELAY_SECONDS = 0.1
_RENAME_RETRY_MAX_DELAY_SECONDS = 2.0

SUMMARY_CHILDREN = (
    "uci_summary_grid",
    "oulad_summary_grid",
    "mooc_summary_grid",
)

RAW_CHILDREN = (
    "uci_s4_raw_references",
    "oulad_s4_raw_references",
    "mooc_s4_raw_references",
)

PRIVACY_CHILDREN = SUMMARY_CHILDREN + RAW_CHILDREN

FULL_CHILDREN = PRIVACY_CHILDREN + (
    "uci_s4_tabddpm_reference",
    "oulad_s4_tabddpm_reference",
    "mooc_s4_tabddpm_reference",
    "reports",
)


def _paths(outputs_root: Path) -> tuple[Path, Path, Path]:
    root = outputs_root.resolve()
    return (
        root / CANONICAL_NAME,
        root / INCOMPLETE_NAME,
        root / PREVIOUS_NAME,
    )


def _assert_managed_path(path: Path, outputs_root: Path) -> None:
    root = outputs_root.resolve()
    if path.parent != root or path.name not in {
        CANONICAL_NAME,
        INCOMPLETE_NAME,
        PREVIOUS_NAME,
    }:
        raise RuntimeError(f"Refusing to manage unexpected output path: {path}")
    is_junction = getattr(path, "is_junction", lambda: False)
    if path.is_symlink() or is_junction():
        raise RuntimeError(f"Refusing to manage linked output path: {path}")
    if path.exists() and path.resolve().parent != root:
        raise RuntimeError(f"Refusing to manage output path outside {root}: {path}")


def _rename_with_windows_retry(source: Path, target: Path) -> Path:
    """Rename once Windows releases transient access/sharing locks."""

    deadline = _monotonic() + _RENAME_RETRY_TIMEOUT_SECONDS
    delay = _RENAME_RETRY_INITIAL_DELAY_SECONDS
    while True:
        try:
            return source.rename(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) not in _RETRYABLE_RENAME_WINERRORS:
                raise
            remaining = deadline - _monotonic()
            if remaining <= 0:
                raise
            _sleep(min(delay, remaining))
            delay = min(delay * 2.0, _RENAME_RETRY_MAX_DELAY_SECONDS)


def prepare(outputs_root: Path) -> Path:
    root = outputs_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    canonical, incomplete, previous = _paths(root)
    for path in (canonical, incomplete, previous):
        _assert_managed_path(path, root)
    if previous.exists():
        raise RuntimeError(
            f"Interrupted publication state found at {previous}. Resolve it before starting a new run."
        )
    if incomplete.exists():
        raise RuntimeError(
            f"Incomplete or active main run found at {incomplete}. Refusing to append or mix results."
        )
    if canonical.exists() and not canonical.is_dir():
        raise RuntimeError(f"Canonical output is not a directory: {canonical}")
    incomplete.mkdir()
    return incomplete


def discard_incomplete(outputs_root: Path) -> Path:
    """Remove only the isolated unpublished staging root after a failed run."""

    root = outputs_root.resolve()
    canonical, incomplete, previous = _paths(root)
    for path in (canonical, incomplete, previous):
        _assert_managed_path(path, root)
    if previous.exists():
        raise RuntimeError(
            f"Refusing to discard staging while a publication backup exists: {previous}"
        )
    if incomplete.exists():
        if not incomplete.is_dir():
            raise RuntimeError(f"Incomplete output is not a directory: {incomplete}")
        shutil.rmtree(incomplete)
    return incomplete


def _publication_scope(
    *,
    summary_only: bool,
    privacy_only: bool,
) -> tuple[tuple[str, ...], str, bool]:
    if summary_only or privacy_only:
        raise ValueError(
            "Partial canonical publication is no longer supported; outputs/main must "
            "contain all nine phases and the paper bundle."
        )
    return FULL_CHILDREN, "full", False


def _validate_complete_run(
    incomplete: Path,
    *,
    summary_only: bool = False,
    privacy_only: bool = False,
) -> None:
    expected, scope, require_exact_directories = _publication_scope(
        summary_only=summary_only,
        privacy_only=privacy_only,
    )
    missing = [name for name in expected if not (incomplete / name).is_dir()]
    if missing:
        raise RuntimeError(
            f"Refusing to publish incomplete {scope} main run; missing directories: {missing}"
        )

    if require_exact_directories:
        unexpected = [
            path.name
            for path in incomplete.iterdir()
            if path.is_dir() and path.name not in expected
        ]
        if unexpected:
            raise RuntimeError(
                f"Refusing to publish a mixed {scope} root; "
                f"unexpected directories: {sorted(unexpected)}"
            )


def publish(
    outputs_root: Path,
    *,
    summary_only: bool = False,
    privacy_only: bool = False,
    post_publish_validator: Callable[[Path], None] | None = None,
) -> Path:
    root = outputs_root.resolve()
    canonical, incomplete, previous = _paths(root)
    for path in (canonical, incomplete, previous):
        _assert_managed_path(path, root)
    if not incomplete.is_dir():
        raise RuntimeError(f"Main-run staging directory does not exist: {incomplete}")
    if previous.exists():
        raise RuntimeError(f"Refusing to overwrite unresolved publication backup: {previous}")
    _validate_complete_run(
        incomplete,
        summary_only=summary_only,
        privacy_only=privacy_only,
    )

    moved_previous = False
    if canonical.exists():
        if not canonical.is_dir():
            raise RuntimeError(f"Canonical output is not a directory: {canonical}")
        _rename_with_windows_retry(canonical, previous)
        moved_previous = True

    published = False
    try:
        _rename_with_windows_retry(incomplete, canonical)
        published = True
        if post_publish_validator is not None:
            post_publish_validator(canonical)
    except BaseException:
        if published and canonical.exists() and not incomplete.exists():
            _rename_with_windows_retry(canonical, incomplete)
        if moved_previous and previous.exists() and not canonical.exists():
            _rename_with_windows_retry(previous, canonical)
        raise

    if moved_previous:
        shutil.rmtree(previous)
    return canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare or publish the isolated canonical main-experiment output directory."
    )
    parser.add_argument("action", choices=("prepare", "publish", "discard-incomplete"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "Deprecated and rejected: partial trees cannot be published as outputs/main."
        ),
    )
    mode.add_argument(
        "--privacy-only",
        action="store_true",
        help=(
            "Deprecated and rejected: partial trees cannot be published as outputs/main."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    outputs_root = repo_root / "outputs"
    if args.action == "prepare":
        result = prepare(outputs_root)
    elif args.action == "discard-incomplete":
        result = discard_incomplete(outputs_root)
    else:
        result = publish(
            outputs_root,
            summary_only=args.summary_only,
            privacy_only=args.privacy_only,
        )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
