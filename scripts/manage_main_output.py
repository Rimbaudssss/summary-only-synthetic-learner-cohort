from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Callable


CANONICAL_NAME = "main"
INCOMPLETE_NAME = ".main.incomplete"
PREVIOUS_NAME = ".main.previous"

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
    "paper",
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


def _publication_scope(
    *,
    summary_only: bool,
    privacy_only: bool,
) -> tuple[tuple[str, ...], str, bool]:
    if summary_only and privacy_only:
        raise ValueError("summary-only and privacy-only publication modes are mutually exclusive")
    if summary_only:
        return SUMMARY_CHILDREN, "summary-only", True
    if privacy_only:
        return PRIVACY_CHILDREN, "privacy-only", True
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
        canonical.rename(previous)
        moved_previous = True

    published = False
    try:
        incomplete.rename(canonical)
        published = True
        if post_publish_validator is not None:
            post_publish_validator(canonical)
    except BaseException:
        if published and canonical.exists() and not incomplete.exists():
            canonical.rename(incomplete)
        if moved_previous and previous.exists() and not canonical.exists():
            previous.rename(canonical)
        raise

    if moved_previous:
        shutil.rmtree(previous)
    return canonical


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare or publish the isolated canonical main-experiment output directory."
    )
    parser.add_argument("action", choices=("prepare", "publish"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary-only",
        action="store_true",
        help=(
            "On publish, require exactly the three audited summary-grid "
            "directories instead of the full raw/privacy/paper matrix."
        ),
    )
    mode.add_argument(
        "--privacy-only",
        action="store_true",
        help=(
            "On publish, require exactly the three audited summary-grid and "
            "three S4 raw/privacy directories."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    outputs_root = repo_root / "outputs"
    result = (
        prepare(outputs_root)
        if args.action == "prepare"
        else publish(
            outputs_root,
            summary_only=args.summary_only,
            privacy_only=args.privacy_only,
        )
    )
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
