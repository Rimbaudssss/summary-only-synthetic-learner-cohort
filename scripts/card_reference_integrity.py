from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


SEEDS = (0, 1, 2)
LEVELS = ("S1", "S2", "S3", "S4")
MANIFEST_FIELDS = frozenset(
    {
        "dataset_instance",
        "split_seed",
        "summary_level",
        "card_path",
        "card_sha256",
        "card_bytes",
    }
)


@dataclass(frozen=True)
class PhaseCardSpec:
    family: str
    instance: str
    directory: str
    kind: str


PHASE_CARD_SPECS = (
    PhaseCardSpec("uci", "uci_both_early", "uci_summary_grid", "summary"),
    PhaseCardSpec("oulad", "oulad_week8", "oulad_summary_grid", "summary"),
    PhaseCardSpec(
        "mooc",
        "mooc_harvardx_day28_50k",
        "mooc_summary_grid",
        "summary",
    ),
    PhaseCardSpec("uci", "uci_both_early", "uci_s4_raw_references", "raw"),
    PhaseCardSpec("oulad", "oulad_week8", "oulad_s4_raw_references", "raw"),
    PhaseCardSpec(
        "mooc",
        "mooc_harvardx_day28_50k",
        "mooc_s4_raw_references",
        "raw",
    ),
    PhaseCardSpec(
        "uci",
        "uci_both_early",
        "uci_s4_tabddpm_reference",
        "tabddpm",
    ),
    PhaseCardSpec(
        "oulad",
        "oulad_week8",
        "oulad_s4_tabddpm_reference",
        "tabddpm",
    ),
    PhaseCardSpec(
        "mooc",
        "mooc_harvardx_day28_50k",
        "mooc_s4_tabddpm_reference",
        "tabddpm",
    ),
)
PHASE_CARD_SPEC_BY_DIRECTORY = {spec.directory: spec for spec in PHASE_CARD_SPECS}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def read_strict_json(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_json_constant,
    )


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def expected_card_keys(
    instance: str,
    kind: str,
    *,
    seeds: Iterable[int] = SEEDS,
) -> set[tuple[str, int, str]]:
    levels = LEVELS if kind == "summary" else ("S4",)
    return {(instance, int(seed), level) for seed in seeds for level in levels}


def canonical_cards_dir(card_root: Path, family: str) -> Path:
    return (card_root / f"{family}_summary_grid" / "cards").resolve()


def canonical_card_path(
    card_root: Path,
    family: str,
    key: tuple[str, int, str],
) -> Path:
    instance, seed, level = key
    return (
        canonical_cards_dir(card_root, family)
        / f"{instance}_seed{seed}_{level}.json"
    ).resolve()


def portable_relative_path(target: Path, origin: Path) -> str:
    return Path(os.path.relpath(target.resolve(), origin.resolve())).as_posix()


def portable_config_paths(spec: PhaseCardSpec) -> tuple[str, str]:
    return (
        f"outputs/main/{spec.directory}",
        f"outputs/main/{spec.family}_summary_grid/cards",
    )


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", lambda: False)
    return path.is_symlink() or bool(is_junction())


def _require_plain_file(path: Path, label: str) -> None:
    if not path.is_file() or _is_link(path):
        raise RuntimeError(f"missing or linked {label}: {path}")


def _require_within(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"{label} escapes Card root {root}: {path}") from exc


def _manifest_key(entry: dict[str, Any], context: str) -> tuple[str, int, str]:
    if set(entry) != MANIFEST_FIELDS:
        raise RuntimeError(
            f"{context} fields mismatch; "
            f"missing={sorted(MANIFEST_FIELDS - set(entry))}, "
            f"extra={sorted(set(entry) - MANIFEST_FIELDS)}"
        )
    seed = entry["split_seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RuntimeError(f"{context} has invalid split_seed={seed!r}")
    return str(entry["dataset_instance"]), seed, str(entry["summary_level"])


def _verify_card(path: Path, entry: dict[str, Any], context: str) -> None:
    _require_plain_file(path, f"{context} Card")
    try:
        card = read_strict_json(path)
    except Exception as exc:
        raise RuntimeError(
            f"invalid strict JSON in {context} Card {path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(card, dict):
        raise RuntimeError(f"{context} Card root must be an object: {path}")
    physical = path.read_bytes()
    canonical = canonical_json_bytes(card)
    if physical != canonical:
        raise RuntimeError(f"{context} Card is not canonical compact JSON: {path}")
    observed_hash = hashlib.sha256(physical).hexdigest()
    if entry["card_sha256"] != observed_hash:
        raise RuntimeError(f"{context} Card SHA-256 mismatch: {path}")
    card_bytes = entry["card_bytes"]
    if (
        isinstance(card_bytes, bool)
        or not isinstance(card_bytes, int)
        or card_bytes != len(physical)
    ):
        raise RuntimeError(
            f"{context} Card byte count mismatch: "
            f"manifest={card_bytes!r}, actual={len(physical)}"
        )


@dataclass(frozen=True)
class PreparedPhaseMetadata:
    phase_directory: str
    manifest_path: Path
    manifest_bytes: bytes
    config_path: Path
    config_bytes: bytes
    changed: bool


def prepare_phase_metadata(
    experiment_root: Path,
    spec: PhaseCardSpec,
    *,
    card_root: Path | None = None,
) -> PreparedPhaseMetadata:
    """Validate first, then prepare a path-only metadata normalization.

    Hashes and byte counts are never regenerated.  A stale Card path is accepted
    only when it is either canonical for the phase's current location or exactly
    the canonical path that was valid below ``.phase_work`` before promotion.
    """

    root = experiment_root.resolve()
    cards_root = root if card_root is None else card_root.resolve()
    phase_root = root / spec.directory
    if not phase_root.is_dir() or _is_link(phase_root):
        raise RuntimeError(f"missing or linked phase directory: {phase_root}")

    manifest_path = phase_root / "card_references.json"
    config_path = phase_root / "run_config.json"
    _require_plain_file(manifest_path, "Card-reference manifest")
    _require_plain_file(config_path, "run config")
    try:
        manifest = read_strict_json(manifest_path)
    except Exception as exc:
        raise RuntimeError(
            f"invalid Card-reference manifest {manifest_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(manifest, list) or not all(
        isinstance(entry, dict) for entry in manifest
    ):
        raise RuntimeError(f"Card-reference manifest must be a list of objects: {manifest_path}")

    expected = expected_card_keys(spec.instance, spec.kind)
    observed: set[tuple[str, int, str]] = set()
    rewritten: list[dict[str, Any]] = []
    work_phase_root = root / ".phase_work" / spec.directory
    for index, entry in enumerate(manifest):
        context = f"{spec.directory} manifest entry {index}"
        key = _manifest_key(entry, context)
        if key not in expected:
            raise RuntimeError(f"{context} has unexpected key {key}")
        if key in observed:
            raise RuntimeError(f"{context} duplicates key {key}")
        observed.add(key)

        card_path = canonical_card_path(cards_root, spec.family, key)
        _require_within(card_path, cards_root, f"{context} canonical Card")
        _verify_card(card_path, entry, context)
        canonical_relative = portable_relative_path(card_path, phase_root)
        promoted_from_work_relative = portable_relative_path(card_path, work_phase_root)
        current_relative = entry["card_path"]
        if not isinstance(current_relative, str) or not current_relative:
            raise RuntimeError(f"{context} must contain a nonempty relative card_path")
        if Path(current_relative).is_absolute():
            raise RuntimeError(f"{context} must not contain an absolute card_path")
        allowed_existing = {canonical_relative, promoted_from_work_relative}
        if current_relative.replace("\\", "/") not in allowed_existing:
            raise RuntimeError(
                f"{context} has an unrecognized card_path={current_relative!r}; "
                f"expected {canonical_relative!r} or the known promotion artifact "
                f"{promoted_from_work_relative!r}"
            )
        rewritten_entry = dict(entry)
        rewritten_entry["card_path"] = canonical_relative
        rewritten.append(rewritten_entry)

    if observed != expected:
        raise RuntimeError(
            f"{spec.directory} Card-reference key mismatch; "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    rewritten.sort(
        key=lambda entry: (
            str(entry["dataset_instance"]),
            int(entry["split_seed"]),
            str(entry["summary_level"]),
        )
    )

    try:
        config = read_strict_json(config_path)
    except Exception as exc:
        raise RuntimeError(
            f"invalid run config {config_path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(config, dict):
        raise RuntimeError(f"run config root must be an object: {config_path}")
    output_dir, card_reference_dir = portable_config_paths(spec)
    normalized_config = dict(config)
    normalized_config["output_dir"] = output_dir
    normalized_config["card_reference_dir"] = card_reference_dir

    manifest_bytes = canonical_json_bytes(rewritten)
    config_bytes = (
        json.dumps(
            normalized_config,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return PreparedPhaseMetadata(
        phase_directory=spec.directory,
        manifest_path=manifest_path,
        manifest_bytes=manifest_bytes,
        config_path=config_path,
        config_bytes=config_bytes,
        changed=(
            manifest_path.read_bytes() != manifest_bytes
            or config_path.read_bytes() != config_bytes
        ),
    )


def _atomic_write(path: Path, content: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def apply_prepared_metadata(prepared: PreparedPhaseMetadata) -> None:
    if not prepared.changed:
        return
    _atomic_write(prepared.manifest_path, prepared.manifest_bytes)
    _atomic_write(prepared.config_path, prepared.config_bytes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate preserved Summary Cards and normalize only phase Card paths "
            "and publish-facing run_config paths."
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--phase",
        nargs="+",
        required=True,
        choices=tuple(PHASE_CARD_SPEC_BY_DIRECTORY),
    )
    parser.add_argument(
        "--card-root",
        type=Path,
        help=(
            "Experiment root containing summary Card phases. Use only while "
            "validating a phase under .phase_work."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report changes without writing either metadata file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prepared_phases = [
        prepare_phase_metadata(
            args.root,
            PHASE_CARD_SPEC_BY_DIRECTORY[name],
            card_root=args.card_root,
        )
        for name in args.phase
    ]
    if not args.dry_run:
        for prepared in prepared_phases:
            apply_prepared_metadata(prepared)
    for prepared in prepared_phases:
        action = "WOULD_UPDATE" if args.dry_run and prepared.changed else (
            "UPDATED" if prepared.changed else "UNCHANGED"
        )
        print(f"[{action}] phase metadata: {prepared.phase_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
