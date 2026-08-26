from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.manage_main_output import prepare, publish


PRIVACY_STAGING_NAME = ".privacy_compact.incomplete"
SEEDS = (0, 1, 2, 3, 4)
MANIFEST_FIELDS = {
    "dataset_instance",
    "split_seed",
    "summary_level",
    "card_path",
    "card_sha256",
    "card_bytes",
}
FAMILY_LAYOUT = {
    "uci": {
        "summary": "uci_summary_grid",
        "raw": "uci_s4_raw_references",
        "instances": ("uci_both_early",),
    },
    "oulad": {
        "summary": "oulad_summary_grid",
        "raw": "oulad_s4_raw_references",
        "instances": ("oulad_week4", "oulad_week8", "oulad_week12"),
    },
    "mooc": {
        "summary": "mooc_summary_grid",
        "raw": "mooc_s4_raw_references",
        "instances": ("mooc_harvardx_50k",),
    },
}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON object key {key!r}")
        value[key] = item
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _read_strict_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except Exception as exc:
        raise RuntimeError(f"Invalid strict JSON at {path}: {type(exc).__name__}: {exc}") from exc


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", lambda: False)
    return path.is_symlink() or bool(is_junction())


def _require_plain_directory(path: Path, label: str) -> None:
    if not path.is_dir():
        raise RuntimeError(f"Missing {label} directory: {path}")
    if _is_link(path):
        raise RuntimeError(f"Refusing linked {label} directory: {path}")
    linked = [candidate for candidate in path.rglob("*") if _is_link(candidate)]
    if linked:
        examples = [str(candidate) for candidate in linked[:5]]
        raise RuntimeError(f"Refusing linked entities inside {label}: {examples}")


def _require_plain_file(path: Path, label: str) -> None:
    if not path.is_file() or _is_link(path):
        raise RuntimeError(f"Missing or linked {label} file: {path}")


def _expected_card_keys(family: str) -> set[tuple[str, int, str]]:
    return {
        (instance, seed, "S4")
        for instance in FAMILY_LAYOUT[family]["instances"]
        for seed in SEEDS
    }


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


def _verify_card_bytes(card_path: Path, entry: dict[str, Any], context: str) -> bytes:
    if not card_path.is_file() or _is_link(card_path):
        raise RuntimeError(f"{context} does not resolve to a plain Card file: {card_path}")
    physical = card_path.read_bytes()
    card = _read_strict_json(card_path)
    if not isinstance(card, dict):
        raise RuntimeError(f"{context} Card root must be an object: {card_path}")
    if physical != _canonical_json_bytes(card):
        raise RuntimeError(f"{context} Card is not canonical compact JSON: {card_path}")
    observed_hash = hashlib.sha256(physical).hexdigest()
    if entry["card_sha256"] != observed_hash:
        raise RuntimeError(f"{context} Card SHA-256 mismatch: {card_path}")
    card_bytes = entry["card_bytes"]
    if isinstance(card_bytes, bool) or not isinstance(card_bytes, int) or card_bytes != len(physical):
        raise RuntimeError(
            f"{context} Card byte count mismatch: manifest={card_bytes!r}, actual={len(physical)}"
        )
    return physical


def _rewrite_phase_references(
    *,
    family: str,
    source_main: Path,
    source_phase: Path,
    assembled_root: Path,
) -> None:
    layout = FAMILY_LAYOUT[family]
    summary_name = str(layout["summary"])
    raw_name = str(layout["raw"])
    source_cards = (source_main / summary_name / "cards").resolve()
    destination_phase = assembled_root / raw_name
    destination_cards = (assembled_root / summary_name / "cards").resolve()
    if (source_phase / "cards").exists():
        raise RuntimeError(f"Raw/privacy source must not materialize a cards path: {source_phase / 'cards'}")

    manifest_path = source_phase / "card_references.json"
    manifest = _read_strict_json(manifest_path)
    if not isinstance(manifest, list) or not all(isinstance(entry, dict) for entry in manifest):
        raise RuntimeError(f"Card-reference manifest must be a list of objects: {manifest_path}")

    expected = _expected_card_keys(family)
    observed: set[tuple[str, int, str]] = set()
    rewritten: list[dict[str, Any]] = []
    for index, entry in enumerate(manifest):
        context = f"{family} manifest entry {index}"
        key = _manifest_key(entry, context)
        if key not in expected:
            raise RuntimeError(f"{context} has unexpected key {key}")
        if key in observed:
            raise RuntimeError(f"{context} duplicates key {key}")
        observed.add(key)

        relative = entry["card_path"]
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise RuntimeError(f"{context} must contain a nonempty relative card_path")
        card_name = f"{key[0]}_seed{key[1]}_{key[2]}.json"
        expected_source_card = (source_cards / card_name).resolve()
        referenced_source_card = (source_phase / relative).resolve()
        if referenced_source_card != expected_source_card:
            raise RuntimeError(
                f"{context} points to {referenced_source_card}, expected {expected_source_card}"
            )
        source_bytes = _verify_card_bytes(expected_source_card, entry, context)

        destination_card = (destination_cards / card_name).resolve()
        if not destination_card.is_file() or destination_card.read_bytes() != source_bytes:
            raise RuntimeError(f"{context} copied sibling Card differs: {destination_card}")
        rewritten_entry = dict(entry)
        rewritten_entry["card_path"] = Path(
            os.path.relpath(destination_card, destination_phase.resolve())
        ).as_posix()
        rewritten.append(rewritten_entry)

    if observed != expected:
        raise RuntimeError(
            f"{family} card-reference key mismatch; "
            f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
        )
    rewritten.sort(
        key=lambda entry: (
            str(entry["dataset_instance"]),
            int(entry["split_seed"]),
            str(entry["summary_level"]),
        )
    )
    (destination_phase / "card_references.json").write_bytes(_canonical_json_bytes(rewritten))

    config_path = destination_phase / "run_config.json"
    config = _read_strict_json(config_path)
    if not isinstance(config, dict):
        raise RuntimeError(f"Run config root must be an object: {config_path}")
    config["output_dir"] = f"outputs/main/{raw_name}"
    config["card_reference_dir"] = f"outputs/main/{summary_name}/cards"
    config_path.write_text(
        json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _update_result_readme(path: Path) -> None:
    """Describe the privacy-only artifact without inventing post-run metrics."""

    text = path.read_text(encoding="utf-8")
    marker = "## Downstream tasks"
    if not text.startswith("# Current summary-only main results") or marker not in text:
        return
    _, retained = text.split(marker, 1)
    introduction = """# Current compact-S4 summary and privacy results

This root contains the complete learner-disjoint S1--S4 summary-only matrix
and the freshly recomputed S4 empirical-privacy phases for Independent,
Y-conditioned, IPF, SUMMIT-LA, CTGAN, and TVAE. The raw-access generators are
reported at `summary_level=RAW` with `reference_summary_level=S4`; their phases
reference the canonical compact cards by verified SHA-256 rather than copying
card files.

The privacy-only publication is accepted only after the six phases pass the
strict card, split, result, exact-privacy, cross-phase consistency, and
post-publication audits. TabDDPM and the full paper bundle remain outside this
privacy-only artifact and must not be described as recomputed here.

"""
    updated = introduction + marker + retained
    updated = updated.replace(
        "python -B scripts/audit_clean_run.py outputs/main --summary-only",
        "python -B scripts/audit_clean_run.py outputs/main --privacy-only --oracle-epochs 300",
    )
    path.write_text(updated, encoding="utf-8")


def assemble_privacy_root(repo_root: Path) -> Path:
    repo = repo_root.resolve()
    outputs_root = repo / "outputs"
    source_main = outputs_root / "main"
    privacy_staging = outputs_root / PRIVACY_STAGING_NAME
    _require_plain_directory(source_main, "canonical main")
    _require_plain_directory(privacy_staging, "privacy staging")
    _require_plain_file(source_main / "README.md", "canonical main README")

    for family, layout in FAMILY_LAYOUT.items():
        _require_plain_directory(source_main / str(layout["summary"]), f"{family} summary source")
        _require_plain_directory(privacy_staging / str(layout["raw"]), f"{family} raw/privacy source")

    assembled_root = prepare(outputs_root)
    shutil.copy2(source_main / "README.md", assembled_root / "README.md")
    _update_result_readme(assembled_root / "README.md")
    for layout in FAMILY_LAYOUT.values():
        summary_name = str(layout["summary"])
        raw_name = str(layout["raw"])
        shutil.copytree(source_main / summary_name, assembled_root / summary_name)
        shutil.copytree(privacy_staging / raw_name, assembled_root / raw_name)

    for family, layout in FAMILY_LAYOUT.items():
        _rewrite_phase_references(
            family=family,
            source_main=source_main,
            source_phase=privacy_staging / str(layout["raw"]),
            assembled_root=assembled_root,
        )
    return assembled_root


def _run_checked(command: list[str], *, cwd: Path) -> None:
    print("[INFO] " + subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _run_privacy_audit(
    repo_root: Path,
    run_root: Path,
    *,
    python: str,
    oracle_epochs: int,
) -> None:
    _run_checked(
        [
            python,
            "-B",
            str(repo_root / "scripts" / "audit_clean_run.py"),
            str(run_root),
            "--oracle-epochs",
            str(oracle_epochs),
            "--privacy-only",
        ],
        cwd=repo_root,
    )


def finalize_privacy_main(
    repo_root: Path,
    *,
    python: str = sys.executable,
    oracle_epochs: int = 300,
) -> Path:
    if oracle_epochs <= 0:
        raise ValueError(f"oracle_epochs must be positive, got {oracle_epochs}")
    repo = repo_root.resolve()
    assembled_root = assemble_privacy_root(repo)
    _run_privacy_audit(
        repo,
        assembled_root,
        python=python,
        oracle_epochs=oracle_epochs,
    )
    _run_checked([python, "-m", "pytest", "-q"], cwd=repo)

    def validate_published(published_root: Path) -> None:
        _run_privacy_audit(
            repo,
            published_root,
            python=python,
            oracle_epochs=oracle_epochs,
        )

    return publish(
        repo / "outputs",
        privacy_only=True,
        post_publish_validator=validate_published,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Safely assemble and publish the completed compact-S4 privacy run "
            "without mutating its source phases."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--oracle-epochs", type=int, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    published = finalize_privacy_main(
        args.repo_root,
        python=args.python,
        oracle_epochs=args.oracle_epochs,
    )
    print(f"[INFO] privacy-only main published at {published}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
