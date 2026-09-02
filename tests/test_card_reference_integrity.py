from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from scripts.audit_multimodel_run import Audit, Phase, _audit_card_references
from scripts.card_reference_integrity import (
    PHASE_CARD_SPEC_BY_DIRECTORY,
    apply_prepared_metadata,
    canonical_json_bytes,
    prepare_phase_metadata,
)


RAW_PHASE_NAME = "uci_s4_raw_references"
RAW_SPEC = PHASE_CARD_SPEC_BY_DIRECTORY[RAW_PHASE_NAME]
RAW_PHASE = Phase(
    RAW_SPEC.family,
    RAW_SPEC.instance,
    RAW_SPEC.directory,
    RAW_SPEC.kind,
    ("ctgan", "tvae"),
)


def _write_promoted_raw_phase(root: Path) -> tuple[Path, list[dict[str, object]]]:
    cards = root / "uci_summary_grid" / "cards"
    phase = root / RAW_PHASE_NAME
    cards.mkdir(parents=True)
    phase.mkdir()
    entries: list[dict[str, object]] = []
    former_work_phase = root / ".phase_work" / RAW_PHASE_NAME
    for seed in (0, 1, 2):
        card_path = cards / f"uci_both_early_seed{seed}_S4.json"
        physical = canonical_json_bytes(
            {"dataset_instance": "uci_both_early", "seed": seed, "level": "S4"}
        )
        card_path.write_bytes(physical)
        entries.append(
            {
                "dataset_instance": "uci_both_early",
                "split_seed": seed,
                "summary_level": "S4",
                "card_path": Path(
                    os.path.relpath(card_path, former_work_phase)
                ).as_posix(),
                "card_sha256": hashlib.sha256(physical).hexdigest(),
                "card_bytes": len(physical),
            }
        )
    (phase / "card_references.json").write_bytes(canonical_json_bytes(entries))
    (phase / "run_config.json").write_text(
        json.dumps(
            {
                "output_dir": str(root / ".phase_work" / RAW_PHASE_NAME),
                "card_reference_dir": str(cards),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return phase, entries


def test_normalizer_repairs_only_relocated_paths_and_publish_metadata(tmp_path: Path) -> None:
    root = tmp_path / ".main.incomplete"
    phase, original_entries = _write_promoted_raw_phase(root)
    original_integrity = [
        (entry["card_sha256"], entry["card_bytes"]) for entry in original_entries
    ]

    prepared = prepare_phase_metadata(root, RAW_SPEC)
    assert prepared.changed
    apply_prepared_metadata(prepared)

    rewritten = json.loads((phase / "card_references.json").read_text(encoding="utf-8"))
    assert [entry["card_path"] for entry in rewritten] == [
        f"../uci_summary_grid/cards/uci_both_early_seed{seed}_S4.json"
        for seed in (0, 1, 2)
    ]
    assert [
        (entry["card_sha256"], entry["card_bytes"]) for entry in rewritten
    ] == original_integrity
    config = json.loads((phase / "run_config.json").read_text(encoding="utf-8"))
    assert config["output_dir"] == "outputs/main/uci_s4_raw_references"
    assert config["card_reference_dir"] == "outputs/main/uci_summary_grid/cards"

    audit = Audit()
    _audit_card_references(root, phase, RAW_PHASE, audit)
    assert audit.errors == []


def test_normalizer_validates_every_card_before_writing(tmp_path: Path) -> None:
    root = tmp_path / ".main.incomplete"
    phase, _ = _write_promoted_raw_phase(root)
    manifest_path = phase / "card_references.json"
    config_path = phase / "run_config.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[2]["card_sha256"] = "0" * 64
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    original_manifest = manifest_path.read_bytes()
    original_config = config_path.read_bytes()

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        prepare_phase_metadata(root, RAW_SPEC)

    assert manifest_path.read_bytes() == original_manifest
    assert config_path.read_bytes() == original_config


def test_phase_audit_rejects_stale_promoted_reference_paths(tmp_path: Path) -> None:
    root = tmp_path / ".main.incomplete"
    phase, _ = _write_promoted_raw_phase(root)

    audit = Audit()
    _audit_card_references(root, phase, RAW_PHASE, audit)

    assert any("noncanonical card_path" in error for error in audit.errors)
    assert any("escapes experiment Card root" in error for error in audit.errors)


def test_phase_audit_requires_exact_seed_instance_level_coverage(tmp_path: Path) -> None:
    root = tmp_path / ".main.incomplete"
    phase, _ = _write_promoted_raw_phase(root)
    prepared = prepare_phase_metadata(root, RAW_SPEC)
    apply_prepared_metadata(prepared)
    manifest_path = phase / "card_references.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop()
    manifest_path.write_bytes(canonical_json_bytes(manifest))

    audit = Audit()
    _audit_card_references(root, phase, RAW_PHASE, audit)

    assert any("Card-reference coverage mismatch" in error for error in audit.errors)
