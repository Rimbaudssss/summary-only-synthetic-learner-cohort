import hashlib
import json
from pathlib import Path

import pytest

from summit_la.visualization.summary_attacks import STYLES, load_summary_attacks


def digest(contents):
    return hashlib.sha256(contents).hexdigest()


@pytest.fixture
def public_summary_archive(tmp_path):
    folder = tmp_path / "outputs/main/summary_attacks"
    folder.mkdir(parents=True)
    metrics = folder / "attack_metrics.csv"
    source = Path(__file__).resolve().parents[1] / "outputs/main/summary_attacks/attack_metrics.csv"
    metrics.write_bytes(source.read_bytes())
    preserved = tmp_path / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv"
    preserved.parent.mkdir(parents=True)
    preserved.write_bytes(b"metric,value\nauroc,0.75\n")
    protocol = {
        "attacks": list(STYLES),
        "implementation_sha256": {
            "summit_la/evaluation/replay.py": digest(b"frozen implementation\n")
        },
    }
    protocol_path = folder / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    audit = {
        "status": "passed",
        "n_cards": 36,
        "n_comparisons": 108,
        "protocol_sha256": digest(protocol_path.read_bytes()),
        "metrics_sha256": digest(metrics.read_bytes()),
        "preserved_files": {
            "outputs/main/paper/supp_tables/raw_privacy_metrics.csv": digest(preserved.read_bytes())
        },
        "inputs_sha256": {"data/processed/cohort.csv": digest(b"private rows\n")},
    }
    (folder / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    return tmp_path, folder, preserved


def test_public_results_load_without_private_replay_inputs(public_summary_archive):
    root, folder, _ = public_summary_archive
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    rows = load_summary_attacks(root)
    assert len(rows) == 108
    assert not (root / "data/processed/cohort.csv").exists()
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    with pytest.raises(FileNotFoundError, match="cohort.csv"):
        load_summary_attacks(root, verify_replay_inputs=True)


def test_replay_mode_still_checks_historical_source_hashes(public_summary_archive):
    root, _, _ = public_summary_archive
    data = root / "data/processed/cohort.csv"
    data.parent.mkdir(parents=True)
    data.write_bytes(b"private rows\n")
    source = root / "summit_la/evaluation/replay.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"frozen implementation\n")
    assert len(load_summary_attacks(root, verify_replay_inputs=True)) == 108
    source.write_bytes(source.read_bytes() + b"changed\n")
    with pytest.raises(ValueError, match="replay.py"):
        load_summary_attacks(root, verify_replay_inputs=True)
    assert len(load_summary_attacks(root)) == 108


@pytest.mark.parametrize("changed", ["metrics", "preserved", "protocol"])
def test_public_loading_rejects_changed_result_artifacts(public_summary_archive, changed):
    root, folder, preserved = public_summary_archive
    target = {
        "metrics": folder / "attack_metrics.csv",
        "preserved": preserved,
        "protocol": folder / "protocol.json",
    }[changed]
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="audited input changed"):
        load_summary_attacks(root)
