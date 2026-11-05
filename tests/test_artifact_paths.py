import hashlib
import json

import pytest

from summit_la.artifacts import resolve_artifact_path
from summit_la.visualization.privacy import load_s3_results


@pytest.mark.parametrize(
    ("stored", "current"),
    [
        ("outputs/main/paper/supp_tables/raw_privacy_metrics.csv", "outputs/main/reports/supp_tables/raw_privacy_metrics.csv"),
        (r"outputs\main\paper\main_tables\metrics.csv", "outputs/main/reports/main_tables/metrics.csv"),
        ("paper/lak2027/draft/figures/figure.png", "results/figures/figure.png"),
        ("paper/lak2027/draft/tables/table.csv", "results/tables/table.csv"),
        ("paper/lak2027/figure_data/figure.csv", "results/figure_data/figure.csv"),
        ("paper/lak2027/table_data/table.csv", "results/table_data/table.csv"),
        ("paper/lak2027/rq_revised/data/metrics.csv", "results/revised/data/metrics.csv"),
        ("scripts/build_lak2027_figures.py", "scripts/build_result_figures.py"),
        ("scripts/build_paper_outputs.py", "scripts/build_result_outputs.py"),
        ("outputs/main/reports/metrics.csv", "outputs/main/reports/metrics.csv"),
        ("outputs/main/paper_backup/metrics.csv", "outputs/main/paper_backup/metrics.csv"),
        ("summit_la/evaluation/privacy.py", "summit_la/evaluation/privacy.py"),
    ],
)
def test_retained_references_resolve_only_known_path_prefixes(tmp_path, stored, current):
    assert resolve_artifact_path(tmp_path, stored) == tmp_path / current


@pytest.fixture
def retained_s3_archive(tmp_path):
    preserved = tmp_path / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv"
    preserved.parent.mkdir(parents=True)
    preserved.write_bytes(b"metric,value\nauroc,0.75\n")
    folder = tmp_path / "outputs/main/privacy_s3/full"
    folder.mkdir(parents=True)
    metrics = folder / "metrics.csv"
    metrics.write_bytes(b"protocol_sha256,value\nfrozen-protocol,1\n")
    metric_digest = hashlib.sha256(metrics.read_bytes()).hexdigest()
    records = {
        "protocol.json": {
            "protocol_sha256": "frozen-protocol",
            "preserved_files": {
                "outputs/main/paper/supp_tables/raw_privacy_metrics.csv": hashlib.sha256(preserved.read_bytes()).hexdigest()
            },
        },
        "manifest.json": {
            "status": "complete",
            "n_cohorts": 9,
            "protocol_sha256": "frozen-protocol",
            "metrics_sha256": metric_digest,
        },
        "audit.json": {
            "status": "passed",
            "protocol_sha256": "frozen-protocol",
            "metrics_sha256": metric_digest,
        },
    }
    for name, record in records.items():
        (folder / name).write_text(json.dumps(record), encoding="utf-8")
    return tmp_path, preserved, folder


def test_loading_migrated_archive_preserves_frozen_records(retained_s3_archive):
    root, _, folder = retained_s3_archive
    before = {p.name: p.read_bytes() for p in folder.glob("*.json")}
    rows = load_s3_results(root, "full")
    assert rows.value.tolist() == [1]
    assert {p.name: p.read_bytes() for p in folder.glob("*.json")} == before


@pytest.mark.parametrize("changed", ["preserved", "metrics"])
def test_migration_keeps_hash_checks_enforced(retained_s3_archive, changed):
    root, preserved, folder = retained_s3_archive
    target = preserved if changed == "preserved" else folder / "metrics.csv"
    target.write_bytes(target.read_bytes() + b"modified\n")
    with pytest.raises(ValueError, match="archive changed|complete audited results"):
        load_s3_results(root, "full")
