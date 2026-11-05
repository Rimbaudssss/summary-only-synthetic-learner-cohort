"""Read-only completion, provenance, and arithmetic audit of artifact attacks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/main"
RESULTS = SOURCE / "privacy_attacks"
ATTACKS = {
    "inference_outcome",
    "inference_protected",
    "linkability",
    "singling_out",
    "mia_dcr",
    "mia_learned_neighbor",
}


def audit() -> dict:
    protocol = json.loads((RESULTS / "protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((RESULTS / "manifest.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(SOURCE / "reports/supp_tables/raw_privacy_metrics.csv")
    metrics = pd.read_csv(RESULTS / "attack_metrics.csv")
    digest = protocol.pop("protocol_sha256")
    assert (
        hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        == digest
    )
    assert manifest["status"] == "complete" and manifest["protocol_sha256"] == digest
    assert manifest["n_cohorts"] == 108 and manifest["n_attack_rows"] == 648
    assert len(metrics) == 648 and metrics.protocol_sha256.eq(digest).all()
    assert not metrics.duplicated(["dataset_family", "seed", "method", "attack"]).any()
    for name, expected in protocol["implementation_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    candidate_fingerprints = {}
    for row in raw.itertuples():
        family, instance, seed = row.dataset_family, row.dataset_instance, int(row.seed)
        subset = metrics[
            (metrics.dataset_family == family)
            & (metrics.seed == seed)
            & (metrics.method == row.method)
        ]
        assert set(subset.attack) == ATTACKS
        saved = json.loads(
            (
                RESULTS / "cohorts" / f"{instance}_seed{seed}_{row.method}.json"
            ).read_text(encoding="utf-8")
        )
        identity = saved["identity"]
        assert identity["protocol_sha256"] == digest
        assert identity["train_group_fingerprint"] == row.train_group_fingerprint
        assert identity["test_group_fingerprint"] == row.test_group_fingerprint
        for prefix in ("train", "control"):
            key = (family, seed, prefix)
            value = identity[f"attack_{prefix}_group_fingerprint"]
            assert candidate_fingerprints.setdefault(key, value) == value
        paths = {
            "synthetic_sha256": SOURCE
            / row.run
            / "synthetic_samples"
            / f"{instance}_seed{seed}_S4_{row.method}.csv.gz",
            "card_sha256": SOURCE
            / f"{family.lower()}_summary_grid/cards/{instance}_seed{seed}_S4.json",
            "processed_sha256": ROOT / f"data/processed/{instance}.csv",
            "schema_sha256": ROOT / f"data/processed/{instance}.meta.json",
        }
        for key, path in paths.items():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == identity[key], path
            assert subset[key].eq(identity[key]).all()
        for item in saved["metrics"]:
            table_row = subset[subset.attack.eq(item["attack"])].iloc[0]
            for name, value in item.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    assert np.isclose(table_row[name], value, atol=1e-12, rtol=0), (
                        family,
                        row.method,
                        name,
                    )
    controlled = metrics[
        metrics.attack.isin(ATTACKS - {"mia_dcr", "mia_learned_neighbor"})
    ]
    for row in controlled.itertuples():
        if row.n_train_attacked == 0:
            assert row.attack == "singling_out" and pd.isna(row.train_rate)
            continue
        assert row.n_train_attacked == row.n_control_attacked
        assert np.isclose(row.train_rate, row.train_successes / row.n_train_attacked)
        assert np.isclose(
            row.control_rate, row.control_successes / row.n_control_attacked
        )
        assert np.isclose(row.excess, row.train_rate - row.control_rate)
        assert -1 <= row.excess <= 1
        assert 0 <= row.baseline_train_rate <= 1 and 0 <= row.baseline_control_rate <= 1
        assert (
            row.train_wilson_low
            <= row.train_rate + 1e-12
            <= row.train_wilson_high + 1e-12
        )
        if row.attack == "singling_out":
            assert row.generated_queries == row.n_train_attacked
            assert np.isclose(
                row.query_coverage, row.generated_queries / row.query_budget
            )
            assert 0 <= row.generated_queries <= row.query_budget
            assert (row.status == "ok") == (row.generated_queries == row.query_budget)
    mia = metrics[metrics.attack.isin({"mia_dcr", "mia_learned_neighbor"})]
    for row in mia.itertuples():
        assert row.n_members == row.n_nonmembers <= 1000
        assert 0 <= row.auroc <= 1
        assert 0 <= row.achieved_fpr_01 <= 0.01 and 0 <= row.achieved_fpr_05 <= 0.05
        assert 0 <= row.tpr_at_fpr_01 <= row.tpr_at_fpr_05 <= 1
    singling = metrics[metrics.attack.eq("singling_out")]
    return {
        "status": "passed",
        "cohorts": 108,
        "attack_rows": 648,
        "protocol_sha256": digest,
        "immutable_artifact_and_card_hashes": "passed",
        "shared_pools_and_split_fingerprints": "passed",
        "checkpoint_csv_arithmetic": "passed",
        "singling_incomplete_budgets": int(singling.query_coverage.lt(1).sum()),
        "singling_unestimable": int(singling.generated_queries.eq(0).sum()),
        "attacks_not_above_random_baseline": int(
            controlled.attack_exceeds_baseline.eq(False).sum()
        ),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
