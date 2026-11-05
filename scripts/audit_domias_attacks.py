"""Verify DOMIAS provenance, disjointness and independently recompute ROC rows."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.run_domias_attacks import fingerprint, sha, source_paths, write_json
from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools
from summit_la.evaluation.privacy_attacks import empirical_roc_points
from summit_la.visualization.labels import PRIVACY_METHODS


def audit(root=ROOT):
    folder = root / "outputs/main/domias_attacks"
    protocol = json.loads((folder / "protocol.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    digest = protocol.pop("protocol_sha256")
    assert (
        hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        == digest
    )
    assert manifest["status"] == "complete" and manifest["n_cohorts"] == 63
    assert manifest["n_attack_rows"] == 126 and manifest["protocol_sha256"] == digest
    for name, expected in protocol["implementation_sha256"].items():
        assert sha(root / name) == expected, name
    table = pd.read_csv(folder / "attack_metrics.csv")
    assert len(table) == 126 and table.protocol_sha256.eq(digest).all()
    assert not table.duplicated(["dataset_family", "method", "seed", "attack"]).any()
    assert set(table.method) == set(PRIVACY_METHODS) and set(table.seed) == {0, 1, 2}
    raw = pd.read_csv(root / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv")
    cache = {}
    for row in raw[raw.method.isin(PRIVACY_METHODS)].itertuples():
        key = f"{row.dataset_instance}_seed{row.seed}_{row.method}"
        saved = json.loads((folder / "cohorts" / f"{key}.json").read_text())
        identity = saved["identity"]
        paths = source_paths(row)
        for name, path in paths.items():
            assert sha(path) == identity[f"{name}_sha256"], path
        split_key = (row.dataset_instance, int(row.seed))
        if split_key not in cache:
            frame, spec = load_processed(paths["processed"], paths["schema"])
            train, test = binary_group_train_test_split(
                frame,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                seed=int(row.seed),
            )
            assert (
                fingerprint(train, spec.split_group_col) == row.train_group_fingerprint
            )
            assert fingerprint(test, spec.split_group_col) == row.test_group_fingerprint
            cache[split_key] = (spec, make_pools(train, test, spec, int(row.seed)))
        spec, pools = cache[split_key]
        for part in ("members", "controls", "reference"):
            assert (
                fingerprint(getattr(pools, part), spec.split_group_col)
                == identity[f"{part}_group_fingerprint"]
            )
        scorefile = root / saved["scores_path"]
        assert sha(scorefile) == saved["scores_sha256"]
        with np.load(scorefile) as arrays:
            y = arrays["labels"]
            n = len(pools.members)
            np.testing.assert_array_equal(y, np.r_[np.ones(n), np.zeros(n)])
            expected = (
                pd.concat([pools.members, pools.controls])[spec.split_group_col]
                .astype(str)
                .to_numpy(dtype=str)
            )
            np.testing.assert_array_equal(arrays["candidate_groups"], expected)
            np.testing.assert_array_equal(
                arrays["reference_groups"],
                pools.reference[spec.split_group_col].astype(str).to_numpy(dtype=str),
            )
            assert not set(arrays["reference_groups"]) & set(arrays["candidate_groups"])
            np.testing.assert_allclose(
                arrays["domias_kde"],
                arrays["log_synthetic"] - arrays["log_reference"],
                rtol=0,
                atol=1e-10,
            )
            subset = table[
                (table.dataset_family == row.dataset_family)
                & (table.method == row.method)
                & (table.seed == row.seed)
            ]
            assert set(subset.attack) == {"domias_kde", "domias_paired_dcr"}
            for item in saved["metrics"]:
                actual = empirical_roc_points(y, arrays[item["attack"]])
                tab = subset[subset.attack == item["attack"]].iloc[0]
                for name, expected_value in actual.items():
                    assert np.isclose(expected_value, item[name], atol=1e-12, rtol=0)
                    assert np.isclose(expected_value, tab[name], atol=1e-12, rtol=0)
                assert tab.n_reference == len(pools.reference)
                assert tab.auroc_ci_low <= tab.auroc_ci_high
                assert tab.achieved_fpr_01 <= 0.01 and tab.achieved_fpr_05 <= 0.05
    return {
        "status": "passed",
        "cohorts": 63,
        "recomputed_attack_rows": 126,
        "protocol_sha256": digest,
        "metric_csv_sha256": sha(folder / "attack_metrics.csv"),
        "reference_candidate_overlap": 0,
        "originals": "unchanged",
        "estimator": "DOMIAS-KDE_mixed_table_adaptation",
    }


if __name__ == "__main__":
    report = audit()
    write_json(ROOT / "outputs/main/domias_attacks/audit.json", report)
    print(report)
