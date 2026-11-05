"""Audit all S3 stages, preserved comparisons, exact overlaps and DOMIAS scores."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from summit_la.artifacts import resolve_artifact_path
from scripts.run_s3_privacy import (
    OUTPUT,
    STAGE_ROWS,
    design,
    fingerprint,
    paths_for,
    sha,
    write_json,
)
from summit_la.data.loaders import load_processed, read_synthetic_cohort
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools
from summit_la.evaluation.privacy import _prepare_frame
from summit_la.evaluation.privacy_attacks import attack_pools, empirical_roc_points


def audit_stage(stage):
    folder = OUTPUT / stage
    protocol = json.loads((folder / "protocol.json").read_text())
    digest = protocol.pop("protocol_sha256")
    assert (
        hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        == digest
    )
    assert protocol["runner_sha256"] == sha(ROOT / "scripts/run_s3_privacy.py")
    for path, expected in protocol["implementation_sha256"].items():
        assert sha(resolve_artifact_path(ROOT, path)) == expected, path
    for path, expected in protocol["preserved_files"].items():
        assert sha(resolve_artifact_path(ROOT, path)) == expected, path
    assert (
        sha(resolve_artifact_path(ROOT, protocol["parent_protocol_path"]))
        == protocol["parent_protocol_file_sha256"]
    )
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["n_cohorts"] == 9
    assert manifest["protocol_sha256"] == digest
    assert manifest["metrics_sha256"] == sha(folder / "metrics.csv")
    table = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
    assert len(table) == manifest["n_metric_rows"] == 9 * STAGE_ROWS[stage]
    assert set(table.method) == {"summit_s3"} and set(table.summary_level) == {"S3"}
    keys = ["dataset_family", "seed"] + ([] if stage == "full" else ["attack"])
    assert not table.duplicated(keys).any()
    assert table.protocol_sha256.eq(digest).all()
    for row in design().itertuples():
        key = f"{row.dataset_instance}_seed{int(row.seed)}_summit_s3"
        saved = json.loads((folder / "cohorts" / f"{key}.json").read_text())
        identity = saved["identity"]
        paths = paths_for(row)
        assert json.loads(paths["card"].read_text())["level"] == "S3"
        subset = table[
            table.dataset_family.eq(row.dataset_family) & table.seed.eq(row.seed)
        ]
        for name, path in paths.items():
            assert sha(path) == identity[f"{name}_sha256"]
            assert subset[f"{name}_sha256"].eq(identity[f"{name}_sha256"]).all()
        assert len(saved["metrics"]) == len(subset) == STAGE_ROWS[stage]
        for item in saved["metrics"]:
            tab = (
                subset.iloc[0]
                if stage == "full"
                else subset[subset.attack.eq(item["attack"])].iloc[0]
            )
            for name, value in item.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    assert np.isclose(tab[name], value, rtol=0, atol=1e-12), (key, name)
        data, spec = load_processed(paths["processed"], paths["schema"])
        train, holdout = binary_group_train_test_split(
            data,
            target_col=spec.target_col,
            group_col=spec.split_group_col,
            seed=int(row.seed),
        )
        assert (
            fingerprint(train, spec.split_group_col)
            == identity["train_group_fingerprint"]
            == row.train_group_fingerprint
        )
        assert (
            fingerprint(holdout, spec.split_group_col)
            == identity["test_group_fingerprint"]
            == row.test_group_fingerprint
        )
        if stage == "full":
            synthetic = read_synthetic_cohort(paths["synthetic"])
            tab = subset.iloc[0]
            assert (
                len(train) == tab.n_train_privacy and len(holdout) == tab.n_test_privacy
            )
            assert len(synthetic) == tab.n_syn_privacy == row.n_syn_privacy
            prepared = [_prepare_frame(f, spec) for f in (train, holdout, synthetic)]
            for categorical in (False, True):
                cols = (
                    [spec.target_col, *spec.categorical_cols]
                    if categorical
                    else list(prepared[0].columns)
                )
                indices = [pd.MultiIndex.from_frame(f[cols]) for f in prepared]
                for i, part in enumerate(("train", "test")):
                    collision = (
                        f"categorical_{part}_match_rate"
                        if categorical
                        else f"exact_{part}_match_rate"
                    )
                    reproduction = (
                        f"categorical_{part}_reproduction_rate"
                        if categorical
                        else f"{part}_record_reproduction_rate"
                    )
                    assert np.isclose(
                        indices[2].isin(indices[i]).mean(), tab[collision], atol=1e-12
                    )
                    assert np.isclose(
                        indices[i].isin(indices[2]).mean(),
                        tab[reproduction],
                        atol=1e-12,
                    )
            assert tab.learned_neighbor_mia_group_overlap_count == 0
            assert (
                tab.learned_neighbor_mia_n_train_groups
                == train[spec.split_group_col].nunique()
            )
            assert (
                tab.learned_neighbor_mia_n_test_groups
                == holdout[spec.split_group_col].nunique()
            )
            assert np.isclose(
                tab.train_closer_rate
                + tab.test_closer_rate
                + tab.train_test_distance_tie_rate,
                1,
            )
        elif stage == "controlled":
            pools = attack_pools(train, holdout, spec, int(row.seed))
            parent = json.loads(
                (
                    ROOT
                    / f"outputs/main/privacy_attacks/cohorts/{row.dataset_instance}_seed{int(row.seed)}_summit.json"
                ).read_text()
            )
            for part in ("train", "control"):
                name = f"attack_{part}_group_fingerprint"
                assert (
                    fingerprint(getattr(pools, part), spec.split_group_col)
                    == saved["details"][name]
                    == parent["identity"][name]
                )
            assert set(subset.attack) == {
                "inference_outcome",
                "inference_protected",
                "linkability",
                "singling_out",
                "mia_dcr",
                "mia_learned_neighbor",
            }
            for item in subset.itertuples():
                if item.attack.startswith("mia_"):
                    assert item.n_members == item.n_nonmembers <= 1000
                    assert 0 <= item.auroc <= 1 and 0 <= item.achieved_fpr_01 <= 0.01
                    assert 0 <= item.tpr_at_fpr_01 <= item.tpr_at_fpr_05 <= 1
                elif item.n_train_attacked:
                    assert item.n_train_attacked == item.n_control_attacked
                    assert np.isclose(
                        item.train_rate, item.train_successes / item.n_train_attacked
                    )
                    assert np.isclose(
                        item.control_rate,
                        item.control_successes / item.n_control_attacked,
                    )
                    assert np.isclose(item.excess, item.train_rate - item.control_rate)
                    if item.attack == "singling_out":
                        assert np.isclose(
                            item.query_coverage,
                            item.generated_queries / item.query_budget,
                        )
                else:
                    assert item.attack == "singling_out" and pd.isna(item.train_rate)
        else:
            pools = make_pools(train, holdout, spec, int(row.seed))
            details = saved["details"]
            parent = json.loads(
                (
                    ROOT
                    / f"outputs/main/domias_attacks/cohorts/{row.dataset_instance}_seed{int(row.seed)}_summit.json"
                ).read_text()
            )
            for part in ("members", "controls", "reference"):
                name = f"{part}_group_fingerprint"
                assert (
                    fingerprint(getattr(pools, part), spec.split_group_col)
                    == details[name]
                    == parent["identity"][name]
                )
            score_path = resolve_artifact_path(ROOT, details["scores_path"])
            assert sha(score_path) == details["scores_sha256"]
            with np.load(score_path) as arrays:
                expected = (
                    pd.concat([pools.members, pools.controls])[spec.split_group_col]
                    .astype(str)
                    .to_numpy(dtype=str)
                )
                np.testing.assert_array_equal(arrays["candidate_groups"], expected)
                np.testing.assert_array_equal(
                    arrays["reference_groups"],
                    pools.reference[spec.split_group_col]
                    .astype(str)
                    .to_numpy(dtype=str),
                )
                assert not set(arrays["reference_groups"]) & set(
                    arrays["candidate_groups"]
                )
                np.testing.assert_array_equal(
                    arrays["labels"],
                    np.r_[np.ones(len(pools.members)), np.zeros(len(pools.controls))],
                )
                np.testing.assert_allclose(
                    arrays["domias_kde"],
                    arrays["log_synthetic"] - arrays["log_reference"],
                    rtol=0,
                    atol=1e-10,
                )
                for item in subset.itertuples():
                    metrics = empirical_roc_points(
                        arrays["labels"], arrays[item.attack]
                    )
                    for name, value in metrics.items():
                        assert np.isclose(
                            getattr(item, name), value, rtol=0, atol=1e-12
                        )
                    assert item.n_reference == len(pools.reference)
                    assert item.achieved_fpr_01 <= 0.01 and item.achieved_fpr_05 <= 0.05
    result = {
        "status": "passed",
        "stage": stage,
        "cohorts": 9,
        "metric_rows": len(table),
        "protocol_sha256": digest,
        "metrics_sha256": sha(folder / "metrics.csv"),
        "S4_and_baseline_results": "unchanged",
        "S3_S4_attack_pools": "identical",
        "immutable_cards_and_synthetic_inputs": "passed",
    }
    write_json(folder / "audit.json", result)
    return result


if __name__ == "__main__":
    reports = [audit_stage(stage) for stage in STAGE_ROWS]
    write_json(OUTPUT / "audit.json", {"status": "passed", "stages": reports})
    print(json.dumps(reports, indent=2))
