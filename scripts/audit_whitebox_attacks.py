"""Verify complete refits, immutable source artifacts, and every reported ROC."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from summit_la.evaluation.privacy_attacks import empirical_roc_points


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root=ROOT):
    folder = root / "outputs/main/whitebox_attacks"
    manifest = json.loads((folder / "manifest.json").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    assert manifest["status"] == "complete", "Refits are not complete"
    assert manifest["n_refits"] == 27 and manifest["attack_rows"] == 81
    assert not protocol["smoke_test"], "Smoke targets cannot be published"
    for name, digest in protocol["implementation_sha256"].items():
        assert sha(root / name) == digest, (
            f"Source changed after protocol freeze: {name}"
        )
    frame = pd.read_csv(folder / "attack_metrics.csv")
    assert (
        len(frame) == 81
        and not frame.duplicated(["dataset_family", "method", "seed", "attack"]).any()
    )
    assert set(frame.method) == {"ctgan", "tvae", "tabddpm"}
    assert set(frame.seed) == {0, 1, 2} and set(frame.dataset_family) == {
        "UCI",
        "OULAD",
        "MOOC",
    }
    assert set(frame.attack) == {
        "whitebox_model_score",
        "whitebox_internal_cv",
        "refit_artifact_dcr",
    }
    assert frame.protocol_sha256.eq(protocol["protocol_sha256"]).all()
    assert manifest["protocol_sha256"] == protocol["protocol_sha256"]
    raw = pd.read_csv(root / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv")
    n_recomputed = 0
    for record in manifest["cohorts"]:
        detail = json.loads((folder / "cohorts" / f"{record['key']}.json").read_text())
        assert {k: v for k, v in detail.items() if k != "metrics"} == record
        row = raw[
            (raw.dataset_family == record["dataset_family"])
            & (raw.method == record["method"])
            & (raw.seed == record["seed"])
        ].iloc[0]
        instance = row.dataset_instance
        original = (
            root
            / "outputs/main"
            / row.run
            / "synthetic_samples"
            / f"{instance}_seed{row.seed}_S4_{row.method}.csv.gz"
        )
        sidecar = original.with_name(
            original.name.replace(".csv.gz", ".oracle_provenance.json")
        )
        card = (
            root
            / f"outputs/main/{row.dataset_family.lower()}_summary_grid/cards/{instance}_seed{row.seed}_S4.json"
        )
        expected = {
            "original_synthetic_sha256": original,
            "original_provenance_sha256": sidecar,
            "card_sha256": card,
            "processed_sha256": root / f"data/processed/{instance}.csv",
            "schema_sha256": root / f"data/processed/{instance}.meta.json",
        }
        for key, path in expected.items():
            assert sha(path) == detail["binding"][key], (
                f"Source artifact changed: {path}"
            )
        assert sha(root / record["checkpoint_path"]) == record["checkpoint_sha256"]
        assert sha(root / record["synthetic_path"]) == record["synthetic_sha256"]
        assert record["train_group_fingerprint"] == row.train_group_fingerprint
        assert record["test_group_fingerprint"] == row.test_group_fingerprint
        provenance = json.loads(sidecar.read_text())["raw_oracle_diagnostics"]
        if row.method == "tabddpm":
            assert (
                record["training_config"]["tabddpm_training_steps"]
                == provenance["oracle_training_steps"]
                == 5000
            )
            assert (
                record["actual_oracle_diagnostics"]["oracle_num_timesteps"]
                == provenance["oracle_num_timesteps"]
                == 1000
            )
        else:
            assert (
                record["training_config"]["epochs"]
                == provenance["oracle_epochs"]
                == 300
            )
        assert (
            record["actual_oracle_diagnostics"]["oracle_batch_size"]
            == provenance["oracle_batch_size"]
        )
        assert record["actual_oracle_diagnostics"]["oracle_gpu_used"]
        scores = np.load(
            (root / record["checkpoint_path"]).with_name(f"{record['key']}_scores.npz")
        )
        valid = scores["valid"]
        assert np.array_equal(np.isfinite(scores["features"]).all(1), valid)
        labels = scores["labels"][valid]
        values = {
            "whitebox_model_score": scores["features"][valid, 0],
            "whitebox_internal_cv": scores["internal_oof"],
            "refit_artifact_dcr": scores["refit_dcr"],
        }
        for metric in detail["metrics"]:
            recomputed = empirical_roc_points(labels, values[metric["attack"]])
            published = frame[
                (frame.dataset_family == row.dataset_family)
                & (frame.method == row.method)
                & (frame.seed == row.seed)
                & (frame.attack == metric["attack"])
            ].iloc[0]
            for key, value in recomputed.items():
                assert np.isclose(metric[key], value, rtol=0, atol=1e-12), (
                    record["key"],
                    key,
                )
                assert np.isclose(published[key], value, rtol=0, atol=1e-12)
            for klass, name in (
                (1, "valid_member_fraction"),
                (0, "valid_control_fraction"),
            ):
                rate = valid[scores["labels"] == klass].mean()
                assert np.isclose(metric[name], rate, atol=1e-12)
                assert np.isclose(published[name], rate, atol=1e-12)
            assert (
                metric["achieved_fpr_01"] <= 0.01 and metric["achieved_fpr_05"] <= 0.05
            )
            n_recomputed += 1
    return {
        "status": "passed",
        "refits": len(manifest["cohorts"]),
        "recomputed_attack_rows": n_recomputed,
        "metric_csv_sha256": sha(folder / "attack_metrics.csv"),
        "protocol_sha256": protocol["protocol_sha256"],
        "original_artifacts_and_cards": "unchanged",
        "checkpoints": "verified_private",
        "training_configuration": "original",
        "model_internal_access": "persisted_parameters_and_transforms",
    }


if __name__ == "__main__":
    result = audit()
    (ROOT / "outputs/main/whitebox_attacks/audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
