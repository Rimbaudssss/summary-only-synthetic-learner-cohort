"""Evaluate saved SUMMIT-LA S3 cohorts with the frozen S4 privacy protocols.

Stages use the original environments: full/domias in the main environment,
controlled in .venv/privacy. Existing S4/baseline results are never rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from summit_la.artifacts import resolve_artifact_path
from summit_la.data.loaders import load_processed, read_synthetic_cohort
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import density_attack, make_pools, score_metrics
from summit_la.evaluation.metrics import disclosure_metrics
from summit_la.evaluation.privacy import (
    _encode_frames,
    _nearest_gower,
    exact_privacy_metrics,
)
from summit_la.evaluation.privacy_attacks import (
    artifact_attacks,
    attack_pools,
    singling_out_attack,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard

OUTPUT = ROOT / "outputs/main/privacy_s3"
RAW = ROOT / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv"
STAGE_ROWS = {"full": 1, "controlled": 6, "domias": 2}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(frame, group):
    return hashlib.sha256(
        "\n".join(sorted(frame[group].astype(str).unique())).encode()
    ).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def design():
    rows = pd.read_csv(RAW)
    rows = rows[rows.method.eq("summit") & rows.summary_level.eq("S4")].copy()
    keys = set(rows[["dataset_family", "seed"]].itertuples(index=False, name=None))
    if len(rows) != 9 or keys != {
        (ds, seed) for ds in ("UCI", "OULAD", "MOOC") for seed in range(3)
    }:
        raise ValueError(
            "S3 requires exactly the nine frozen SUMMIT-LA reporting splits"
        )
    return rows.sort_values(
        ["dataset_family", "seed"],
        key=lambda x: (
            x.map({"UCI": 0, "OULAD": 1, "MOOC": 2})
            if x.name == "dataset_family"
            else x
        ),
    )


def paths_for(row):
    run = f"{row.dataset_family.lower()}_summary_grid"
    key = f"{row.dataset_instance}_seed{int(row.seed)}_S3"
    return {
        "synthetic": ROOT / f"outputs/main/{run}/synthetic_samples/{key}_summit.csv.gz",
        "card": ROOT / f"outputs/main/{run}/cards/{key}.json",
        "processed": ROOT / f"data/processed/{row.dataset_instance}.csv",
        "schema": ROOT / f"data/processed/{row.dataset_instance}.meta.json",
    }


def stage_protocol(stage):
    parent_folder = "privacy_attacks" if stage == "controlled" else "domias_attacks"
    parent_path = ROOT / f"outputs/main/{parent_folder}/protocol.json"
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    for path, expected in parent["implementation_sha256"].items():
        if sha(resolve_artifact_path(ROOT, path)) != expected:
            raise ValueError(f"Frozen S4 implementation changed: {path}")
    for package, version in parent["packages"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(
                f"Use the original {stage} environment: {package}=={version}"
            )
    return {
        "scope": "SUMMIT-LA_S3_saved_artifacts_only",
        "stage": stage,
        "expected_cohorts": 9,
        "expected_rows": 9 * STAGE_ROWS[stage],
        "seeds": [0, 1, 2],
        "parent_protocol_path": parent_path.relative_to(ROOT).as_posix(),
        "parent_protocol_sha256": parent["protocol_sha256"],
        "parent_protocol_file_sha256": sha(parent_path),
        "packages": parent["packages"],
        "runner_sha256": sha(Path(__file__)),
        "implementation_sha256": {
            **parent["implementation_sha256"],
            "summit_la/evaluation/metrics.py": sha(
                ROOT / "summit_la/evaluation/metrics.py"
            ),
            "summit_la/data/loaders.py": sha(ROOT / "summit_la/data/loaders.py"),
            "summit_la/summary/card.py": sha(ROOT / "summit_la/summary/card.py"),
        },
        "preserved_files": {
            name: sha(resolve_artifact_path(ROOT, name))
            for name in (
                "outputs/main/reports/supp_tables/raw_privacy_metrics.csv",
                "outputs/main/privacy_attacks/attack_metrics.csv",
                "outputs/main/domias_attacks/attack_metrics.csv",
                "outputs/main/whitebox_attacks/attack_metrics.csv",
            )
        },
        "full_data_settings": {
            "min_cell": 10,
            "batch_size": 128,
            "seed": "replicate",
            "groups": "explicit_original_split",
        },
        "comparability": "identical_attack_functions_settings_named_streams_and_learner_pools_as_S4",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def evaluate(stage, row, train, holdout, synthetic, spec, card, private):
    seed = int(row.seed)
    if stage == "full":
        values = exact_privacy_metrics(
            train,
            holdout,
            synthetic,
            spec,
            card=card,
            min_cell=10,
            batch_size=128,
            seed=seed,
            train_groups=train[spec.split_group_col],
            test_groups=holdout[spec.split_group_col],
        )
        disclosure = disclosure_metrics(train, synthetic, card, spec, min_cell=10)
        values.update(
            {key: value for key, value in disclosure.items() if key not in values}
        )
        return [values], {}
    if stage == "controlled":
        pools = attack_pools(train, holdout, spec, seed)
        old = json.loads(
            (
                ROOT
                / f"outputs/main/privacy_attacks/cohorts/{row.dataset_instance}_seed{seed}_summit.json"
            ).read_text()
        )
        for part in ("train", "control"):
            if (
                fingerprint(getattr(pools, part), spec.split_group_col)
                != old["identity"][f"attack_{part}_group_fingerprint"]
            ):
                raise ValueError("S3/S4 controlled attack pools differ")
        metrics = artifact_attacks(train, pools, synthetic, spec, card, seed)
        metrics.append(singling_out_attack(pools, synthetic, spec, seed))
        return metrics, {
            f"attack_{part}_group_fingerprint": fingerprint(
                getattr(pools, part), spec.split_group_col
            )
            for part in ("train", "control")
        }

    pools = make_pools(train, holdout, spec, seed)
    old = json.loads(
        (
            ROOT
            / f"outputs/main/domias_attacks/cohorts/{row.dataset_instance}_seed{seed}_summit.json"
        ).read_text()
    )
    extra = {}
    for part in ("members", "controls", "reference"):
        name = f"{part}_group_fingerprint"
        extra[name] = fingerprint(getattr(pools, part), spec.split_group_col)
        if extra[name] != old["identity"][name]:
            raise ValueError("S3/S4 DOMIAS pools differ")
    candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
    labels = np.r_[np.ones(len(pools.members), int), np.zeros(len(pools.controls), int)]
    score, log_syn, log_ref, diagnostics = density_attack(
        pools.reference,
        synthetic,
        candidates,
        spec,
        "cuda" if torch.cuda.is_available() else "cpu",
    )
    enc, ranges = _encode_frames([pools.reference, candidates, synthetic], spec)
    dcr = -_nearest_gower(enc[1], enc[2], ranges, batch_size=128)[:, 0]
    metrics = [
        dict(
            attack=attack,
            **score_metrics(
                labels, values, named_stream_seed(seed, f"domias:ci:{attack}")
            ),
            **diagnostics,
        )
        for attack, values in (("domias_kde", score), ("domias_paired_dcr", dcr))
    ]
    private.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        private,
        labels=labels,
        domias_kde=score,
        log_synthetic=log_syn,
        log_reference=log_ref,
        domias_paired_dcr=dcr,
        candidate_groups=candidates[spec.split_group_col]
        .astype(str)
        .to_numpy(dtype=str),
        reference_groups=pools.reference[spec.split_group_col]
        .astype(str)
        .to_numpy(dtype=str),
    )
    extra.update(
        scores_path=private.relative_to(ROOT).as_posix(), scores_sha256=sha(private)
    )
    return metrics, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGE_ROWS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol = stage_protocol(args.stage)
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    folder = OUTPUT / args.stage
    (folder / "cohorts").mkdir(parents=True, exist_ok=True)
    if args.resume and (folder / "protocol.json").exists():
        saved = json.loads((folder / "protocol.json").read_text())
        if saved["protocol_sha256"] != digest:
            raise ValueError(
                "S3 resume protocol changed; existing results were not overwritten"
            )
    write_json(folder / "protocol.json", dict(protocol, protocol_sha256=digest))
    completed, rows = [], []
    start = time.perf_counter()

    def status(state, **extra):
        write_json(
            folder / "manifest.json",
            dict(
                status=state,
                stage=args.stage,
                pid=os.getpid(),
                protocol_sha256=digest,
                n_cohorts=len(completed),
                n_metric_rows=len(rows),
                elapsed_seconds=time.perf_counter() - start,
                cohorts=completed,
                **extra,
            ),
        )

    status("running")
    try:
        with threadpool_limits(limits=1):
            for index, row in enumerate(design().itertuples(), 1):
                paths = paths_for(row)
                key = f"{row.dataset_instance}_seed{int(row.seed)}_summit_s3"
                data, spec = load_processed(paths["processed"], paths["schema"])
                train, holdout = binary_group_train_test_split(
                    data,
                    target_col=spec.target_col,
                    group_col=spec.split_group_col,
                    seed=int(row.seed),
                )
                if (
                    fingerprint(train, spec.split_group_col)
                    != row.train_group_fingerprint
                    or fingerprint(holdout, spec.split_group_col)
                    != row.test_group_fingerprint
                ):
                    raise ValueError("Original learner-disjoint split mismatch")
                identity = dict(
                    dataset_family=row.dataset_family,
                    dataset_instance=row.dataset_instance,
                    run=f"{row.dataset_family.lower()}_summary_grid",
                    seed=int(row.seed),
                    method="summit_s3",
                    generator_method="summit",
                    summary_level="S3",
                    train_group_fingerprint=row.train_group_fingerprint,
                    test_group_fingerprint=row.test_group_fingerprint,
                    protocol_sha256=digest,
                    **{f"{name}_sha256": sha(path) for name, path in paths.items()},
                )
                checkpoint = folder / "cohorts" / f"{key}.json"
                if args.resume and checkpoint.exists():
                    saved = json.loads(checkpoint.read_text())
                    if saved["identity"] != identity:
                        raise ValueError("S3 input/protocol changed")
                    if (
                        "scores_path" in saved["details"]
                        and sha(ROOT / saved["details"]["scores_path"])
                        != saved["details"]["scores_sha256"]
                    ):
                        raise ValueError("Saved DOMIAS scores changed")
                else:
                    print(f"[{index}/9] START {args.stage} {key}", flush=True)
                    synthetic, card = (
                        read_synthetic_cohort(paths["synthetic"]),
                        SummaryCard.load(paths["card"]),
                    )
                    if len(synthetic) != row.n_syn_privacy:
                        raise ValueError(
                            "S3 synthetic size differs from its S4 comparison"
                        )
                    tick = time.perf_counter()
                    metrics, details = evaluate(
                        args.stage,
                        row,
                        train,
                        holdout,
                        synthetic,
                        spec,
                        card,
                        ROOT / f".venv/privacy_s3_scores/{key}.npz",
                    )
                    saved = {
                        "identity": identity,
                        "metrics": metrics,
                        "details": details,
                        "elapsed_seconds": time.perf_counter() - tick,
                    }
                    if any(
                        sha(path) != identity[f"{name}_sha256"]
                        for name, path in paths.items()
                    ):
                        raise ValueError("An immutable S3 input changed")
                    write_json(checkpoint, saved)
                rows.extend(dict(identity, **metric) for metric in saved["metrics"])
                completed.append(
                    {"key": key, "elapsed_seconds": saved["elapsed_seconds"]}
                )
                frame = pd.DataFrame(rows)
                for col in frame:
                    if (
                        frame[col]
                        .map(lambda v: isinstance(v, (list, tuple, dict)))
                        .any()
                    ):
                        frame[col] = frame[col].map(
                            lambda v: (
                                json.dumps(v)
                                if isinstance(v, (list, tuple, dict))
                                else v
                            )
                        )
                frame.to_csv(folder / "metrics.csv", index=False)
                status("running")
                print(
                    f"[{index}/9] DONE {args.stage} {key} {saved['elapsed_seconds']:.1f}s",
                    flush=True,
                )
        for path, expected in protocol["preserved_files"].items():
            if sha(resolve_artifact_path(ROOT, path)) != expected:
                raise ValueError("Existing comparison results changed")
        if len(completed) != 9 or len(rows) != protocol["expected_rows"]:
            raise ValueError("Incomplete S3 coverage")
        status("complete", metrics_sha256=sha(folder / "metrics.csv"))
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
