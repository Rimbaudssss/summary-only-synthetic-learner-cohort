"""DOMIAS on all seven saved main methods, three tasks and three seeds.

No generator fitting, Card regeneration, API calls or main-cohort writes.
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

from summit_la.data.loaders import load_processed, read_synthetic_cohort
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import (
    BOOTSTRAPS,
    COVARIANCE_RIDGE,
    REFERENCE_FRACTION,
    TARGET_CAP,
    density_attack,
    make_pools,
    score_metrics,
)
from summit_la.evaluation.privacy import _encode_frames, _nearest_gower
from summit_la.randomness import named_stream_seed
from summit_la.visualization.labels import PRIVACY_METHODS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(frame, group):
    return hashlib.sha256(
        "\n".join(sorted(frame[group].astype(str).unique())).encode()
    ).hexdigest()


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def source_paths(row):
    instance, seed, family = (
        row.dataset_instance,
        int(row.seed),
        row.dataset_family.lower(),
    )
    return {
        "synthetic": ROOT
        / "outputs/main"
        / row.run
        / "synthetic_samples"
        / f"{instance}_seed{seed}_S4_{row.method}.csv.gz",
        "card": ROOT
        / f"outputs/main/{family}_summary_grid/cards/{instance}_seed{seed}_S4.json",
        "processed": ROOT / f"data/processed/{instance}.csv",
        "schema": ROOT / f"data/processed/{instance}.meta.json",
    }


def protocol(device):
    return {
        "attack": "DOMIAS-KDE",
        "paper": "https://proceedings.mlr.press/v206/breugel23a.html",
        "formula": "Eq2_log_p_synthetic_minus_log_p_reference",
        "density_estimator": "Gaussian_KDE_full_covariance_Scott_bandwidth",
        "mixed_table_adaptation": "full_one_hot_reference_scaled_numeric_missing_indicators_fit_constant_dimensions_removed",
        "covariance_ridge": COVARIANCE_RIDGE,
        "reference_fraction_of_holdout_learners": REFERENCE_FRACTION,
        "reference_access": "auxiliary_real_same_population_records_not_published_card",
        "candidate_selection": "one_row_per_learner_equal_member_control_pools_disjoint_reference_shared_seven_methods",
        "attack_target_cap_per_class": TARGET_CAP,
        "reference_test_separation": "disjoint_learners_no_membership_labels_in_density_fitting",
        "score_orientation": "larger_density_ratio_predicts_member_no_posthoc_inversion",
        "paired_dcr": "same_candidates_same_original_synthetic_full_reference_only_Gower_ranges",
        "bootstrap_repetitions": BOOTSTRAPS,
        "uncertainty": "conditional_stratified_target_bootstrap_not_generator_refit_CI",
        "low_fpr": "empirical_ROC_no_interpolation_no_population_FPR_guarantee",
        "expected_cohorts": 63,
        "methods": PRIVACY_METHODS,
        "seeds": [0, 1, 2],
        "device": device,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch")
        },
        "implementation_sha256": {
            name: sha(ROOT / name)
            for name in (
                "summit_la/evaluation/domias.py",
                "scripts/run_domias_attacks.py",
                "summit_la/evaluation/privacy.py",
                "summit_la/evaluation/privacy_attacks.py",
                "summit_la/data/splitting.py",
                "summit_la/randomness.py",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Isolated smoke output, never published"
    )
    args = parser.parse_args()
    base = ROOT / (
        ".venv/domias_smoke" if args.limit else "outputs/main/domias_attacks"
    )
    private = ROOT / (
        ".venv/domias_smoke/scores" if args.limit else ".venv/domias_scores"
    )
    (base / "cohorts").mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    p = protocol(device)
    digest = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    write_json(base / "protocol.json", dict(p, protocol_sha256=digest))
    raw = pd.read_csv(ROOT / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv")
    raw = raw[raw.method.isin(PRIVACY_METHODS)].copy()
    if len(raw) != 63 or raw.duplicated(["dataset_family", "seed", "method"]).any():
        raise ValueError("Expected exactly 63 main synthetic cohorts, no ablations")
    raw["order"] = raw.dataset_family.map({"UCI": 0, "OULAD": 1, "MOOC": 2})
    raw = raw.sort_values(["order", "seed", "method"])
    if args.limit:
        raw = raw.head(args.limit)
    rows, completed, cache = [], [], {}
    start = time.perf_counter()

    def status(state, **extra):
        write_json(
            base / "manifest.json",
            dict(
                status=state,
                pid=os.getpid(),
                protocol_sha256=digest,
                n_cohorts=len(completed),
                n_attack_rows=len(rows),
                expected_cohorts=63,
                elapsed_seconds=time.perf_counter() - start,
                cohorts=completed,
                **extra,
            ),
        )

    status("running")
    try:
        with threadpool_limits(limits=1):
            for i, row in enumerate(raw.itertuples(), 1):
                key = f"{row.dataset_instance}_seed{row.seed}_{row.method}"
                paths = source_paths(row)
                split_key = (row.dataset_instance, int(row.seed))
                if split_key not in cache:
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
                        raise ValueError("Original split mismatch")
                    cache[split_key] = (
                        spec,
                        make_pools(train, holdout, spec, int(row.seed)),
                    )
                spec, pools = cache[split_key]
                identity = dict(
                    dataset_family=row.dataset_family,
                    dataset_instance=row.dataset_instance,
                    method=row.method,
                    seed=int(row.seed),
                    protocol_sha256=digest,
                    train_group_fingerprint=row.train_group_fingerprint,
                    test_group_fingerprint=row.test_group_fingerprint,
                    **{f"{name}_sha256": sha(path) for name, path in paths.items()},
                    **{
                        f"{name}_group_fingerprint": fingerprint(
                            getattr(pools, name), spec.split_group_col
                        )
                        for name in ("members", "controls", "reference")
                    },
                )
                checkpoint = base / "cohorts" / f"{key}.json"
                scores_path = private / f"{key}.npz"
                if args.resume and checkpoint.exists():
                    saved = json.loads(checkpoint.read_text())
                    if (
                        saved["identity"] != identity
                        or sha(scores_path) != saved["scores_sha256"]
                    ):
                        raise ValueError(f"Stale DOMIAS resume target: {key}")
                else:
                    print(f"[{i}/{len(raw)}] SCORE {key}", flush=True)
                    tick = time.perf_counter()
                    synthetic = read_synthetic_cohort(paths["synthetic"])
                    if len(synthetic) != row.n_syn_privacy:
                        raise ValueError("Synthetic size mismatch")
                    candidates = pd.concat(
                        [pools.members, pools.controls], ignore_index=True
                    )
                    labels = np.r_[
                        np.ones(len(pools.members), int),
                        np.zeros(len(pools.controls), int),
                    ]
                    score, log_syn, log_ref, diagnostics = density_attack(
                        pools.reference, synthetic, candidates, spec, device
                    )
                    enc, ranges = _encode_frames(
                        [pools.reference, candidates, synthetic], spec
                    )
                    dcr = -_nearest_gower(enc[1], enc[2], ranges, batch_size=128)[:, 0]
                    metrics = []
                    for attack, values in (
                        ("domias_kde", score),
                        ("domias_paired_dcr", dcr),
                    ):
                        metrics.append(
                            dict(
                                attack=attack,
                                **score_metrics(
                                    labels,
                                    values,
                                    named_stream_seed(
                                        int(row.seed), f"domias:ci:{attack}"
                                    ),
                                ),
                                **diagnostics,
                            )
                        )
                    np.savez_compressed(
                        scores_path,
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
                    saved = {
                        "identity": identity,
                        "metrics": metrics,
                        "scores_sha256": sha(scores_path),
                        "scores_path": scores_path.relative_to(ROOT).as_posix(),
                        "elapsed_seconds": time.perf_counter() - tick,
                    }
                    if any(
                        sha(path) != identity[f"{name}_sha256"]
                        for name, path in paths.items()
                    ):
                        raise ValueError("Immutable source changed")
                    write_json(checkpoint, saved)
                rows.extend(dict(identity, **metric) for metric in saved["metrics"])
                completed.append(
                    {"key": key, "elapsed_seconds": saved["elapsed_seconds"]}
                )
                pd.DataFrame(rows).to_csv(base / "attack_metrics.csv", index=False)
                status("running")
                print(
                    f"[{i}/{len(raw)}] {key}: DOMIAS={saved['metrics'][0]['auroc']:.4f}, paired DCR={saved['metrics'][1]['auroc']:.4f}, {saved['elapsed_seconds']:.1f}s",
                    flush=True,
                )
        complete = len(completed) == 63 and len(rows) == 126 and not args.limit
        status("complete" if complete else "smoke_test_only")
        print("DOMIAS COMPLETE" if complete else "DOMIAS SMOKE ONLY", flush=True)
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
