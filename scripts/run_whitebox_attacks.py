"""Refit original deep baselines and evaluate actual internal-access attacks."""

from __future__ import annotations

import argparse
import gc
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

from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.privacy import _encode_frames, _nearest_gower
from summit_la.evaluation.privacy_attacks import attack_pools, empirical_roc_points
from summit_la.evaluation.whitebox import (
    CTGAN_CONTEXTS,
    DIFFUSION_DRAWS,
    DIFFUSION_FRACTIONS,
    TVAE_DRAWS,
    capture_fit,
    checkpoint_bundle,
    evaluate_internal,
    internal_features,
)
from summit_la.generation.raw_oracles import generate_raw_oracle
from summit_la.randomness import named_stream_seed, synthesis_stream_seed


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def group_hash(frame, column):
    return hashlib.sha256(
        "\n".join(sorted(frame[column].astype(str).unique())).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["UCI", "OULAD", "MOOC"],
        default=["UCI", "OULAD", "MOOC"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["ctgan", "tvae", "tabddpm"],
        default=["ctgan", "tvae", "tabddpm"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=[0, 1, 2], default=[0, 1, 2]
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two epochs/three steps, private temporary outputs; never published",
    )
    args = parser.parse_args()
    root = ROOT / "outputs/main"
    out = ROOT / ".venv/whitebox_smoke" if args.smoke else root / "whitebox_attacks"
    private = out / "private" if args.smoke else ROOT / ".venv/whitebox_models"
    for folder in (out, out / "cohorts", out / "synthetic_samples", private):
        folder.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("White-box baseline refits require CUDA")
    protocol = {
        "target_status": "separate_refits_original_splits_and_training_config_main_results_unchanged",
        "expected_refits": 27,
        "replicate_seeds": [0, 1, 2],
        "target_pools": "same_one_learner_equal_pools_as_artifact_audit_cap1000",
        "ctgan": {
            "score": "critic_mean_synthetic_background_packs",
            "contexts": CTGAN_CONTEXTS,
        },
        "tvae": {"score": "negative_mc_elbo_upstream_objective", "draws": TVAE_DRAWS},
        "tabddpm": {
            "score": "negative_mean_mixed_loss_on_fixed_timestep_grid",
            "fractions": DIFFUSION_FRACTIONS,
            "draws_per_timestep": DIFFUSION_DRAWS,
        },
        "secondary_attack": "300_ExtraTrees_leaf5_5fold_stratified_group_CV_on_internal_features",
        "comparators": "negative_Gower_DCR_on_refit_synthetic_data_same_valid_targets",
        "checkpoints": "private_ignored_directory_no_training_row_sampler_or_loader",
        "unknown_tabddpm_categories": "not_scorable_report_coverage_no_class_clipping",
        "score_orientation": "prespecified_no_heldout_inversion_or_best_attack_selection",
        "implementation_sha256": {
            name: sha(ROOT / name)
            for name in (
                "scripts/run_whitebox_attacks.py",
                "summit_la/evaluation/whitebox.py",
                "summit_la/generation/raw_oracles.py",
                "summit_la/evaluation/privacy_attacks.py",
            )
        },
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "sdv",
                "ctgan",
                "synthyverse",
                "numpy",
                "scikit-learn",
            )
        },
        "smoke_test": args.smoke,
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    old_protocol = out / "protocol.json"
    if (
        args.resume
        and old_protocol.exists()
        and json.loads(old_protocol.read_text())["protocol_sha256"] != protocol_hash
    ):
        raise RuntimeError(
            "White-box protocol changed; do not resume incompatible refits"
        )
    write_json(old_protocol, dict(protocol, protocol_sha256=protocol_hash))
    raw = pd.read_csv(root / "paper/supp_tables/raw_privacy_metrics.csv")
    selected = raw[
        raw.dataset_family.isin(args.datasets)
        & raw.method.isin(args.methods)
        & raw.seed.isin(args.seeds)
    ]
    selected = selected.assign(
        _ds=selected.dataset_family.map({"UCI": 0, "OULAD": 1, "MOOC": 2}),
        _method=selected.method.map({"ctgan": 0, "tvae": 1, "tabddpm": 2}),
    )
    selected = selected.sort_values(["_ds", "seed", "_method"])
    all_rows, records = [], []
    started = time.perf_counter()

    def manifest(status, **extra):
        write_json(
            out / "manifest.json",
            dict(
                status=status,
                pid=os.getpid(),
                protocol_sha256=protocol_hash,
                n_refits=len(records),
                expected_refits=27,
                attack_rows=len(all_rows),
                elapsed_seconds=time.perf_counter() - started,
                cohorts=records,
                **extra,
            ),
        )

    manifest("running")
    try:
        with threadpool_limits(limits=1):
            torch.set_num_threads(1)
            for number, row in enumerate(selected.itertuples(), 1):
                instance, seed, method = row.dataset_instance, int(row.seed), row.method
                key = f"{instance}_seed{seed}_{method}"
                result_path = out / "cohorts" / f"{key}.json"
                original = (
                    root
                    / row.run
                    / "synthetic_samples"
                    / f"{instance}_seed{seed}_S4_{method}.csv.gz"
                )
                sidecar = original.with_name(
                    original.name.replace(".csv.gz", ".oracle_provenance.json")
                )
                card = (
                    root
                    / f"{row.dataset_family.lower()}_summary_grid/cards/{instance}_seed{seed}_S4.json"
                )
                data_path = ROOT / f"data/processed/{instance}.csv"
                schema_path = data_path.with_suffix(".meta.json")
                binding = {
                    "protocol_sha256": protocol_hash,
                    "original_synthetic_sha256": sha(original),
                    "original_provenance_sha256": sha(sidecar),
                    "card_sha256": sha(card),
                    "processed_sha256": sha(data_path),
                    "schema_sha256": sha(schema_path),
                }
                if args.resume and result_path.exists():
                    result = json.loads(result_path.read_text())
                    if (
                        result["binding"] != binding
                        or sha(ROOT / result["checkpoint_path"])
                        != result["checkpoint_sha256"]
                    ):
                        raise RuntimeError(f"Refit checkpoint/source mismatch: {key}")
                    all_rows.extend(result["metrics"])
                    records.append({k: v for k, v in result.items() if k != "metrics"})
                    print(f"[{number}/{len(selected)}] resume {key}", flush=True)
                    continue
                print(f"[{number}/{len(selected)}] FIT {key}", flush=True)
                cohort_started = time.perf_counter()
                provenance = json.loads(sidecar.read_text())
                diag = provenance["raw_oracle_diagnostics"]
                data, spec = load_processed(data_path, schema_path)
                train, control = binary_group_train_test_split(
                    data,
                    target_col=spec.target_col,
                    group_col=spec.split_group_col,
                    seed=seed,
                )
                if (
                    group_hash(train, spec.split_group_col)
                    != row.train_group_fingerprint
                    or group_hash(control, spec.split_group_col)
                    != row.test_group_fingerprint
                ):
                    raise RuntimeError(f"Split mismatch: {key}")
                train_kwargs = {
                    "epochs": 2 if args.smoke else int(diag.get("oracle_epochs", 300)),
                    "batch_size": int(diag.get("oracle_batch_size", 500)),
                    "tabddpm_training_steps": 3
                    if args.smoke
                    else int(diag.get("oracle_training_steps", 5000)),
                    "tabddpm_batch_size": int(diag.get("oracle_batch_size", 1024)),
                    "tabddpm_num_timesteps": int(
                        diag.get("oracle_num_timesteps", 1000)
                    ),
                }
                fit_started = time.perf_counter()
                with capture_fit(method) as captured:
                    syn = generate_raw_oracle(
                        method,
                        train,
                        spec,
                        n=len(train),
                        seed=synthesis_stream_seed(seed),
                        **train_kwargs,
                    )
                fit_seconds = time.perf_counter() - fit_started
                bundle = checkpoint_bundle(method, captured)
                del captured
                checkpoint = private / f"{key}.pt"
                torch.save(
                    {
                        "bundle": bundle,
                        "binding": binding,
                        "training_config": train_kwargs,
                    },
                    checkpoint,
                )
                checkpoint_hash = sha(checkpoint)
                # Exercise persistence before using any weights in the attack.
                del bundle
                gc.collect()
                bundle = torch.load(
                    checkpoint, map_location="cuda", weights_only=False
                )["bundle"]
                syn_path = out / "synthetic_samples" / f"{key}.csv.gz"
                syn.to_csv(syn_path, index=False, compression="gzip")
                pools = attack_pools(train, control, spec, seed)
                candidates = pd.concat([pools.train, pools.control], ignore_index=True)
                labels = np.r_[
                    np.ones(len(pools.train), dtype=int),
                    np.zeros(len(pools.control), dtype=int),
                ]
                # Mix members/controls before stochastic encoding and MC draws.
                order = np.random.default_rng(
                    named_stream_seed(seed, "whitebox:candidate_order")
                ).permutation(len(candidates))
                candidates, labels = (
                    candidates.iloc[order].reset_index(drop=True),
                    labels[order],
                )
                columns = [spec.target_col, *spec.categorical_cols, *spec.numeric_cols]
                attack_started = time.perf_counter()
                features, feature_names = internal_features(
                    bundle,
                    candidates[columns],
                    syn[columns],
                    named_stream_seed(seed, f"whitebox:{instance}:{method}"),
                )
                metrics, valid, oof = evaluate_internal(
                    features,
                    labels,
                    candidates[spec.split_group_col].astype(str).to_numpy(),
                    seed,
                )
                enc, ranges = _encode_frames([train, candidates.loc[valid], syn], spec)
                dcr = -_nearest_gower(enc[1], enc[2], ranges, batch_size=256)[:, 0]
                metrics.append(
                    dict(
                        attack="refit_artifact_dcr",
                        **empirical_roc_points(labels[valid], dcr),
                        valid_member_fraction=float(valid[labels == 1].mean()),
                        valid_control_fraction=float(valid[labels == 0].mean()),
                    )
                )
                np.savez_compressed(
                    private / f"{key}_scores.npz",
                    labels=labels,
                    features=features,
                    valid=valid,
                    internal_oof=oof,
                    refit_dcr=dcr,
                )
                for metric in metrics:
                    metric.update(
                        dataset_family=row.dataset_family,
                        dataset_instance=instance,
                        method=method,
                        seed=seed,
                        protocol_sha256=protocol_hash,
                        checkpoint_sha256=checkpoint_hash,
                    )
                # Original artifacts and Cards are read-only inputs throughout.
                if (
                    sha(original) != binding["original_synthetic_sha256"]
                    or sha(card) != binding["card_sha256"]
                ):
                    raise RuntimeError("Original artifact/Card changed during refit")
                result = {
                    "binding": binding,
                    "key": key,
                    "dataset_family": row.dataset_family,
                    "method": method,
                    "seed": seed,
                    "checkpoint_path": checkpoint.relative_to(ROOT).as_posix(),
                    "checkpoint_sha256": checkpoint_hash,
                    "synthetic_path": syn_path.relative_to(ROOT).as_posix(),
                    "synthetic_sha256": sha(syn_path),
                    "train_group_fingerprint": row.train_group_fingerprint,
                    "test_group_fingerprint": row.test_group_fingerprint,
                    "attack_train_group_fingerprint": group_hash(
                        pools.train, spec.split_group_col
                    ),
                    "attack_control_group_fingerprint": group_hash(
                        pools.control, spec.split_group_col
                    ),
                    "training_config": train_kwargs,
                    "actual_oracle_diagnostics": syn.attrs.get(
                        "oracle_diagnostics", {}
                    ),
                    "feature_names": feature_names,
                    "fit_and_synthesis_seconds": fit_seconds,
                    "attack_seconds": time.perf_counter() - attack_started,
                    "elapsed_seconds": time.perf_counter() - cohort_started,
                    "metrics": metrics,
                }
                write_json(result_path, result)
                all_rows.extend(metrics)
                records.append({k: v for k, v in result.items() if k != "metrics"})
                pd.DataFrame(all_rows).to_csv(out / "attack_metrics.csv", index=False)
                manifest("running", current_key=key)
                print(
                    f"DONE {key}: "
                    + ", ".join(f"{m['attack']}={m['auroc']:.4f}" for m in metrics),
                    flush=True,
                )
                del bundle, features, data, train, control, syn, enc
                gc.collect()
                torch.cuda.empty_cache()
        pd.DataFrame(all_rows).to_csv(out / "attack_metrics.csv", index=False)
        complete = len(records) == 27 and len(all_rows) == 81 and not args.smoke
        manifest(
            "complete" if complete else "partial_smoke" if args.smoke else "partial"
        )
        print(
            f"WHITEBOX {'COMPLETE' if complete else 'PARTIAL'}: {len(records)} refits, {len(all_rows)} metrics",
            flush=True,
        )
    except Exception as exc:
        manifest("failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
