"""Re-evaluate saved artifacts only; never train or regenerate a cohort."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from threadpoolctl import threadpool_limits

from summit_la.data.loaders import load_processed, read_synthetic_cohort
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.privacy_attacks import (
    ATTACK_TARGET_CAP,
    SINGLING_ARITIES,
    SINGLING_MAX_ATTEMPTS,
    SINGLING_QUERY_BUDGET,
    artifact_attacks,
    attack_pools,
    singling_out_attack,
)
from summit_la.randomness import STREAM_DERIVATION
from summit_la.summary.card import SummaryCard

METRIC_RENAMES = {
    "whitebox_mia": "learned_neighbor_mia",
    "privacy_whitebox_cv": "privacy_learned_neighbor_cv",
    "exploratory_posthoc_upper_bound": "exploratory_posthoc_selected_feature",
    "full_profile_unique_rate": "full_profile_distinct_ratio",
    "unique_profile_rate": "protected_profile_distinct_ratio",
    "full_profile_rare_rate": "full_profile_low_support_rate",
}


def migrate_metric_names(root: Path) -> int:
    """Mechanical label-only migration; preserve numeric bytes and Cards."""
    count = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in (".csv", ".md", ".json"):
            continue
        if {"cards", "synthetic_samples", "privacy_attacks"}.intersection(path.parts):
            continue
        old = path.read_bytes()
        new = old
        for source, target in METRIC_RENAMES.items():
            new = new.replace(source.encode(), target.encode())
        if old != new:
            path.write_bytes(new)
            count += 1
    return count


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_fingerprint(frame: pd.DataFrame, column: str) -> str:
    return hashlib.sha256(
        "\n".join(sorted(frame[column].astype(str).unique())).encode()
    ).hexdigest()


def write_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "outputs/main")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Smoke test only; never considered complete",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output_dir or root / "privacy_attacks"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out / "cohorts"
    checkpoint_dir.mkdir(exist_ok=True)
    migrated = migrate_metric_names(root)
    print(
        f"Canonicalized labels in {migrated} derived files; no numeric changes",
        flush=True,
    )
    raw = pd.read_csv(root / "paper/supp_tables/raw_privacy_metrics.csv")
    keys = ["dataset_family", "seed", "method"]
    if len(raw) != 108 or raw.duplicated(keys).any():
        raise RuntimeError("Expected exactly 108 unique S4/RAW cohorts")
    if set(raw.seed) != {0, 1, 2} or raw.method.nunique() != 12:
        raise RuntimeError("Unexpected replicate/method coverage")
    selected = raw.sort_values(["dataset_instance", "seed", "method"])
    # Begin with the small task, then advance to the larger cohorts.
    selected = selected.assign(
        _order=selected.dataset_family.map({"UCI": 0, "OULAD": 1, "MOOC": 2})
    )
    selected = selected.sort_values(["_order", "seed", "method"])
    if args.limit:
        selected = selected.head(args.limit)
    protocol = {
        "scope": "saved_S4_and_RAW_cohorts_only_no_generator_training",
        "expected_cohorts": 108,
        "replicate_seeds": [0, 1, 2],
        "attack_target_cap_per_pool": ATTACK_TARGET_CAP,
        "target_selection": "one_random_row_per_learner_equal_pools_shared_across_methods",
        "singling_query_budget": SINGLING_QUERY_BUDGET,
        "singling_max_attempts": SINGLING_MAX_ATTEMPTS,
        "singling_arities": SINGLING_ARITIES,
        "singling_escalation": "increase_arity_only_on_synthetic_query_shortfall_never_real_success",
        "singling_real_duplicates": "retained_no_size_correction_fit",
        "singling_denominator": "constructed_queries_with_budget_yield_and_coverage_also_reported",
        "inference_secrets": "outcome_and_first_protected_attribute_in_existing_task_contract",
        "inference_baselines": "analytic_random_synthetic_label_and_synthetic_majority",
        "linkability_views": "alphabetically_sorted_predictors_alternating_disjoint_halves_no_target",
        "linkability_neighbors": 1,
        "linkability_baseline": "analytic_1_over_n_synthetic",
        "neighbor_distance": "missing_aware_gower_full_train_only_numeric_ranges",
        "neighbor_ties": "prespecified_random_reference_order_independent_across_link_views",
        "mia_cv": "five_fold_learner_group_disjoint_out_of_fold",
        "mia_low_fpr": "empirical_ROC_1pct_and_5pct_no_interpolation_no_inversion",
        "uncertainty": "Wilson_marginal_intervals_and_three_replicate_observed_ranges",
        "random_stream_derivation": STREAM_DERIVATION,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scikit-learn", "anonymeter", "polars")
        },
        "implementation_sha256": {
            name: sha256(ROOT / name)
            for name in (
                "summit_la/evaluation/privacy.py",
                "summit_la/evaluation/privacy_attacks.py",
                "scripts/run_privacy_attacks.py",
            )
        },
    }
    protocol_hash = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    write_json(out / "protocol.json", dict(protocol, protocol_sha256=protocol_hash))
    write_json(
        out / "manifest.json",
        {
            "status": "running",
            "protocol_sha256": protocol_hash,
            "n_cohorts": 0,
            "n_attack_rows": 0,
        },
    )
    all_rows, manifest = [], []
    cached_split = {}
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        for index, row in enumerate(selected.itertuples(), 1):
            family, instance, seed = (
                row.dataset_family,
                row.dataset_instance,
                int(row.seed),
            )
            split_key = (instance, seed)
            if split_key not in cached_split:
                data_path = ROOT / "data/processed" / f"{instance}.csv"
                meta_path = data_path.with_suffix(".meta.json")
                data, spec = load_processed(data_path, meta_path)
                train, control = binary_group_train_test_split(
                    data,
                    target_col=spec.target_col,
                    group_col=spec.split_group_col,
                    seed=seed,
                )
                if (
                    group_fingerprint(train, spec.split_group_col)
                    != row.train_group_fingerprint
                    or group_fingerprint(control, spec.split_group_col)
                    != row.test_group_fingerprint
                ):
                    raise RuntimeError(
                        f"Existing split fingerprint mismatch: {split_key}"
                    )
                pools = attack_pools(train, control, spec, seed)
                cached_split[split_key] = (
                    train,
                    spec,
                    pools,
                    sha256(data_path),
                    sha256(meta_path),
                )
            train, spec, pools, data_hash, meta_hash = cached_split[split_key]
            card_path = (
                root
                / f"{family.lower()}_summary_grid/cards/{instance}_seed{seed}_S4.json"
            )
            syn_path = (
                root
                / row.run
                / "synthetic_samples"
                / f"{instance}_seed{seed}_S4_{row.method}.csv.gz"
            )
            identity = {
                "dataset_family": family,
                "dataset_instance": instance,
                "seed": seed,
                "method": row.method,
                "summary_level": row.summary_level,
                "synthetic_sha256": sha256(syn_path),
                "card_sha256": sha256(card_path),
                "processed_sha256": data_hash,
                "schema_sha256": meta_hash,
                "protocol_sha256": protocol_hash,
                "train_group_fingerprint": row.train_group_fingerprint,
                "test_group_fingerprint": row.test_group_fingerprint,
                "attack_train_group_fingerprint": group_fingerprint(
                    pools.train, spec.split_group_col
                ),
                "attack_control_group_fingerprint": group_fingerprint(
                    pools.control, spec.split_group_col
                ),
            }
            path = checkpoint_dir / f"{instance}_seed{seed}_{row.method}.json"
            if args.resume and path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if saved["identity"] != identity:
                    raise RuntimeError(f"Refusing stale resume checkpoint {path}")
            else:
                syn, card = read_synthetic_cohort(syn_path), SummaryCard.load(card_path)
                if len(syn) != row.n_syn_privacy:
                    raise RuntimeError("Saved cohort size changed")
                tick = time.perf_counter()
                results = artifact_attacks(train, pools, syn, spec, card, seed)
                results.append(singling_out_attack(pools, syn, spec, seed))
                saved = {
                    "identity": identity,
                    "metrics": results,
                    "elapsed_seconds": time.perf_counter() - tick,
                }
                if (
                    sha256(card_path) != identity["card_sha256"]
                    or sha256(syn_path) != identity["synthetic_sha256"]
                ):
                    raise RuntimeError("An immutable input changed during evaluation")
                write_json(path, saved)
            all_rows.extend(dict(identity, **metric) for metric in saved["metrics"])
            manifest.append(dict(identity, elapsed_seconds=saved["elapsed_seconds"]))
            print(
                f"[{index}/{len(selected)}] {family} seed={seed} {row.method}: "
                f"6 attacks, {saved['elapsed_seconds']:.1f}s",
                flush=True,
            )
    frame = pd.DataFrame(all_rows)
    for column in ("auxiliary_columns", "query_arities", "queries_by_arity"):
        frame[column] = frame[column].map(
            lambda x: json.dumps(x) if isinstance(x, (list, tuple, dict)) else x
        )
    frame.to_csv(out / "attack_metrics.csv", index=False)
    complete = len(selected) == 108 and len(frame) == 648
    write_json(
        out / "manifest.json",
        {
            "status": "complete" if complete else "smoke_test_only",
            "protocol_sha256": protocol_hash,
            "n_cohorts": len(selected),
            "n_attack_rows": len(frame),
            "elapsed_seconds": time.perf_counter() - started,
            "cohorts": manifest,
        },
    )
    print(
        f"{'COMPLETE' if complete else 'SMOKE ONLY'}: {len(frame)} rows -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
