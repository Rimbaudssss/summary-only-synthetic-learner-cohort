from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from summit_la.config import DisclosurePolicy, ExperimentConfig
from summit_la.data.loaders import load_processed, maybe_prepare_dataset
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.metrics import (
    aggregate_records,
    dashboard_fidelity,
    disclosure_metrics,
    fairness_summary_and_fidelity,
    numeric_moment_fidelity,
    summary_fidelity,
)
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.evaluation.privacy import exact_privacy_metrics
from summit_la.generation.baselines import make_generator
from summit_la.generation.ipf import IPF_CONSTRAINT_ORDER
from summit_la.generation.numeric import (
    NUMERIC_FEATURE_TYPING,
    NUMERIC_MISSINGNESS,
    NUMERIC_SAMPLING,
)
from summit_la.generation.raw_oracles import (
    OracleUnavailable,
    generate_raw_oracle,
    target_support_diagnostics,
)
from summit_la.methods import (
    PUBLIC_GENERATION_METHODS,
    RAW_GENERATOR_METHODS,
    SUMMARY_LEVELS,
    SUMMARY_ONLY_METHODS,
)
from summit_la.summary.card import build_summary_card
from summit_la.visualization.plots import make_all_figures

SUMMARY_ONLY_METHOD_SET = frozenset(SUMMARY_ONLY_METHODS)
RAW_ORACLE_METHODS = frozenset(RAW_GENERATOR_METHODS)
PUBLIC_METHODS = list(PUBLIC_GENERATION_METHODS)


def reported_summary_level(method: str, reference_level: str) -> str:
    """Separate a generator's access level from its card comparison slot."""

    return reference_level if method.lower() in SUMMARY_ONLY_METHOD_SET else "RAW"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SUMMIT-LA experiments.")
    p.add_argument("--dataset", choices=["toy", "uci", "oulad", "mooc"], required=True)
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--processed_data_dir", default="data/processed")
    p.add_argument("--output_dir", default="outputs/run")
    p.add_argument(
        "--card_reference_dir",
        default=None,
        help=(
            "Optional canonical cards directory. When set, cards are verified "
            "against this directory and only a SHA-256 manifest is written in "
            "the current phase."
        ),
    )
    p.add_argument("--download", action="store_true")
    p.add_argument("--process", action="store_true")
    p.add_argument("--uci_subject", choices=["mat", "por", "both"], default="both")
    p.add_argument("--uci_task", choices=["early", "gradeinformed"], default="early")
    p.add_argument("--oulad_weeks", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--mooc_sample_n", type=int, default=50_000)
    p.add_argument("--mooc_seed", type=int, default=42)
    p.add_argument("--sample_max_rows", type=int, default=None, help="Optional row cap during OULAD processing/debugging.")
    p.add_argument(
        "--summary_levels",
        nargs="+",
        choices=SUMMARY_LEVELS,
        default=list(SUMMARY_LEVELS),
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=PUBLIC_METHODS,
        default=["independent", "outcome_conditioned", "ipf", "summit"],
    )
    p.add_argument(
        "--include_oracles",
        action="store_true",
        help="Allow raw-row CTGAN/TVAE/TabDDPM references when their packages are installed.",
    )
    p.add_argument("--oracle_epochs", type=int, default=300)
    p.add_argument(
        "--oracle_batch_size",
        type=int,
        default=None,
        help="CTGAN/TVAE batch size. Default: auto (TVAE uses <=128 when training rows <2000).",
    )
    p.add_argument("--tabddpm_training_steps", type=int, default=5_000)
    p.add_argument("--tabddpm_batch_size", type=int, default=1_024)
    p.add_argument("--tabddpm_num_timesteps", type=int, default=1_000)
    p.add_argument("--model", choices=["logistic", "rf", "hgb", "lightgbm"], default="logistic")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--test_size", type=float, default=0.30)
    p.add_argument("--min_cell", type=int, default=10)
    p.add_argument("--n_synthetic_multiplier", type=float, default=1.0)
    p.add_argument("--save_synthetic", action="store_true")
    p.add_argument("--make_plots", action="store_true")
    p.add_argument("--no_coarsen", action="store_true")
    p.add_argument("--compute_privacy", action="store_true", help="Compute exact full-data empirical privacy metrics.")
    p.add_argument("--privacy_batch_size", type=int, default=128, help="Batch size for exact privacy distance computation.")
    return p.parse_args()


def _coerce_to_spec_columns(df: pd.DataFrame, spec) -> pd.DataFrame:
    out = df.copy()
    for col in spec.categorical_cols:
        if col not in out:
            out[col] = "__MISSING__"
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        if col not in out:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    target = pd.to_numeric(out[spec.target_col], errors="coerce").round()
    out[spec.target_col] = target.astype(int) if target.notna().all() else target.astype("Int64")
    return out


def _group_fingerprint(values: pd.Series) -> str:
    canonical = "\n".join(sorted(values.astype(str).unique().tolist()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _split(
    df: pd.DataFrame,
    spec,
    seed: int,
    test_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    group_col = getattr(spec, "split_group_col", None)
    requires_group_split = str(spec.name).startswith(("uci_", "oulad_", "mooc_"))
    if requires_group_split and (not group_col or group_col not in df.columns):
        raise ValueError(
            f"{spec.name} requires learner-disjoint splitting, but its processed data has no "
            "valid split_group_col. Reprocess the dataset with the current code before running."
        )

    if group_col:
        train, test = binary_group_train_test_split(
            df,
            target_col=spec.target_col,
            group_col=group_col,
            test_size=test_size,
            seed=seed,
            positive_label=spec.positive_label,
        )
        train_groups = train[group_col]
        test_groups = test[group_col]
        overlap = set(train_groups.astype(str)).intersection(test_groups.astype(str))
        strategy = "learner_group_disjoint"
    else:
        strat = df[spec.target_col] if df[spec.target_col].nunique() > 1 else None
        train, test = train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=strat,
        )
        train = train.reset_index(drop=True)
        test = test.reset_index(drop=True)
        train_groups = train[spec.id_col]
        test_groups = test[spec.id_col]
        overlap = set()
        strategy = "row_stratified"

    if overlap:
        raise RuntimeError(
            f"learner-disjoint split invariant failed for {spec.name}: "
            f"{len(overlap)} groups overlap"
        )
    diagnostics = {
        "split_strategy": strategy,
        "split_group_col": group_col or spec.id_col,
        "split_seed": int(seed),
        "n_train_groups": int(train_groups.nunique(dropna=False)),
        "n_test_groups": int(test_groups.nunique(dropna=False)),
        "group_overlap_count": 0,
        "train_group_fingerprint": _group_fingerprint(train_groups),
        "test_group_fingerprint": _group_fingerprint(test_groups),
        "train_target_positive_rate": float(
            (train[spec.target_col].astype(int) == int(spec.positive_label)).mean()
        ),
        "test_target_positive_rate": float(
            (test[spec.target_col].astype(int) == int(spec.positive_label)).mean()
        ),
    }
    return train, test, diagnostics


def _prepare_output_dirs(output_dir: Path, *, create_card_dir: bool = True) -> Dict[str, Path]:
    dirs = {
        "root": output_dir,
        "cards": output_dir / "cards",
        "synthetic": output_dir / "synthetic_samples",
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for name, d in dirs.items():
        if name == "cards" and not create_card_dir:
            continue
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _record_card_reference(
    output_root: Path,
    reference_path: Path,
    card,
    dataset_instance: str,
    seed: int,
) -> None:
    """Record a verified canonical card without copying it into this phase."""

    if not reference_path.is_file():
        raise FileNotFoundError(f"canonical card does not exist: {reference_path}")
    referenced = type(card).load(reference_path)
    if referenced.canonical_bytes() != card.canonical_bytes():
        raise RuntimeError(
            "canonical card differs from the card rebuilt for "
            f"{dataset_instance}, seed={seed}, level={card.level}"
        )

    manifest_path = output_root / "card_references.json"
    if manifest_path.exists():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise RuntimeError(f"invalid card-reference manifest: {manifest_path}")
    else:
        entries = []
    entry = {
        "dataset_instance": dataset_instance,
        "split_seed": int(seed),
        "summary_level": str(card.level),
        "card_path": Path(
            os.path.relpath(reference_path.resolve(), output_root.resolve())
        ).as_posix(),
        "card_sha256": card.canonical_sha256(),
        "card_bytes": len(card.canonical_bytes()),
    }
    natural_key = (
        entry["dataset_instance"],
        entry["split_seed"],
        entry["summary_level"],
    )
    retained = [
        item
        for item in entries
        if (
            item.get("dataset_instance"),
            item.get("split_seed"),
            item.get("summary_level"),
        )
        != natural_key
    ]
    retained.append(entry)
    retained.sort(
        key=lambda item: (
            str(item["dataset_instance"]),
            int(item["split_seed"]),
            str(item["summary_level"]),
        )
    )
    manifest_path.write_text(
        json.dumps(
            retained,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _failed_model_row(
    extra: Dict,
    n_train: int,
    n_test: int,
    status: str,
    reason: str,
) -> Dict:
    return {
        **extra,
        "n_train": n_train,
        "n_test": n_test,
        "evaluation_status": status,
        "failure_reason": reason,
    }


def _failed_fairness_row(extra: Dict, status: str, reason: str) -> Dict:
    return {
        **extra,
        "grouping": "__not_evaluated__",
        "n_groups": np.nan,
        "evaluation_status": status,
        "failure_reason": reason,
    }


def _record_mean_or_nan(records: List[Dict], key: str) -> float:
    values = np.asarray([record.get(key, np.nan) for record in records], dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else np.nan


def _compact_result_row(
    extra: Dict,
    model_metrics: Dict,
    dash: List[Dict],
    disc: Dict,
    status: str,
    reason: str = "",
) -> Dict:
    return {
        **extra,
        "evaluation_status": status,
        "failure_reason": reason,
        "auroc": model_metrics.get("auroc", np.nan),
        "auprc": model_metrics.get("auprc", np.nan),
        "top10_recall": model_metrics.get("top10_recall", np.nan),
        "auroc_utility_ratio": model_metrics.get("auroc_utility_ratio", np.nan),
        "top10_recall_ratio": model_metrics.get("top10_recall_ratio", np.nan),
        "dashboard_risk_spearman_mean": _record_mean_or_nan(dash, "risk_spearman"),
        "dashboard_risk_mae_mean": _record_mean_or_nan(dash, "risk_mae"),
        "rare_combination_exposure_rate": disc.get("rare_combination_exposure_rate", np.nan),
        "mean_suppression_rate": disc.get("mean_suppression_rate", np.nan),
    }


def run_one_dataset_instance(
    df: pd.DataFrame,
    spec,
    dataset_instance: str,
    args: argparse.Namespace,
    dirs: Dict[str, Path],
) -> None:
    all_model_rows: List[Dict] = []
    all_summary_rows: List[Dict] = []
    all_numeric_rows: List[Dict] = []
    all_dashboard_rows: List[Dict] = []
    all_fairness_rows: List[Dict] = []
    all_disclosure_rows: List[Dict] = []
    all_privacy_rows: List[Dict] = []
    all_result_rows: List[Dict] = []

    # Write/append helper at the end of this dataset instance.
    for seed in args.seeds:
        train_raw, test_raw, split_diagnostics = _split(
            df,
            spec,
            seed=seed,
            test_size=args.test_size,
        )
        train_raw = _coerce_to_spec_columns(train_raw, spec)
        test_raw = _coerce_to_spec_columns(test_raw, spec)
        seed_diagnostics = {
            **split_diagnostics,
            # The canonical five-run design pairs the two roles one-to-one.
            # Separate columns keep the estimands explicit and allow a future
            # crossed split/synthesis-seed design without changing table keys.
            "synthesis_seed": int(seed),
        }

        # Real upper-bound model: always fit once per split for utility ratios and fairness fidelity.
        real_model, real_metrics, real_y_score = train_and_evaluate(train_raw, test_raw, spec, args.model, random_state=seed)
        real_metrics.update(
            {
                "dataset_instance": dataset_instance,
                "week": spec.week if spec.week is not None else dataset_instance,
                "seed": seed,
                "summary_level": "RAW",
                "reference_summary_level": "RAW",
                "method": "real",
                "access": "raw_rows",
                **seed_diagnostics,
                "n_train": len(train_raw),
                "n_test": len(test_raw),
                "evaluation_status": "ok",
                "failure_reason": "",
            }
        )
        all_model_rows.append(real_metrics)
        fair_real = fairness_summary_and_fidelity(test_raw, real_y_score, None, spec, min_group_n=args.min_cell)
        all_fairness_rows.extend(aggregate_records(fair_real, {"dataset_instance": dataset_instance, "week": spec.week if spec.week is not None else dataset_instance, "seed": seed, "summary_level": "RAW", "reference_summary_level": "RAW", "method": "real", "access": "raw_rows", **seed_diagnostics, "evaluation_status": "ok", "failure_reason": ""}))

        for level in args.summary_levels:
            print(f"[INFO] {dataset_instance} seed={seed} level={level}", file=sys.stderr, flush=True)
            policy = DisclosurePolicy(
                min_cell=args.min_cell,
                suppress_small_cells=True,
                coarsen_low_frequency_categories=not args.no_coarsen,
            )
            card, train_released_frame = build_summary_card(train_raw, spec, level=level, policy=policy)
            card_name = f"{dataset_instance}_seed{seed}_{level}.json"
            if args.card_reference_dir:
                _record_card_reference(
                    dirs["root"],
                    Path(args.card_reference_dir) / card_name,
                    card,
                    dataset_instance,
                    seed,
                )
            else:
                card.save(dirs["cards"] / card_name)
            n_syn = max(1, int(round(len(train_raw) * args.n_synthetic_multiplier)))

            for method in args.methods:
                method = method.lower()
                print(f"[INFO] running method={method} level={level} seed={seed}", file=sys.stderr, flush=True)
                if method in RAW_ORACLE_METHODS and not args.include_oracles:
                    continue

                access = "summary_only" if method in SUMMARY_ONLY_METHOD_SET else "raw_rows"
                reported_level = reported_summary_level(method, level)
                extra = {
                    "dataset_instance": dataset_instance,
                    "week": spec.week if spec.week is not None else dataset_instance,
                    "seed": seed,
                    "summary_level": reported_level,
                    "reference_summary_level": level,
                    "method": method,
                    "access": access,
                    **seed_diagnostics,
                }
                try:
                    if method in SUMMARY_ONLY_METHOD_SET:
                        gen = make_generator(method, card, seed=seed)
                        syn = gen.generate(n=n_syn)
                    elif method == "tabddpm":
                        syn = generate_raw_oracle(
                            method,
                            train_raw,
                            spec,
                            n=n_syn,
                            seed=seed,
                            tabddpm_training_steps=args.tabddpm_training_steps,
                            tabddpm_batch_size=args.tabddpm_batch_size,
                            tabddpm_num_timesteps=args.tabddpm_num_timesteps,
                        )
                    elif method in RAW_ORACLE_METHODS:
                        syn = generate_raw_oracle(
                            method,
                            train_raw,
                            spec,
                            n=n_syn,
                            seed=seed,
                            epochs=args.oracle_epochs,
                            batch_size=args.oracle_batch_size,
                        )
                    else:
                        print(f"[WARN] Unknown method '{method}', skipping.", file=sys.stderr)
                        continue
                except OracleUnavailable as exc:
                    print(f"[WARN] Oracle {method} unavailable: {exc}", file=sys.stderr)
                    reason = f"{type(exc).__name__}: {exc}"
                    all_model_rows.append(
                        _failed_model_row(extra, 0, len(test_raw), "failed_generation", reason)
                    )
                    all_fairness_rows.append(
                        _failed_fairness_row(extra, "failed_generation", reason)
                    )
                    all_result_rows.append(
                        _compact_result_row(extra, {}, [], {}, "failed_generation", reason)
                    )
                    continue
                except Exception as exc:
                    print(f"[WARN] Method {method} failed for {dataset_instance}, seed={seed}, level={level}: {exc}", file=sys.stderr)
                    reason = f"{type(exc).__name__}: {exc}"
                    all_model_rows.append(
                        _failed_model_row(extra, 0, len(test_raw), "failed_generation", reason)
                    )
                    all_fairness_rows.append(
                        _failed_fairness_row(extra, "failed_generation", reason)
                    )
                    all_result_rows.append(
                        _compact_result_row(extra, {}, [], {}, "failed_generation", reason)
                    )
                    continue

                oracle_diagnostics = {
                    key: value
                    for key, value in syn.attrs.get("oracle_diagnostics", {}).items()
                    if key.startswith("oracle_")
                }
                syn = _coerce_to_spec_columns(syn, spec)
                quality_extra = {
                    **extra,
                    **target_support_diagnostics(train_raw, syn, spec),
                    **oracle_diagnostics,
                }
                if args.save_synthetic:
                    syn_path = dirs["synthetic"] / f"{dataset_instance}_seed{seed}_{level}_{method}.csv.gz"
                    syn.to_csv(syn_path, index=False, compression="gzip")

                # Summary and numerical fidelity.
                all_summary_rows.extend(aggregate_records(summary_fidelity(syn, card), extra))
                all_numeric_rows.extend(aggregate_records(numeric_moment_fidelity(syn, card), extra))

                # Dashboard fidelity against raw training rows, because Summary Card represents the institutional cohort.
                dash = dashboard_fidelity(train_raw, syn, spec, min_group_n=args.min_cell)
                all_dashboard_rows.extend(aggregate_records(dash, extra))

                # Disclosure diagnostics.
                disc = disclosure_metrics(train_raw, syn, card, spec, min_cell=args.min_cell)
                disc.update(quality_extra)
                all_disclosure_rows.append(disc)

                if args.compute_privacy:
                    privacy = exact_privacy_metrics(
                        train_raw,
                        test_raw,
                        syn,
                        spec,
                        card=card,
                        min_cell=args.min_cell,
                        batch_size=args.privacy_batch_size,
                    )
                    privacy.update(quality_extra)
                    all_privacy_rows.append(privacy)

                # TSTR/prototype-to-real utility.
                if quality_extra["generated_target_nunique"] < 2:
                    status = "failed_single_class"
                    reason = (
                        "TSTR requires at least two generated target classes; "
                        f"observed support {quality_extra['generated_target_support']}"
                    )
                elif not quality_extra["target_support_complete"]:
                    status = "failed_target_support"
                    reason = quality_extra["target_support_reason"]
                else:
                    status = "ok"
                    reason = ""
                    try:
                        _, model_metrics, y_score = train_and_evaluate(
                            syn,
                            test_raw,
                            spec,
                            args.model,
                            random_state=seed,
                        )
                    except Exception as exc:
                        status = "failed_model_training"
                        reason = f"{type(exc).__name__}: {exc}"

                if status != "ok":
                    print(f"[WARN] Model training not evaluated for {method} {level}: {reason}", file=sys.stderr)
                    all_model_rows.append(
                        _failed_model_row(quality_extra, len(syn), len(test_raw), status, reason)
                    )
                    all_fairness_rows.append(_failed_fairness_row(quality_extra, status, reason))
                    all_result_rows.append(
                        _compact_result_row(quality_extra, {}, dash, disc, status, reason)
                    )
                    continue
                # Utility ratios versus raw upper bound.
                if np.isfinite(real_metrics.get("auroc", np.nan)) and real_metrics.get("auroc", 0) > 0.5:
                    model_metrics["auroc_utility_ratio"] = (model_metrics.get("auroc", np.nan) - 0.5) / (real_metrics["auroc"] - 0.5)
                else:
                    model_metrics["auroc_utility_ratio"] = np.nan
                if np.isfinite(real_metrics.get("top10_recall", np.nan)) and real_metrics.get("top10_recall", 0) > 0:
                    model_metrics["top10_recall_ratio"] = model_metrics.get("top10_recall", np.nan) / real_metrics["top10_recall"]
                else:
                    model_metrics["top10_recall_ratio"] = np.nan
                model_metrics.update(quality_extra)
                model_metrics["n_train"] = len(syn)
                model_metrics["n_test"] = len(test_raw)
                model_metrics["evaluation_status"] = "ok"
                model_metrics["failure_reason"] = ""
                all_model_rows.append(model_metrics)

                # Fairness fidelity against real-data model on the same held-out test set.
                fair = fairness_summary_and_fidelity(test_raw, y_score, real_y_score, spec, min_group_n=args.min_cell)
                all_fairness_rows.extend(
                    aggregate_records(
                        fair,
                        {**quality_extra, "evaluation_status": "ok", "failure_reason": ""},
                    )
                )

                # Compact all-results row for quick inspection.
                all_result_rows.append(
                    _compact_result_row(quality_extra, model_metrics, dash, disc, "ok")
                )

    _append_tables(dirs["tables"], {
        "model_metrics.csv": pd.DataFrame(all_model_rows),
        "summary_fidelity.csv": pd.DataFrame(all_summary_rows),
        "numeric_fidelity.csv": pd.DataFrame(all_numeric_rows),
        "dashboard_metrics.csv": pd.DataFrame(all_dashboard_rows),
        "fairness_metrics.csv": pd.DataFrame(all_fairness_rows),
        "disclosure_metrics.csv": pd.DataFrame(all_disclosure_rows),
        "privacy_metrics.csv": pd.DataFrame(all_privacy_rows),
        "results_long.csv": pd.DataFrame(all_result_rows),
    })


def _append_tables(tables_dir: Path, tables: Dict[str, pd.DataFrame]) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = tables_dir / name
        if df.empty:
            continue
        if path.exists():
            old = pd.read_csv(path)
            if "dataset_instance" in old.columns and "dataset_instance" in df.columns:
                replacing = set(df["dataset_instance"].astype(str).unique())
                old = old[~old["dataset_instance"].astype(str).isin(replacing)]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    dirs = _prepare_output_dirs(
        output_dir,
        create_card_dir=not bool(args.card_reference_dir),
    )
    config = ExperimentConfig(
        dataset=args.dataset,
        summary_levels=args.summary_levels,
        methods=args.methods,
        model=args.model,
        seeds=args.seeds,
        min_cell=args.min_cell,
        test_size=args.test_size,
        n_synthetic_multiplier=args.n_synthetic_multiplier,
        output_dir=str(output_dir),
        include_oracles=args.include_oracles,
        save_synthetic=args.save_synthetic,
        compute_privacy=args.compute_privacy,
    )
    run_config = config.to_dict()
    run_config.update(
        {
            "oracle_epochs": args.oracle_epochs,
            "oracle_batch_size": args.oracle_batch_size if args.oracle_batch_size is not None else "auto",
            "oracle_enable_gpu": True,
            "tabddpm_training_steps": args.tabddpm_training_steps,
            "tabddpm_batch_size": args.tabddpm_batch_size,
            "tabddpm_num_timesteps": args.tabddpm_num_timesteps,
            "tabddpm_missing_imputation": "median",
            "tabddpm_conditional_generation": True,
            "tabddpm_full_determinism": True,
            "tabddpm_training_row_order": "seeded_permutation_before_fit",
            "tabddpm_require_gpu": True,
            "split_strategy": (
                "learner_group_disjoint"
                if args.dataset in {"uci", "oulad", "mooc"}
                else "row_stratified"
            ),
            "split_candidate_search": 512,
            "seed_pairing": "split_seed_equals_synthesis_seed",
            "card_storage": (
                "verified_sha256_reference"
                if args.card_reference_dir
                else "canonical_compact_json"
            ),
            "card_reference_dir": args.card_reference_dir or "",
            "privacy_batch_size": int(args.privacy_batch_size),
            "numeric_sampling": NUMERIC_SAMPLING,
            "numeric_feature_typing": NUMERIC_FEATURE_TYPING,
            "numeric_missingness": NUMERIC_MISSINGNESS,
            "ipf_constraint_order": IPF_CONSTRAINT_ORDER,
        }
    )
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    datasets = maybe_prepare_dataset(
        dataset=args.dataset,
        raw_dir=args.raw_data_dir,
        processed_dir=args.processed_data_dir,
        download=args.download,
        process=args.process,
        uci_subject=args.uci_subject,
        uci_task=args.uci_task,
        oulad_weeks=args.oulad_weeks,
        sample_max_rows=args.sample_max_rows,
        mooc_sample_n=args.mooc_sample_n,
        mooc_seed=args.mooc_seed,
    )

    for csv_path, meta_path in datasets:
        df, spec = load_processed(csv_path, meta_path)
        run_one_dataset_instance(df, spec, spec.name, args, dirs)

    if args.make_plots:
        make_all_figures(dirs["tables"], dirs["figures"])
    print(f"Done. Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
