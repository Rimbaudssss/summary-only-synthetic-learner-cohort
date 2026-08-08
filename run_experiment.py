from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from summit_la.config import DisclosurePolicy, ExperimentConfig
from summit_la.data.loaders import load_processed, maybe_prepare_dataset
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
from summit_la.generation.raw_oracles import OracleUnavailable, generate_raw_oracle
from summit_la.summary.card import build_summary_card
from summit_la.visualization.plots import make_all_figures

SUMMARY_ONLY_METHODS = {
    "outcome_only",
    "independent",
    "outcome_conditioned",
    "group_outcome",
    "ipf",
    "ipf_moments",
    "summit",
}
RAW_ORACLE_METHODS = {"real", "ctgan", "tvae", "gaussiancopula"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SUMMIT-LA experiments.")
    p.add_argument("--dataset", choices=["toy", "uci", "oulad", "mooc"], required=True)
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--processed_data_dir", default="data/processed")
    p.add_argument("--output_dir", default="outputs/run")
    p.add_argument("--download", action="store_true")
    p.add_argument("--process", action="store_true")
    p.add_argument("--uci_subject", choices=["mat", "por", "both"], default="both")
    p.add_argument("--uci_task", choices=["early", "gradeinformed"], default="early")
    p.add_argument("--oulad_weeks", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--mooc_sample_n", type=int, default=50_000)
    p.add_argument("--mooc_seed", type=int, default=42)
    p.add_argument("--sample_max_rows", type=int, default=None, help="Optional row cap during OULAD processing/debugging.")
    p.add_argument("--summary_levels", nargs="+", default=["S1", "S2", "S3", "S4"])
    p.add_argument(
        "--methods",
        nargs="+",
        default=["outcome_only", "independent", "outcome_conditioned", "group_outcome", "ipf", "ipf_moments", "summit", "real"],
    )
    p.add_argument("--include_oracles", action="store_true", help="Allow CTGAN/TVAE/GaussianCopula if requested and SDV is installed.")
    p.add_argument("--oracle_epochs", type=int, default=100)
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
    out[spec.target_col] = pd.to_numeric(out[spec.target_col], errors="coerce").fillna(0).round().astype(int)
    return out


def _split(df: pd.DataFrame, spec, seed: int, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strat = df[spec.target_col] if df[spec.target_col].nunique() > 1 else None
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _prepare_output_dirs(output_dir: Path) -> Dict[str, Path]:
    dirs = {
        "root": output_dir,
        "cards": output_dir / "cards",
        "synthetic": output_dir / "synthetic_samples",
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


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
        train_raw, test_raw = _split(df, spec, seed=seed, test_size=args.test_size)
        train_raw = _coerce_to_spec_columns(train_raw, spec)
        test_raw = _coerce_to_spec_columns(test_raw, spec)

        # Real upper-bound model: always fit once per split for utility ratios and fairness fidelity.
        real_model, real_metrics, real_y_score = train_and_evaluate(train_raw, test_raw, spec, args.model, random_state=seed)
        real_metrics.update(
            {
                "dataset_instance": dataset_instance,
                "week": spec.week if spec.week is not None else dataset_instance,
                "seed": seed,
                "summary_level": "RAW",
                "method": "real",
                "access": "raw_rows",
                "n_train": len(train_raw),
                "n_test": len(test_raw),
            }
        )
        all_model_rows.append(real_metrics)
        fair_real = fairness_summary_and_fidelity(test_raw, real_y_score, None, spec, min_group_n=args.min_cell)
        all_fairness_rows.extend(aggregate_records(fair_real, {"dataset_instance": dataset_instance, "week": spec.week if spec.week is not None else dataset_instance, "seed": seed, "summary_level": "RAW", "method": "real", "access": "raw_rows"}))

        for level in args.summary_levels:
            print(f"[INFO] {dataset_instance} seed={seed} level={level}", file=sys.stderr, flush=True)
            policy = DisclosurePolicy(
                min_cell=args.min_cell,
                suppress_small_cells=True,
                coarsen_low_frequency_categories=not args.no_coarsen,
            )
            card, train_released_frame = build_summary_card(train_raw, spec, level=level, policy=policy)
            card_path = dirs["cards"] / f"{dataset_instance}_seed{seed}_{level}.json"
            card.save(card_path)
            n_syn = max(1, int(round(len(train_raw) * args.n_synthetic_multiplier)))

            for method in args.methods:
                method = method.lower()
                print(f"[INFO] running method={method} level={level} seed={seed}", file=sys.stderr, flush=True)
                if method in RAW_ORACLE_METHODS and method != "real" and not args.include_oracles:
                    continue
                if method == "real":
                    # Already evaluated as RAW. Additionally add one row under every summary level for plotting frontiers.
                    row = dict(real_metrics)
                    row.update({"summary_level": level})
                    all_model_rows.append(row)
                    continue

                access = "summary_only" if method in SUMMARY_ONLY_METHODS else "raw_rows"
                try:
                    if method in SUMMARY_ONLY_METHODS:
                        gen = make_generator(method, card, seed=seed)
                        syn = gen.generate(n=n_syn)
                    elif method in RAW_ORACLE_METHODS:
                        syn = generate_raw_oracle(method, train_raw, spec, n=n_syn, seed=seed, epochs=args.oracle_epochs)
                    else:
                        print(f"[WARN] Unknown method '{method}', skipping.", file=sys.stderr)
                        continue
                except OracleUnavailable as exc:
                    print(f"[WARN] Oracle {method} unavailable: {exc}", file=sys.stderr)
                    continue
                except Exception as exc:
                    print(f"[WARN] Method {method} failed for {dataset_instance}, seed={seed}, level={level}: {exc}", file=sys.stderr)
                    continue

                syn = _coerce_to_spec_columns(syn, spec)
                if args.save_synthetic:
                    syn_path = dirs["synthetic"] / f"{dataset_instance}_seed{seed}_{level}_{method}.csv.gz"
                    syn.to_csv(syn_path, index=False, compression="gzip")

                # Summary and numerical fidelity.
                extra = {
                    "dataset_instance": dataset_instance,
                    "week": spec.week if spec.week is not None else dataset_instance,
                    "seed": seed,
                    "summary_level": level,
                    "method": method,
                    "access": access,
                }
                all_summary_rows.extend(aggregate_records(summary_fidelity(syn, card), extra))
                all_numeric_rows.extend(aggregate_records(numeric_moment_fidelity(syn, card), extra))

                # Dashboard fidelity against raw training rows, because Summary Card represents the institutional cohort.
                dash = dashboard_fidelity(train_raw, syn, spec, min_group_n=args.min_cell)
                all_dashboard_rows.extend(aggregate_records(dash, extra))

                # Disclosure diagnostics.
                disc = disclosure_metrics(train_raw, syn, card, spec, min_cell=args.min_cell)
                disc.update(extra)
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
                    privacy.update(extra)
                    all_privacy_rows.append(privacy)

                # TSTR/prototype-to-real utility.
                try:
                    _, model_metrics, y_score = train_and_evaluate(syn, test_raw, spec, args.model, random_state=seed)
                except Exception as exc:
                    print(f"[WARN] Model training failed for {method} {level}: {exc}", file=sys.stderr)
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
                model_metrics.update(extra)
                model_metrics["n_train"] = len(syn)
                model_metrics["n_test"] = len(test_raw)
                all_model_rows.append(model_metrics)

                # Fairness fidelity against real-data model on the same held-out test set.
                fair = fairness_summary_and_fidelity(test_raw, y_score, real_y_score, spec, min_group_n=args.min_cell)
                all_fairness_rows.extend(aggregate_records(fair, extra))

                # Compact all-results row for quick inspection.
                compact = {
                    **extra,
                    "auroc": model_metrics.get("auroc"),
                    "auprc": model_metrics.get("auprc"),
                    "top10_recall": model_metrics.get("top10_recall"),
                    "auroc_utility_ratio": model_metrics.get("auroc_utility_ratio"),
                    "top10_recall_ratio": model_metrics.get("top10_recall_ratio"),
                    "dashboard_risk_spearman_mean": np.nanmean([x.get("risk_spearman", np.nan) for x in dash]) if dash else np.nan,
                    "dashboard_risk_mae_mean": np.nanmean([x.get("risk_mae", np.nan) for x in dash]) if dash else np.nan,
                    "rare_combination_exposure_rate": disc.get("rare_combination_exposure_rate"),
                    "mean_suppression_rate": disc.get("mean_suppression_rate"),
                }
                all_result_rows.append(compact)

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
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    dirs = _prepare_output_dirs(output_dir)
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
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)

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
