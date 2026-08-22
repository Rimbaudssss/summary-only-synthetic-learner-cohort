"""Run the isolated OULAD S4+R shrinkage sweep.

The production experiment and ``outputs/`` tree are read-only.  All artifacts
are written beneath ``tests/experimental_results/rank_shrinkage_oulad``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experimental_rank_shrinkage import (  # noqa: E402
    injection_coverage,
    inject_rank_sidecar,
    invariant_diagnostics,
    numeric_stratum_signature,
    rank_fidelity,
    release_rank_sidecar,
    select_lambda_train_only,
    sidecar_diagnostics,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


DEFAULT_LAMBDAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
DEFAULT_MODES = ("global", "target_conditioned")
DEFAULT_SCOPES = ("all_supported", "semantic_blocks")
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--lambdas", nargs="+", type=float, default=list(DEFAULT_LAMBDAS))
    parser.add_argument("--modes", nargs="+", choices=DEFAULT_MODES, default=list(DEFAULT_MODES))
    parser.add_argument("--pair-scopes", nargs="+", choices=DEFAULT_SCOPES, default=list(DEFAULT_SCOPES))
    parser.add_argument("--min-pair-count", type=int, default=30)
    parser.add_argument("--quantization-decimals", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--model", default="logistic", choices=["logistic", "rf", "hgb", "lightgbm"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "rank_shrinkage_oulad",
    )
    return parser.parse_args()


def _coerce(frame: pd.DataFrame, spec) -> pd.DataFrame:
    out = frame.copy()
    for col in spec.categorical_cols:
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[spec.target_col] = pd.to_numeric(out[spec.target_col], errors="raise").astype(int)
    return out.reset_index(drop=True)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flatten_aggregate(
    frame: pd.DataFrame,
    *,
    group_cols: list[str],
    metric_cols: Iterable[str],
) -> pd.DataFrame:
    metrics = [metric for metric in metric_cols if metric in frame.columns]
    aggregate = frame.groupby(group_cols, dropna=False)[metrics].agg(["mean", "std", "count"])
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    return aggregate.reset_index()


def _write_report(
    output_dir: Path,
    sweep: pd.DataFrame,
    selected: pd.DataFrame,
    releases: pd.DataFrame,
) -> None:
    keys = ["week", "split_seed", "pair_scope", "release_mode"]
    rank_zero = sweep.loc[
        sweep["shrinkage_lambda"].eq(0.0), keys + ["rank_mae_to_full_release"]
    ].rename(columns={"rank_mae_to_full_release": "rank_mae_lambda0"})
    enriched = selected.merge(rank_zero, on=keys, how="left", validate="one_to_one")
    enriched["rank_error_reduction"] = 1.0 - (
        enriched["rank_mae_to_full_release"] / enriched["rank_mae_lambda0"]
    )
    summary_cols = [
        "shrinkage_lambda",
        "rank_error_reduction",
        "delta_auroc_vs_base",
        "delta_auprc_vs_base",
        "delta_top10_recall_vs_base",
        "delta_ece_vs_base",
    ]
    overall = enriched.groupby(["pair_scope", "release_mode"])[summary_cols].agg(
        ["mean", "std"]
    )
    overall.columns = [f"{metric}_{stat}" for metric, stat in overall.columns]
    overall = overall.reset_index().round(6)
    by_week = enriched.groupby(["week", "pair_scope", "release_mode"])[
        ["rank_error_reduction", "delta_auroc_vs_base", "delta_auprc_vs_base", "delta_top10_recall_vs_base", "delta_ece_vs_base"]
    ].mean().reset_index().round(6)
    invariants_ok = bool(
        sweep[
            [
                "categorical_target_exact",
                "numeric_missing_mask_exact",
                "s4_stratum_numeric_multisets_exact",
            ]
        ].all().all()
    )
    selected_counts = selected.groupby(
        ["pair_scope", "release_mode", "shrinkage_lambda"], dropna=False
    ).size()
    psd_min = float(releases["pre_psd_min_eigenvalue"].min())
    psd_max_displacement = float(releases["psd_frobenius_displacement"].max())
    min_row_coverage = float(sweep["reorderable_row_coverage"].min())
    min_value_coverage = float(sweep["within_selected_reorder_coverage"].min())
    lines = [
        "# Tests-only OULAD S4+R shrinkage sweep",
        "",
        "This directory is an isolated mechanism experiment. It does not replace or modify formal results.",
        "Lambda selection uses only synthetic-vs-released training-side rank MAE. Held-out utility is never part of selection.",
        "",
        "## Audit",
        "",
        f"- Complete fixed sweep: {len(sweep)} rows; selected deployments: {len(selected)} rows.",
        f"- All categorical/target columns, missing masks, and joint protected+target numeric multisets preserved: {invariants_ok}.",
        f"- Minimum reorderable row coverage: {min_row_coverage:.4%}; minimum within-selected finite-value coverage: {min_value_coverage:.4%}.",
        f"- Worst pre-projection eigenvalue: {psd_min:.6f}; maximum Gaussian-matrix Frobenius projection displacement: {psd_max_displacement:.6f}.",
        "- Learner-disjoint test rows were used only after generation and never for lambda selection.",
        "",
        "## Train-only selected lambda counts",
        "",
        "```text",
        selected_counts.to_string(),
        "```",
        "",
        "## Selected-lambda aggregate across 3 weeks x 5 split seeds",
        "",
        "```text",
        overall.to_string(index=False),
        "```",
        "",
        "## Selected-lambda result by week (five-seed means)",
        "",
        "```text",
        by_week.to_string(index=False),
        "```",
        "",
        "## Interpretation boundary",
        "",
        "The full all-numeric matrix improves released-rank fidelity but harms held-out utility, especially when target-conditioned. In this sweep, the predeclared engagement/assessment blocks avoid that failure and global blocks improve mean AUROC/AUPRC at the original synthesis-seed offset. The separately labeled post-hoc offset check shows that this utility gain is synthesis-seed-sensitive, so it is not a robust improvement claim. Top-10 recall changes remain small. These are mechanism results, not promotion into the formal method.",
        "",
        "See `aggregate_metrics.csv` for every fixed lambda and `release_diagnostics.csv` for support and PSD details.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_rows: list[dict[str, Any]] = []
    release_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    input_files: list[dict[str, Any]] = []

    for week in args.weeks:
        csv_path = ROOT / "data" / "processed" / f"oulad_week{week}.csv"
        meta_path = ROOT / "data" / "processed" / f"oulad_week{week}.meta.json"
        input_files.extend(
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _file_sha256(path),
            }
            for path in (csv_path, meta_path)
        )
        full, spec = load_processed(csv_path, meta_path)
        for split_seed in args.seeds:
            print(
                f"[rank-sweep] week={week} split_seed={split_seed}: split/card/base",
                flush=True,
            )
            train, test = binary_group_train_test_split(
                full,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=spec.positive_label,
            )
            train = _coerce(train, spec)
            test = _coerce(test, spec)
            if set(train[spec.split_group_col].astype(str)).intersection(
                test[spec.split_group_col].astype(str)
            ):
                raise RuntimeError("learner-disjoint split invariant failed")

            card, released_train = build_summary_card(
                train,
                spec,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=10,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            synthesis_seed = 10_000 + int(split_seed)
            base = SummitLAGenerator(card, seed=synthesis_seed).generate(n=len(train))
            base = _coerce(base, spec)
            _, base_metrics, _ = train_and_evaluate(
                base, test, spec, args.model, random_state=split_seed
            )
            _, real_metrics, _ = train_and_evaluate(
                train, test, spec, args.model, random_state=split_seed
            )
            reference_rows.append(
                {
                    "week": week,
                    "split_seed": split_seed,
                    "synthesis_seed": synthesis_seed,
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_train_learners": train[spec.split_group_col].nunique(dropna=False),
                    "n_test_learners": test[spec.split_group_col].nunique(dropna=False),
                    "learner_overlap_count": 0,
                    "train_positive_rate": float(train[spec.target_col].mean()),
                    "test_positive_rate": float(test[spec.target_col].mean()),
                    **{f"base_{key}": base_metrics[key] for key in UTILITY_METRICS},
                    **{f"real_{key}": real_metrics[key] for key in UTILITY_METRICS},
                }
            )

            base_signature: str | None = None
            for pair_scope in args.pair_scopes:
                for release_mode in args.modes:
                    sidecar = release_rank_sidecar(
                        released_train,
                        spec,
                        release_mode=release_mode,
                        pair_scope=pair_scope,
                        min_pair_count=args.min_pair_count,
                        quantization_decimals=args.quantization_decimals,
                    )
                    if base_signature is None:
                        base_signature = numeric_stratum_signature(
                            base,
                            preservation_cols=sidecar.preservation_cols,
                            numeric_cols=spec.numeric_cols,
                        )
                    coverage = injection_coverage(base, sidecar)
                    for record in sidecar_diagnostics(sidecar):
                        release_rows.append(
                            {
                                "week": week,
                                "split_seed": split_seed,
                                "synthesis_seed": synthesis_seed,
                                **coverage,
                                **record,
                            }
                        )

                    for lam in args.lambdas:
                        print(
                            f"[rank-sweep] week={week} seed={split_seed} scope={pair_scope} "
                            f"mode={release_mode} lambda={lam:g}",
                            flush=True,
                        )
                        candidate = inject_rank_sidecar(
                            base,
                            sidecar,
                            shrinkage_lambda=lam,
                            seed=synthesis_seed + 50_000,
                        )
                        fidelity = rank_fidelity(
                            candidate, sidecar, shrinkage_lambda=lam
                        )
                        invariants = invariant_diagnostics(
                            base,
                            candidate,
                            spec,
                            sidecar,
                            base_stratum_signature=base_signature,
                        )
                        if float(lam) == 0.0:
                            utility = dict(base_metrics)
                        else:
                            _, utility, _ = train_and_evaluate(
                                candidate,
                                test,
                                spec,
                                args.model,
                                random_state=split_seed,
                            )
                        row: dict[str, Any] = {
                            "dataset": "OULAD",
                            "week": week,
                            "split_seed": split_seed,
                            "synthesis_seed": synthesis_seed,
                            "summary_level": "S4+R_tests_only",
                            "base_method": "summit",
                            "pair_scope": pair_scope,
                            "release_mode": release_mode,
                            "shrinkage_lambda": float(lam),
                            "lambda_selection_source": "train_side_released_rank_mae_only",
                            "heldout_used_for_selection": False,
                            "n_train": len(train),
                            "n_test": len(test),
                            **coverage,
                            **fidelity,
                            **invariants,
                        }
                        for metric in UTILITY_METRICS:
                            row[metric] = utility[metric]
                            row[f"base_{metric}"] = base_metrics[metric]
                            row[f"delta_{metric}_vs_base"] = utility[metric] - base_metrics[metric]
                            row[f"real_{metric}"] = real_metrics[metric]
                        sweep_rows.append(row)

    sweep = pd.DataFrame(sweep_rows)
    selection_groups = ["week", "split_seed", "pair_scope", "release_mode"]
    selected = select_lambda_train_only(sweep, group_cols=selection_groups)
    selected["selected_by_train_rank_fidelity"] = True
    sweep = sweep.merge(
        selected[selection_groups + ["shrinkage_lambda"]].assign(
            selected_by_train_rank_fidelity=True
        ),
        on=selection_groups + ["shrinkage_lambda"],
        how="left",
    )
    sweep["selected_by_train_rank_fidelity"] = sweep[
        "selected_by_train_rank_fidelity"
    ].eq(True)

    metric_cols = [
        "rank_mae_to_full_release",
        "rank_mae_to_shrunk_target",
        "rank_evaluation_coverage",
        "reorderable_row_coverage",
        "within_selected_reorder_coverage",
        "overall_numeric_reorder_coverage",
        *UTILITY_METRICS,
        *[f"delta_{metric}_vs_base" for metric in UTILITY_METRICS],
    ]
    aggregate = _flatten_aggregate(
        sweep,
        group_cols=["week", "pair_scope", "release_mode", "shrinkage_lambda"],
        metric_cols=metric_cols,
    )
    selected_aggregate = _flatten_aggregate(
        selected,
        group_cols=["week", "pair_scope", "release_mode"],
        metric_cols=["shrinkage_lambda", *metric_cols],
    )

    sweep.to_csv(output_dir / "sweep_metrics.csv", index=False)
    selected.to_csv(output_dir / "selected_metrics.csv", index=False)
    aggregate.to_csv(output_dir / "aggregate_metrics.csv", index=False)
    selected_aggregate.to_csv(output_dir / "selected_aggregate.csv", index=False)
    release_frame = pd.DataFrame(release_rows)
    release_frame.to_csv(output_dir / "release_diagnostics.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(output_dir / "base_real_reference.csv", index=False)

    manifest = {
        "status": "tests_only_not_formal_results",
        "protocol": "s4-plus-r-v1",
        "dataset": "OULAD",
        "weeks": list(args.weeks),
        "split_seeds": list(args.seeds),
        "synthesis_seed_rule": "10000 + split_seed",
        "lambdas": [float(value) for value in args.lambdas],
        "release_modes": list(args.modes),
        "pair_scopes": list(args.pair_scopes),
        "min_pair_count": int(args.min_pair_count),
        "quantization_decimals": int(args.quantization_decimals),
        "model": args.model,
        "test_size": float(args.test_size),
        "lambda_selection": "minimum train-side synthetic-vs-released full rank MAE; lower lambda breaks exact ties",
        "heldout_used_for_selection": False,
        "s4_invariant_strategy": "reorder only within joint(target + all protected columns) strata",
        "input_files": input_files,
        "row_counts": {
            "sweep_metrics": len(sweep),
            "selected_metrics": len(selected),
            "release_diagnostics": len(release_rows),
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(output_dir, sweep, selected, release_frame)
    print(f"[rank-sweep] complete: {output_dir}", flush=True)


if __name__ == "__main__":
    run(parse_args())
