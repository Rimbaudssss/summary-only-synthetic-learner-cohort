"""Run the fixed tests-only TARDF OULAD experiment.

No hyperparameter search is performed.  No learner-level or synthetic rows are
written.  The only outputs are experiment-level metrics and aggregate release
diagnostics beneath ``tests/experimental_results``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_rank_shrinkage import (  # noqa: E402
    invariant_diagnostics,
    numeric_stratum_signature,
)
from experimental_task_anchored_forest import (  # noqa: E402
    PROTOCOL_NAME,
    compile_dependency_forest,
    deterministic_forest_transport,
    developer_signature_has_no_rng,
    edge_records,
    forest_edge_fidelity,
    release_diagnostics,
)
from run_rank_shrinkage_experiment import _coerce  # noqa: E402
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


STATUS = "TESTS_ONLY_FIXED_PROTOCOL_NOT_FORMAL_RESULTS"
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
DEFAULT_OFFSETS = (0, 10_000, 20_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--synthesis-seed-offsets", nargs="+", type=int, default=list(DEFAULT_OFFSETS)
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "task_anchored_forest_oulad",
    )
    return parser.parse_args()


def _canonical_json_bytes(payload: dict[str, Any]) -> int:
    return len(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aggregate_metrics(
    frame: pd.DataFrame,
    *,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    metric_cols = [
        "base_edge_rank_mae",
        "tardf_edge_rank_mae",
        "edge_rank_mae_delta",
        "edge_rank_error_reduction",
        "base_edge_direction_agreement",
        "tardf_edge_direction_agreement",
        "edge_direction_agreement_delta",
        "eligible_block_row_coverage",
        "transported_selected_value_coverage",
        "edge_group_application_rate",
        *[f"base_{metric}" for metric in UTILITY_METRICS],
        *[f"tardf_{metric}" for metric in UTILITY_METRICS],
        *[f"delta_{metric}" for metric in UTILITY_METRICS],
    ]
    grouped = frame.groupby(list(group_cols), dropna=False, sort=True)
    aggregate = grouped[metric_cols].agg(["mean", "std", "min", "max", "count"])
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    out = aggregate.reset_index()
    counts = grouped.agg(
        positive_auroc_run_count=("delta_auroc", lambda values: int((values > 0).sum())),
        positive_auprc_run_count=("delta_auprc", lambda values: int((values > 0).sum())),
        positive_top10_run_count=("delta_top10_recall", lambda values: int((values > 0).sum())),
        improved_ece_run_count=("delta_ece", lambda values: int((values < 0).sum())),
    ).reset_index()
    return out.merge(counts, on=list(group_cols), how="left", validate="one_to_one")


def _variance_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for offset, group in frame.groupby("synthesis_seed_offset", sort=True):
        row: dict[str, Any] = {
            "synthesis_seed_offset": int(offset),
            "run_count": len(group),
        }
        for metric in UTILITY_METRICS:
            base = pd.to_numeric(group[f"base_{metric}"], errors="coerce")
            candidate = pd.to_numeric(group[f"tardf_{metric}"], errors="coerce")
            delta = pd.to_numeric(group[f"delta_{metric}"], errors="coerce")
            row[f"base_{metric}_variance"] = float(base.var(ddof=1))
            row[f"tardf_{metric}_variance"] = float(candidate.var(ddof=1))
            row[f"variance_delta_{metric}"] = float(
                candidate.var(ddof=1) - base.var(ddof=1)
            )
            row[f"base_{metric}_std"] = float(base.std(ddof=1))
            row[f"tardf_{metric}_std"] = float(candidate.std(ddof=1))
            row[f"std_delta_{metric}"] = float(
                candidate.std(ddof=1) - base.std(ddof=1)
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_release_diagnostics(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "feature_count",
        "candidate_pair_count",
        "support_eligible_pair_count",
        "direction_stable_pair_count",
        "effect_stable_pair_count",
        "selected_edge_count",
        "maximum_forest_edge_count",
        "component_count",
        "selected_edge_sign_agreement_min",
        "selected_edge_sign_agreement_mean",
        "selected_edge_median_abs_rho_mean",
        "selected_edge_fold_mad_mean",
        "selected_edge_minimum_support",
        "inner_fold_learner_overlap_count",
        "s4_card_canonical_json_bytes",
        "forest_sidecar_canonical_json_bytes",
        "sidecar_to_card_byte_ratio",
    ]
    grouped = frame.groupby(["week", "block"], sort=True)[metrics].agg(
        ["mean", "std", "min", "max"]
    )
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _aggregate_edge_stability(
    frame: pd.DataFrame, cards_per_week: int
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for (week, block, left, right), group in frame.groupby(
        ["week", "block", "left", "right"], sort=True
    ):
        parent_direction = group["parent"].astype(str) + "->" + group["child"].astype(str)
        direction_mode = sorted(
            parent_direction.value_counts().items(), key=lambda item: (-item[1], item[0])
        )[0]
        rows.append(
            {
                "week": int(week),
                "block": block,
                "left": left,
                "right": right,
                "selected_card_count": len(group),
                "selection_frequency_across_applicable_cards": (
                    len(group) / cards_per_week
                ),
                "correlation_mean": float(group["correlation"].mean()),
                "correlation_std": float(group["correlation"].std(ddof=1)),
                "correlation_min": float(group["correlation"].min()),
                "correlation_max": float(group["correlation"].max()),
                "correlation_sign_consistency": float(
                    max((group["direction"] > 0).mean(), (group["direction"] < 0).mean())
                ),
                "inner_fold_sign_agreement_mean": float(group["fold_sign_agreement"].mean()),
                "inner_fold_sign_agreement_min": float(group["fold_sign_agreement"].min()),
                "fold_correlation_mad_mean": float(group["fold_correlation_mad"].mean()),
                "minimum_fold_support_min": int(group["minimum_fold_support"].min()),
                "most_common_orientation": direction_mode[0],
                "orientation_stability_when_selected": direction_mode[1] / len(group),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_gate(
    paired: pd.DataFrame,
    by_offset: pd.DataFrame,
    variance: pd.DataFrame,
    release_frame: pd.DataFrame,
) -> dict[str, Any]:
    offset_checks: list[dict[str, Any]] = []
    for row in by_offset.itertuples(index=False):
        offset = int(row.synthesis_seed_offset)
        checks = {
            "mean_edge_rank_error_reduction_ge_0_50": bool(
                row.edge_rank_error_reduction_mean >= 0.50
            ),
            "mean_delta_auroc_ge_minus_0_01": bool(row.delta_auroc_mean >= -0.01),
            "mean_delta_auprc_ge_minus_0_01": bool(row.delta_auprc_mean >= -0.01),
            "mean_delta_top10_ge_minus_0_005": bool(
                row.delta_top10_recall_mean >= -0.005
            ),
            "mean_delta_ece_le_plus_0_02": bool(row.delta_ece_mean <= 0.02),
        }
        variance_row = variance.loc[
            variance["synthesis_seed_offset"].eq(offset)
        ].iloc[0]
        checks["auroc_std_increase_le_0_01"] = bool(
            variance_row["std_delta_auroc"] <= 0.01
        )
        offset_checks.append(
            {
                "synthesis_seed_offset": offset,
                "checks": checks,
                "passed": bool(all(checks.values())),
            }
        )
    global_checks = {
        "all_categorical_target_exact": bool(paired["categorical_target_exact"].all()),
        "all_missing_masks_exact": bool(paired["numeric_missing_mask_exact"].all()),
        "all_s4_conditional_multisets_exact": bool(
            paired["s4_stratum_numeric_multisets_exact"].all()
        ),
        "all_edge_metrics_finite": bool(
            np.isfinite(
                paired[
                    [
                        "base_edge_rank_mae",
                        "tardf_edge_rank_mae",
                        "edge_rank_error_reduction",
                        "tardf_edge_direction_agreement",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "all_inner_fold_learner_overlap_zero": bool(
            release_frame["inner_fold_learner_overlap_count"].eq(0).all()
        ),
        "developer_transport_has_no_rng_parameter": developer_signature_has_no_rng(),
        "all_forests_respect_edge_budget": bool(
            (release_frame["selected_edge_count"] <= release_frame["maximum_forest_edge_count"]).all()
        ),
        "minimum_selected_value_coverage_ge_0_85": bool(
            paired["transported_selected_value_coverage"].min() >= 0.85
        ),
    }
    passed = bool(
        all(global_checks.values())
        and all(record["passed"] for record in offset_checks)
    )
    return {
        "gate_status": "PASS" if passed else "FAIL",
        "passed": passed,
        "interpretation": (
            "Tests-only advancement gate; passing does not promote the method into formal results."
        ),
        "global_checks": global_checks,
        "offset_checks": offset_checks,
    }


def _write_report(
    output_dir: Path,
    by_offset: pd.DataFrame,
    by_week: pd.DataFrame,
    variance: pd.DataFrame,
    release_aggregate: pd.DataFrame,
    gate: dict[str, Any],
) -> None:
    offset_cols = [
        "synthesis_seed_offset",
        "edge_rank_error_reduction_mean",
        "base_edge_rank_mae_mean",
        "tardf_edge_rank_mae_mean",
        "tardf_edge_direction_agreement_mean",
        "delta_auroc_mean",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
        "positive_auroc_run_count",
        "positive_auprc_run_count",
        "positive_top10_run_count",
        "improved_ece_run_count",
    ]
    week_cols = [
        "synthesis_seed_offset",
        "week",
        "edge_rank_error_reduction_mean",
        "delta_auroc_mean",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
    ]
    variance_cols = [
        "synthesis_seed_offset",
        "base_auroc_std",
        "tardf_auroc_std",
        "std_delta_auroc",
    ]
    release_cols = [
        "week",
        "block",
        "selected_edge_count_mean",
        "direction_stable_pair_count_mean",
        "selected_edge_sign_agreement_mean_mean",
        "forest_sidecar_canonical_json_bytes_mean",
        "sidecar_to_card_byte_ratio_mean",
    ]
    lines = [
        "# Tests-only fixed Task-Anchored Residual Dependency Forest",
        "",
        "This is an isolated fixed-protocol performance gate. It does not modify or replace formal results.",
        "No held-out test metric was used to select blocks, edges, thresholds, correlations, or transport parameters.",
        "",
        f"Gate status: **{gate['gate_status']}**",
        "",
        "## By synthesis-seed offset (15 paired runs each)",
        "",
        "```text",
        by_offset[offset_cols].round(6).to_string(index=False),
        "```",
        "",
        "## By offset and week (five paired runs each)",
        "",
        "```text",
        by_week[week_cols].round(6).to_string(index=False),
        "```",
        "",
        "## AUROC variance",
        "",
        "```text",
        variance[variance_cols].round(6).to_string(index=False),
        "```",
        "",
        "## Aggregate release burden and stability",
        "",
        "```text",
        release_aggregate[release_cols].round(6).to_string(index=False),
        "```",
        "",
        "See `gate_results.json` for every fixed gate condition and the CSV files for complete aggregate metrics.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paired_rows: list[dict[str, Any]] = []
    raw_release_diagnostics: list[dict[str, Any]] = []
    raw_edges: list[dict[str, Any]] = []
    input_files: list[dict[str, str]] = []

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
        for split_seed in args.split_seeds:
            print(
                f"[tardf] week={week} split_seed={split_seed}: split/card/forest",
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
                raise RuntimeError("outer learner-disjoint split invariant failed")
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
            institution_frame = released_train.copy()
            institution_frame[spec.split_group_col] = train[
                spec.split_group_col
            ].to_numpy()
            forest = compile_dependency_forest(
                institution_frame,
                card,
                spec,
                inner_fold_count=5,
                inner_fold_random_state=31_415,
                min_pair_support=30,
                required_sign_folds=4,
                min_median_abs_correlation=0.10,
                correlation_decimals=2,
                correlation_cap=0.95,
                min_transport_rows=30,
            )
            card_bytes = _canonical_json_bytes(card.to_dict())
            forest_bytes = _canonical_json_bytes(forest.public_payload())
            for diagnostic in release_diagnostics(forest):
                raw_release_diagnostics.append(
                    {
                        "week": week,
                        "split_seed": split_seed,
                        **diagnostic,
                        "s4_card_canonical_json_bytes": card_bytes,
                        "forest_sidecar_canonical_json_bytes": forest_bytes,
                        "sidecar_to_card_byte_ratio": forest_bytes / card_bytes,
                    }
                )
            for edge in edge_records(forest):
                raw_edges.append(
                    {"week": week, "split_seed": split_seed, **edge}
                )

            for offset in args.synthesis_seed_offsets:
                synthesis_seed = int(offset) + int(split_seed)
                print(
                    f"[tardf] week={week} split_seed={split_seed} offset={offset}",
                    flush=True,
                )
                base = _coerce(
                    SummitLAGenerator(card, seed=synthesis_seed).generate(n=len(train)),
                    spec,
                )
                transport = deterministic_forest_transport(base, forest)
                candidate = transport.frame
                base_edge = forest_edge_fidelity(base, forest)
                candidate_edge = forest_edge_fidelity(candidate, forest)
                base_signature = numeric_stratum_signature(
                    base,
                    preservation_cols=forest.preservation_cols,
                    numeric_cols=spec.numeric_cols,
                )
                invariants = invariant_diagnostics(
                    base,
                    candidate,
                    spec,
                    forest,
                    base_stratum_signature=base_signature,
                )
                _, base_metrics, _ = train_and_evaluate(
                    base, test, spec, "logistic", random_state=split_seed
                )
                _, candidate_metrics, _ = train_and_evaluate(
                    candidate, test, spec, "logistic", random_state=split_seed
                )
                base_rank_mae = float(base_edge["edge_rank_mae"])
                candidate_rank_mae = float(candidate_edge["edge_rank_mae"])
                row: dict[str, Any] = {
                    "analysis_status": STATUS,
                    "protocol": PROTOCOL_NAME,
                    "dataset": "OULAD",
                    "week": int(week),
                    "split_seed": int(split_seed),
                    "synthesis_seed_offset": int(offset),
                    "synthesis_seed": synthesis_seed,
                    "n_train": len(train),
                    "n_test": len(test),
                    "outer_learner_overlap_count": 0,
                    "heldout_used_for_protocol_selection": False,
                    "base_edge_rank_mae": base_rank_mae,
                    "tardf_edge_rank_mae": candidate_rank_mae,
                    "edge_rank_mae_delta": candidate_rank_mae - base_rank_mae,
                    "edge_rank_error_reduction": (
                        1.0 - candidate_rank_mae / base_rank_mae
                        if base_rank_mae > 0
                        else np.nan
                    ),
                    "base_edge_direction_agreement": base_edge[
                        "edge_direction_agreement"
                    ],
                    "tardf_edge_direction_agreement": candidate_edge[
                        "edge_direction_agreement"
                    ],
                    "edge_direction_agreement_delta": (
                        candidate_edge["edge_direction_agreement"]
                        - base_edge["edge_direction_agreement"]
                    ),
                    "released_edge_count": candidate_edge["released_edge_count"],
                    "evaluated_edge_count": candidate_edge["evaluated_edge_count"],
                    "edge_evaluation_coverage": candidate_edge[
                        "edge_evaluation_coverage"
                    ],
                    **transport.diagnostics.to_dict(),
                    "categorical_target_exact": invariants["categorical_target_exact"],
                    "numeric_missing_mask_exact": invariants["numeric_missing_mask_exact"],
                    "s4_stratum_numeric_multisets_exact": invariants[
                        "s4_stratum_numeric_multisets_exact"
                    ],
                }
                for metric in UTILITY_METRICS:
                    row[f"base_{metric}"] = float(base_metrics[metric])
                    row[f"tardf_{metric}"] = float(candidate_metrics[metric])
                    row[f"delta_{metric}"] = float(
                        candidate_metrics[metric] - base_metrics[metric]
                    )
                paired_rows.append(row)

    paired = pd.DataFrame(paired_rows).sort_values(
        ["synthesis_seed_offset", "week", "split_seed"], kind="mergesort"
    )
    natural_key = ["synthesis_seed_offset", "week", "split_seed"]
    expected_rows = (
        len(args.synthesis_seed_offsets) * len(args.weeks) * len(args.split_seeds)
    )
    if len(paired) != expected_rows or paired.duplicated(natural_key).any():
        raise RuntimeError("paired experiment is incomplete or has duplicate natural keys")
    release_frame = pd.DataFrame(raw_release_diagnostics)
    expected_release_rows = len(args.weeks) * len(args.split_seeds) * 2
    if len(release_frame) != expected_release_rows:
        raise RuntimeError("release diagnostic coverage is incomplete")

    by_offset = _aggregate_metrics(
        paired, group_cols=["synthesis_seed_offset"]
    )
    by_offset_week = _aggregate_metrics(
        paired, group_cols=["synthesis_seed_offset", "week"]
    )
    overall = _aggregate_metrics(
        paired.assign(aggregation_scope="all_offsets"),
        group_cols=["aggregation_scope"],
    )
    variance = _variance_metrics(paired)
    release_aggregate = _aggregate_release_diagnostics(release_frame)
    edge_stability = _aggregate_edge_stability(
        pd.DataFrame(raw_edges),
        cards_per_week=len(args.split_seeds),
    )
    gate = _evaluate_gate(paired, by_offset, variance, release_frame)

    paired.to_csv(output_dir / "paired_metrics.csv", index=False)
    by_offset.to_csv(output_dir / "metrics_by_offset.csv", index=False)
    by_offset_week.to_csv(output_dir / "metrics_by_offset_week.csv", index=False)
    overall.to_csv(output_dir / "metrics_overall.csv", index=False)
    variance.to_csv(output_dir / "variance_by_offset.csv", index=False)
    release_aggregate.to_csv(
        output_dir / "release_diagnostics_aggregate.csv", index=False
    )
    edge_stability.to_csv(
        output_dir / "edge_stability_aggregate.csv", index=False
    )
    (output_dir / "gate_results.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "analysis_status": STATUS,
        "formal_results_modified": False,
        "protocol": PROTOCOL_NAME,
        "protocol_fixed_before_this_run": True,
        "hyperparameter_search_performed": False,
        "heldout_used_for_protocol_selection": False,
        "learner_or_synthetic_rows_written": False,
        "weeks": list(args.weeks),
        "split_seeds": list(args.split_seeds),
        "synthesis_seed_offsets": list(args.synthesis_seed_offsets),
        "natural_key": natural_key,
        "paired_row_count": len(paired),
        "fixed_parameters": {
            "blocks": ["engagement", "assessment"],
            "preservation_partition": "target + all protected columns",
            "inner_fold_count": 5,
            "inner_fold_random_state": 31_415,
            "min_pair_support": 30,
            "required_sign_folds": 4,
            "min_median_abs_correlation": 0.10,
            "correlation_decimals": 2,
            "correlation_cap": 0.95,
            "min_transport_rows": 30,
            "transport_rng": None,
        },
        "gate": gate,
        "input_files": input_files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(
        output_dir,
        by_offset,
        by_offset_week,
        variance,
        release_aggregate,
        gate,
    )
    print(f"[tardf] complete: {output_dir} gate={gate['gate_status']}", flush=True)


if __name__ == "__main__":
    run(parse_args())
