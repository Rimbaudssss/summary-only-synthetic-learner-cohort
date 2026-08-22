"""OULAD same-serialized-S4 controlled-integerization experiment.

Artifacts are aggregate-only and confined to ``tests/experimental_results``.
No Card field, sidecar, learner row, production module, or formal result is
created or modified by this runner.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPOSITORY_ROOT / "tests"
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from experiments.same_card_controlled_ipf import (  # noqa: E402
    SameCardControlledGenerator,
    canonical_joint_columns,
    fit_canonical_ipf,
    functional_dependency_violation_rate,
    released_count_errors,
)
from experiments.factorized_ipf import public_schema_fds  # noqa: E402
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.metrics import dashboard_fidelity, summary_fidelity  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.generation.ipf import run_ipf, select_joint_columns  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


METHODS = (
    "current_summit_s4",
    "same_card_controlled",
    "same_card_controlled_fd",
)
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
PAIRED_METRICS = (
    *UTILITY_METRICS,
    "summary_l1_mean",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "fd_violation_rate",
    "released_count_residual_mean",
)
RUN_METRICS = (
    *UTILITY_METRICS,
    "summary_l1_mean",
    "summary_l1_max",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "dashboard_top_group_overlap_mean",
    "fd_violation_rate",
    "released_count_residual_max",
    "released_count_residual_mean",
    "target_count_residual_max",
    "generation_seconds",
    "cold_end_to_end_seconds",
    "joint_projection_row_change_rate",
    "joint_projection_cell_change_rate",
    "fd_repair_row_change_rate",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS_ROOT / "experimental_results" / "same_card_controlled_ipf",
    )
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--offsets", nargs="+", type=int, default=[0, 1009, 2027])
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--min-cell", type=int, default=10)
    parser.add_argument("--max-cells", type=int, default=200_000)
    parser.add_argument("--model", default="logistic")
    parser.add_argument(
        "--sequential-after-offset0-gate",
        action="store_true",
        help=(
            "Label a multi-offset report as exploratory because extra offsets "
            "were run only after inspecting the offset-0 gate."
        ),
    )
    return parser.parse_args()


def _coerce(frame: pd.DataFrame, spec) -> pd.DataFrame:
    out = frame.copy()
    for col in spec.categorical_cols:
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[spec.target_col] = pd.to_numeric(
        out[spec.target_col], errors="raise"
    ).astype(int)
    return out


def _serialized_card(card: SummaryCard) -> tuple[bytes, dict[str, Any], str]:
    encoded = json.dumps(
        card.to_dict(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    payload = json.loads(encoded.decode("utf-8"))
    return encoded, payload, sha256(encoded).hexdigest()


def _finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(
        pd.Series([row.get(key, np.nan) for row in rows]), errors="coerce"
    )
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def _finite_max(rows: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(
        pd.Series([row.get(key, np.nan) for row in rows]), errors="coerce"
    )
    values = values[np.isfinite(values)]
    return float(values.max()) if len(values) else float("nan")


def _production_probability_residuals(card: SummaryCard, result) -> np.ndarray:
    allowed = set(result.joint_cols) | {card.target_col}
    errors: list[float] = []
    for _, released in sorted(card.tables.items()):
        dims = list(released.dims)
        if not set(dims).issubset(allowed):
            continue
        table = released.to_frame().copy()
        if table.empty:
            continue
        for dim in dims:
            if dim == card.target_col:
                table[dim] = table[dim].map(lambda value: int(float(value)))
            else:
                table[dim] = table[dim].astype(str)
        current = (
            result.joint.groupby(dims, dropna=False)["weight"]
            .sum()
            .reset_index(name="probability")
        )
        comparison = table.merge(current, on=dims, how="left")
        errors.extend(
            np.abs(
                comparison["probability"].fillna(0.0).to_numpy(dtype=float)
                - comparison["count"].to_numpy(dtype=float) / float(card.n)
            ).tolist()
        )
    return np.asarray(errors, dtype=float)


def _compact_evaluation(
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    card: SummaryCard,
    spec,
    *,
    split_seed: int,
    model: str,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    _, utility, _ = train_and_evaluate(
        synthetic,
        test,
        spec,
        model_name=model,
        random_state=split_seed,
    )
    summary = summary_fidelity(synthetic, card)
    dashboard = dashboard_fidelity(train, synthetic, spec, min_group_n=10)
    residuals = released_count_errors(synthetic, card)
    target_residuals = residuals.loc[residuals["table"].eq("target"), "error"]
    compact = {
        **utility,
        "summary_l1_mean": _finite_mean(summary, "normalized_l1"),
        "summary_l1_max": _finite_max(summary, "normalized_l1"),
        "dashboard_risk_mae_mean": _finite_mean(dashboard, "risk_mae"),
        "dashboard_risk_spearman_mean": _finite_mean(
            dashboard, "risk_spearman"
        ),
        "dashboard_top_group_overlap_mean": _finite_mean(
            dashboard, "top_group_overlap"
        ),
        "released_count_residual_max": float(residuals["error"].abs().max()),
        "released_count_residual_mean": float(residuals["error"].abs().mean()),
        "target_count_residual_max": float(target_residuals.abs().max()),
    }
    return compact, dashboard


def _attach_dashboard(
    rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    week: int,
    split_seed: int,
    pairing_offset: int,
    method: str,
) -> None:
    for record in records:
        rows.append(
            {
                "week": int(week),
                "split_seed": int(split_seed),
                "pairing_offset": int(pairing_offset),
                "method": method,
                **record,
            }
        )


def _aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (week, method), group in runs.groupby(["week", "method"], sort=True):
        row: dict[str, Any] = {
            "week": int(week),
            "method": method,
            "n_runs": int(len(group)),
            "n_split_seeds": int(group["split_seed"].nunique()),
            "n_offsets": int(group["pairing_offset"].nunique()),
        }
        for metric in RUN_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired(
    runs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    index = ["week", "split_seed", "pairing_offset"]
    baseline = runs.loc[runs["method"].eq("current_summit_s4")].set_index(index)
    metrics = list(PAIRED_METRICS)
    rows: list[dict[str, Any]] = []
    for method in ("same_card_controlled", "same_card_controlled_fd"):
        candidate = runs.loc[runs["method"].eq(method)].set_index(index)
        for key in baseline.index.intersection(candidate.index):
            week, split_seed, offset = key
            row: dict[str, Any] = {
                "week": int(week),
                "split_seed": int(split_seed),
                "pairing_offset": int(offset),
                "method": method,
                "baseline": "current_summit_s4",
            }
            for metric in metrics:
                row[f"delta_{metric}"] = float(
                    candidate.loc[key, metric] - baseline.loc[key, metric]
                )
            rows.append(row)
    paired = pd.DataFrame(rows)
    all_rows: list[dict[str, Any]] = []
    for (week, method), group in paired.groupby(["week", "method"], sort=True):
        row = {
            "week": int(week),
            "method": method,
            "n_pairs": int(len(group)),
            "n_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in metrics:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd"] = float(values.std(ddof=1))
        all_rows.append(row)
    split = (
        paired.groupby(["week", "method", "split_seed"], as_index=False)[
            [f"delta_{metric}" for metric in metrics]
        ]
        .mean()
    )
    split_rows: list[dict[str, Any]] = []
    for (week, method), group in split.groupby(["week", "method"], sort=True):
        row = {
            "week": int(week),
            "method": method,
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in metrics:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd_across_splits"] = float(values.std(ddof=1))
        split_rows.append(row)
    return paired, pd.DataFrame(all_rows), pd.DataFrame(split_rows)


def _paired_by_offset(paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (week, method, offset), group in paired.groupby(
        ["week", "method", "pairing_offset"], sort=True
    ):
        row: dict[str, Any] = {
            "week": int(week),
            "method": method,
            "pairing_offset": int(offset),
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in PAIRED_METRICS:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd_across_splits"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_overall_by_split(paired: pd.DataFrame) -> pd.DataFrame:
    delta_columns = [f"delta_{metric}" for metric in PAIRED_METRICS]
    split = paired.groupby(["method", "split_seed"], as_index=False)[
        delta_columns
    ].mean()
    rows: list[dict[str, Any]] = []
    for method, group in split.groupby("method", sort=True):
        row: dict[str, Any] = {
            "method": method,
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
            "n_weeks": int(paired["week"].nunique()),
            "n_offsets": int(paired["pairing_offset"].nunique()),
        }
        for metric in PAIRED_METRICS:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd_across_splits"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _offset_stability(runs: pd.DataFrame) -> pd.DataFrame:
    within = (
        runs.groupby(["week", "method", "split_seed"], as_index=False)[
            list(UTILITY_METRICS)
        ]
        .std(ddof=1)
        .rename(
            columns={
                metric: f"{metric}_sd_across_offsets"
                for metric in UTILITY_METRICS
            }
        )
    )
    rows: list[dict[str, Any]] = []
    for (week, method), group in within.groupby(["week", "method"], sort=True):
        row = {
            "week": int(week),
            "method": method,
            "n_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in UTILITY_METRICS:
            values = group[f"{metric}_sd_across_offsets"]
            row[f"{metric}_offset_sd_mean"] = float(values.mean())
            row[f"{metric}_offset_sd_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _write_report(
    output_dir: Path,
    args: argparse.Namespace,
    runs: pd.DataFrame,
    aggregate: pd.DataFrame,
    paired_split: pd.DataFrame,
    paired_offset: pd.DataFrame,
    paired_overall: pd.DataFrame,
    stability: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    controlled = runs.loc[runs["method"].eq("same_card_controlled")]
    fd = runs.loc[runs["method"].eq("same_card_controlled_fd")]
    protocol = {
        "same_card_hash_within_split": bool(
            runs.groupby(["week", "split_seed"])["card_sha256"].nunique().eq(1).all()
        ),
        "single_serialized_card_input": bool(runs["input_artifact_count"].eq(1).all()),
        "extra_card_fields": bool(runs["extra_card_field_count"].ne(0).any()),
        "sidecar_bytes": int(runs["sidecar_bytes"].max()),
        "learner_disjoint": bool(runs["learner_overlap_count"].eq(0).all()),
        "hard_max_cells": bool(audit["canonical_state_count"].le(args.max_cells).all()),
        "controlled_target_exact": bool(
            controlled["target_count_residual_max"].eq(0).all()
        ),
        "controlled_released_margins_exact": bool(
            controlled["released_count_residual_max"].eq(0).all()
        ),
        "fd_arm_released_margins_exact": bool(
            fd["released_count_residual_max"].eq(0).all()
        ),
        "held_out_used_for_algorithm_selection": False,
        "held_out_used_for_offset_continuation": bool(
            getattr(args, "sequential_after_offset0_gate", False)
        ),
        "confirmatory_analysis": False,
    }
    if len(args.offsets) == 1:
        analysis_stage = "single_offset_exploratory_gate"
    elif getattr(args, "sequential_after_offset0_gate", False):
        analysis_stage = "multi_offset_exploratory_stability_after_offset0_gate"
    else:
        analysis_stage = "multi_offset_stability_evaluation"
    payload = {
        "scope": "tests_only_same_serialized_S4",
        "analysis_stage": analysis_stage,
        "sequential_gate_policy": (
            "offsets 10000 and 20000 were evaluated after the offset-0 utility gate"
            if getattr(args, "sequential_after_offset0_gate", False)
            else None
        ),
        "production_modified": False,
        "learner_or_synthetic_rows_saved": False,
        "main_candidate": "same_card_controlled",
        "fd_arm_status": (
            "separate dataset-specific metadata assumption: OULAD course_id public "
            "string-format parser; not claimed as Card-information-equivalent"
        ),
        "configuration": {
            "weeks": args.weeks,
            "split_seeds": args.seeds,
            "pairing_offsets": args.offsets,
            "max_cells": args.max_cells,
            "min_cell": args.min_cell,
            "model": args.model,
        },
        "protocol_checks": protocol,
        "input_audit": _records(audit),
        "aggregate": _records(aggregate),
        "paired_primary_split_aggregate": _records(paired_split),
        "paired_by_offset": _records(paired_offset),
        "paired_overall_by_split": _records(paired_overall),
        "offset_stability": _records(stability),
    }
    with (output_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)

    columns = [
        "week",
        "method",
        "delta_auroc_mean",
        "delta_auroc_sd_across_splits",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
        "delta_summary_l1_mean_mean",
        "delta_fd_violation_rate_mean",
    ]
    lines = [
        "# Same-serialized-S4 controlled IPF (tests-only)",
        "",
        "The main candidate receives exactly the same serialized S4 Card as current",
        "SUMMIT. It uses no sidecar, added Card field, learner row, or selected",
        "cross-feature statistic. Held-out test data are evaluator-only.",
        "",
        "## Paired deltas vs current SUMMIT-S4",
        "",
        paired_split[columns].to_markdown(index=False, floatfmt=".6f"),
        "",
        (
            "This is a single-offset exploratory gate across independent splits; it "
            "does not estimate synthesis-offset stability. Positive ECE/summary-L1/FD "
            "deltas are worse."
            if len(args.offsets) == 1
            else (
                "Each split is an independent unit after averaging its synthesis "
                "offsets. Positive ECE/summary-L1/FD deltas are worse. This remains "
                "exploratory: the two supplemental offsets were run after the "
                "offset-0 utility gate."
                if getattr(args, "sequential_after_offset0_gate", False)
                else "Each split is an independent unit after averaging its "
                "synthesis offsets. Positive ECE/summary-L1/FD deltas are worse."
            )
        ),
        "",
        "## Overall paired deltas",
        "",
        paired_overall[
            [
                "method",
                "n_independent_split_seeds",
                "delta_auroc_mean",
                "delta_auroc_sd_across_splits",
                "delta_auprc_mean",
                "delta_top10_recall_mean",
                "delta_ece_mean",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "Overall values first average weeks and synthesis offsets within each split",
        "seed; the five split seeds are the independent reporting units.",
        "",
        "## Per-offset direction",
        "",
        paired_offset[
            [
                "week",
                "method",
                "pairing_offset",
                "delta_auroc_mean",
                "delta_auprc_mean",
                "delta_top10_recall_mean",
                "delta_ece_mean",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Synthesis-offset variability",
        "",
        stability[
            [
                "week",
                "method",
                "auroc_offset_sd_mean",
                "auprc_offset_sd_mean",
                "top10_recall_offset_sd_mean",
                "ece_offset_sd_mean",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "Values are the mean within-split SD across the three synthesis offsets.",
        "",
        "## Input and protocol audit",
        "",
        pd.DataFrame([protocol]).to_markdown(index=False),
        "",
        "## Important FD-arm qualification",
        "",
        "`same_card_controlled_fd` is deliberately separate from the main candidate.",
        "It assumes the dataset-specific public OULAD rule that `course_id` can be",
        "parsed as `MODULE_PRESENTATION`. That rule is not a new institution statistic,",
        "but it is metadata outside the serialized Card and is not described as",
        "Card-information-equivalent. Its margin effects are reported independently.",
        "",
        "## Limits",
        "",
        "Controlled projection exactly matches existing released node/intersection",
        "margins, but the anonymous suppressed-cell complement remains underidentified.",
        "The projection minimizes categorical edits from the full canonical joint; it",
        "does not reconstruct unreported cross-component dependence or justify a formal",
        "privacy guarantee.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.model != "logistic":
        raise ValueError("this preregistered ablation uses logistic")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    dashboard_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for week in args.weeks:
        frame, spec = load_processed(
            args.processed_dir / f"oulad_week{week}.csv",
            args.processed_dir / f"oulad_week{week}.meta.json",
        )
        for split_seed in args.seeds:
            print(f"[same-card] prepare week={week} split={split_seed}", flush=True)
            train, test = binary_group_train_test_split(
                frame,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=spec.positive_label,
            )
            train, test = _coerce(train, spec), _coerce(test, spec)
            overlap = len(
                set(train[spec.split_group_col].astype(str)).intersection(
                    test[spec.split_group_col].astype(str)
                )
            )
            if overlap:
                raise RuntimeError(f"learner-disjoint split violated: {overlap}")
            institution_card, _ = build_summary_card(
                train,
                spec,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=args.min_cell,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            encoded, payload, card_hash = _serialized_card(institution_card)
            card = SummaryCard.from_dict(payload)
            payload_keys = set(payload)
            expected_keys = {
                "dataset_name",
                "level",
                "n",
                "target_col",
                "positive_label",
                "categorical_cols",
                "numeric_cols",
                "protected_cols",
                "intersectional_pairs",
                "policy",
                "categorical_levels",
                "tables",
                "numeric_moments",
                "coarsening_report",
                "release_report",
            }
            extra_fields = payload_keys.difference(expected_keys)
            if extra_fields:
                raise RuntimeError(f"unexpected Card fields: {sorted(extra_fields)}")

            current_cols = tuple(select_joint_columns(card, max_cells=args.max_cells))
            canonical_cols = canonical_joint_columns(card, max_cells=args.max_cells)
            if set(current_cols) != set(canonical_cols):
                raise RuntimeError(
                    "canonical protocol changed the current bounded-IPF column set"
                )
            current_fit_start = time.perf_counter()
            current_fit = run_ipf(
                card, max_iter=100, max_cells=args.max_cells
            )
            current_fit_seconds = time.perf_counter() - current_fit_start
            current_probability_errors = _production_probability_residuals(
                card, current_fit
            )
            canonical_fit_start = time.perf_counter()
            canonical_fit = fit_canonical_ipf(
                card, max_cells=args.max_cells
            )
            canonical_fit_seconds = time.perf_counter() - canonical_fit_start
            if sha256(encoded).hexdigest() != card_hash:
                raise RuntimeError("serialized Card bytes changed during fitting")
            audit_rows.append(
                {
                    "week": int(week),
                    "split_seed": int(split_seed),
                    "card_sha256": card_hash,
                    "card_bytes": int(len(encoded)),
                    "card_field_count": int(len(payload_keys)),
                    "extra_card_field_count": int(len(extra_fields)),
                    "sidecar_bytes": 0,
                    "input_artifact_count": 1,
                    "current_joint_cols": "|".join(current_cols),
                    "canonical_joint_cols": "|".join(canonical_cols),
                    "same_joint_column_set": True,
                    "current_state_count": int(len(current_fit.joint)),
                    "canonical_state_count": int(len(canonical_fit.states)),
                    "max_cells": int(args.max_cells),
                    "current_probability_residual_max": float(
                        current_probability_errors.max()
                    ),
                    "canonical_probability_residual_max": float(
                        canonical_fit.max_probability_residual
                    ),
                    "current_fit_seconds": float(current_fit_seconds),
                    "canonical_fit_seconds": float(canonical_fit_seconds),
                    "held_out_used_for_algorithm_selection": False,
                }
            )
            _, real_metrics, _ = train_and_evaluate(
                train,
                test,
                spec,
                model_name=args.model,
                random_state=split_seed,
            )

            for offset in args.offsets:
                synthesis_seed = int(split_seed + offset)
                method_generators = (
                    (
                        "current_summit_s4",
                        SummitLAGenerator(
                            SummaryCard.from_dict(json.loads(encoded.decode("utf-8"))),
                            seed=synthesis_seed,
                        ),
                        current_fit_seconds,
                        int(len(current_fit.joint)),
                        "none",
                    ),
                    (
                        "same_card_controlled",
                        SameCardControlledGenerator(
                            SummaryCard.from_dict(json.loads(encoded.decode("utf-8"))),
                            fit=canonical_fit,
                            seed=synthesis_seed,
                            max_cells=args.max_cells,
                        ),
                        canonical_fit_seconds,
                        int(len(canonical_fit.states)),
                        "none",
                    ),
                    (
                        "same_card_controlled_fd",
                        SameCardControlledGenerator(
                            SummaryCard.from_dict(json.loads(encoded.decode("utf-8"))),
                            fit=canonical_fit,
                            seed=synthesis_seed,
                            max_cells=args.max_cells,
                            repair_fds=True,
                            schema_name="oulad",
                        ),
                        canonical_fit_seconds,
                        int(len(canonical_fit.states)),
                        "public OULAD course_id string-format parser",
                    ),
                )
                for method, generator, fit_seconds, state_count, metadata in method_generators:
                    print(
                        f"[same-card] week={week} split={split_seed} "
                        f"offset={offset} method={method}",
                        flush=True,
                    )
                    started = time.perf_counter()
                    synthetic = generator.generate(n=len(train))
                    generation_seconds = time.perf_counter() - started
                    _, after_payload, after_hash = _serialized_card(generator.card)
                    if after_hash != card_hash or after_payload != payload:
                        raise RuntimeError(f"{method} mutated or augmented the Card")
                    compact, dashboard = _compact_evaluation(
                        synthetic,
                        train,
                        test,
                        card,
                        spec,
                        split_seed=split_seed,
                        model=args.model,
                    )
                    dependencies = public_schema_fds(card, schema_name="oulad")
                    fd_rate = functional_dependency_violation_rate(
                        synthetic, dependencies
                    )
                    diagnostics = getattr(generator, "last_diagnostics", {})
                    run_rows.append(
                        {
                            "dataset_instance": spec.name,
                            "week": int(week),
                            "split_seed": int(split_seed),
                            "pairing_offset": int(offset),
                            "synthesis_seed": synthesis_seed,
                            "method": method,
                            "n_train": int(len(train)),
                            "n_test": int(len(test)),
                            "learner_overlap_count": int(overlap),
                            "train_positive_rate": float(train[spec.target_col].mean()),
                            "test_positive_rate": float(test[spec.target_col].mean()),
                            "real_auroc": float(real_metrics["auroc"]),
                            "real_auprc": float(real_metrics["auprc"]),
                            "real_top10_recall": float(real_metrics["top10_recall"]),
                            "real_ece": float(real_metrics["ece"]),
                            **compact,
                            "fd_violation_rate": float(fd_rate),
                            "generation_seconds": float(generation_seconds),
                            "fit_seconds": float(fit_seconds),
                            "cold_end_to_end_seconds": float(
                                generation_seconds
                                if method == "current_summit_s4"
                                else generation_seconds + fit_seconds
                            ),
                            "state_count": state_count,
                            "fit_probability_residual_max": float(
                                current_probability_errors.max()
                                if method == "current_summit_s4"
                                else canonical_fit.max_probability_residual
                            ),
                            "joint_projection_row_change_rate": float(
                                diagnostics.get("joint_projection_row_change_rate", np.nan)
                            ),
                            "joint_projection_cell_change_rate": float(
                                diagnostics.get("joint_projection_cell_change_rate", np.nan)
                            ),
                            "fd_repair_row_change_rate": float(
                                diagnostics.get("fd_repair_row_change_rate", np.nan)
                            ),
                            "fd_repair_cell_change_rate": float(
                                diagnostics.get("fd_repair_cell_change_rate", np.nan)
                            ),
                            "card_sha256": card_hash,
                            "card_bytes": int(len(encoded)),
                            "card_field_count": int(len(payload_keys)),
                            "extra_card_field_count": 0,
                            "sidecar_bytes": 0,
                            "input_artifact_count": 1,
                            "metadata_assumption": metadata,
                            "held_out_used_for_algorithm_selection": False,
                        }
                    )
                    _attach_dashboard(
                        dashboard_rows,
                        dashboard,
                        week=week,
                        split_seed=split_seed,
                        pairing_offset=offset,
                        method=method,
                    )

    runs = pd.DataFrame(run_rows).sort_values(
        ["week", "split_seed", "pairing_offset", "method"]
    )
    dashboard_frame = pd.DataFrame(dashboard_rows).sort_values(
        ["week", "split_seed", "pairing_offset", "method", "grouping"]
    )
    audit = pd.DataFrame(audit_rows).sort_values(["week", "split_seed"])
    aggregate = _aggregate(runs)
    paired, paired_aggregate, paired_split = _paired(runs)
    paired_offset = _paired_by_offset(paired)
    paired_overall = _paired_overall_by_split(paired)
    stability = _offset_stability(runs)
    outputs = {
        "runs.csv": runs,
        "aggregate.csv": aggregate,
        "paired_deltas.csv": paired,
        "paired_delta_aggregate.csv": paired_aggregate,
        "paired_delta_split_aggregate.csv": paired_split,
        "paired_delta_offset_aggregate.csv": paired_offset,
        "paired_delta_overall_split_aggregate.csv": paired_overall,
        "offset_stability.csv": stability,
        "input_audit.csv": audit,
        "dashboard_fidelity.csv": dashboard_frame,
    }
    for name, frame_out in outputs.items():
        frame_out.to_csv(args.output_dir / name, index=False)
    _write_report(
        args.output_dir,
        args,
        runs,
        aggregate,
        paired_split,
        paired_offset,
        paired_overall,
        stability,
        audit,
    )
    print(f"[same-card] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
