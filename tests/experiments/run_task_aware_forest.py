"""Run the isolated OULAD task-aware categorical-forest experiment.

Only aggregate experiment artifacts are written under ``tests/``.  Synthetic
learner rows, train/test rows, Summary Cards, and sidecars remain in memory.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPOSITORY_ROOT / "tests"
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from experiments.factorized_ipf import (  # noqa: E402
    FactorizedSummitGenerator,
    functional_dependency_violation_rate,
    public_schema_fds,
)
from experiments.task_aware_forest import (  # noqa: E402
    ForestEdgeCandidate,
    TaskAwareForestGenerator,
    compile_dependency_forest,
    selected_edge_count_errors,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.metrics import summary_fidelity  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.generation.ipf import run_ipf  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


METHODS = ("summit_s4", "factor_no_cross", "task_aware_forest")
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
PRIMARY_CATEGORICAL_ROOTS = (
    "course_id",
    "gender",
    "region",
    "highest_education3",
    "imd_band3",
    "age_band",
    "prev_attempts_bin",
    "studied_credits_bin",
    "disability",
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
        default=TESTS_ROOT
        / "experimental_results"
        / "task_aware_categorical_forest",
    )
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--offsets", nargs="+", type=int, default=[0, 1009, 2027]
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--min-cell", type=int, default=10)
    parser.add_argument("--min-released-mass", type=float, default=0.98)
    parser.add_argument("--cell-budget", type=int, default=400)
    parser.add_argument("--max-states", type=int, default=5_000)
    parser.add_argument("--max-card-increment", type=float, default=0.10)
    parser.add_argument("--model", default="logistic")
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


def _public_card(card: SummaryCard) -> tuple[SummaryCard, int]:
    encoded = json.dumps(
        card.to_dict(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return SummaryCard.from_dict(json.loads(encoded.decode("utf-8"))), len(encoded)


def _mutual_information(table: pd.DataFrame, left: str, right: str) -> float:
    matrix = table.pivot_table(
        index=left,
        columns=right,
        values="count",
        aggfunc="sum",
        fill_value=0.0,
    ).to_numpy(dtype=float)
    total = float(matrix.sum())
    if total <= 0:
        return 0.0
    joint = matrix / total
    independent = joint.sum(axis=1, keepdims=True) @ joint.sum(
        axis=0, keepdims=True
    )
    mask = (joint > 0) & (independent > 0)
    return float(np.sum(joint[mask] * np.log(joint[mask] / independent[mask])))


def _task_score(
    released: pd.DataFrame,
    left: str,
    right: str,
    target_col: str,
) -> tuple[float, float, float]:
    """Released-cell CMI times class heterogeneity per released cell."""

    parts: list[tuple[float, float]] = []
    for _, group in released.groupby(target_col, sort=True, dropna=False):
        mass = float(group["count"].sum())
        parts.append((mass, _mutual_information(group, left, right)))
    total = sum(mass for mass, _ in parts)
    conditional_mi = (
        sum(mass * value for mass, value in parts) / total if total else 0.0
    )
    heterogeneity = (
        abs(parts[1][1] - parts[0][1]) if len(parts) == 2 else 0.0
    )
    score = conditional_mi * heterogeneity / max(len(released), 1)
    return float(score), float(conditional_mi), float(heterogeneity)


def _base_candidates(card: SummaryCard) -> list[ForestEdgeCandidate]:
    dependencies = public_schema_fds(card, schema_name="oulad")
    dependent_to_root = {
        dependent: fd.determinant
        for fd in dependencies
        for dependent in fd.dependents
    }
    candidates: list[ForestEdgeCandidate] = []
    seen: set[tuple[str, str]] = set()
    for first, second in card.intersectional_pairs:
        left = dependent_to_root.get(first, first)
        right = dependent_to_root.get(second, second)
        pair = tuple(sorted((left, right)))
        if left == right or pair in seen:
            continue
        name = f"intersection::{first}::{second}"
        if name not in card.tables:
            raise ValueError(f"missing public base intersection table: {name}")
        table = card.get_table(name).copy()
        rename = {}
        if first != left:
            rename[first] = left
        if second != right:
            rename[second] = right
        if rename:
            table = table.rename(columns=rename)
        candidates.append(
            ForestEdgeCandidate(
                left=left,
                right=right,
                counts=table,
                score=0.0,
                mandatory=True,
                name=f"base::{pair[0]}::{pair[1]}",
                incremental_cost=0,
            )
        )
        seen.add(pair)
    return candidates


def _institution_candidates(
    work: pd.DataFrame,
    card: SummaryCard,
    *,
    min_cell: int,
    min_released_mass: float,
) -> tuple[list[ForestEdgeCandidate], list[dict[str, Any]]]:
    """Institution-side candidate release; no held-out rows enter this function."""

    available = tuple(
        col for col in PRIMARY_CATEGORICAL_ROOTS if col in card.categorical_cols
    )
    base_pairs = {
        tuple(sorted(pair))
        for pair in card.intersectional_pairs
        if set(pair).issubset(available)
    }
    candidates: list[ForestEdgeCandidate] = []
    diagnostics: list[dict[str, Any]] = []
    for left, right in combinations(available, 2):
        if tuple(sorted((left, right))) in base_pairs:
            continue
        raw = (
            work.groupby([left, right, card.target_col], dropna=False)
            .size()
            .rename("count")
            .reset_index()
        )
        released = raw.loc[raw["count"].ge(min_cell)].copy().reset_index(drop=True)
        released_mass = float(released["count"].sum() / card.n)
        score, conditional_mi, heterogeneity = _task_score(
            released, left, right, card.target_col
        )
        eligible = bool(
            len(released)
            and released_mass >= min_released_mass
            and released["count"].min() >= min_cell
        )
        name = f"xdep::{left}::{right}"
        diagnostics.append(
            {
                "edge": name,
                "left": left,
                "right": right,
                "score": score,
                "conditional_mi": conditional_mi,
                "class_association_heterogeneity": heterogeneity,
                "released_cells": int(len(released)),
                "observed_cells": int(len(raw)),
                "min_released_cell": int(released["count"].min())
                if len(released)
                else 0,
                "released_mass": released_mass,
                "eligible": eligible,
            }
        )
        if eligible:
            candidates.append(
                ForestEdgeCandidate(
                    left=left,
                    right=right,
                    counts=released,
                    score=score,
                    mandatory=False,
                    name=name,
                )
            )
    return candidates, diagnostics


def _selected_sidecar(
    forest,
    *,
    min_cell: int,
    cell_budget: int,
    max_states: int,
) -> tuple[dict[str, Any], bytes]:
    edges: list[dict[str, Any]] = []
    for edge in forest.edges:
        if not edge.name.startswith("xdep::"):
            continue
        counts = [
            {
                edge.left: left,
                edge.right: right,
                forest.manifest.target_col: target,
                "count": int(round(count)),
            }
            for left, right, target, count in edge.released_counts
        ]
        edges.append(
            {
                "name": edge.name,
                "left": edge.left,
                "right": edge.right,
                "released_cells": edge.release_cells,
                "counts": counts,
            }
        )
    payload = {
        "protocol": "task-aware-categorical-forest-v1",
        "selection": {
            "score": "released_CMI_x_class_MI_gap_per_released_cell",
            "tie_break": "score_desc_cost_asc_lexical",
            "min_cell": int(min_cell),
            "cell_budget": int(cell_budget),
            "max_states": int(max_states),
        },
        "selected_edges": sorted(edges, key=lambda row: row["name"]),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return payload, encoded


def _compile_public_sidecar(
    card: SummaryCard,
    payload: dict[str, Any],
    *,
    cell_budget: int,
    max_states: int,
):
    # A selected sidecar is a release artifact, not a second selection pass.
    selected = [
        ForestEdgeCandidate(
            left=row["left"],
            right=row["right"],
            counts=pd.DataFrame(row["counts"]),
            score=1.0,
            mandatory=True,
            name=row["name"],
            incremental_cost=int(row["released_cells"]),
        )
        for row in payload["selected_edges"]
    ]
    return compile_dependency_forest(
        card,
        _base_candidates(card) + selected,
        budget_cells=cell_budget,
        schema_name="oulad",
        max_states=max_states,
    )


def _finite_mean(rows: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(pd.Series([row.get(key, np.nan) for row in rows]), errors="coerce")
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def _finite_max(rows: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(pd.Series([row.get(key, np.nan) for row in rows]), errors="coerce")
    values = values[np.isfinite(values)]
    return float(values.max()) if len(values) else float("nan")


def _learner_overlap(train: pd.DataFrame, test: pd.DataFrame, group_col: str) -> int:
    return int(
        len(set(train[group_col].astype(str)).intersection(test[group_col].astype(str)))
    )


def _evaluate(
    synthetic: pd.DataFrame,
    test: pd.DataFrame,
    card: SummaryCard,
    spec,
    *,
    split_seed: int,
) -> dict[str, float]:
    _, utility, _ = train_and_evaluate(
        synthetic,
        test,
        spec,
        model_name="logistic",
        random_state=split_seed,
    )
    summary = summary_fidelity(synthetic, card)
    return {
        **utility,
        "summary_l1_mean": _finite_mean(summary, "normalized_l1"),
        "summary_l1_max": _finite_max(summary, "normalized_l1"),
    }


def _aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        *UTILITY_METRICS,
        "summary_l1_mean",
        "summary_l1_max",
        "fd_violation_rate",
        "edge_count_residual_max",
        "generation_seconds",
        "state_count",
        "card_increment_ratio",
    ]
    rows: list[dict[str, Any]] = []
    for (week, method), group in runs.groupby(["week", "method"], sort=True):
        row: dict[str, Any] = {
            "week": int(week),
            "method": method,
            "n_pairs": int(len(group)),
            "n_split_seeds": int(group["split_seed"].nunique()),
            "n_offsets": int(group["pairing_offset"].nunique()),
        }
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_deltas(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    index = ["week", "split_seed", "pairing_offset"]
    baseline = runs.loc[runs["method"].eq("summit_s4")].set_index(index)
    rows: list[dict[str, Any]] = []
    delta_metrics = [*UTILITY_METRICS, "summary_l1_mean", "fd_violation_rate"]
    for method in ("factor_no_cross", "task_aware_forest"):
        candidate = runs.loc[runs["method"].eq(method)].set_index(index)
        for key in baseline.index.intersection(candidate.index):
            week, split_seed, offset = key
            row: dict[str, Any] = {
                "week": int(week),
                "split_seed": int(split_seed),
                "pairing_offset": int(offset),
                "method": method,
                "baseline": "summit_s4",
            }
            for metric in delta_metrics:
                row[f"delta_{metric}"] = float(
                    candidate.loc[key, metric] - baseline.loc[key, metric]
                )
            rows.append(row)
    paired = pd.DataFrame(rows)

    aggregate_rows: list[dict[str, Any]] = []
    for (week, method), group in paired.groupby(["week", "method"], sort=True):
        row = {
            "week": int(week),
            "method": method,
            "baseline": "summit_s4",
            "n_pairs": int(len(group)),
            "n_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in delta_metrics:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd"] = float(values.std(ddof=1))
        aggregate_rows.append(row)

    split_means = (
        paired.groupby(["week", "method", "split_seed"], as_index=False)[
            [f"delta_{metric}" for metric in delta_metrics]
        ]
        .mean()
    )
    split_rows: list[dict[str, Any]] = []
    for (week, method), group in split_means.groupby(["week", "method"], sort=True):
        row = {
            "week": int(week),
            "method": method,
            "baseline": "summit_s4",
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in delta_metrics:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd_across_splits"] = float(values.std(ddof=1))
        split_rows.append(row)
    return paired, pd.DataFrame(aggregate_rows), pd.DataFrame(split_rows)


def _offset_stability(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_offset_rows: list[dict[str, Any]] = []
    for (week, method, offset), group in runs.groupby(
        ["week", "method", "pairing_offset"], sort=True
    ):
        row = {
            "week": int(week),
            "method": method,
            "pairing_offset": int(offset),
            "n_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in UTILITY_METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd_across_splits"] = float(group[metric].std(ddof=1))
        per_offset_rows.append(row)

    within = (
        runs.groupby(["week", "method", "split_seed"], as_index=False)[
            list(UTILITY_METRICS)
        ]
        .std(ddof=1)
        .rename(columns={metric: f"{metric}_sd_across_offsets" for metric in UTILITY_METRICS})
    )
    stability_rows: list[dict[str, Any]] = []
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
        stability_rows.append(row)
    return pd.DataFrame(per_offset_rows), pd.DataFrame(stability_rows)


def _edge_stability(selected: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = selected[["week", "split_seed"]].drop_duplicates().shape[0]
    for edge, group in selected.groupby("edge", sort=True):
        rows.append(
            {
                "edge": edge,
                "selected_split_week_count": int(
                    group[["week", "split_seed"]].drop_duplicates().shape[0]
                ),
                "eligible_split_week_count": int(total),
                "selection_rate": float(
                    group[["week", "split_seed"]].drop_duplicates().shape[0] / total
                ),
                "score_mean": float(group["score"].mean()),
                "score_sd": float(group["score"].std(ddof=1)),
                "released_cells_mean": float(group["released_cells"].mean()),
                "released_mass_min": float(group["released_mass"].min()),
                "min_released_cell_min": int(group["min_released_cell"].min()),
            }
        )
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
    aggregate: pd.DataFrame,
    paired_split: pd.DataFrame,
    offset_stability: pd.DataFrame,
    edge_stability: pd.DataFrame,
    runs: pd.DataFrame,
) -> None:
    forest_delta = paired_split.loc[
        paired_split["method"].eq("task_aware_forest")
    ].copy()
    gates: list[dict[str, Any]] = []
    for row in forest_delta.to_dict(orient="records"):
        gates.append(
            {
                "week": int(row["week"]),
                "auroc_delta_ge_minus_0_01": row["delta_auroc_mean"] >= -0.01,
                "auprc_delta_ge_minus_0_01": row["delta_auprc_mean"] >= -0.01,
                "top10_delta_ge_minus_0_005": row[
                    "delta_top10_recall_mean"
                ]
                >= -0.005,
                "ece_delta_le_plus_0_02": row["delta_ece_mean"] <= 0.02,
            }
        )
    forest_runs = runs.loc[runs["method"].eq("task_aware_forest")]
    contrast_index = ["week", "split_seed", "pairing_offset"]
    forest_indexed = forest_runs.set_index(contrast_index)
    no_cross_indexed = runs.loc[
        runs["method"].eq("factor_no_cross")
    ].set_index(contrast_index)
    recovery_pairs: list[dict[str, Any]] = []
    for key in forest_indexed.index.intersection(no_cross_indexed.index):
        week, split_seed, offset = key
        row: dict[str, Any] = {
            "week": int(week),
            "split_seed": int(split_seed),
            "pairing_offset": int(offset),
        }
        for metric in UTILITY_METRICS:
            row[f"delta_{metric}"] = float(
                forest_indexed.loc[key, metric]
                - no_cross_indexed.loc[key, metric]
            )
        recovery_pairs.append(row)
    recovery = pd.DataFrame(recovery_pairs)
    recovery_split = (
        recovery.groupby(["week", "split_seed"], as_index=False)[
            [f"delta_{metric}" for metric in UTILITY_METRICS]
        ]
        .mean()
    )
    recovery_rows: list[dict[str, Any]] = []
    for week, group in recovery_split.groupby("week", sort=True):
        row = {
            "week": int(week),
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for metric in UTILITY_METRICS:
            values = group[f"delta_{metric}"]
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd_across_splits"] = float(
                values.std(ddof=1)
            )
        recovery_rows.append(row)
    recovery_aggregate = pd.DataFrame(recovery_rows)
    protocol_gates = {
        "learner_disjoint": bool(forest_runs["learner_overlap_count"].eq(0).all()),
        "fd_exact": bool(forest_runs["fd_violation_rate"].eq(0).all()),
        "released_edges_exact": bool(
            forest_runs["edge_count_residual_max"].eq(0).all()
        ),
        "state_budget": bool(forest_runs["state_count"].le(args.max_states).all()),
        "card_increment_budget": bool(
            forest_runs["card_increment_ratio"].le(args.max_card_increment).all()
        ),
        "minimum_support": bool(
            forest_runs["selected_min_released_cell"].ge(args.min_cell).all()
        ),
        "held_out_used_for_edge_selection": False,
    }
    payload = {
        "scope": "tests_only",
        "production_modified": False,
        "learner_rows_saved": False,
        "generator_inputs": [
            "serialized_public_S4_SummaryCard",
            "serialized_selected_aggregate_edge_sidecar",
            "public_OULAD_schema_FD",
        ],
        "institution_only_inputs": [
            "coarsened_training_rows_for_candidate_scoring_and_suppressed_release"
        ],
        "evaluator_only_inputs": ["learner_disjoint_held_out_test_rows"],
        "configuration": {
            "weeks": args.weeks,
            "split_seeds": args.seeds,
            "synthesis_pairing_offsets": args.offsets,
            "test_size": args.test_size,
            "min_cell": args.min_cell,
            "min_released_mass": args.min_released_mass,
            "cell_budget": args.cell_budget,
            "max_states": args.max_states,
            "max_card_increment": args.max_card_increment,
            "model": args.model,
            "candidate_roots": list(PRIMARY_CATEGORICAL_ROOTS),
            "score": "released_CMI * abs(class_specific_MI_gap) / released_cells",
            "tie_break": "score_desc_then_cost_asc_then_lexical",
        },
        "protocol_gates": protocol_gates,
        "utility_success_gates": gates,
        "aggregate": _records(aggregate),
        "paired_delta_primary_split_aggregate": _records(paired_split),
        "task_forest_recovery_vs_no_cross": _records(recovery_aggregate),
        "offset_stability": _records(offset_stability),
        "edge_stability": _records(edge_stability),
    }
    with (output_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)

    utility_columns = [
        "week",
        "method",
        "delta_auroc_mean",
        "delta_auroc_sd_across_splits",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
    ]
    recovery_columns = [
        "week",
        "delta_auroc_mean",
        "delta_auroc_sd_across_splits",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
    ]
    lines = [
        "# Task-aware categorical dependency forest (tests-only)",
        "",
        "No learner-level or synthetic rows are saved. Edge selection uses only each",
        "learner-disjoint training partition; held-out test labels are evaluator-only.",
        "",
        "## Primary paired deltas vs current SUMMIT-S4",
        "",
        paired_split[utility_columns].to_markdown(index=False, floatfmt=".6f"),
        "",
        "The standard deviations above use the five independent split seeds after",
        "averaging the three synthesis/pairing offsets within each split.",
        "",
        "## Recovery relative to the no-cross factor",
        "",
        recovery_aggregate[recovery_columns].to_markdown(
            index=False, floatfmt=".6f"
        ),
        "",
        "Positive AUROC/AUPRC deltas here mean that the selected categorical",
        "dependencies recover utility lost by the no-cross factor. Against current",
        "SUMMIT-S4, W4 still misses the preregistered AUROC/AUPRC non-inferiority",
        "gates; this experiment does not justify a claim of uniform dominance.",
        "",
        "## Utility gates vs current SUMMIT-S4",
        "",
        pd.DataFrame(gates).to_markdown(index=False),
        "",
        "## Selected-edge stability",
        "",
        edge_stability.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Protocol gates",
        "",
        pd.DataFrame([protocol_gates]).to_markdown(index=False),
        "",
        "## Limits",
        "",
        "This is an isolated OULAD ablation, not a replacement for the formal main",
        "experiment. Selection identity itself leaks a bounded aggregate signal; no",
        "formal differential-privacy claim is made. Anonymous suppressed-cell",
        "completion is underidentified, and results should be interpreted across all",
        "three synthesis offsets rather than from a single favorable run.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.model != "logistic":
        raise ValueError("this preregistered experiment uses model=logistic")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    protocol_rows: list[dict[str, Any]] = []

    for week in args.weeks:
        frame, spec = load_processed(
            args.processed_dir / f"oulad_week{week}.csv",
            args.processed_dir / f"oulad_week{week}.meta.json",
        )
        for split_seed in args.seeds:
            print(
                f"[task-forest] prepare week={week} split_seed={split_seed}",
                flush=True,
            )
            train, test = binary_group_train_test_split(
                frame,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=spec.positive_label,
            )
            train, test = _coerce(train, spec), _coerce(test, spec)
            overlap = _learner_overlap(train, test, spec.split_group_col)
            if overlap:
                raise RuntimeError(f"learner-disjoint split violated: {overlap}")
            institution_card, work = build_summary_card(
                train,
                spec,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=args.min_cell,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            card, base_card_bytes = _public_card(institution_card)

            optional, diagnostics = _institution_candidates(
                work,
                card,
                min_cell=args.min_cell,
                min_released_mass=args.min_released_mass,
            )
            institution_forest = compile_dependency_forest(
                card,
                _base_candidates(card) + optional,
                budget_cells=args.cell_budget,
                schema_name="oulad",
                max_states=args.max_states,
            )
            sidecar, sidecar_bytes_raw = _selected_sidecar(
                institution_forest,
                min_cell=args.min_cell,
                cell_budget=args.cell_budget,
                max_states=args.max_states,
            )
            # Explicit serialized public boundary.  The public generator never
            # receives ``train`` or ``work``.
            public_sidecar = json.loads(sidecar_bytes_raw.decode("utf-8"))
            forest = _compile_public_sidecar(
                card,
                public_sidecar,
                cell_budget=args.cell_budget,
                max_states=args.max_states,
            )
            selected_names = {
                edge.name for edge in forest.edges if edge.name.startswith("xdep::")
            }
            institution_names = {
                edge.name
                for edge in institution_forest.edges
                if edge.name.startswith("xdep::")
            }
            if selected_names != institution_names:
                raise RuntimeError("public sidecar changed selected-edge identity")
            increment_ratio = len(sidecar_bytes_raw) / base_card_bytes
            if increment_ratio > args.max_card_increment:
                raise RuntimeError(
                    f"sidecar exceeds card byte budget: {increment_ratio:.4%}"
                )
            if forest.manifest.implicit_state_count > args.max_states:
                raise RuntimeError("forest exceeds implicit state budget")

            diag_by_name = {row["edge"]: row for row in diagnostics}
            decision_by_name = {
                decision.name: decision
                for decision in institution_forest.manifest.decisions
            }
            for edge_name in sorted(selected_names):
                diagnostic = diag_by_name[edge_name]
                decision = decision_by_name[edge_name]
                selection_rows.append(
                    {
                        "week": int(week),
                        "split_seed": int(split_seed),
                        **diagnostic,
                        "selected": True,
                        "selection_reason": decision.reason,
                    }
                )
            selected_diagnostics = [diag_by_name[name] for name in selected_names]
            min_selected_cell = min(
                row["min_released_cell"] for row in selected_diagnostics
            )
            min_selected_mass = min(row["released_mass"] for row in selected_diagnostics)
            sidecar_hash = sha256(sidecar_bytes_raw).hexdigest()
            protocol_rows.append(
                {
                    "week": int(week),
                    "split_seed": int(split_seed),
                    "learner_overlap_count": overlap,
                    "candidate_count": int(len(optional)),
                    "selected_new_edge_count": int(len(selected_names)),
                    "selected_new_edges": "|".join(sorted(selected_names)),
                    "selection_manifest_digest": institution_forest.manifest.digest,
                    "public_sidecar_sha256": sidecar_hash,
                    "base_card_bytes": int(base_card_bytes),
                    "sidecar_bytes": int(len(sidecar_bytes_raw)),
                    "card_increment_ratio": float(increment_ratio),
                    "released_new_cells": int(
                        sum(
                            edge.release_cells
                            for edge in forest.edges
                            if edge.name.startswith("xdep::")
                        )
                    ),
                    "selected_min_released_cell": int(min_selected_cell),
                    "selected_min_released_mass": float(min_selected_mass),
                    "implicit_state_count": int(
                        forest.manifest.implicit_state_count
                    ),
                    "held_out_used_for_edge_selection": False,
                }
            )

            production_fit = run_ipf(card, max_iter=100)
            production_state_count = int(len(production_fit.joint))
            no_cross_probe = FactorizedSummitGenerator(
                card,
                seed=split_seed,
                schema_name="oulad",
                max_states=args.max_states,
            )
            no_cross_state_count = int(no_cross_probe.fit.total_state_count)
            _, real_metrics, _ = train_and_evaluate(
                train,
                test,
                spec,
                model_name=args.model,
                random_state=split_seed,
            )

            for offset in args.offsets:
                synthesis_seed = int(split_seed + offset)
                generators = (
                    (
                        "summit_s4",
                        SummitLAGenerator(card, seed=synthesis_seed),
                        production_state_count,
                    ),
                    (
                        "factor_no_cross",
                        FactorizedSummitGenerator(
                            card,
                            seed=synthesis_seed,
                            schema_name="oulad",
                            max_states=args.max_states,
                        ),
                        no_cross_state_count,
                    ),
                    (
                        "task_aware_forest",
                        TaskAwareForestGenerator(
                            card, forest, seed=synthesis_seed
                        ),
                        int(forest.manifest.implicit_state_count),
                    ),
                )
                for method, generator, state_count in generators:
                    print(
                        f"[task-forest] week={week} split={split_seed} "
                        f"offset={offset} method={method}",
                        flush=True,
                    )
                    started = time.perf_counter()
                    synthetic = generator.generate(n=len(train))
                    generation_seconds = time.perf_counter() - started
                    compact = _evaluate(
                        synthetic,
                        test,
                        card,
                        spec,
                        split_seed=split_seed,
                    )
                    fd_rate = functional_dependency_violation_rate(
                        synthetic, public_schema_fds(card, schema_name="oulad")
                    )
                    if method == "task_aware_forest":
                        residuals = selected_edge_count_errors(
                            synthetic, card, forest
                        )
                        edge_residual_max = float(residuals["error"].abs().max())
                        edge_residual_mean = float(residuals["error"].abs().mean())
                        method_increment_ratio = increment_ratio
                        method_sidecar_bytes = len(sidecar_bytes_raw)
                        method_selected_edges = len(selected_names)
                        method_min_cell = min_selected_cell
                        method_min_mass = min_selected_mass
                    else:
                        edge_residual_max = float("nan")
                        edge_residual_mean = float("nan")
                        method_increment_ratio = 0.0
                        method_sidecar_bytes = 0
                        method_selected_edges = 0
                        method_min_cell = float("nan")
                        method_min_mass = float("nan")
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
                            "learner_overlap_count": overlap,
                            "train_positive_rate": float(
                                train[spec.target_col].mean()
                            ),
                            "test_positive_rate": float(
                                test[spec.target_col].mean()
                            ),
                            "real_auroc": float(real_metrics["auroc"]),
                            "real_auprc": float(real_metrics["auprc"]),
                            "real_top10_recall": float(
                                real_metrics["top10_recall"]
                            ),
                            "real_ece": float(real_metrics["ece"]),
                            **compact,
                            "fd_violation_rate": float(fd_rate),
                            "course_tuple_valid_rate": float(1.0 - fd_rate),
                            "edge_count_residual_max": edge_residual_max,
                            "edge_count_residual_mean": edge_residual_mean,
                            "state_count": int(state_count),
                            "generation_seconds": float(generation_seconds),
                            "base_card_bytes": int(base_card_bytes),
                            "sidecar_bytes": int(method_sidecar_bytes),
                            "card_increment_ratio": float(
                                method_increment_ratio
                            ),
                            "selected_new_edge_count": int(
                                method_selected_edges
                            ),
                            "selected_min_released_cell": method_min_cell,
                            "selected_min_released_mass": method_min_mass,
                            "public_sidecar_sha256": sidecar_hash
                            if method == "task_aware_forest"
                            else "",
                            "held_out_used_for_edge_selection": False,
                        }
                    )

    runs = pd.DataFrame(run_rows).sort_values(
        ["week", "split_seed", "pairing_offset", "method"]
    )
    selected = pd.DataFrame(selection_rows).sort_values(
        ["week", "split_seed", "edge"]
    )
    protocol = pd.DataFrame(protocol_rows).sort_values(["week", "split_seed"])
    aggregate = _aggregate(runs)
    paired, paired_aggregate, paired_split = _paired_deltas(runs)
    per_offset, offset_stability = _offset_stability(runs)
    edge_stability = _edge_stability(selected)

    outputs = {
        "runs.csv": runs,
        "aggregate.csv": aggregate,
        "paired_deltas.csv": paired,
        "paired_delta_aggregate.csv": paired_aggregate,
        "paired_delta_split_aggregate.csv": paired_split,
        "per_offset_aggregate.csv": per_offset,
        "offset_stability.csv": offset_stability,
        "selected_edges.csv": selected,
        "edge_stability.csv": edge_stability,
        "protocol_checks.csv": protocol,
    }
    for name, frame_out in outputs.items():
        frame_out.to_csv(args.output_dir / name, index=False)
    _write_report(
        args.output_dir,
        args,
        aggregate,
        paired_split,
        offset_stability,
        edge_stability,
        runs,
    )
    print(f"[task-forest] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
