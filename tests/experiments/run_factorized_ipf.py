"""Run the isolated FD-aware factorized-IPF experiment.

Outputs are confined to ``tests/experimental_results/factorized_ipf`` by
default.  This script does not edit production code, formal cards, or outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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
    factor_released_probability_errors,
    functional_dependency_violation_rate,
    public_schema_fds,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.metrics import (  # noqa: E402
    dashboard_fidelity,
    numeric_moment_fidelity,
    summary_fidelity,
)
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.generation.ipf import run_ipf  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


RUN_COLUMNS = [
    "auroc",
    "auprc",
    "top10_recall",
    "summary_l1_mean",
    "summary_l1_max",
    "numeric_mean_scaled_error_mean",
    "numeric_std_abs_error_mean",
    "numeric_missing_rate_error_mean",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "dashboard_top_group_overlap_mean",
    "fd_violation_rate",
    "state_count",
    "released_cell_probability_residual_max",
    "released_cell_probability_residual_mean",
    "end_to_end_generation_seconds",
    "diagnostic_fit_seconds",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=REPOSITORY_ROOT / "data" / "processed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS_ROOT / "experimental_results" / "factorized_ipf",
    )
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--min-cell", type=int, default=10)
    parser.add_argument("--model", default="logistic")
    parser.add_argument("--max-states", type=int, default=200_000)
    return parser.parse_args()


def _coerce(frame: pd.DataFrame, spec) -> pd.DataFrame:
    out = frame.copy()
    for col in spec.categorical_cols:
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out[spec.target_col] = pd.to_numeric(out[spec.target_col], errors="raise").astype(int)
    return out


def _public_round_trip(card: SummaryCard) -> SummaryCard:
    payload = json.loads(json.dumps(card.to_dict(), allow_nan=False))
    return SummaryCard.from_dict(payload)


def _finite_mean(records: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(pd.Series([row.get(key, np.nan) for row in records]), errors="coerce")
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else float("nan")


def _finite_max(records: list[dict[str, Any]], key: str) -> float:
    values = pd.to_numeric(pd.Series([row.get(key, np.nan) for row in records]), errors="coerce")
    finite = values[np.isfinite(values)]
    return float(finite.max()) if len(finite) else float("nan")


def _production_released_probability_errors(card: SummaryCard, result) -> np.ndarray:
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
        current = result.joint.groupby(dims, dropna=False)["weight"].sum().reset_index(name="probability")
        comparison = table.merge(current, on=dims, how="left")
        errors.extend(
            np.abs(
                comparison["probability"].fillna(0.0).to_numpy(dtype=float)
                - comparison["count"].to_numpy(dtype=float) / float(card.n)
            ).tolist()
        )
    return np.asarray(errors, dtype=float)


def _attach(
    rows: list[dict[str, Any]],
    *,
    dataset_instance: str,
    week: int,
    seed: int,
    method: str,
) -> list[dict[str, Any]]:
    return [
        {
            "dataset_instance": dataset_instance,
            "week": week,
            "seed": seed,
            "method": method,
            **row,
        }
        for row in rows
    ]


def _evaluate_one(
    synthetic: pd.DataFrame,
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    card: SummaryCard,
    spec,
    seed: int,
    model_name: str,
) -> tuple[dict[str, float], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    _, utility, _ = train_and_evaluate(
        synthetic, test, spec, model_name=model_name, random_state=seed
    )
    summary = summary_fidelity(synthetic, card)
    numeric = numeric_moment_fidelity(synthetic, card)
    dashboard = dashboard_fidelity(train, synthetic, spec, min_group_n=10)
    compact = {
        **utility,
        "summary_l1_mean": _finite_mean(summary, "normalized_l1"),
        "summary_l1_max": _finite_max(summary, "normalized_l1"),
        "numeric_mean_scaled_error_mean": _finite_mean(numeric, "mean_scaled_error"),
        "numeric_std_abs_error_mean": _finite_mean(numeric, "std_abs_error"),
        "numeric_missing_rate_error_mean": _finite_mean(numeric, "missing_rate_error"),
        "dashboard_risk_mae_mean": _finite_mean(dashboard, "risk_mae"),
        "dashboard_risk_spearman_mean": _finite_mean(dashboard, "risk_spearman"),
        "dashboard_top_group_overlap_mean": _finite_mean(dashboard, "top_group_overlap"),
    }
    return compact, summary, numeric, dashboard


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (dataset, week, method), group in runs.groupby(
        ["dataset_instance", "week", "method"], sort=True
    ):
        row: dict[str, Any] = {
            "dataset_instance": dataset,
            "week": int(week),
            "method": method,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in RUN_COLUMNS:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_deltas(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = runs.loc[runs["method"].eq("summit_s4")].set_index(
        ["dataset_instance", "week", "seed"]
    )
    candidate = runs.loc[runs["method"].eq("factorized_ipf_v2")].set_index(
        ["dataset_instance", "week", "seed"]
    )
    rows: list[dict[str, Any]] = []
    for key in baseline.index.intersection(candidate.index):
        dataset, week, seed = key
        row = {"dataset_instance": dataset, "week": int(week), "seed": int(seed)}
        for metric in RUN_COLUMNS:
            row[f"delta_{metric}"] = float(candidate.loc[key, metric] - baseline.loc[key, metric])
        rows.append(row)
    paired = pd.DataFrame(rows)
    aggregate_rows: list[dict[str, Any]] = []
    for (dataset, week), group in paired.groupby(["dataset_instance", "week"], sort=True):
        row = {
            "dataset_instance": dataset,
            "week": int(week),
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in RUN_COLUMNS:
            values = pd.to_numeric(group[f"delta_{metric}"], errors="coerce")
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_sd"] = float(values.std(ddof=1))
        aggregate_rows.append(row)
    return paired, pd.DataFrame(aggregate_rows)


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    numeric_rows: list[dict[str, Any]] = []
    dashboard_rows: list[dict[str, Any]] = []

    for week in args.weeks:
        csv_path = args.processed_dir / f"oulad_week{week}.csv"
        meta_path = args.processed_dir / f"oulad_week{week}.meta.json"
        frame, spec = load_processed(csv_path, meta_path)
        for seed in args.seeds:
            print(f"[factorized-ipf] week={week} seed={seed}", flush=True)
            train, test = binary_group_train_test_split(
                frame,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                test_size=args.test_size,
                seed=seed,
                positive_label=spec.positive_label,
            )
            train, test = _coerce(train, spec), _coerce(test, spec)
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
            card = _public_round_trip(institution_card)
            dependencies = public_schema_fds(card, schema_name="oulad")

            _, real_metrics, _ = train_and_evaluate(
                train, test, spec, model_name=args.model, random_state=seed
            )

            baseline_fit_start = time.perf_counter()
            baseline_fit = run_ipf(card, max_iter=100, max_cells=args.max_states)
            baseline_fit_seconds = time.perf_counter() - baseline_fit_start
            baseline_errors = _production_released_probability_errors(card, baseline_fit)
            baseline_start = time.perf_counter()
            baseline = SummitLAGenerator(card, seed=seed).generate(n=len(train))
            baseline_seconds = time.perf_counter() - baseline_start

            candidate_start = time.perf_counter()
            candidate_generator = FactorizedSummitGenerator(
                card, seed=seed, schema_name="oulad", max_states=args.max_states
            )
            candidate_fit_seconds = time.perf_counter() - candidate_start
            candidate = candidate_generator.generate(n=len(train))
            candidate_seconds = time.perf_counter() - candidate_start
            candidate_errors = factor_released_probability_errors(candidate_generator.fit)

            method_payloads = [
                (
                    "summit_s4",
                    baseline,
                    len(baseline_fit.joint),
                    baseline_errors,
                    baseline_seconds,
                    baseline_fit_seconds,
                    len(baseline_fit.convergence),
                    baseline_fit.convergence[-1] if baseline_fit.convergence else np.nan,
                ),
                (
                    "factorized_ipf_v2",
                    candidate,
                    candidate_generator.fit.total_state_count,
                    candidate_errors,
                    candidate_seconds,
                    candidate_fit_seconds,
                    max((len(factor.convergence) for factor in candidate_generator.fit.factors), default=0),
                    max((factor.convergence[-1] for factor in candidate_generator.fit.factors), default=np.nan),
                ),
            ]
            for (
                method,
                synthetic,
                state_count,
                residuals,
                generation_seconds,
                fit_seconds,
                iterations,
                final_step_change,
            ) in method_payloads:
                compact, summary, numeric, dashboard = _evaluate_one(
                    synthetic,
                    train=train,
                    test=test,
                    card=card,
                    spec=spec,
                    seed=seed,
                    model_name=args.model,
                )
                extra = {
                    "dataset_instance": spec.name,
                    "week": int(week),
                    "seed": int(seed),
                    "method": method,
                }
                run_rows.append(
                    {
                        **extra,
                        "n_train": int(len(train)),
                        "n_test": int(len(test)),
                        "train_positive_rate": float(train[spec.target_col].mean()),
                        "test_positive_rate": float(test[spec.target_col].mean()),
                        "real_auroc": float(real_metrics["auroc"]),
                        "real_auprc": float(real_metrics["auprc"]),
                        **compact,
                        "fd_violation_rate": functional_dependency_violation_rate(
                            synthetic, dependencies
                        ),
                        "state_count": int(state_count),
                        "released_cell_probability_residual_max": float(
                            np.max(residuals) if len(residuals) else np.nan
                        ),
                        "released_cell_probability_residual_mean": float(
                            np.mean(residuals) if len(residuals) else np.nan
                        ),
                        "end_to_end_generation_seconds": float(generation_seconds),
                        "diagnostic_fit_seconds": float(fit_seconds),
                        "ipf_iterations": int(iterations),
                        "ipf_final_step_change": float(final_step_change),
                    }
                )
                summary_rows.extend(_attach(summary, **extra))
                numeric_rows.extend(_attach(numeric, **extra))
                dashboard_rows.extend(_attach(dashboard, **extra))

    runs = pd.DataFrame(run_rows).sort_values(["week", "seed", "method"])
    aggregates = _aggregate_runs(runs)
    paired, paired_aggregate = _paired_deltas(runs)
    frames = {
        "runs.csv": runs,
        "aggregate.csv": aggregates,
        "paired_deltas.csv": paired,
        "paired_delta_aggregate.csv": paired_aggregate,
        "summary_fidelity.csv": pd.DataFrame(summary_rows),
        "numeric_fidelity.csv": pd.DataFrame(numeric_rows),
        "dashboard_fidelity.csv": pd.DataFrame(dashboard_rows),
    }
    for name, data in frames.items():
        data.to_csv(args.output_dir / name, index=False)

    report = {
        "scope": "tests_only",
        "production_modified": False,
        "generator_inputs": ["serialized_public_S4_SummaryCard", "public_OULAD_schema_FD"],
        "evaluator_only_inputs": ["learner_disjoint_train_rows", "held_out_test_rows"],
        "configuration": {
            "weeks": args.weeks,
            "seeds": args.seeds,
            "test_size": args.test_size,
            "min_cell": args.min_cell,
            "model": args.model,
            "max_states": args.max_states,
        },
        "aggregate": [
            {key: _json_scalar(value) for key, value in row.items()}
            for row in aggregates.to_dict(orient="records")
        ],
        "paired_delta_aggregate": [
            {key: _json_scalar(value) for key, value in row.items()}
            for row in paired_aggregate.to_dict(orient="records")
        ],
    }
    with (args.output_dir / "report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(f"[factorized-ipf] wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
