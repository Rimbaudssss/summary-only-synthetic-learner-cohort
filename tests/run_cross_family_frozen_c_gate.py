"""Run the fixed, tests-only UCI/MOOC confirmation of frozen numeric method C.

The institutional side builds the existing S4 SummaryCard from the training
partition.  Both developer-side generators receive only a JSON-roundtripped
Card, a JSON-roundtripped schema, and a named synthesis seed.  Only aggregate
metrics are written; learner and synthetic rows are never persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_numeric import (  # noqa: E402
    MOMENT_FIELD_ALLOWLIST,
    CurrentSummitCardOnlyGenerator,
    StratifiedQuantileCardOnlyGenerator,
    canonical_sha256,
    generator_constructor_has_only_parity_inputs,
    json_roundtrip_card,
    json_roundtrip_schema,
)
from run_rank_shrinkage_experiment import _coerce  # noqa: E402
from run_same_card_numeric_experiment import (  # noqa: E402
    _file_sha256,
    released_card_numeric_fidelity,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


STATUS = "TESTS_ONLY_CROSS_FAMILY_FIXED_CONFIRMATION_NOT_FORMAL_RESULTS"
PROTOCOL = "tests-only-cross-family-frozen-C-v1"
METHOD_A = "A_current_summit"
METHOD_N = "N_frozen_C_stratified_quantiles"
FULL_FAMILIES = ("UCI", "MOOC")
FULL_SPLIT_SEEDS = (5, 6, 7, 8, 9)
FULL_SYNTHESIS_OFFSETS = (30_000, 40_000, 50_000)
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
FIDELITY_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
)
DELTA_METRICS = (*UTILITY_METRICS, *FIDELITY_METRICS)
FAMILY_SPECS = {
    "UCI": {
        "dataset": "uci_both_early",
        "csv": ROOT / "data" / "processed" / "uci_both_early.csv",
        "meta": ROOT / "data" / "processed" / "uci_both_early.meta.json",
    },
    "MOOC": {
        "dataset": "mooc_harvardx_50k",
        "csv": ROOT / "data" / "processed" / "mooc_harvardx_50k.csv",
        "meta": ROOT / "data" / "processed" / "mooc_harvardx_50k.meta.json",
    },
}
FROZEN_ARTIFACT_PATHS = {
    "cross_family_runner": Path(__file__).resolve(),
    "numeric_implementation": TESTS / "experimental_same_card_numeric.py",
    "oulad_numeric_report": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "REPORT.md",
    "oulad_numeric_manifest": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "protocol_manifest.json",
}
GATE_SPECS = {
    "delta_auroc": {"metric": "delta_auroc", "operator": ">=", "threshold": -0.005},
    "delta_auprc": {"metric": "delta_auprc", "operator": ">=", "threshold": -0.005},
    "delta_top10": {
        "metric": "delta_top10_recall",
        "operator": ">=",
        "threshold": -0.003,
    },
    "delta_ece": {"metric": "delta_ece", "operator": "<=", "threshold": 0.020},
    "numeric_mean_noninferior": {
        "metric": "delta_numeric_mean_scaled_error",
        "operator": "<=",
        "threshold": 0.0,
    },
    "numeric_std_noninferior": {
        "metric": "delta_numeric_std_scaled_error",
        "operator": "<=",
        "threshold": 0.0,
    },
    "numeric_quantile_noninferior": {
        "metric": "delta_numeric_quantile_scaled_error",
        "operator": "<=",
        "threshold": 0.0,
    },
}
PRE_RESULT_RUNNER_CORRECTIONS = [
    {
        "scope": "manifest bookkeeping only",
        "before_any_full_artifact_was_written": True,
        "issue": "component protocol was incorrectly required to have one cross-family group-key allowlist",
        "fix": "record the expected schema-specific component protocol by family and method",
        "algorithm_or_gate_changed": False,
    }
]


class FrozenCNumericGenerator(StratifiedQuantileCardOnlyGenerator):
    """Naming-only alias for C after its OULAD freeze; no algorithm override."""

    method_name = METHOD_N


GENERATOR_CLASSES = (
    CurrentSummitCardOnlyGenerator,
    FrozenCNumericGenerator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--families", nargs="+", choices=FULL_FAMILIES, default=list(FULL_FAMILIES))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=list(FULL_SPLIT_SEEDS))
    parser.add_argument(
        "--synthesis-seed-offsets",
        nargs="+",
        type=int,
        default=list(FULL_SYNTHESIS_OFFSETS),
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS
        / "experimental_results"
        / "same_card_numeric_cross_family_frozen_c",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.execution_mode == "full":
        if tuple(args.families) != FULL_FAMILIES:
            raise ValueError(f"full mode families are frozen to {FULL_FAMILIES}")
        if tuple(args.split_seeds) != FULL_SPLIT_SEEDS:
            raise ValueError(f"full mode split seeds are frozen to {FULL_SPLIT_SEEDS}")
        if tuple(args.synthesis_seed_offsets) != FULL_SYNTHESIS_OFFSETS:
            raise ValueError(
                "full mode synthesis offsets are frozen to "
                f"{FULL_SYNTHESIS_OFFSETS}"
            )
    if len(set(args.families)) != len(args.families):
        raise ValueError("families must be unique")
    if len(set(args.split_seeds)) != len(args.split_seeds):
        raise ValueError("split seeds must be unique")
    if len(set(args.synthesis_seed_offsets)) != len(args.synthesis_seed_offsets):
        raise ValueError("synthesis seed offsets must be unique")
    if not 0.0 < float(args.test_size) < 1.0:
        raise ValueError("test-size must be strictly between zero and one")


def _frozen_artifact_hashes() -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for name, path in FROZEN_ARTIFACT_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"required frozen artifact is missing: {path}")
        records[name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _file_sha256(path),
        }
    return records


def _class_source_sha256(generator_class: type) -> str:
    return hashlib.sha256(inspect.getsource(generator_class).encode("utf-8")).hexdigest()


def _input_file_records(families: Sequence[str]) -> list[dict[str, str]]:
    records = []
    for family in families:
        for key in ("csv", "meta"):
            path = Path(FAMILY_SPECS[family][key])
            records.append(
                {
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": _file_sha256(path),
                }
            )
    return records


def _paired_deltas(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["family", "dataset", "split_seed", "synthesis_seed_offset", "synthesis_seed"]
    current = metrics.loc[metrics["method"].eq(METHOD_A), [*keys, *DELTA_METRICS]].rename(
        columns={metric: f"A_{metric}" for metric in DELTA_METRICS}
    )
    frozen = metrics.loc[metrics["method"].eq(METHOD_N), [*keys, *DELTA_METRICS]].rename(
        columns={metric: f"N_{metric}" for metric in DELTA_METRICS}
    )
    paired = frozen.merge(current, on=keys, how="inner", validate="one_to_one")
    for metric in DELTA_METRICS:
        paired[f"delta_{metric}"] = paired[f"N_{metric}"] - paired[f"A_{metric}"]
    return paired.sort_values(
        ["family", "synthesis_seed_offset", "split_seed"], kind="mergesort"
    ).reset_index(drop=True)


def _method_aggregate(metrics: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    aggregate = metrics.groupby(list(group_cols), sort=True)[[*UTILITY_METRICS, *FIDELITY_METRICS]].agg(
        ["mean", "std", "min", "max", "count"]
    )
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    return aggregate.reset_index()


def _paired_aggregate(paired: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    delta_columns = [f"delta_{metric}" for metric in DELTA_METRICS]
    aggregate = paired.groupby(list(group_cols), sort=True)[delta_columns].agg(
        ["mean", "std", "min", "max", "count"]
    )
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    out = aggregate.reset_index()
    positive_metrics = ("auroc", "auprc", "top10_recall")
    for metric in positive_metrics:
        counts = (
            paired.assign(_positive=paired[f"delta_{metric}"] > 0)
            .groupby(list(group_cols), sort=True)["_positive"]
            .sum()
            .reset_index(name=f"delta_{metric}_positive_count")
        )
        out = out.merge(counts, on=list(group_cols), how="left", validate="one_to_one")
    ece_counts = (
        paired.assign(_improved=paired["delta_ece"] < 0)
        .groupby(list(group_cols), sort=True)["_improved"]
        .sum()
        .reset_index(name="delta_ece_improved_count")
    )
    return out.merge(ece_counts, on=list(group_cols), how="left", validate="one_to_one")


def evaluate_family_gates(
    metrics: pd.DataFrame,
    paired: pd.DataFrame,
    parity: pd.DataFrame,
    *,
    expected_cells_per_family: int,
    frozen_artifacts_unchanged: bool,
) -> pd.DataFrame:
    """Apply the frozen per-family mean gates without selecting a method."""

    rows: list[dict[str, Any]] = []
    for family in sorted(metrics["family"].unique()):
        family_metrics = metrics.loc[metrics["family"].eq(family)]
        family_pairs = paired.loc[paired["family"].eq(family)]
        family_parity = parity.loc[parity["family"].eq(family)]
        natural_key = ["method", "family", "split_seed", "synthesis_seed_offset"]
        protocol_checks = {
            "expected_paired_cells": len(family_pairs) == expected_cells_per_family,
            "two_method_rows_per_cell": len(family_metrics) == 2 * expected_cells_per_family,
            "natural_keys_unique": not family_metrics.duplicated(natural_key).any(),
            "identical_card_hash_per_cell": family_parity["unique_card_hash_count"].eq(1).all(),
            "zero_sidecar_bytes": family_parity["all_sidecar_bytes"].eq(0).all(),
            "learner_disjoint": family_parity["outer_learner_overlap_count"].eq(0).all(),
            "generator_constructor_parity": family_metrics[
                "generator_constructor_parity"
            ].all(),
            "card_unchanged": family_metrics["card_unchanged_after_generation"].all(),
            "moment_field_allowlist": family_metrics[
                "moment_field_allowlist_respected"
            ].all(),
            "test_evaluator_only": (~family_metrics["heldout_used_for_protocol_selection"]).all(),
            "categorical_target_skeleton_exact": family_metrics[
                "categorical_target_exact_vs_A"
            ].all(),
            "frozen_artifacts_unchanged": frozen_artifacts_unchanged,
        }
        for name, passed in protocol_checks.items():
            rows.append(
                {
                    "family": family,
                    "gate_group": "protocol",
                    "gate": name,
                    "metric": name,
                    "operator": "==",
                    "threshold": 1.0,
                    "observed": float(bool(passed)),
                    "passed": bool(passed),
                }
            )
        mean_deltas = family_pairs[
            [f"delta_{metric}" for metric in DELTA_METRICS]
        ].mean()
        for gate_name, spec in GATE_SPECS.items():
            observed = float(mean_deltas[spec["metric"]])
            threshold = float(spec["threshold"])
            passed = observed >= threshold if spec["operator"] == ">=" else observed <= threshold
            rows.append(
                {
                    "family": family,
                    "gate_group": "scientific",
                    "gate": gate_name,
                    "metric": spec["metric"],
                    "operator": spec["operator"],
                    "threshold": threshold,
                    "observed": observed,
                    "passed": bool(passed),
                }
            )
    return pd.DataFrame(rows).sort_values(
        ["family", "gate_group", "gate"], kind="mergesort"
    ).reset_index(drop=True)


def _write_report(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    method_aggregate: pd.DataFrame,
    paired_aggregate: pd.DataFrame,
    offset_aggregate: pd.DataFrame,
    gates: pd.DataFrame,
) -> None:
    method_columns = [
        "family",
        "method",
        "auroc_mean",
        "auprc_mean",
        "top10_recall_mean",
        "ece_mean",
        "numeric_moment_coverage_mean",
        "numeric_mean_scaled_error_mean",
        "numeric_std_scaled_error_mean",
        "numeric_quantile_scaled_error_mean",
    ]
    paired_columns = [
        "family",
        "delta_auroc_mean",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
        "delta_numeric_mean_scaled_error_mean",
        "delta_numeric_std_scaled_error_mean",
        "delta_numeric_quantile_scaled_error_mean",
        "delta_auroc_positive_count",
        "delta_auprc_positive_count",
        "delta_top10_recall_positive_count",
        "delta_ece_improved_count",
    ]
    offset_columns = [
        "family",
        "synthesis_seed_offset",
        "delta_auroc_mean",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
    ]
    gate_display = gates[
        ["family", "gate_group", "gate", "operator", "threshold", "observed", "passed"]
    ]
    family_status = gates.groupby("family", sort=True)["passed"].all()
    if args.execution_mode == "full":
        gate_scope_text = (
            "The scientific gates use the paired mean over five learner-disjoint "
            "splits and three synthesis offsets within each family."
        )
        status_label = "Family status"
    else:
        gate_scope_text = (
            "Smoke mode applies the frozen formulas only to the requested subset "
            "to validate mechanics. Its PASS/FAIL values are not the formal "
            "five-split, three-offset family gates."
        )
        status_label = "Smoke mechanics status"
    lines = [
        "# Frozen-C cross-family fixed gate",
        "",
        f"Status: `{STATUS}`. Execution mode: `{args.execution_mode}`.",
        "",
        "C was frozen from the completed OULAD same-serialized-S4 numeric audit before this UCI/MOOC evaluation. There is no method search, hyperparameter search, or held-out protocol selection in this runner.",
        "",
        "Both A and N receive only the identical JSON-roundtripped S4 Card, JSON-roundtripped schema, and named seed. No sidecar or new Card field is released, and no learner or synthetic rows are saved.",
        "",
        "## Absolute aggregate metrics",
        "",
        "```text",
        method_aggregate[method_columns].round(6).to_string(index=False),
        "```",
        "",
        "## Paired N - A changes",
        "",
        "```text",
        paired_aggregate[paired_columns].round(6).to_string(index=False),
        "```",
        "",
        "## Offset-specific paired changes",
        "",
        "```text",
        offset_aggregate[offset_columns].round(6).to_string(index=False),
        "```",
        "",
        "## Frozen gates",
        "",
        gate_scope_text + " Fidelity-error deltas at or below zero are non-inferior.",
        "",
        "```text",
        gate_display.round(6).to_string(index=False),
        "```",
        "",
        status_label + ": "
        + ", ".join(
            f"{family}={'PASS' if passed else 'FAIL'}"
            for family, passed in family_status.items()
        ),
        "",
        "This is a fixed tests-only cross-family confirmation. A failed scientific gate is retained and reported; it does not trigger model or parameter replacement.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def _checkpoint_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "execution_mode": args.execution_mode,
        "families": list(args.families),
        "split_seeds": list(args.split_seeds),
        "synthesis_seed_offsets": list(args.synthesis_seed_offsets),
        "test_size": float(args.test_size),
    }


def _write_checkpoint(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    rows: Sequence[Mapping[str, Any]],
    parity_rows: Sequence[Mapping[str, Any]],
    component_specs: Mapping[str, Mapping[str, Any]],
    frozen_artifacts: Mapping[str, Mapping[str, str]],
    status: str,
) -> None:
    """Atomically persist aggregate cell metrics; never persist generated rows."""

    metrics = pd.DataFrame(rows).sort_values(
        ["family", "method", "synthesis_seed_offset", "split_seed"],
        kind="mergesort",
    )
    parity = pd.DataFrame(parity_rows).sort_values(
        ["family", "synthesis_seed_offset", "split_seed"], kind="mergesort"
    )
    metric_path = output_dir / "checkpoint_method_metrics.csv"
    parity_path = output_dir / "checkpoint_information_parity.csv"
    state_path = output_dir / "checkpoint_state.json"
    metric_tmp = metric_path.with_suffix(".csv.tmp")
    parity_tmp = parity_path.with_suffix(".csv.tmp")
    state_tmp = state_path.with_suffix(".json.tmp")
    metrics.to_csv(metric_tmp, index=False)
    parity.to_csv(parity_tmp, index=False)
    metric_tmp.replace(metric_path)
    parity_tmp.replace(parity_path)
    state = {
        "analysis_status": STATUS,
        "checkpoint_status": status,
        "aggregate_only": True,
        "learner_or_synthetic_rows_saved": False,
        "signature": _checkpoint_signature(args),
        "frozen_artifacts": frozen_artifacts,
        "completed_paired_cell_count": int(len(parity)),
        "completed_method_run_count": int(len(metrics)),
        "completed_cells": [
            {
                "family": str(row["family"]),
                "split_seed": int(row["split_seed"]),
                "synthesis_seed_offset": int(row["synthesis_seed_offset"]),
            }
            for row in parity.to_dict(orient="records")
        ],
        "component_protocols_by_family_method": component_specs,
    }
    state_tmp.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    state_tmp.replace(state_path)


def _load_checkpoint(
    output_dir: Path,
    *,
    args: argparse.Namespace,
    frozen_artifacts: Mapping[str, Mapping[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    state_path = output_dir / "checkpoint_state.json"
    metric_path = output_dir / "checkpoint_method_metrics.csv"
    parity_path = output_dir / "checkpoint_information_parity.csv"
    existing = [path.exists() for path in (state_path, metric_path, parity_path)]
    if not any(existing):
        return [], [], {}
    if not all(existing):
        raise RuntimeError("incomplete checkpoint file set; use a new output directory")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if state.get("signature") != _checkpoint_signature(args):
        raise RuntimeError("checkpoint protocol signature mismatch")
    if state.get("frozen_artifacts") != frozen_artifacts:
        raise RuntimeError("checkpoint frozen-artifact hashes do not match")
    if not state.get("aggregate_only") or state.get("learner_or_synthetic_rows_saved"):
        raise RuntimeError("checkpoint information-boundary invariant failed")
    metrics = pd.read_csv(metric_path)
    parity = pd.read_csv(parity_path)
    metric_key = ["family", "method", "synthesis_seed_offset", "split_seed"]
    parity_key = ["family", "synthesis_seed_offset", "split_seed"]
    if metrics.duplicated(metric_key).any() or parity.duplicated(parity_key).any():
        raise RuntimeError("checkpoint natural keys are not unique")
    if len(metrics) != 2 * len(parity):
        raise RuntimeError("checkpoint does not contain two method rows per paired cell")
    if int(state.get("completed_paired_cell_count", -1)) != len(parity):
        raise RuntimeError("checkpoint paired-cell count mismatch")
    if int(state.get("completed_method_run_count", -1)) != len(metrics):
        raise RuntimeError("checkpoint method-run count mismatch")
    component_specs = dict(state.get("component_protocols_by_family_method", {}))
    return (
        metrics.to_dict(orient="records"),
        parity.to_dict(orient="records"),
        component_specs,
    )


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    started = time.time()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frozen_before = _frozen_artifact_hashes()
    input_files = _input_file_records(args.families)
    rows, parity_rows, component_specs = _load_checkpoint(
        output_dir, args=args, frozen_artifacts=frozen_before
    )
    completed_cells = {
        (
            str(row["family"]),
            int(row["split_seed"]),
            int(row["synthesis_seed_offset"]),
        )
        for row in parity_rows
    }

    for family in args.families:
        family_spec = FAMILY_SPECS[family]
        full, schema = load_processed(family_spec["csv"], family_spec["meta"])
        if not schema.split_group_col:
            raise RuntimeError(f"{family} has no learner split-group column")
        for split_seed in args.split_seeds:
            print(f"[cross-family-C] family={family} split={split_seed}: split/card", flush=True)
            train, test = binary_group_train_test_split(
                full,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=schema.positive_label,
            )
            train = _coerce(train, schema)
            test = _coerce(test, schema)
            overlap = set(train[schema.split_group_col].astype(str)).intersection(
                test[schema.split_group_col].astype(str)
            )
            if overlap:
                raise RuntimeError("outer learner-disjoint invariant failed")
            institution_card, _ = build_summary_card(
                train,
                schema,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=10,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            public_card = json_roundtrip_card(institution_card)
            public_schema = json_roundtrip_schema(schema)
            card_hash = canonical_sha256(public_card.to_dict())
            schema_hash = canonical_sha256(public_schema.to_dict())

            for offset in args.synthesis_seed_offsets:
                synthesis_seed = int(offset) + int(split_seed)
                cell_key = (family, int(split_seed), int(offset))
                if cell_key in completed_cells:
                    checkpoint_row = next(
                        row
                        for row in parity_rows
                        if (
                            str(row["family"]),
                            int(row["split_seed"]),
                            int(row["synthesis_seed_offset"]),
                        )
                        == cell_key
                    )
                    if (
                        str(checkpoint_row["card_sha256"]) != card_hash
                        or str(checkpoint_row["schema_sha256"]) != schema_hash
                    ):
                        raise RuntimeError("checkpoint Card/schema hash mismatch")
                    print(
                        f"[cross-family-C] family={family} split={split_seed} "
                        f"offset={offset}: checkpoint-resume",
                        flush=True,
                    )
                    continue
                print(
                    f"[cross-family-C] family={family} split={split_seed} offset={offset}",
                    flush=True,
                )
                cell_hashes: set[str] = set()
                current_skeleton: pd.DataFrame | None = None
                for generator_class in GENERATOR_CLASSES:
                    method_started = time.perf_counter()
                    constructor_parity = generator_constructor_has_only_parity_inputs(
                        generator_class
                    )
                    if not constructor_parity:
                        raise RuntimeError(
                            f"constructor input parity failed: {generator_class.__name__}"
                        )
                    generator = generator_class(
                        json_roundtrip_card(public_card),
                        json_roundtrip_schema(public_schema),
                        synthesis_seed,
                    )
                    if generator.card_hash != card_hash or generator.schema_hash != schema_hash:
                        raise RuntimeError("serialized Card/schema hash parity failed")
                    before_hash = canonical_sha256(generator.card.to_dict())
                    synthetic = _coerce(generator.generate(n=len(train)), schema)
                    after_hash = canonical_sha256(generator.card.to_dict())
                    if before_hash != after_hash:
                        raise RuntimeError("generator mutated serialized Card input")
                    skeleton = synthetic[[*schema.categorical_cols, schema.target_col]].reset_index(
                        drop=True
                    )
                    if generator.method_name == METHOD_A:
                        current_skeleton = skeleton.copy()
                        skeleton_exact = True
                    else:
                        if current_skeleton is None:
                            raise RuntimeError("A must run before frozen C")
                        skeleton_exact = skeleton.equals(current_skeleton)
                    if not skeleton_exact:
                        raise RuntimeError("frozen C changed the A categorical/target skeleton")

                    _, utility, _ = train_and_evaluate(
                        synthetic, test, schema, "logistic", random_state=split_seed
                    )
                    fidelity = released_card_numeric_fidelity(synthetic, public_card)
                    numeric_diagnostics = (
                        generator.numeric_diagnostics.to_dict()
                        if generator.numeric_diagnostics is not None
                        else {}
                    )
                    actual_fields = set(
                        numeric_diagnostics.get("accessed_moment_fields", tuple())
                    )
                    allowed_fields = MOMENT_FIELD_ALLOWLIST.union(
                        set(schema.categorical_cols + [schema.target_col])
                    )
                    allowlist_respected = actual_fields.issubset(allowed_fields)
                    if not allowlist_respected:
                        raise RuntimeError(
                            f"forbidden Card-field access: {sorted(actual_fields - allowed_fields)}"
                        )
                    component = generator.component_manifest()
                    if component["sidecar_bytes"] != 0:
                        raise RuntimeError("non-zero sidecar release")
                    stable_component = {
                        key: value
                        for key, value in component.items()
                        if key not in {"card_sha256", "schema_sha256"}
                    }
                    component_key = f"{family}/{generator.method_name}"
                    component_specs.setdefault(component_key, stable_component)
                    if component_specs[component_key] != stable_component:
                        raise RuntimeError("component protocol changed across cells")
                    cell_hashes.add(generator.card_hash)
                    rows.append(
                        {
                            "analysis_status": STATUS,
                            "protocol": PROTOCOL,
                            "execution_mode": args.execution_mode,
                            "family": family,
                            "dataset": family_spec["dataset"],
                            "split_seed": int(split_seed),
                            "synthesis_seed_offset": int(offset),
                            "synthesis_seed": synthesis_seed,
                            "method": generator.method_name,
                            "n_train": len(train),
                            "n_test": len(test),
                            "outer_learner_overlap_count": 0,
                            "heldout_used_for_protocol_selection": False,
                            "generator_constructor_parity": constructor_parity,
                            "card_sha256": card_hash,
                            "schema_sha256": schema_hash,
                            "sidecar_bytes": 0,
                            "additional_card_field_count": 0,
                            "card_unchanged_after_generation": before_hash == after_hash,
                            "moment_field_allowlist_respected": allowlist_respected,
                            "categorical_target_exact_vs_A": skeleton_exact,
                            "numeric_assignment_coverage": numeric_diagnostics.get(
                                "assignment_coverage", np.nan
                            ),
                            **{metric: float(utility[metric]) for metric in UTILITY_METRICS},
                            **{metric: float(fidelity[metric]) for metric in FIDELITY_METRICS},
                        }
                    )
                    print(
                        f"[cross-family-C]   {generator.method_name}: "
                        f"{time.perf_counter() - method_started:.2f}s",
                        flush=True,
                    )
                if cell_hashes != {card_hash}:
                    raise RuntimeError("A and N did not consume one identical Card hash")
                parity_rows.append(
                    {
                        "family": family,
                        "dataset": family_spec["dataset"],
                        "split_seed": int(split_seed),
                        "synthesis_seed_offset": int(offset),
                        "synthesis_seed": synthesis_seed,
                        "method_count": len(GENERATOR_CLASSES),
                        "unique_card_hash_count": len(cell_hashes),
                        "card_sha256": card_hash,
                        "schema_sha256": schema_hash,
                        "all_sidecar_bytes": 0,
                        "additional_card_field_count": 0,
                        "outer_learner_overlap_count": 0,
                        "categorical_target_skeleton_exact": True,
                    }
                )
                completed_cells.add(cell_key)
                _write_checkpoint(
                    output_dir,
                    args=args,
                    rows=rows,
                    parity_rows=parity_rows,
                    component_specs=component_specs,
                    frozen_artifacts=frozen_before,
                    status="RUNNING",
                )

    frozen_after = _frozen_artifact_hashes()
    frozen_unchanged = frozen_before == frozen_after
    if not frozen_unchanged:
        raise RuntimeError("a frozen implementation/report artifact changed during the run")

    metrics = pd.DataFrame(rows).sort_values(
        ["family", "method", "synthesis_seed_offset", "split_seed"], kind="mergesort"
    ).reset_index(drop=True)
    parity = pd.DataFrame(parity_rows).sort_values(
        ["family", "synthesis_seed_offset", "split_seed"], kind="mergesort"
    ).reset_index(drop=True)
    natural_key = ["family", "method", "synthesis_seed_offset", "split_seed"]
    expected_cells = len(args.families) * len(args.split_seeds) * len(
        args.synthesis_seed_offsets
    )
    expected_rows = expected_cells * len(GENERATOR_CLASSES)
    if len(metrics) != expected_rows or metrics.duplicated(natural_key).any():
        raise RuntimeError("method result natural-key completeness failed")
    if len(parity) != expected_cells:
        raise RuntimeError("parity result completeness failed")
    numeric_columns = [*UTILITY_METRICS, *FIDELITY_METRICS]
    if not np.isfinite(metrics[numeric_columns].to_numpy(dtype=float)).all():
        raise RuntimeError("non-finite final aggregate metric")

    paired = _paired_deltas(metrics)
    method_aggregate = _method_aggregate(metrics, ["family", "method"])
    method_offset_aggregate = _method_aggregate(
        metrics, ["family", "method", "synthesis_seed_offset"]
    )
    paired_aggregate = _paired_aggregate(paired, ["family"])
    paired_offset_aggregate = _paired_aggregate(
        paired, ["family", "synthesis_seed_offset"]
    )
    gates = evaluate_family_gates(
        metrics,
        paired,
        parity,
        expected_cells_per_family=len(args.split_seeds)
        * len(args.synthesis_seed_offsets),
        frozen_artifacts_unchanged=frozen_unchanged,
    )

    metrics.to_csv(output_dir / "method_metrics.csv", index=False)
    paired.to_csv(output_dir / "paired_deltas.csv", index=False)
    parity.to_csv(output_dir / "information_parity.csv", index=False)
    method_aggregate.to_csv(output_dir / "metrics_by_family_method.csv", index=False)
    method_offset_aggregate.to_csv(
        output_dir / "metrics_by_family_method_offset.csv", index=False
    )
    paired_aggregate.to_csv(output_dir / "paired_by_family.csv", index=False)
    paired_offset_aggregate.to_csv(
        output_dir / "paired_by_family_offset.csv", index=False
    )
    gates.to_csv(output_dir / "gates.csv", index=False)

    family_gate_status = {
        str(family): bool(group["passed"].all())
        for family, group in gates.groupby("family", sort=True)
    }
    manifest = {
        "analysis_status": STATUS,
        "protocol": PROTOCOL,
        "execution_mode": args.execution_mode,
        "formal_full_grid_gate_evaluable": args.execution_mode == "full",
        "smoke_gate_values_are_formal_evidence": False,
        "algorithm_frozen_before_cross_family_evaluation": True,
        "frozen_on_family": "OULAD",
        "frozen_method": "C_stratified_quantiles",
        "confirmation_alias": METHOD_N,
        "no_method_selection": True,
        "no_hyperparameter_sweep": True,
        "pre_result_runner_corrections": PRE_RESULT_RUNNER_CORRECTIONS,
        "heldout_protocol_selection": False,
        "families": list(args.families),
        "split_seeds": list(args.split_seeds),
        "synthesis_seed_offsets": list(args.synthesis_seed_offsets),
        "outer_split": "learner-disjoint",
        "scientific_gate_aggregation": "paired mean over all split seeds and synthesis offsets within each family",
        "scientific_gate_specs": GATE_SPECS,
        "generator_constructor_inputs": [
            "JSON-roundtripped SummaryCard",
            "JSON-roundtripped DatasetSpec",
            "named synthesis seed",
        ],
        "additional_card_fields": [],
        "sidecar": None,
        "raw_train_generator_access": False,
        "heldout_generator_access": False,
        "heldout_role": "final evaluator only",
        "learner_or_synthetic_rows_saved": False,
        "frozen_artifacts": frozen_before,
        "frozen_artifacts_unchanged_during_run": frozen_unchanged,
        "frozen_C_class_source_sha256": _class_source_sha256(
            StratifiedQuantileCardOnlyGenerator
        ),
        "runner_sha256_at_completion": _file_sha256(Path(__file__)),
        "component_protocols_by_family_method": component_specs,
        "moment_field_allowlist": sorted(MOMENT_FIELD_ALLOWLIST),
        "input_files": input_files,
        "result_completeness": {
            "paired_cell_count": int(len(paired)),
            "method_run_count": int(len(metrics)),
            "expected_paired_cell_count": expected_cells,
            "expected_method_run_count": expected_rows,
            "natural_key_duplicate_count": int(metrics.duplicated(natural_key).sum()),
            "rows_by_family_method": {
                f"{family}/{method}": int(count)
                for (family, method), count in metrics.groupby(
                    ["family", "method"], sort=True
                ).size().items()
            },
        },
        "information_parity_audit": {
            "unique_card_hash_count_one_in_every_cell": bool(
                parity["unique_card_hash_count"].eq(1).all()
            ),
            "zero_sidecar_bytes_in_every_cell": bool(
                parity["all_sidecar_bytes"].eq(0).all()
            ),
            "zero_additional_card_fields_in_every_cell": bool(
                parity["additional_card_field_count"].eq(0).all()
            ),
            "zero_outer_learner_overlap_in_every_cell": bool(
                parity["outer_learner_overlap_count"].eq(0).all()
            ),
            "categorical_target_skeleton_exact_in_every_cell": bool(
                parity["categorical_target_skeleton_exact"].all()
            ),
        },
        "family_gate_status": family_gate_status,
        "all_families_pass": bool(all(family_gate_status.values())),
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / "protocol_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(
        output_dir,
        args=args,
        method_aggregate=method_aggregate,
        paired_aggregate=paired_aggregate,
        offset_aggregate=paired_offset_aggregate,
        gates=gates,
    )
    _write_checkpoint(
        output_dir,
        args=args,
        rows=rows,
        parity_rows=parity_rows,
        component_specs=component_specs,
        frozen_artifacts=frozen_before,
        status="COMPLETE",
    )
    print(
        f"[cross-family-C] complete output={output_dir} "
        f"all_families_pass={manifest['all_families_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    run(parse_args())
