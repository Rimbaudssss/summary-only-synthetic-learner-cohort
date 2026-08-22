"""Run the fixed fidelity-only MOOC mechanism smoke for tests-only C2.

This is not a downstream model-selection run.  The held-out partition is never
evaluated.  A, frozen C, and C2 receive only one identical JSON-roundtripped S4
Card, JSON-roundtripped schema, and named seed; only aggregate diagnostics are
persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_c2 import (  # noqa: E402
    C2_METHOD,
    CalibratedStratifiedCardOnlyGenerator,
)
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
from summit_la.summary.card import build_summary_card  # noqa: E402


STATUS = "TESTS_ONLY_C2_FIDELITY_MECHANISM_SMOKE_NOT_FORMAL_RESULT"
PROTOCOL = "tests-only-same-card-C2-mooc-mechanism-smoke-v1"
FAMILY = "MOOC"
DATASET = "mooc_harvardx_50k"
SPLIT_SEED = 5
SYNTHESIS_SEED_OFFSET = 30_000
SYNTHESIS_SEED = SPLIT_SEED + SYNTHESIS_SEED_OFFSET
METHOD_A = CurrentSummitCardOnlyGenerator.method_name
METHOD_C = StratifiedQuantileCardOnlyGenerator.method_name
METHOD_C2 = C2_METHOD
FIDELITY_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
)
FROZEN_BINDINGS = {
    "frozen_C_implementation": TESTS / "experimental_same_card_numeric.py",
    "C2_implementation": TESTS / "experimental_same_card_c2.py",
    "C2_smoke_runner": Path(__file__).resolve(),
    "OULAD_C_selection_report": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "REPORT.md",
    "cross_family_C_report": TESTS
    / "experimental_results"
    / "same_card_numeric_cross_family_frozen_c_v2"
    / "REPORT.md",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "same_card_c2_mooc_mechanism_smoke",
    )
    return parser.parse_args()


def _binding_manifest() -> dict[str, dict[str, str]]:
    records = {}
    for name, path in FROZEN_BINDINGS.items():
        if not path.is_file():
            raise FileNotFoundError(f"required binding artifact missing: {path}")
        records[name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _file_sha256(path),
        }
    return records


def _source_sha256(value: Any) -> str:
    return hashlib.sha256(inspect.getsource(value).encode("utf-8")).hexdigest()


def _mechanism_gates(
    metrics: pd.DataFrame,
    c2_diagnostics: dict[str, Any],
    protocol_checks: dict[str, bool],
) -> pd.DataFrame:
    rows = [
        {
            "gate_group": "protocol",
            "gate": name,
            "operator": "==",
            "threshold": 1.0,
            "observed": float(passed),
            "passed": bool(passed),
        }
        for name, passed in protocol_checks.items()
    ]
    by_method = metrics.set_index("method")
    for metric in (
        "numeric_mean_scaled_error",
        "numeric_std_scaled_error",
        "numeric_quantile_scaled_error",
    ):
        observed = float(by_method.loc[METHOD_C2, metric] - by_method.loc[METHOD_C, metric])
        rows.append(
            {
                "gate_group": "released_card_fidelity",
                "gate": f"C2_minus_C_{metric}_noninferior",
                "operator": "<=",
                "threshold": 0.0,
                "observed": observed,
                "passed": observed <= 0.0,
            }
        )
    for metric in ("mean_scaled_error", "std_scaled_error", "quantile_scaled_error"):
        observed = float(
            c2_diagnostics[f"post_{metric}"] - c2_diagnostics[f"pre_{metric}"]
        )
        rows.append(
            {
                "gate_group": "assigned_stratum_fidelity",
                "gate": f"post_minus_pre_{metric}_noninferior",
                "operator": "<=",
                "threshold": 0.0,
                "observed": observed,
                "passed": observed <= 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["gate_group", "gate"], kind="mergesort"
    ).reset_index(drop=True)


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("C2 smoke output directory must be new or empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    bindings_before = _binding_manifest()
    csv_path = ROOT / "data" / "processed" / "mooc_harvardx_50k.csv"
    meta_path = ROOT / "data" / "processed" / "mooc_harvardx_50k.meta.json"
    full, schema = load_processed(csv_path, meta_path)
    train, heldout = binary_group_train_test_split(
        full,
        target_col=schema.target_col,
        group_col=schema.split_group_col,
        test_size=0.30,
        seed=SPLIT_SEED,
        positive_label=schema.positive_label,
    )
    train = _coerce(train, schema)
    heldout = _coerce(heldout, schema)
    overlap = set(train[schema.split_group_col].astype(str)).intersection(
        heldout[schema.split_group_col].astype(str)
    )
    if overlap:
        raise RuntimeError("learner-disjoint split failed")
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
    generators = (
        CurrentSummitCardOnlyGenerator,
        StratifiedQuantileCardOnlyGenerator,
        CalibratedStratifiedCardOnlyGenerator,
    )
    rows = []
    components = {}
    cell_hashes = set()
    synthetic_by_method: dict[str, pd.DataFrame] = {}
    c2_diagnostics: dict[str, Any] | None = None
    c2_feature_diagnostics: tuple[dict[str, Any], ...] = tuple()
    accessed_fields: dict[str, list[str]] = {}

    for generator_class in generators:
        if not generator_constructor_has_only_parity_inputs(generator_class):
            raise RuntimeError("generator constructor information parity failed")
        generator = generator_class(
            json_roundtrip_card(public_card),
            json_roundtrip_schema(public_schema),
            SYNTHESIS_SEED,
        )
        before_hash = canonical_sha256(generator.card.to_dict())
        synthetic = _coerce(generator.generate(n=len(train)), schema)
        after_hash = canonical_sha256(generator.card.to_dict())
        if before_hash != after_hash:
            raise RuntimeError("generator mutated Card")
        fidelity = released_card_numeric_fidelity(synthetic, public_card)
        diagnostics = (
            generator.numeric_diagnostics.to_dict()
            if generator.numeric_diagnostics is not None
            else {}
        )
        fields = sorted(set(diagnostics.get("accessed_moment_fields", tuple())))
        allowed = MOMENT_FIELD_ALLOWLIST.union(
            set(schema.categorical_cols + [schema.target_col])
        )
        if not set(fields).issubset(allowed):
            raise RuntimeError("generator accessed a non-allowlisted Card field")
        component = generator.component_manifest()
        if component["sidecar_bytes"] != 0:
            raise RuntimeError("non-zero sidecar")
        components[generator.method_name] = {
            key: value
            for key, value in component.items()
            if key not in {"card_sha256", "schema_sha256"}
        }
        accessed_fields[generator.method_name] = fields
        cell_hashes.add(generator.card_hash)
        synthetic_by_method[generator.method_name] = synthetic
        rows.append(
            {
                "analysis_status": STATUS,
                "protocol": PROTOCOL,
                "family": FAMILY,
                "dataset": DATASET,
                "split_seed": SPLIT_SEED,
                "synthesis_seed_offset": SYNTHESIS_SEED_OFFSET,
                "synthesis_seed": SYNTHESIS_SEED,
                "method": generator.method_name,
                "card_sha256": card_hash,
                "schema_sha256": schema_hash,
                "sidecar_bytes": 0,
                "additional_card_field_count": 0,
                "heldout_rows_used": False,
                "utility_metrics_evaluated": False,
                "card_unchanged_after_generation": True,
                **{metric: float(fidelity[metric]) for metric in FIDELITY_METRICS},
            }
        )
        if generator.method_name == METHOD_C2:
            if generator.calibration_diagnostics is None:
                raise RuntimeError("C2 calibration diagnostics missing")
            c2_diagnostics = generator.calibration_diagnostics.to_dict()
            c2_feature_diagnostics = generator.calibration_feature_diagnostics

    if cell_hashes != {card_hash} or c2_diagnostics is None:
        raise RuntimeError("same-Card input parity failed")
    skeleton_columns = [*schema.categorical_cols, schema.target_col]
    skeleton_exact = all(
        synthetic_by_method[method][skeleton_columns].equals(
            synthetic_by_method[METHOD_A][skeleton_columns]
        )
        for method in (METHOD_C, METHOD_C2)
    )
    missing_mask_exact = synthetic_by_method[METHOD_C][schema.numeric_cols].isna().equals(
        synthetic_by_method[METHOD_C2][schema.numeric_cols].isna()
    )
    bindings_after = _binding_manifest()
    bindings_unchanged = bindings_before == bindings_after
    protocol_checks = {
        "one_identical_card_hash": len(cell_hashes) == 1,
        "zero_sidecar": all(row["sidecar_bytes"] == 0 for row in rows),
        "zero_additional_card_fields": all(
            row["additional_card_field_count"] == 0 for row in rows
        ),
        "learner_disjoint": not overlap,
        "heldout_not_used": all(not row["heldout_rows_used"] for row in rows),
        "utility_not_evaluated": all(
            not row["utility_metrics_evaluated"] for row in rows
        ),
        "categorical_target_skeleton_exact": skeleton_exact,
        "C_to_C2_missing_mask_exact": missing_mask_exact,
        "C2_rank_preserved": c2_diagnostics["rank_violation_count"] == 0,
        "C2_bounds_valid": c2_diagnostics["bound_violation_count"] == 0,
        "C2_count_values_integer": c2_diagnostics["noninteger_count"] == 0,
        "binding_hashes_unchanged": bindings_unchanged,
    }
    metrics = pd.DataFrame(rows).sort_values("method", kind="mergesort")
    gates = _mechanism_gates(metrics, c2_diagnostics, protocol_checks)
    mechanism_repaired = bool(gates["passed"].all())
    feature_diagnostics = pd.DataFrame(c2_feature_diagnostics).sort_values(
        "feature", kind="mergesort"
    )
    c2_diagnostics_frame = pd.DataFrame([c2_diagnostics])

    metrics.to_csv(output_dir / "method_fidelity.csv", index=False)
    feature_diagnostics.to_csv(
        output_dir / "assigned_diagnostics_by_feature.csv", index=False
    )
    c2_diagnostics_frame.to_csv(
        output_dir / "assigned_diagnostics_overall.csv", index=False
    )
    gates.to_csv(output_dir / "mechanism_gates.csv", index=False)
    manifest = {
        "analysis_status": STATUS,
        "protocol": PROTOCOL,
        "development_smoke_only": True,
        "formal_unseen_gate_started": False,
        "method_selection_performed": False,
        "hyperparameter_search_performed": False,
        "utility_metrics_evaluated": False,
        "calibration_objective": "released assigned-stratum mean/std fidelity and semantic invariants only",
        "fixed_cell": {
            "family": FAMILY,
            "dataset": DATASET,
            "split_seed": SPLIT_SEED,
            "synthesis_seed_offset": SYNTHESIS_SEED_OFFSET,
            "synthesis_seed": SYNTHESIS_SEED,
        },
        "outer_split": "learner-disjoint",
        "outer_learner_overlap_count": 0,
        "heldout_role": "not evaluated in mechanism smoke",
        "generator_constructor_inputs": [
            "JSON-roundtripped SummaryCard",
            "JSON-roundtripped DatasetSpec",
            "named synthesis seed",
        ],
        "additional_card_fields": [],
        "sidecar": None,
        "learner_or_synthetic_rows_saved": False,
        "bindings": bindings_before,
        "bindings_unchanged_during_run": bindings_unchanged,
        "C2_class_source_sha256": _source_sha256(
            CalibratedStratifiedCardOnlyGenerator
        ),
        "components": components,
        "actual_accessed_fields_by_method": accessed_fields,
        "moment_field_allowlist": sorted(MOMENT_FIELD_ALLOWLIST),
        "protocol_checks": protocol_checks,
        "mechanism_gate_definition": (
            "all protocol invariants; C2<=C for released mean/std/quantile error; "
            "post<=pre for assigned-stratum mean/std/quantile error"
        ),
        "mechanism_repaired": mechanism_repaired,
        "failed_gates": gates.loc[~gates["passed"], "gate"].tolist(),
        "input_files": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _file_sha256(path),
            }
            for path in (csv_path, meta_path)
        ],
        "result_files_are_aggregate_only": True,
    }
    (output_dir / "protocol_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fidelity_display = metrics[
        ["method", *FIDELITY_METRICS]
    ].round(6).to_string(index=False)
    diagnostic_display = c2_diagnostics_frame.round(6).to_string(index=False)
    gate_display = gates.round(6).to_string(index=False)
    lines = [
        "# Same-Card C2 MOOC mechanism smoke",
        "",
        f"Status: `{STATUS}`. This run does not evaluate utility or use held-out rows.",
        "",
        "C2 was defined before this smoke using only the already released assigned-stratum mean/std and deterministic semantic invariants. It adds no Card field, sidecar, parameter search, or RNG.",
        "",
        "## Released-Card fidelity",
        "",
        "```text",
        fidelity_display,
        "```",
        "",
        "## Assigned-stratum calibration diagnostics",
        "",
        "```text",
        diagnostic_display,
        "```",
        "",
        "## Predeclared mechanism gates",
        "",
        "```text",
        gate_display,
        "```",
        "",
        f"Mechanism repaired: `{'PASS' if mechanism_repaired else 'FAIL'}`.",
        "",
        "A FAIL is retained as a mechanism diagnosis and does not trigger calibration tuning or an unseen full run.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"[C2-smoke] complete output={output_dir} mechanism_repaired={mechanism_repaired}",
        flush=True,
    )


if __name__ == "__main__":
    run(parse_args())
