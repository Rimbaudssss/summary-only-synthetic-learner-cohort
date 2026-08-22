"""Run the fixed tests-only optimized SUMMIT release-level matrix.

This runner writes aggregate metrics and audits only.  Public generators receive
one JSON-roundtripped SummaryCard, public schema metadata, and a named seed;
learner rows and held-out rows remain evaluator-side.  Each paired cell is an
independent atomic JSON checkpoint so an interrupted run can resume safely.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
RESULTS_ROOT = TESTS / "experimental_results"
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_numeric import (  # noqa: E402
    MOMENT_FIELD_ALLOWLIST,
    canonical_json,
    canonical_sha256,
    json_roundtrip_card,
    json_roundtrip_schema,
)
from experiments.optimized_matrix_metrics import (  # noqa: E402
    evaluate_real_reference,
    evaluate_synthetic_aggregate,
)
from experiments.run_same_card_controlled_ipf import _coerce  # noqa: E402
from experiments.same_card_combined import apply_numeric_arm  # noqa: E402
from experiments.same_card_controlled_ipf import released_count_errors  # noqa: E402
from experiments.same_card_controlled_levels import (  # noqa: E402
    generate_controlled_categorical_skeleton,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


PROTOCOL = "tests-only-optimized-summit-full-matrix-v1"
STATUS = "TESTS_ONLY_FIXED_FULL_MATRIX_NOT_PRODUCTION_RESULTS"
INFORMATION_BOUNDARY = "same_serialized_card_schema_seed_only"
FULL_INSTANCES = (
    "uci_both_early",
    "oulad_week4",
    "oulad_week8",
    "oulad_week12",
    "mooc_harvardx_50k",
)
FULL_LEVELS = ("S1", "S2", "S3", "S4")
FULL_SPLIT_SEEDS = (0, 1, 2, 3, 4)
FULL_SYNTHESIS_OFFSETS = (0, 10_000, 20_000)
METHOD_ROLES = ("A", "N", "BN")
METHOD_NAMES = {
    "A": "A_current_summit",
    "N": "N_frozen_C_stratified_quantiles",
    "BN": "BN_controlled_categorical_plus_frozen_C",
}
INSTANCE_FAMILY = {
    "uci_both_early": "UCI",
    "oulad_week4": "OULAD",
    "oulad_week8": "OULAD",
    "oulad_week12": "OULAD",
    "mooc_harvardx_50k": "MOOC",
}
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
PAIR_METRICS = (
    *UTILITY_METRICS,
    "summary_l1_mean",
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "released_count_residual_max",
)
CELL_KEY = ("instance", "level", "split_seed", "synthesis_seed_offset")
ROLE_KEY = (*CELL_KEY, "method_role")
REAL_KEY = ("instance", "split_seed")

FROZEN_ARTIFACT_PATHS = {
    "runner": Path(__file__).resolve(),
    "level_adaptive_categorical": TESTS / "experiments" / "same_card_controlled_levels.py",
    "controlled_categorical_core": TESTS / "experiments" / "same_card_controlled_ipf.py",
    "numeric_C_implementation": TESTS / "experimental_same_card_numeric.py",
    "numeric_composition": TESTS / "experiments" / "same_card_combined.py",
    "aggregate_evaluator": TESTS / "experiments" / "optimized_matrix_metrics.py",
    "current_SUMMIT": ROOT / "summit_la" / "generation" / "baselines.py",
    "card_builder": ROOT / "summit_la" / "summary" / "card.py",
    "group_split": ROOT / "summit_la" / "data" / "splitting.py",
    "numeric_selection_report": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "REPORT.md",
    "numeric_selection_manifest": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "protocol_manifest.json",
    "categorical_selection_report": TESTS
    / "experimental_results"
    / "same_card_controlled_ipf"
    / "REPORT.md",
    "categorical_selection_record": TESTS
    / "experimental_results"
    / "same_card_controlled_ipf"
    / "report.json",
    "combined_selection_report": TESTS
    / "experimental_results"
    / "same_card_combined_oulad_C_unseen_s5-9_o30k-50k_v2"
    / "REPORT.md",
    "combined_selection_record": TESTS
    / "experimental_results"
    / "same_card_combined_oulad_C_unseen_s5-9_o30k-50k_v2"
    / "report.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--instances", nargs="+", choices=FULL_INSTANCES, default=list(FULL_INSTANCES))
    parser.add_argument("--levels", nargs="+", choices=FULL_LEVELS, default=list(FULL_LEVELS))
    parser.add_argument("--split-seeds", nargs="+", type=int, default=list(FULL_SPLIT_SEEDS))
    parser.add_argument(
        "--synthesis-seed-offsets",
        nargs="+",
        type=int,
        default=list(FULL_SYNTHESIS_OFFSETS),
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--min-cell", type=int, default=10)
    parser.add_argument("--max-cells", type=int, default=200_000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_ROOT / "optimized_summit_full_matrix",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    axes = {
        "instances": tuple(args.instances),
        "levels": tuple(args.levels),
        "split_seeds": tuple(int(value) for value in args.split_seeds),
        "synthesis_seed_offsets": tuple(
            int(value) for value in args.synthesis_seed_offsets
        ),
    }
    for name, values in axes.items():
        if not values or len(values) != len(set(values)):
            raise ValueError(f"{name} must be nonempty and unique")
    if args.execution_mode == "full":
        expected = {
            "instances": FULL_INSTANCES,
            "levels": FULL_LEVELS,
            "split_seeds": FULL_SPLIT_SEEDS,
            "synthesis_seed_offsets": FULL_SYNTHESIS_OFFSETS,
        }
        if axes != expected:
            raise ValueError(f"full axes are frozen: {expected}")
    if not 0.0 < float(args.test_size) < 1.0:
        raise ValueError("test-size must be strictly between zero and one")
    if int(args.min_cell) < 1 or int(args.max_cells) < 1:
        raise ValueError("min-cell and max-cells must be positive")
    output = args.output_dir.resolve()
    try:
        output.relative_to(RESULTS_ROOT.resolve())
    except ValueError as error:
        raise ValueError(f"output-dir must remain below {RESULTS_ROOT}") from error


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_artifacts() -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for name, path in FROZEN_ARTIFACT_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"required frozen artifact missing: {path}")
        records[name] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": _file_sha256(path),
        }
    return records


def _input_files(instances: Sequence[str]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for instance in instances:
        for suffix in ("csv", "meta.json"):
            path = ROOT / "data" / "processed" / f"{instance}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
            result.append(
                {
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": _file_sha256(path),
                }
            )
    return result


def _manifest_payload(args: argparse.Namespace) -> dict[str, Any]:
    cell_count = (
        len(args.instances)
        * len(args.levels)
        * len(args.split_seeds)
        * len(args.synthesis_seed_offsets)
    )
    return {
        "protocol": PROTOCOL,
        "status": STATUS,
        "execution_mode": args.execution_mode,
        "information_boundary": INFORMATION_BOUNDARY,
        "exact_privacy_computed": False,
        "exact_privacy_scope": "explicitly_excluded_from_this_tests_only_matrix",
        "fairness_computed": True,
        "disclosure_diagnostics_computed": True,
        "learner_or_synthetic_rows_saved": False,
        "test_evaluator_only": True,
        "axes": {
            "instances": list(args.instances),
            "summary_levels": list(args.levels),
            "split_seeds": [int(value) for value in args.split_seeds],
            "synthesis_seed_offsets": [
                int(value) for value in args.synthesis_seed_offsets
            ],
            "method_roles": list(METHOD_ROLES),
        },
        "matrix": {
            "paired_cell_count": int(cell_count),
            "method_row_count": int(cell_count * len(METHOD_ROLES)),
            "real_reference_count": int(
                len(args.instances) * len(args.split_seeds)
            ),
        },
        "parameters": {
            "test_size": float(args.test_size),
            "min_cell": int(args.min_cell),
            "max_cells": int(args.max_cells),
            "model": "logistic",
            "numeric_arm": "C_stratified_quantiles_frozen_before_matrix",
        },
        "frozen_artifacts": _frozen_artifacts(),
        "input_files": _input_files(args.instances),
    }


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(_canonical_bytes(payload))
    temporary.replace(path)


def _initialize_output(
    output_dir: Path, manifest: Mapping[str, Any]
) -> tuple[str, bool]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    expected_bytes = _canonical_bytes(manifest)
    expected_hash = hashlib.sha256(expected_bytes).hexdigest()
    existing_entries = [path for path in output_dir.iterdir() if not path.name.endswith(".tmp")]
    if existing_entries:
        if not manifest_path.is_file():
            raise RuntimeError(
                "nonempty output directory has no matching run_manifest.json"
            )
        if manifest_path.read_bytes() != expected_bytes:
            raise RuntimeError("nonempty output directory manifest mismatch")
        resumed = True
    else:
        _atomic_json(manifest_path, manifest)
        resumed = False
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    return expected_hash, resumed


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if pd.isna(value) if not isinstance(value, (list, tuple, dict, set)) else False:
        return None
    return value


def _json_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_scalar(value) for key, value in record.items()}


def _cell_filename(instance: str, level: str, split_seed: int, offset: int) -> str:
    return f"cell__{instance}__{level}__s{split_seed}__o{offset}.json"


def _real_filename(instance: str, split_seed: int) -> str:
    return f"real__{instance}__s{split_seed}.json"


def _load_checkpoints(
    output_dir: Path,
    *,
    manifest_sha256: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    method_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    real_rows: list[dict[str, Any]] = []
    checkpoint_dir = output_dir / "checkpoints"
    for path in sorted(checkpoint_dir.glob("cell__*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != PROTOCOL or payload.get(
            "run_manifest_sha256"
        ) != manifest_sha256:
            raise RuntimeError(f"cell checkpoint manifest mismatch: {path.name}")
        rows = payload.get("method_rows", [])
        audits = payload.get("input_audit_rows", [])
        if len(rows) != 3 or {str(row.get("method_role")) for row in rows} != set(
            METHOD_ROLES
        ):
            raise RuntimeError(f"cell checkpoint is not a complete three-role unit: {path.name}")
        if len(audits) != 1:
            raise RuntimeError(f"cell checkpoint audit cardinality failed: {path.name}")
        keys = {tuple(row.get(key) for key in CELL_KEY) for row in rows}
        keys.add(tuple(audits[0].get(key) for key in CELL_KEY))
        if len(keys) != 1:
            raise RuntimeError(f"cell checkpoint natural key mismatch: {path.name}")
        method_rows.extend(rows)
        audit_rows.extend(audits)
    for path in sorted(checkpoint_dir.glob("real__*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != PROTOCOL or payload.get(
            "run_manifest_sha256"
        ) != manifest_sha256:
            raise RuntimeError(f"real checkpoint manifest mismatch: {path.name}")
        row = payload.get("real_reference")
        if not isinstance(row, dict):
            raise RuntimeError(f"real checkpoint record missing: {path.name}")
        real_rows.append(row)
    method_frame = pd.DataFrame(method_rows)
    audit_frame = pd.DataFrame(audit_rows)
    real_frame = pd.DataFrame(real_rows)
    if len(method_frame) and method_frame.duplicated(list(ROLE_KEY)).any():
        raise RuntimeError("duplicate role natural key across cell checkpoints")
    if len(audit_frame) and audit_frame.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("duplicate cell natural key across checkpoints")
    if len(real_frame) and real_frame.duplicated(list(REAL_KEY)).any():
        raise RuntimeError("duplicate Real natural key across checkpoints")
    if len(method_frame) != 3 * len(audit_frame):
        raise RuntimeError("checkpoint role/cell cardinality mismatch")
    return method_rows, audit_rows, real_rows


def _categorical_signature(frame: pd.DataFrame, schema) -> str:
    columns = list(schema.categorical_cols) + [schema.target_col]
    hashed = pd.util.hash_pandas_object(
        frame[columns].reset_index(drop=True), index=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _coerce_categorical_skeleton(frame: pd.DataFrame, schema) -> pd.DataFrame:
    out = frame.copy()
    for column in schema.categorical_cols:
        out[column] = out[column].astype(str).fillna("__MISSING__")
    out[schema.target_col] = pd.to_numeric(
        out[schema.target_col], errors="raise"
    ).astype(int)
    return out


def _target_table_complete(card: SummaryCard) -> bool:
    target = card.get_table("target")
    counts = pd.to_numeric(target["count"], errors="coerce")
    return bool(
        len(target)
        and np.isfinite(counts).all()
        and np.isclose(float(counts.sum()), float(card.n))
    )


def _base_method_row(
    *,
    instance: str,
    level: str,
    split_seed: int,
    offset: int,
    synthesis_seed: int,
    role: str,
    card_hash: str,
    schema_hash: str,
    card_bytes: int,
    overlap: int,
) -> dict[str, Any]:
    return {
        "analysis_status": STATUS,
        "protocol": PROTOCOL,
        "information_boundary": INFORMATION_BOUNDARY,
        "instance": instance,
        "family": INSTANCE_FAMILY[instance],
        "level": level,
        "split_seed": int(split_seed),
        "synthesis_seed_offset": int(offset),
        "synthesis_seed": int(synthesis_seed),
        "method_role": role,
        "method": METHOD_NAMES[role],
        "card_sha256": card_hash,
        "schema_sha256": schema_hash,
        "card_bytes": int(card_bytes),
        "input_card_artifact_count": 1,
        "extra_card_field_count": 0,
        "sidecar_bytes": 0,
        "card_bytes_unchanged": True,
        "raw_train_received_by_generator": False,
        "heldout_received_by_generator": False,
        "learner_overlap_count": int(overlap),
        "exact_privacy_computed": False,
        "test_evaluator_only": True,
        "learner_or_synthetic_rows_saved": False,
        "numeric_arm_frozen_before_matrix": True,
        "heldout_used_for_method_or_parameter_selection": False,
    }


def _generate_cell(
    *,
    instance: str,
    level: str,
    split_seed: int,
    offset: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    public_card: SummaryCard,
    evaluator_card: SummaryCard,
    public_schema,
    real_metrics: Mapping[str, Any],
    real_y_score: np.ndarray,
    overlap: int,
    max_cells: int,
    cached_controlled_fit: Any,
    controlled_fit_seconds: float,
    offset_count: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    cell_started = time.perf_counter()
    synthesis_seed = int(split_seed) + int(offset)
    source_card_text = canonical_json(public_card.to_dict())
    source_card_bytes = source_card_text.encode("utf-8")
    card_hash = hashlib.sha256(source_card_bytes).hexdigest()
    schema_hash = canonical_sha256(public_schema.to_dict())

    started = time.perf_counter()
    current_card = json_roundtrip_card(public_card)
    before_A = canonical_sha256(current_card.to_dict())
    current = _coerce(
        SummitLAGenerator(current_card, seed=synthesis_seed).generate(n=len(train)),
        public_schema,
    )
    current_seconds = time.perf_counter() - started
    if canonical_sha256(current_card.to_dict()) != before_A or before_A != card_hash:
        raise RuntimeError("current SUMMIT mutated or did not receive the serialized Card")

    started = time.perf_counter()
    controlled_card = json_roundtrip_card(public_card)
    before_B = canonical_sha256(controlled_card.to_dict())
    controlled = generate_controlled_categorical_skeleton(
        controlled_card,
        seed=synthesis_seed,
        n=len(train),
        max_cells=max_cells,
        fit=cached_controlled_fit,
    )
    controlled_sample_seconds = time.perf_counter() - started
    if canonical_sha256(controlled_card.to_dict()) != before_B or before_B != card_hash:
        raise RuntimeError("controlled categorical stage mutated the serialized Card")
    cached_controlled_fit = controlled.fit
    internal_B = controlled.frame.copy()
    internal_B.insert(
        0,
        "synthetic_id",
        [f"SYN_controlled_{synthesis_seed}_{index:07d}" for index in range(len(internal_B))],
    )
    internal_B = _coerce_categorical_skeleton(internal_B, public_schema)

    started = time.perf_counter()
    numeric_N = apply_numeric_arm(
        current,
        json_roundtrip_card(public_card),
        json_roundtrip_schema(public_schema),
        arm_name="C",
        synthesis_seed=synthesis_seed,
    )
    numeric_N_seconds = time.perf_counter() - started
    started = time.perf_counter()
    numeric_BN = apply_numeric_arm(
        internal_B,
        json_roundtrip_card(public_card),
        json_roundtrip_schema(public_schema),
        arm_name="C",
        synthesis_seed=synthesis_seed,
    )
    numeric_BN_seconds = time.perf_counter() - started

    synthetic_by_role = {
        "A": current,
        "N": _coerce(numeric_N.frame, public_schema),
        "BN": _coerce(numeric_BN.frame, public_schema),
    }
    signatures = {
        role: _categorical_signature(frame, public_schema)
        for role, frame in synthetic_by_role.items()
    }
    internal_B_signature = _categorical_signature(internal_B, public_schema)
    if signatures["A"] != signatures["N"]:
        raise RuntimeError("frozen C changed A categorical/target rows")
    if internal_B_signature != signatures["BN"]:
        raise RuntimeError("frozen C changed controlled categorical/target rows")

    numeric_manifests = [numeric_N.manifest, numeric_BN.manifest]
    if any(str(manifest["card_sha256"]) != card_hash for manifest in numeric_manifests):
        raise RuntimeError("numeric arm Card hash parity failed")
    if any(int(manifest["sidecar_bytes"]) != 0 for manifest in numeric_manifests):
        raise RuntimeError("numeric arm received a sidecar")
    if any(int(manifest["extra_card_field_count"]) != 0 for manifest in numeric_manifests):
        raise RuntimeError("numeric arm added a Card field")
    for application in (numeric_N, numeric_BN):
        fields = set(application.numeric_diagnostics.get("accessed_moment_fields", []))
        allowed = MOMENT_FIELD_ALLOWLIST.union(
            set(public_schema.categorical_cols + [public_schema.target_col])
        )
        if not fields.issubset(allowed):
            raise RuntimeError(f"numeric arm accessed forbidden Card fields: {sorted(fields - allowed)}")

    stage_seconds = {
        "A": (current_seconds, 0.0),
        "N": (current_seconds, numeric_N_seconds),
        "BN": (
            controlled_sample_seconds
            + float(controlled_fit_seconds) / max(int(offset_count), 1),
            numeric_BN_seconds,
        ),
    }
    rows: list[dict[str, Any]] = []
    for role in METHOD_ROLES:
        evaluated = evaluate_synthetic_aggregate(
            synthetic_by_role[role],
            train,
            test,
            public_card,
            evaluator_card,
            public_schema,
            split_seed,
            real_metrics,
            real_y_score,
        )
        if isinstance(evaluated, tuple):
            metrics = evaluated[0]
        else:
            metrics = evaluated
        dashboard_rank = float(metrics.get("dashboard_risk_spearman_mean", np.nan))
        dashboard_rank_defined = bool(np.isfinite(dashboard_rank))
        if not dashboard_rank_defined:
            # A constant or single-group dashboard has no defined rank
            # correlation.  Keep the required compact scalar finite while the
            # explicit coverage/flag preserves the undefined semantics.
            metrics["dashboard_risk_spearman_mean"] = 0.0
        metrics["dashboard_risk_spearman_defined"] = dashboard_rank_defined
        metrics["dashboard_rank_undefined_zero_convention"] = (
            not dashboard_rank_defined
        )
        base_seconds, numeric_seconds = stage_seconds[role]
        released_residual = released_count_errors(synthetic_by_role[role], public_card)
        residual_max = (
            float(released_residual["error"].abs().max())
            if len(released_residual)
            else 0.0
        )
        row = _base_method_row(
            instance=instance,
            level=level,
            split_seed=split_seed,
            offset=offset,
            synthesis_seed=synthesis_seed,
            role=role,
            card_hash=card_hash,
            schema_hash=schema_hash,
            card_bytes=len(source_card_bytes),
            overlap=overlap,
        )
        row.update(
            {
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "categorical_signature": signatures[role],
                "internal_B_categorical_signature": (
                    internal_B_signature if role == "BN" else ""
                ),
                "base_generation_seconds": float(base_seconds),
                "numeric_stage_seconds": float(numeric_seconds),
                "logical_total_generation_seconds": float(base_seconds + numeric_seconds),
                "controlled_fit_seconds_unamortized": (
                    float(controlled_fit_seconds) if role == "BN" else 0.0
                ),
                "released_count_residual_max": residual_max,
                **metrics,
            }
        )
        rows.append(row)

    controlled_diagnostics = controlled.diagnostics
    released_names = sorted(public_card.tables)
    numeric_dims = sorted(
        {str(moment.get("group_dims", "")) for moment in public_card.numeric_moments}
    )
    audit = {
        "protocol": PROTOCOL,
        "instance": instance,
        "family": INSTANCE_FAMILY[instance],
        "level": level,
        "split_seed": int(split_seed),
        "synthesis_seed_offset": int(offset),
        "synthesis_seed": synthesis_seed,
        "card_sha256": card_hash,
        "schema_sha256": schema_hash,
        "card_bytes": len(source_card_bytes),
        "unique_arm_card_hash_count": 1,
        "all_extra_card_field_count": 0,
        "all_sidecar_bytes": 0,
        "all_card_bytes_unchanged": True,
        "all_raw_train_received": False,
        "all_heldout_received": False,
        "A_equals_N_categorical_signature": True,
        "B_equals_BN_categorical_signature": True,
        "target_table_complete": _target_table_complete(public_card),
        "released_table_names_json": json.dumps(released_names, separators=(",", ":")),
        "numeric_group_dims_json": json.dumps(numeric_dims, separators=(",", ":")),
        "numeric_non_global_moment_count": int(
            sum(
                str(moment.get("group_dims", "")) != ""
                for moment in public_card.numeric_moments
            )
        ),
        "controlled_used_table_names_json": json.dumps(
            controlled_diagnostics["controlled_used_table_names"],
            separators=(",", ":"),
        ),
        "controlled_fallback_mode": controlled_diagnostics[
            "controlled_fallback_mode"
        ],
        "controlled_empty_table_names_json": json.dumps(
            controlled_diagnostics.get("empty_table_names", []),
            separators=(",", ":"),
        ),
        "controlled_derived_anonymous_table_names_json": json.dumps(
            controlled_diagnostics.get("derived_anonymous_table_names", []),
            separators=(",", ":"),
        ),
        "controlled_ignored_intersection_due_budget_json": json.dumps(
            controlled_diagnostics.get("ignored_intersection_due_budget", []),
            separators=(",", ":"),
        ),
        "controlled_fit_state_count": int(
            controlled_diagnostics.get("controlled_fit_state_count", 0)
        ),
        "controlled_released_count_residual_max_before_numeric": float(
            controlled_diagnostics.get(
                "released_count_residual_max_before_numeric", 0.0
            )
        ),
        "cell_wall_seconds": float(time.perf_counter() - cell_started),
        "learner_or_synthetic_rows_saved": False,
        "test_evaluator_only": True,
        "exact_privacy_computed": False,
    }
    return rows, audit, cached_controlled_fit


def _paired_deltas(methods: pd.DataFrame) -> pd.DataFrame:
    key = list(CELL_KEY)
    base = methods.loc[methods["method_role"].eq("A"), [*key, *PAIR_METRICS]].rename(
        columns={metric: f"A_{metric}" for metric in PAIR_METRICS}
    )
    rows: list[pd.DataFrame] = []
    for role in ("N", "BN"):
        candidate = methods.loc[
            methods["method_role"].eq(role), [*key, *PAIR_METRICS]
        ].rename(columns={metric: f"candidate_{metric}" for metric in PAIR_METRICS})
        paired = candidate.merge(base, on=key, how="inner", validate="one_to_one")
        paired.insert(len(key), "candidate_role", role)
        for metric in PAIR_METRICS:
            paired[f"delta_{metric}"] = (
                paired[f"candidate_{metric}"] - paired[f"A_{metric}"]
            )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def _aggregate(methods: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        column
        for column in (
            *PAIR_METRICS,
            "auroc_chance_adjusted_ratio",
            "auprc_chance_adjusted_ratio",
            "top10_recall_chance_adjusted_ratio",
            "summary_table_coverage_rate",
            "numeric_coverage_rate",
            "dashboard_grouping_coverage_rate",
            "dashboard_rank_coverage_rate",
            "fairness_grouping_coverage_rate",
            "fairness_rank_coverage_rate",
            "rare_combination_exposure_rate",
            "unsupported_combination_rate",
            "logical_total_generation_seconds",
        )
        if column in methods.columns
    ]
    grouped = methods.groupby(
        ["instance", "level", "method_role"], sort=True, dropna=False
    )[numeric].agg(["mean", "std", "min", "max", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _write_report(
    output_dir: Path,
    methods: pd.DataFrame,
    audits: pd.DataFrame,
    reals: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    elapsed_seconds: float,
    resumed: bool,
) -> None:
    utility = (
        paired.groupby(["instance", "level", "candidate_role"], sort=True)[
            [f"delta_{metric}" for metric in UTILITY_METRICS]
        ]
        .mean()
        .reset_index()
    )
    lines = [
        "# Optimized SUMMIT full release-level matrix (tests-only)",
        "",
        f"Status: `{STATUS}`.",
        "",
        f"Completed {len(audits)} paired cells, {len(methods)} A/N/BN aggregate rows, and {len(reals)} offset-independent Real references.",
        f"Wall time: {elapsed_seconds:.1f}s. Resume used: {resumed}.",
        "",
        "Generators received only one JSON-roundtripped Card, public schema metadata, and a named seed. Test rows were evaluator-only; no learner or synthetic rows were saved.",
        "",
        "Fairness and low-cost disclosure diagnostics are included. Exact privacy attacks were explicitly out of scope and were not computed.",
        "",
        "## Mean paired deltas versus current SUMMIT A",
        "",
        utility.to_markdown(index=False),
        "",
        "Positive AUROC/AUPRC/top10 deltas are better; negative ECE deltas are better. The fixed matrix is descriptive and did not select a method or parameter from held-out results.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_final_outputs(
    output_dir: Path,
    method_rows: Sequence[Mapping[str, Any]],
    audit_rows: Sequence[Mapping[str, Any]],
    real_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha256: str,
    frozen_before: Mapping[str, Mapping[str, str]],
    elapsed_seconds: float,
    resumed: bool,
    args: argparse.Namespace,
) -> None:
    methods = pd.DataFrame(method_rows).sort_values(list(ROLE_KEY), kind="mergesort")
    audits = pd.DataFrame(audit_rows).sort_values(list(CELL_KEY), kind="mergesort")
    reals = pd.DataFrame(real_rows).sort_values(list(REAL_KEY), kind="mergesort")
    expected_cells = (
        len(args.instances)
        * len(args.levels)
        * len(args.split_seeds)
        * len(args.synthesis_seed_offsets)
    )
    if len(methods) != expected_cells * 3 or methods.duplicated(list(ROLE_KEY)).any():
        raise RuntimeError("final method natural-key completeness failed")
    if len(audits) != expected_cells or audits.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("final input-audit natural-key completeness failed")
    expected_reals = len(args.instances) * len(args.split_seeds)
    if len(reals) != expected_reals or reals.duplicated(list(REAL_KEY)).any():
        raise RuntimeError("final Real-reference natural-key completeness failed")
    mandatory_finite = [*UTILITY_METRICS, *PAIR_METRICS[4:], "logical_total_generation_seconds"]
    if not np.isfinite(methods[mandatory_finite].to_numpy(dtype=float)).all():
        bad = methods[mandatory_finite].columns[
            ~np.isfinite(methods[mandatory_finite].to_numpy(dtype=float)).all(axis=0)
        ].tolist()
        raise RuntimeError(f"non-finite mandatory method metrics: {bad}")
    if not np.isfinite(reals[list(UTILITY_METRICS)].to_numpy(dtype=float)).all():
        raise RuntimeError("non-finite Real utility metrics")

    paired = _paired_deltas(methods)
    aggregate = _aggregate(methods)
    methods.to_csv(output_dir / "method_metrics.csv", index=False)
    audits.to_csv(output_dir / "input_audit.csv", index=False)
    reals.to_csv(output_dir / "real_reference.csv", index=False)
    paired.to_csv(output_dir / "paired_deltas.csv", index=False)
    aggregate.to_csv(output_dir / "metrics_by_instance_level_role.csv", index=False)
    _write_report(
        output_dir,
        methods,
        audits,
        reals,
        paired,
        elapsed_seconds=elapsed_seconds,
        resumed=resumed,
    )
    frozen_after = _frozen_artifacts()
    if frozen_after != frozen_before:
        raise RuntimeError("a frozen implementation or selection report changed during execution")
    output_hashes = {
        path.name: _file_sha256(path)
        for path in (
            output_dir / "method_metrics.csv",
            output_dir / "input_audit.csv",
            output_dir / "real_reference.csv",
            output_dir / "paired_deltas.csv",
            output_dir / "metrics_by_instance_level_role.csv",
            output_dir / "REPORT.md",
        )
    }
    _atomic_json(
        output_dir / "final_manifest.json",
        {
            "protocol": PROTOCOL,
            "status": "COMPLETE",
            "run_manifest_sha256": manifest_sha256,
            "completed_cell_count": int(len(audits)),
            "completed_method_row_count": int(len(methods)),
            "completed_real_reference_count": int(len(reals)),
            "aggregate_only": True,
            "learner_or_synthetic_rows_saved": False,
            "exact_privacy_computed": False,
            "frozen_artifacts_unchanged": True,
            "output_sha256": output_hashes,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    run_started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    manifest = _manifest_payload(args)
    frozen_before = manifest["frozen_artifacts"]
    manifest_sha256, resumed = _initialize_output(output_dir, manifest)
    method_rows, audit_rows, real_rows = _load_checkpoints(
        output_dir, manifest_sha256=manifest_sha256
    )
    completed_cells = {
        tuple(row[key] for key in CELL_KEY) for row in audit_rows
    }
    completed_reals = {tuple(row[key] for key in REAL_KEY) for row in real_rows}
    total_cells = int(manifest["matrix"]["paired_cell_count"])
    print(
        f"[optimized-matrix] start mode={args.execution_mode} cells={total_cells} "
        f"resume_cells={len(completed_cells)} real={len(completed_reals)}",
        flush=True,
    )

    for instance in args.instances:
        frame, schema = load_processed(
            ROOT / "data" / "processed" / f"{instance}.csv",
            ROOT / "data" / "processed" / f"{instance}.meta.json",
        )
        if not schema.split_group_col:
            raise RuntimeError(f"{instance} has no learner split-group column")
        for split_seed in args.split_seeds:
            split_cells = {
                (instance, level, int(split_seed), int(offset))
                for level in args.levels
                for offset in args.synthesis_seed_offsets
            }
            if split_cells.issubset(completed_cells) and (
                instance,
                int(split_seed),
            ) in completed_reals:
                print(
                    f"[optimized-matrix] {instance} split={split_seed}: checkpoint-resume-all",
                    flush=True,
                )
                continue
            train, test = binary_group_train_test_split(
                frame,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=args.test_size,
                seed=int(split_seed),
                positive_label=schema.positive_label,
            )
            train, test = _coerce(train, schema), _coerce(test, schema)
            overlap = len(
                set(train[schema.split_group_col].astype(str)).intersection(
                    test[schema.split_group_col].astype(str)
                )
            )
            if overlap:
                raise RuntimeError(f"learner-disjoint split failed: {overlap}")

            real_metrics, real_y_score = evaluate_real_reference(
                train, test, schema, int(split_seed)
            )
            real_key = (instance, int(split_seed))
            real_path = output_dir / "checkpoints" / _real_filename(*real_key)
            real_row = {
                "protocol": PROTOCOL,
                "instance": instance,
                "family": INSTANCE_FAMILY[instance],
                "split_seed": int(split_seed),
                "learner_overlap_count": int(overlap),
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "test_positive_rate": float(test[schema.target_col].mean()),
                **real_metrics,
            }
            if real_key not in completed_reals:
                _atomic_json(
                    real_path,
                    {
                        "protocol": PROTOCOL,
                        "run_manifest_sha256": manifest_sha256,
                        "real_reference": _json_record(real_row),
                    },
                )
                real_rows.append(_json_record(real_row))
                completed_reals.add(real_key)
            else:
                previous = next(
                    row for row in real_rows if tuple(row[key] for key in REAL_KEY) == real_key
                )
                for metric in UTILITY_METRICS:
                    if not np.isclose(float(previous[metric]), float(real_metrics[metric])):
                        raise RuntimeError("resumed Real reference is not reproducible")

            public_schema = json_roundtrip_schema(schema)
            schema_hash = canonical_sha256(public_schema.to_dict())
            for level in args.levels:
                pending = [
                    int(offset)
                    for offset in args.synthesis_seed_offsets
                    if (instance, level, int(split_seed), int(offset))
                    not in completed_cells
                ]
                if not pending:
                    continue
                institution_card, _ = build_summary_card(
                    train,
                    schema,
                    level=level,
                    policy=DisclosurePolicy(
                        min_cell=int(args.min_cell),
                        suppress_small_cells=True,
                        coarsen_low_frequency_categories=True,
                    ),
                )
                public_card = json_roundtrip_card(institution_card)
                card_hash = canonical_sha256(public_card.to_dict())
                controlled_fit = None
                fit_seconds = 0.0
                for offset in args.synthesis_seed_offsets:
                    cell_key = (instance, level, int(split_seed), int(offset))
                    if cell_key in completed_cells:
                        previous = next(
                            row
                            for row in audit_rows
                            if tuple(row[key] for key in CELL_KEY) == cell_key
                        )
                        if str(previous["card_sha256"]) != card_hash or str(
                            previous["schema_sha256"]
                        ) != schema_hash:
                            raise RuntimeError("resumed cell Card/schema hash mismatch")
                        continue
                    print(
                        f"[optimized-matrix] cell={len(completed_cells)+1}/{total_cells} "
                        f"{instance} {level} split={split_seed} offset={offset}",
                        flush=True,
                    )
                    rows, audit, controlled_fit = _generate_cell(
                        instance=instance,
                        level=level,
                        split_seed=int(split_seed),
                        offset=int(offset),
                        train=train,
                        test=test,
                        public_card=public_card,
                        evaluator_card=institution_card,
                        public_schema=public_schema,
                        real_metrics=real_metrics,
                        real_y_score=real_y_score,
                        overlap=overlap,
                        max_cells=int(args.max_cells),
                        cached_controlled_fit=controlled_fit,
                        controlled_fit_seconds=fit_seconds,
                        offset_count=len(args.synthesis_seed_offsets),
                    )
                    checkpoint = output_dir / "checkpoints" / _cell_filename(
                        instance, level, int(split_seed), int(offset)
                    )
                    _atomic_json(
                        checkpoint,
                        {
                            "protocol": PROTOCOL,
                            "run_manifest_sha256": manifest_sha256,
                            "method_rows": [_json_record(row) for row in rows],
                            "input_audit_rows": [_json_record(audit)],
                        },
                    )
                    method_rows.extend(_json_record(row) for row in rows)
                    audit_rows.append(_json_record(audit))
                    completed_cells.add(cell_key)
                    print(
                        f"[optimized-matrix] cell={len(completed_cells)}/{total_cells} done "
                        f"wall={audit['cell_wall_seconds']:.2f}s",
                        flush=True,
                    )

    _write_final_outputs(
        output_dir,
        method_rows,
        audit_rows,
        real_rows,
        manifest_sha256=manifest_sha256,
        frozen_before=frozen_before,
        elapsed_seconds=time.perf_counter() - run_started,
        resumed=resumed,
        args=args,
    )
    print(
        f"[optimized-matrix] COMPLETE cells={len(audit_rows)} rows={len(method_rows)} "
        f"real={len(real_rows)} output={output_dir}",
        flush=True,
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
