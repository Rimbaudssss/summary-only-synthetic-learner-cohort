"""Run the frozen tests-only C versus C2 full release-level matrix.

The institution-side step builds one SummaryCard from the learner-disjoint
training partition.  Both public methods receive only an identical
JSON-roundtripped Card, JSON-roundtripped public schema, and a named seed.  C2
is applied directly to C's internal synthetic frame so its categorical/target
skeleton and elementwise numeric missing mask are exactly paired.  Held-out
rows are passed only to the downstream evaluator.  Only aggregate metrics,
hashes, and diagnostics are persisted; each cell is an atomic resume-safe
checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
RESULTS_ROOT = TESTS / "experimental_results"
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_c2 import (  # noqa: E402
    C2_METHOD,
    AssignedMomentCalibrator,
    CalibratedStratifiedCardOnlyGenerator,
)
from experimental_same_card_numeric import (  # noqa: E402
    MOMENT_FIELD_ALLOWLIST,
    ExistingMomentNumericSampler,
    StratifiedQuantileCardOnlyGenerator,
    canonical_json,
    canonical_sha256,
    generator_constructor_has_only_parity_inputs,
    json_roundtrip_card,
    json_roundtrip_schema,
)
from experiments.run_same_card_controlled_ipf import _coerce  # noqa: E402
from run_same_card_numeric_experiment import (  # noqa: E402
    released_card_numeric_fidelity,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


PROTOCOL = "tests-only-same-card-C2-full-matrix-v1"
STATUS = "TESTS_ONLY_FIXED_C2_FULL_MATRIX_NOT_PRODUCTION_RESULTS"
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
METHOD_ROLES = ("C", "C2")
METHOD_NAMES = {
    "C": StratifiedQuantileCardOnlyGenerator.method_name,
    "C2": C2_METHOD,
}
INSTANCE_FAMILY = {
    "uci_both_early": "UCI",
    "oulad_week4": "OULAD",
    "oulad_week8": "OULAD",
    "oulad_week12": "OULAD",
    "mooc_harvardx_50k": "MOOC",
}
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
NUMERIC_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
)
PAIR_METRICS = (*UTILITY_METRICS, *NUMERIC_METRICS)
CELL_KEY = ("instance", "level", "split_seed", "synthesis_seed_offset")
ROLE_KEY = (*CELL_KEY, "method_role")

FROZEN_ARTIFACT_PATHS = {
    "runner": Path(__file__).resolve(),
    "frozen_C_implementation": TESTS / "experimental_same_card_numeric.py",
    "frozen_C2_implementation": TESTS / "experimental_same_card_c2.py",
    "released_numeric_evaluator": TESTS / "run_same_card_numeric_experiment.py",
    "utility_evaluator": ROOT / "summit_la" / "evaluation" / "modeling.py",
    "card_builder": ROOT / "summit_la" / "summary" / "card.py",
    "group_split": ROOT / "summit_la" / "data" / "splitting.py",
    "C_OULAD_selection_report": TESTS
    / "experimental_results"
    / "same_card_numeric_oulad"
    / "REPORT.md",
    "C_cross_family_report": TESTS
    / "experimental_results"
    / "same_card_numeric_cross_family_frozen_c_v2"
    / "REPORT.md",
    "C2_mechanism_smoke_report": TESTS
    / "experimental_results"
    / "same_card_c2_mooc_mechanism_smoke"
    / "REPORT.md",
    "C2_mechanism_smoke_manifest": TESTS
    / "experimental_results"
    / "same_card_c2_mooc_mechanism_smoke"
    / "protocol_manifest.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-mode", choices=("full", "smoke"), default="full")
    parser.add_argument(
        "--instances", nargs="+", choices=FULL_INSTANCES, default=list(FULL_INSTANCES)
    )
    parser.add_argument(
        "--levels", nargs="+", choices=FULL_LEVELS, default=list(FULL_LEVELS)
    )
    parser.add_argument("--split-seeds", nargs="+", type=int, default=list(FULL_SPLIT_SEEDS))
    parser.add_argument(
        "--synthesis-seed-offsets",
        nargs="+",
        type=int,
        default=list(FULL_SYNTHESIS_OFFSETS),
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--min-cell", type=int, default=10)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_ROOT / "same_card_c2_full_matrix",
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
    if int(args.min_cell) < 1:
        raise ValueError("min-cell must be positive")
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
    rows: list[dict[str, str]] = []
    for instance in instances:
        for suffix in ("csv", "meta.json"):
            path = ROOT / "data" / "processed" / f"{instance}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
            rows.append(
                {
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": _file_sha256(path),
                }
            )
    return rows


def _manifest_payload(args: argparse.Namespace) -> dict[str, Any]:
    cells = (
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
        "method_frozen_before_matrix": True,
        "heldout_used_for_method_or_parameter_selection": False,
        "exact_privacy_computed": False,
        "exact_privacy_scope": "explicitly_excluded_from_this_tests_only_matrix",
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
            "paired_cell_count": int(cells),
            "method_row_count": int(cells * len(METHOD_ROLES)),
            "real_reference_count": 0,
            "canonical_public_card_artifact_count": int(
                len(args.instances) * len(args.levels) * len(args.split_seeds)
            ),
            "canonical_public_schema_artifact_count": int(len(args.instances)),
        },
        "parameters": {
            "test_size": float(args.test_size),
            "min_cell": int(args.min_cell),
            "model": "logistic",
            "C": METHOD_NAMES["C"],
            "C2": METHOD_NAMES["C2"],
            "C2_seed_namespace_offset": 101,
            "C2_objective": "released assigned-stratum numeric moment fidelity only",
        },
        "optimization_note": (
            "C is generated once per cell; the frozen AssignedMomentCalibrator is "
            "then applied to that internal C frame. This is algebraically the same "
            "C2 pipeline and avoids regenerating C."
        ),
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


def _persist_canonical_public_artifact(path: Path, payload: Mapping[str, Any]) -> None:
    """Write once, or prove a resume artifact is byte-identical."""

    expected = _canonical_bytes(payload)
    if path.exists():
        if not path.is_file() or path.read_bytes() != expected:
            raise RuntimeError(f"canonical public artifact mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(expected)
    temporary.replace(path)


def _initialize_output(
    output_dir: Path, manifest: Mapping[str, Any]
) -> tuple[str, bool]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    expected_bytes = _canonical_bytes(manifest)
    expected_hash = hashlib.sha256(expected_bytes).hexdigest()
    entries = [path for path in output_dir.iterdir() if not path.name.endswith(".tmp")]
    if entries:
        if not manifest_path.is_file():
            raise RuntimeError("nonempty output directory has no run_manifest.json")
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
    if not isinstance(value, (list, tuple, dict, set)) and pd.isna(value):
        return None
    return value


def _json_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _json_scalar(value) for key, value in record.items()}


def _cell_filename(instance: str, level: str, split_seed: int, offset: int) -> str:
    return f"cell__{instance}__{level}__s{split_seed}__o{offset}.json"


def _load_checkpoints(
    output_dir: Path, *, manifest_sha256: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    methods: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    for path in sorted((output_dir / "checkpoints").glob("cell__*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != PROTOCOL or payload.get(
            "run_manifest_sha256"
        ) != manifest_sha256:
            raise RuntimeError(f"checkpoint manifest mismatch: {path.name}")
        cell_methods = payload.get("method_rows", [])
        cell_audits = payload.get("input_audit_rows", [])
        cell_diagnostics = payload.get("calibration_diagnostics_rows", [])
        if len(cell_methods) != 2 or {
            str(row.get("method_role")) for row in cell_methods
        } != set(METHOD_ROLES):
            raise RuntimeError(f"checkpoint is not a complete C/C2 pair: {path.name}")
        if len(cell_audits) != 1 or len(cell_diagnostics) != 1:
            raise RuntimeError(f"checkpoint diagnostic cardinality failed: {path.name}")
        keys = {tuple(row.get(key) for key in CELL_KEY) for row in cell_methods}
        keys.add(tuple(cell_audits[0].get(key) for key in CELL_KEY))
        keys.add(tuple(cell_diagnostics[0].get(key) for key in CELL_KEY))
        if len(keys) != 1:
            raise RuntimeError(f"checkpoint natural key mismatch: {path.name}")
        methods.extend(cell_methods)
        audits.extend(cell_audits)
        diagnostics.extend(cell_diagnostics)
    method_frame = pd.DataFrame(methods)
    audit_frame = pd.DataFrame(audits)
    diagnostic_frame = pd.DataFrame(diagnostics)
    if len(method_frame) and method_frame.duplicated(list(ROLE_KEY)).any():
        raise RuntimeError("duplicate method natural key across checkpoints")
    if len(audit_frame) and audit_frame.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("duplicate audit natural key across checkpoints")
    if len(diagnostic_frame) and diagnostic_frame.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("duplicate diagnostic natural key across checkpoints")
    if len(method_frame) != 2 * len(audit_frame) or len(audits) != len(diagnostics):
        raise RuntimeError("checkpoint C/C2/audit/diagnostic cardinality mismatch")
    return methods, audits, diagnostics


def _categorical_signature(frame: pd.DataFrame, schema) -> str:
    columns = list(schema.categorical_cols) + [schema.target_col]
    hashed = pd.util.hash_pandas_object(
        frame[columns].reset_index(drop=True), index=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _missing_mask_signature(frame: pd.DataFrame, schema) -> str:
    mask = frame[list(schema.numeric_cols)].isna().to_numpy(dtype=np.uint8)
    header = canonical_json(
        {
            "columns": list(schema.numeric_cols),
            "shape": [int(value) for value in mask.shape],
            "bitorder": "little",
            "row_major": True,
        }
    ).encode("utf-8")
    packed = np.packbits(mask.reshape(-1), bitorder="little").tobytes()
    return hashlib.sha256(header + b"\x00" + packed).hexdigest()


def _nonfinite_nonmissing_numeric_count(frame: pd.DataFrame, schema) -> int:
    values = frame[list(schema.numeric_cols)].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    return int(np.sum(~np.isnan(values) & ~np.isfinite(values)))


def _actual_assigned_group_dims(
    sampler: ExistingMomentNumericSampler, frame: pd.DataFrame, schema
) -> list[str]:
    dims: set[str] = set()
    for feature in schema.numeric_cols:
        assignments = sampler._assignments(frame, feature)
        for key, positions in assignments.items():
            if len(positions):
                dims.add("|".join(sampler.records[key].dims))
    return sorted(dims, key=lambda value: (len(value.split("|")) if value else 0, value))


def _target_table_complete(card: SummaryCard) -> bool:
    target = card.get_table("target")
    counts = pd.to_numeric(target["count"], errors="coerce")
    return bool(
        len(target)
        and np.isfinite(counts).all()
        and np.isclose(float(counts.sum()), float(card.n))
    )


def _utility_metrics(synthetic: pd.DataFrame, test: pd.DataFrame, schema, seed: int):
    _, metrics, _ = train_and_evaluate(
        synthetic,
        test,
        schema,
        model_name="logistic",
        random_state=int(seed),
    )
    result = {metric: float(metrics[metric]) for metric in UTILITY_METRICS}
    if not np.isfinite(np.asarray(list(result.values()), dtype=float)).all():
        raise RuntimeError(f"non-finite utility metric: {result}")
    return result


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
    schema_bytes: int,
    categorical_signature: str,
    missing_mask_signature: str,
    nonfinite_nonmissing_numeric_count: int,
    overlap: int,
    card_artifact_relpath: str,
    schema_artifact_relpath: str,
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
        "offset": int(offset),
        "synthesis_seed": int(synthesis_seed),
        "method_role": role,
        "method": METHOD_NAMES[role],
        "card_sha256": card_hash,
        "card_bytes": int(card_bytes),
        "schema_sha256": schema_hash,
        "schema_bytes": int(schema_bytes),
        "categorical_signature": categorical_signature,
        "categorical_y_ordered_digest": categorical_signature,
        "numeric_missing_mask_signature": missing_mask_signature,
        "numeric_missing_mask_bitpacked_digest": missing_mask_signature,
        "nonfinite_nonmissing_numeric_count": int(
            nonfinite_nonmissing_numeric_count
        ),
        "card_artifact_relpath": card_artifact_relpath,
        "schema_artifact_relpath": schema_artifact_relpath,
        "input_card_artifact_count": 1,
        "extra_card_field_count": 0,
        "sidecar_bytes": 0,
        "card_bytes_unchanged": True,
        "raw_train_received": False,
        "heldout_received": False,
        "learner_group_overlap": int(overlap),
        "exact_privacy_computed": False,
        "test_evaluator_only": True,
        "learner_or_synthetic_rows_saved": False,
        "method_frozen_before_matrix": True,
        "heldout_used_for_method_or_parameter_selection": False,
    }


def _generate_cell(
    *,
    instance: str,
    level: str,
    split_seed: int,
    offset: int,
    train_n: int,
    test: pd.DataFrame,
    public_card: SummaryCard,
    public_schema,
    overlap: int,
    card_artifact_relpath: str,
    schema_artifact_relpath: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    cell_started = time.perf_counter()
    synthesis_seed = int(split_seed) + int(offset)
    source_card_bytes = canonical_json(public_card.to_dict()).encode("utf-8")
    source_schema_bytes = canonical_json(public_schema.to_dict()).encode("utf-8")
    card_hash = hashlib.sha256(source_card_bytes).hexdigest()
    schema_hash = hashlib.sha256(source_schema_bytes).hexdigest()

    c_card = json_roundtrip_card(public_card)
    c_schema = json_roundtrip_schema(public_schema)
    before_c_hash = canonical_sha256(c_card.to_dict())
    c_started = time.perf_counter()
    c_generator = StratifiedQuantileCardOnlyGenerator(c_card, c_schema, synthesis_seed)
    c_frame = _coerce(c_generator.generate(n=int(train_n)), c_schema).reset_index(drop=True)
    c_seconds = time.perf_counter() - c_started
    c_manifest = c_generator.component_manifest()
    if before_c_hash != card_hash or canonical_sha256(c_card.to_dict()) != card_hash:
        raise RuntimeError("C did not receive or preserve the serialized Card")
    if str(c_manifest.get("card_sha256")) != card_hash:
        raise RuntimeError("C component manifest Card hash mismatch")

    c2_card = json_roundtrip_card(public_card)
    c2_schema = json_roundtrip_schema(public_schema)
    before_c2_hash = canonical_sha256(c2_card.to_dict())
    c2_started = time.perf_counter()
    calibrator = AssignedMomentCalibrator(c2_card, c2_schema, synthesis_seed + 101)
    c2_frame = _coerce(calibrator.calibrate(c_frame.copy()), c2_schema).reset_index(
        drop=True
    )
    c2_seconds = time.perf_counter() - c2_started
    if calibrator.diagnostics is None:
        raise RuntimeError("C2 calibration diagnostics missing")
    c2_diagnostics = calibrator.diagnostics.to_dict()
    c2_manifest = CalibratedStratifiedCardOnlyGenerator(
        json_roundtrip_card(public_card),
        json_roundtrip_schema(public_schema),
        synthesis_seed,
    ).component_manifest()
    if before_c2_hash != card_hash or canonical_sha256(c2_card.to_dict()) != card_hash:
        raise RuntimeError("C2 did not receive or preserve the serialized Card")
    if canonical_sha256(calibrator.sampler.card.to_dict()) != card_hash:
        raise RuntimeError("C2 internal sampler Card hash mismatch")
    if str(c2_manifest.get("card_sha256")) != card_hash:
        raise RuntimeError("C2 component manifest Card hash mismatch")

    for manifest in (c_manifest, c2_manifest):
        if int(manifest.get("sidecar_bytes", -1)) != 0:
            raise RuntimeError("a numeric method received a sidecar")
    if c2_manifest.get("additional_card_fields"):
        raise RuntimeError("C2 declared an additional Card field")

    if c_generator.numeric_diagnostics is None:
        raise RuntimeError("C numeric diagnostics missing")
    c_accessed = set(c_generator.numeric_diagnostics.accessed_moment_fields)
    c2_accessed = set(c2_diagnostics["accessed_moment_fields"])
    allowed = MOMENT_FIELD_ALLOWLIST.union(
        set(public_schema.categorical_cols + [public_schema.target_col])
    )
    if not c_accessed.issubset(allowed) or not c2_accessed.issubset(allowed):
        forbidden = sorted((c_accessed | c2_accessed) - allowed)
        raise RuntimeError(f"numeric method accessed forbidden fields: {forbidden}")

    categorical_c = _categorical_signature(c_frame, public_schema)
    categorical_c2 = _categorical_signature(c2_frame, public_schema)
    missing_c = _missing_mask_signature(c_frame, public_schema)
    missing_c2 = _missing_mask_signature(c2_frame, public_schema)
    if categorical_c != categorical_c2:
        raise RuntimeError("C2 changed the categorical/target skeleton")
    if missing_c != missing_c2 or not bool(c2_diagnostics["missing_mask_preserved"]):
        raise RuntimeError("C2 changed the elementwise numeric missing mask")
    for field in ("rank_violation_count", "bound_violation_count", "noninteger_count"):
        if int(c2_diagnostics[field]) != 0:
            raise RuntimeError(f"C2 invariant failed: {field}={c2_diagnostics[field]}")
    nonfinite = {
        "C": _nonfinite_nonmissing_numeric_count(c_frame, public_schema),
        "C2": _nonfinite_nonmissing_numeric_count(c2_frame, public_schema),
    }
    if any(nonfinite.values()):
        raise RuntimeError(f"nonfinite nonmissing numeric value: {nonfinite}")
    assigned_group_dims = _actual_assigned_group_dims(
        calibrator.sampler, c_frame, public_schema
    )
    if level != "S4" and any(assigned_group_dims):
        raise RuntimeError(
            f"{level} numeric sampler accessed conditional group dims: {assigned_group_dims}"
        )

    frames = {"C": c_frame, "C2": c2_frame}
    signatures = {
        "C": (categorical_c, missing_c),
        "C2": (categorical_c2, missing_c2),
    }
    generation_seconds = {"C": c_seconds, "C2": c_seconds}
    calibration_seconds = {"C": 0.0, "C2": c2_seconds}
    evaluation_seconds: dict[str, float] = {}
    metrics_by_role: dict[str, dict[str, Any]] = {}
    for role in METHOD_ROLES:
        evaluation_started = time.perf_counter()
        utility = _utility_metrics(frames[role], test, public_schema, split_seed)
        numeric = released_card_numeric_fidelity(frames[role], public_card)
        evaluation_seconds[role] = time.perf_counter() - evaluation_started
        mandatory_numeric = np.asarray(
            [float(numeric[metric]) for metric in NUMERIC_METRICS], dtype=float
        )
        if not np.isfinite(mandatory_numeric).all():
            raise RuntimeError(f"non-finite released numeric fidelity for {role}")
        metrics_by_role[role] = {**utility, **numeric}

    cell_seconds = time.perf_counter() - cell_started
    rows: list[dict[str, Any]] = []
    for role in METHOD_ROLES:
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
            schema_bytes=len(source_schema_bytes),
            categorical_signature=signatures[role][0],
            missing_mask_signature=signatures[role][1],
            nonfinite_nonmissing_numeric_count=nonfinite[role],
            overlap=overlap,
            card_artifact_relpath=card_artifact_relpath,
            schema_artifact_relpath=schema_artifact_relpath,
        )
        row.update(
            {
                "n_rows": int(len(frames[role])),
                "n_train": int(train_n),
                "n_test": int(len(test)),
                "test_positive_rate": float(test[public_schema.target_col].mean()),
                "base_C_generation_seconds": float(generation_seconds[role]),
                "C2_calibration_seconds": float(calibration_seconds[role]),
                "evaluation_seconds": float(evaluation_seconds[role]),
                "cell_wall_seconds": float(cell_seconds),
                **metrics_by_role[role],
            }
        )
        rows.append(row)

    released_names = sorted(public_card.tables)
    numeric_dims = sorted(
        {str(moment.get("group_dims", "")) for moment in public_card.numeric_moments}
    )
    non_global_moments = int(
        sum(
            str(moment.get("group_dims", "")) not in ("", "GLOBAL_CORRELATION")
            for moment in public_card.numeric_moments
        )
    )
    level_scope_pass = bool(level == "S4" or non_global_moments == 0)
    if not level_scope_pass:
        raise RuntimeError(f"{level} Card leaked conditional numeric moments")
    audit = {
        "protocol": PROTOCOL,
        "information_boundary": INFORMATION_BOUNDARY,
        "instance": instance,
        "family": INSTANCE_FAMILY[instance],
        "level": level,
        "split_seed": int(split_seed),
        "synthesis_seed_offset": int(offset),
        "offset": int(offset),
        "synthesis_seed": int(synthesis_seed),
        "card_sha256": card_hash,
        "card_bytes": len(source_card_bytes),
        "schema_sha256": schema_hash,
        "schema_bytes": len(source_schema_bytes),
        "card_artifact_relpath": card_artifact_relpath,
        "schema_artifact_relpath": schema_artifact_relpath,
        "card_artifact_sha256": card_hash,
        "schema_artifact_sha256": schema_hash,
        "unique_arm_card_hash_count": 1,
        "extra_card_field_count": 0,
        "sidecar_bytes": 0,
        "card_bytes_unchanged": True,
        "raw_train_received": False,
        "heldout_received": False,
        "learner_group_overlap": int(overlap),
        "C_equals_C2_categorical_signature": categorical_c == categorical_c2,
        "C_equals_C2_missing_mask_signature": missing_c == missing_c2,
        "C_categorical_signature": categorical_c,
        "C2_categorical_signature": categorical_c2,
        "C_missing_mask_signature": missing_c,
        "C2_missing_mask_signature": missing_c2,
        "C_categorical_y_ordered_digest": categorical_c,
        "C2_categorical_y_ordered_digest": categorical_c2,
        "C_missing_mask_bitpacked_digest": missing_c,
        "C2_missing_mask_bitpacked_digest": missing_c2,
        "C_nonfinite_nonmissing_numeric_count": nonfinite["C"],
        "C2_nonfinite_nonmissing_numeric_count": nonfinite["C2"],
        "target_table_complete": _target_table_complete(public_card),
        "released_table_names_json": json.dumps(released_names, separators=(",", ":")),
        "numeric_group_dims_json": json.dumps(numeric_dims, separators=(",", ":")),
        "numeric_non_global_moment_count": non_global_moments,
        "level_numeric_scope_pass": level_scope_pass,
        "S1_S3_no_conditional_numeric_pass": bool(
            level == "S4" or non_global_moments == 0
        ),
        "C_accessed_moment_fields_json": json.dumps(
            sorted(c_accessed), separators=(",", ":")
        ),
        "C2_accessed_moment_fields_json": json.dumps(
            sorted(c2_accessed), separators=(",", ":")
        ),
        "C_accessed_numeric_group_dims_json": json.dumps(
            assigned_group_dims, separators=(",", ":")
        ),
        "C2_accessed_numeric_group_dims_json": json.dumps(
            assigned_group_dims, separators=(",", ":")
        ),
        "C_accessed_fields_allowlist_pass": c_accessed.issubset(allowed),
        "C2_accessed_fields_allowlist_pass": c2_accessed.issubset(allowed),
        "C2_internal_input_is_C_output_only": True,
        "test_evaluator_only": True,
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "cell_wall_seconds": float(cell_seconds),
    }

    diagnostics = {
        "protocol": PROTOCOL,
        "instance": instance,
        "family": INSTANCE_FAMILY[instance],
        "level": level,
        "split_seed": int(split_seed),
        "synthesis_seed_offset": int(offset),
        "offset": int(offset),
        "synthesis_seed": int(synthesis_seed),
        "card_sha256": card_hash,
        "schema_sha256": schema_hash,
        **{
            key: value
            for key, value in c2_diagnostics.items()
            if key != "accessed_moment_fields"
        },
        "accessed_moment_fields_json": json.dumps(
            sorted(c2_accessed), separators=(",", ":")
        ),
        "feature_diagnostics_sha256": canonical_sha256(
            list(calibrator.feature_diagnostics)
        ),
        "same_categorical_signature": categorical_c == categorical_c2,
        "same_missing_mask_signature": missing_c == missing_c2,
        "C2_calibration_seconds": float(c2_seconds),
    }
    return rows, audit, diagnostics


def _paired_deltas(methods: pd.DataFrame) -> pd.DataFrame:
    key = list(CELL_KEY)
    c = methods.loc[
        methods["method_role"].eq("C"), [*key, "synthesis_seed", *PAIR_METRICS]
    ].rename(columns={metric: f"C_{metric}" for metric in PAIR_METRICS})
    c2 = methods.loc[
        methods["method_role"].eq("C2"), [*key, *PAIR_METRICS]
    ].rename(columns={metric: f"C2_{metric}" for metric in PAIR_METRICS})
    paired = c2.merge(c, on=key, how="inner", validate="one_to_one")
    for metric in PAIR_METRICS:
        paired[f"delta_{metric}"] = paired[f"C2_{metric}"] - paired[f"C_{metric}"]
    return paired.sort_values(key, kind="mergesort").reset_index(drop=True)


def _aggregate(methods: pd.DataFrame) -> pd.DataFrame:
    metrics = [*PAIR_METRICS, "base_C_generation_seconds", "C2_calibration_seconds"]
    grouped = methods.groupby(
        ["instance", "level", "method_role"], sort=True, dropna=False
    )[metrics].agg(["mean", "std", "min", "max", "count"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def _write_report(
    output_dir: Path,
    methods: pd.DataFrame,
    audits: pd.DataFrame,
    diagnostics: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    elapsed_seconds: float,
    resumed: bool,
) -> None:
    summary = (
        paired.groupby(["instance", "level"], sort=True)[
            [f"delta_{metric}" for metric in PAIR_METRICS]
        ]
        .mean()
        .reset_index()
    )
    lines = [
        "# Frozen C versus C2 full release-level matrix (tests-only)",
        "",
        f"Status: `{STATUS}`.",
        "",
        f"Completed {len(audits)} paired cells and {len(methods)} aggregate C/C2 method rows in {elapsed_seconds:.1f}s. Resume used: {resumed}.",
        "",
        "C and C2 received the identical JSON-roundtripped Card, public schema, and named seed. C2 operated only on C's internal synthetic output and preserved its categorical/target skeleton and elementwise missing mask. Held-out rows were evaluator-only; no learner or synthetic rows were saved.",
        "",
        "The C2 mechanism was frozen before this matrix. No utility result was used to choose a method or parameter. Numeric fidelity is evaluated against the same released Card; exact privacy attacks were explicitly excluded and were not computed.",
        "",
        "C2 does not guarantee that every released overlapping moment improves: calibration targets the actual first-match assigned strata. The paired table below is therefore descriptive, not a selection record.",
        "",
        "## Mean paired C2 minus C deltas",
        "",
        summary.to_markdown(index=False),
        "",
        "Positive AUROC/AUPRC/top10 deltas and negative ECE/fidelity-error deltas are favorable.",
        "",
        f"Protocol audit rows: {len(audits)}. Calibration diagnostic rows: {len(diagnostics)}.",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_final_outputs(
    output_dir: Path,
    method_rows: Sequence[Mapping[str, Any]],
    audit_rows: Sequence[Mapping[str, Any]],
    diagnostic_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_sha256: str,
    frozen_before: Mapping[str, Mapping[str, str]],
    elapsed_seconds: float,
    resumed: bool,
    args: argparse.Namespace,
) -> None:
    methods = pd.DataFrame(method_rows).sort_values(list(ROLE_KEY), kind="mergesort")
    audits = pd.DataFrame(audit_rows).sort_values(list(CELL_KEY), kind="mergesort")
    diagnostics = pd.DataFrame(diagnostic_rows).sort_values(
        list(CELL_KEY), kind="mergesort"
    )
    expected_cells = (
        len(args.instances)
        * len(args.levels)
        * len(args.split_seeds)
        * len(args.synthesis_seed_offsets)
    )
    if len(methods) != expected_cells * 2 or methods.duplicated(list(ROLE_KEY)).any():
        raise RuntimeError("final method natural-key completeness failed")
    if len(audits) != expected_cells or audits.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("final input-audit natural-key completeness failed")
    if len(diagnostics) != expected_cells or diagnostics.duplicated(list(CELL_KEY)).any():
        raise RuntimeError("final calibration-diagnostic natural-key completeness failed")
    mandatory = [*PAIR_METRICS, "base_C_generation_seconds", "evaluation_seconds"]
    if not np.isfinite(methods[mandatory].to_numpy(dtype=float)).all():
        raise RuntimeError("non-finite mandatory method metric")
    calibration_finite = [
        "pre_mean_scaled_error",
        "post_mean_scaled_error",
        "pre_std_scaled_error",
        "post_std_scaled_error",
        "pre_quantile_scaled_error",
        "post_quantile_scaled_error",
    ]
    if not np.isfinite(diagnostics[calibration_finite].to_numpy(dtype=float)).all():
        raise RuntimeError("non-finite mandatory C2 diagnostic")
    required_audit_true = [
        "card_bytes_unchanged",
        "C_equals_C2_categorical_signature",
        "C_equals_C2_missing_mask_signature",
        "target_table_complete",
        "level_numeric_scope_pass",
        "C_accessed_fields_allowlist_pass",
        "C2_accessed_fields_allowlist_pass",
        "C2_internal_input_is_C_output_only",
        "test_evaluator_only",
    ]
    if not audits[required_audit_true].astype(bool).to_numpy().all():
        raise RuntimeError("a required same-card audit invariant failed")
    if (
        audits[
            [
                "extra_card_field_count",
                "sidecar_bytes",
                "learner_group_overlap",
                "C_nonfinite_nonmissing_numeric_count",
                "C2_nonfinite_nonmissing_numeric_count",
            ]
        ]
        .to_numpy(dtype=float)
        .any()
    ):
        raise RuntimeError("a zero-valued information-boundary audit failed")
    if audits[["raw_train_received", "heldout_received", "exact_privacy_computed"]].astype(bool).to_numpy().any():
        raise RuntimeError("generator information boundary or privacy scope failed")
    if diagnostics[
        ["rank_violation_count", "bound_violation_count", "noninteger_count"]
    ].to_numpy(dtype=float).any():
        raise RuntimeError("C2 numeric invariant failed")

    paired = _paired_deltas(methods)
    aggregate = _aggregate(methods)
    card_artifacts = sorted((output_dir / "public_cards").glob("*.json"))
    schema_artifacts = sorted((output_dir / "public_schemas").glob("*.json"))
    expected_card_artifacts = (
        len(args.instances) * len(args.levels) * len(args.split_seeds)
    )
    if len(card_artifacts) != expected_card_artifacts:
        raise RuntimeError(
            f"canonical Card artifact completeness failed: "
            f"{len(card_artifacts)} != {expected_card_artifacts}"
        )
    if len(schema_artifacts) != len(args.instances):
        raise RuntimeError("canonical schema artifact completeness failed")
    artifact_lookup = {
        str(path.relative_to(output_dir)).replace("\\", "/"): _file_sha256(path)
        for path in (*card_artifacts, *schema_artifacts)
    }
    for audit in audit_rows:
        if artifact_lookup[str(audit["card_artifact_relpath"])] != str(
            audit["card_artifact_sha256"]
        ):
            raise RuntimeError("canonical Card artifact hash audit failed")
        if artifact_lookup[str(audit["schema_artifact_relpath"])] != str(
            audit["schema_artifact_sha256"]
        ):
            raise RuntimeError("canonical schema artifact hash audit failed")
    methods.to_csv(output_dir / "method_metrics.csv", index=False)
    audits.to_csv(output_dir / "input_audit.csv", index=False)
    diagnostics.to_csv(output_dir / "calibration_diagnostics.csv", index=False)
    paired.to_csv(output_dir / "paired_c2_minus_c.csv", index=False)
    aggregate.to_csv(output_dir / "metrics_by_instance_level_role.csv", index=False)
    _write_report(
        output_dir,
        methods,
        audits,
        diagnostics,
        paired,
        elapsed_seconds=elapsed_seconds,
        resumed=resumed,
    )
    frozen_after = _frozen_artifacts()
    if frozen_after != frozen_before:
        raise RuntimeError("a frozen implementation/report changed during execution")
    artifacts = (
        output_dir / "method_metrics.csv",
        output_dir / "input_audit.csv",
        output_dir / "calibration_diagnostics.csv",
        output_dir / "paired_c2_minus_c.csv",
        output_dir / "metrics_by_instance_level_role.csv",
        output_dir / "REPORT.md",
    )
    _atomic_json(
        output_dir / "final_manifest.json",
        {
            "protocol": PROTOCOL,
            "status": "COMPLETE",
            "run_manifest_sha256": manifest_sha256,
            "completed_cell_count": int(len(audits)),
            "completed_method_row_count": int(len(methods)),
            "completed_calibration_diagnostic_count": int(len(diagnostics)),
            "aggregate_only": True,
            "learner_or_synthetic_rows_saved": False,
            "exact_privacy_computed": False,
            "frozen_artifacts_unchanged": True,
            "canonical_public_card_artifact_count": len(card_artifacts),
            "canonical_public_schema_artifact_count": len(schema_artifacts),
            "public_artifact_sha256": artifact_lookup,
            "output_sha256": {path.name: _file_sha256(path) for path in artifacts},
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def run(args: argparse.Namespace) -> None:
    validate_args(args)
    if not generator_constructor_has_only_parity_inputs(
        StratifiedQuantileCardOnlyGenerator
    ) or not generator_constructor_has_only_parity_inputs(
        CalibratedStratifiedCardOnlyGenerator
    ):
        raise RuntimeError("public generator constructor information parity failed")
    run_started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    manifest = _manifest_payload(args)
    frozen_before = manifest["frozen_artifacts"]
    manifest_sha256, resumed = _initialize_output(output_dir, manifest)
    method_rows, audit_rows, diagnostic_rows = _load_checkpoints(
        output_dir, manifest_sha256=manifest_sha256
    )
    completed = {tuple(row[key] for key in CELL_KEY) for row in audit_rows}
    total = int(manifest["matrix"]["paired_cell_count"])
    print(
        f"[c2-matrix] start mode={args.execution_mode} cells={total} resume={len(completed)}",
        flush=True,
    )

    for instance in args.instances:
        full, schema = load_processed(
            ROOT / "data" / "processed" / f"{instance}.csv",
            ROOT / "data" / "processed" / f"{instance}.meta.json",
        )
        if not schema.split_group_col:
            raise RuntimeError(f"{instance} has no learner split-group column")
        public_schema_artifact = json_roundtrip_schema(schema)
        schema_relpath = f"public_schemas/{instance}.json"
        _persist_canonical_public_artifact(
            output_dir / schema_relpath, public_schema_artifact.to_dict()
        )
        for split_seed in args.split_seeds:
            split_keys = {
                (instance, level, int(split_seed), int(offset))
                for level in args.levels
                for offset in args.synthesis_seed_offsets
            }
            if split_keys.issubset(completed):
                print(
                    f"[c2-matrix] {instance} split={split_seed}: checkpoint-resume-all",
                    flush=True,
                )
                continue
            train, test = binary_group_train_test_split(
                full,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=float(args.test_size),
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
            public_schema = json_roundtrip_schema(schema)
            for level in args.levels:
                pending = [
                    int(offset)
                    for offset in args.synthesis_seed_offsets
                    if (instance, level, int(split_seed), int(offset)) not in completed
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
                card_relpath = (
                    f"public_cards/{instance}__{level}__s{int(split_seed)}.json"
                )
                _persist_canonical_public_artifact(
                    output_dir / card_relpath, public_card.to_dict()
                )
                for offset in pending:
                    cell_key = (instance, level, int(split_seed), int(offset))
                    print(
                        f"[c2-matrix] cell={len(completed)+1}/{total} "
                        f"{instance}/{level}/split={split_seed}/offset={offset}",
                        flush=True,
                    )
                    rows, audit, diagnostic = _generate_cell(
                        instance=instance,
                        level=level,
                        split_seed=int(split_seed),
                        offset=int(offset),
                        train_n=len(train),
                        test=test,
                        public_card=json_roundtrip_card(public_card),
                        public_schema=json_roundtrip_schema(public_schema),
                        overlap=overlap,
                        card_artifact_relpath=card_relpath,
                        schema_artifact_relpath=schema_relpath,
                    )
                    checkpoint = output_dir / "checkpoints" / _cell_filename(*cell_key)
                    _atomic_json(
                        checkpoint,
                        {
                            "protocol": PROTOCOL,
                            "run_manifest_sha256": manifest_sha256,
                            "method_rows": [_json_record(row) for row in rows],
                            "input_audit_rows": [_json_record(audit)],
                            "calibration_diagnostics_rows": [
                                _json_record(diagnostic)
                            ],
                        },
                    )
                    method_rows.extend(_json_record(row) for row in rows)
                    audit_rows.append(_json_record(audit))
                    diagnostic_rows.append(_json_record(diagnostic))
                    completed.add(cell_key)
                    elapsed = time.perf_counter() - run_started
                    eta = elapsed / max(len(completed), 1) * (total - len(completed))
                    print(
                        f"[c2-matrix] cell={len(completed)}/{total} done "
                        f"wall={float(audit['cell_wall_seconds']):.2f}s eta={eta/60:.1f}m",
                        flush=True,
                    )

    _write_final_outputs(
        output_dir,
        method_rows,
        audit_rows,
        diagnostic_rows,
        manifest_sha256=manifest_sha256,
        frozen_before=frozen_before,
        elapsed_seconds=time.perf_counter() - run_started,
        resumed=resumed,
        args=args,
    )
    print(
        f"[c2-matrix] complete cells={len(completed)} output={output_dir}",
        flush=True,
    )


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
