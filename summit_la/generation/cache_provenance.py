from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

ORACLE_CACHE_PROVENANCE_STATUS = "verified_content_addressed_sidecar"
ORACLE_CACHE_PROVENANCE_SCHEMA_VERSION = 1

_ALLOWED_METHODS = frozenset({"ctgan", "tvae", "tabddpm"})
_EXPECTED_DOWNSTREAM_MODELS = frozenset(
    {"logistic", "mlp", "lightgbm", "macro_average"}
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_INTEGER_FIELDS = frozenset(
    {
        "seed",
        "split_seed",
        "replicate_seed",
        "synthesis_stream_seed",
        "n_train_groups",
        "n_test_groups",
        "group_overlap_count",
        "n_train",
        "n_test",
        "n_synthetic",
        "generated_target_nunique",
        "generated_target_invalid_count",
        "oracle_epochs",
        "oracle_batch_size",
        "oracle_training_steps",
        "oracle_num_timesteps",
        "oracle_training_row_shuffle_seed",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "train_target_positive_rate",
        "test_target_positive_rate",
        "generated_target_positive_rate",
        "synthetic_acquisition_seconds",
        "synthetic_serialization_seconds",
        "fidelity_seconds",
        "privacy_seconds",
        "downstream_seconds",
        "total_seconds",
        "oracle_cache_original_synthetic_acquisition_seconds",
    }
)
_BOOLEAN_FIELDS = frozenset(
    {
        "target_support_complete",
        "oracle_gpu_used",
        "oracle_conditional_generation",
        "oracle_full_determinism",
    }
)
_JSON_FIELDS = frozenset({"generated_target_support", "generated_target_counts"})
_EMPTY_ALLOWED_FIELDS = frozenset({"target_support_reason"})

_ROW_IDENTITY_FIELDS = (
    "dataset_instance",
    "week",
    "seed",
    "summary_level",
    "reference_summary_level",
    "method",
    "access",
)
_SPLIT_AND_SYNTHESIS_FIELDS = (
    "week",
    "access",
    "split_strategy",
    "split_group_col",
    "split_seed",
    "n_train_groups",
    "n_test_groups",
    "group_overlap_count",
    "train_group_fingerprint",
    "test_group_fingerprint",
    "train_target_positive_rate",
    "test_target_positive_rate",
    "replicate_seed",
    "synthesis_stream",
    "synthesis_stream_seed",
    "random_stream_derivation",
)
_TARGET_DIAGNOSTIC_FIELDS = (
    "generated_target_nunique",
    "generated_target_support",
    "generated_target_counts",
    "generated_target_positive_rate",
    "generated_target_invalid_count",
    "target_support_complete",
    "target_support_status",
    "target_support_reason",
)
_RUNTIME_FIELDS = (
    "runtime_scope",
    "synthetic_acquisition_seconds",
    "synthetic_serialization_seconds",
    "fidelity_seconds",
    "privacy_seconds",
    "downstream_seconds",
    "total_seconds",
    "n_synthetic",
    "runtime_status",
)

_SDV_REQUIRED_DIAGNOSTICS = (
    "oracle_epochs",
    "oracle_batch_size",
    "oracle_device",
    "oracle_gpu_used",
)
_TABDDPM_REQUIRED_DIAGNOSTICS = (
    "oracle_backend",
    "oracle_backend_version",
    "oracle_upstream",
    "oracle_upstream_commit",
    "oracle_algorithm_reference",
    "oracle_training_steps",
    "oracle_batch_size",
    "oracle_num_timesteps",
    "oracle_device",
    "oracle_gpu_used",
    "oracle_missing_imputation",
    "oracle_conditional_generation",
    "oracle_full_determinism",
    "oracle_training_row_order",
    "oracle_training_row_shuffle_seed",
)
_CACHE_BINDING_FIELDS = (
    "oracle_cache_provenance_status",
    "oracle_cache_source_file_sha256",
    "oracle_cache_original_runtime_scope",
    "oracle_cache_original_synthetic_acquisition_seconds",
)


class OracleCacheProvenanceError(ValueError):
    """Raised when a raw-oracle cache cannot be verified without ambiguity."""


def _fail(message: str) -> None:
    raise OracleCacheProvenanceError(message)


def _normal_method(method: str) -> str:
    value = str(method).strip().lower()
    if value not in _ALLOWED_METHODS:
        _fail(f"unsupported oracle cache method {method!r}")
    return value


def _normal_seed(seed: int) -> int:
    if isinstance(seed, bool):
        _fail("seed must be an integer, not bool")
    try:
        value = int(seed)
    except (TypeError, ValueError) as exc:
        raise OracleCacheProvenanceError(f"invalid seed {seed!r}") from exc
    if str(seed).strip() not in {str(value), f"{value}.0"}:
        _fail(f"seed must be integral, got {seed!r}")
    return value


def _normal_key(
    dataset_instance: str,
    method: str,
    seed: int,
    reference_summary_level: str,
) -> dict[str, Any]:
    dataset = str(dataset_instance).strip()
    reference = str(reference_summary_level).strip()
    if not dataset or Path(dataset).name != dataset:
        _fail(
            f"dataset_instance must be a non-empty filename token, got {dataset_instance!r}"
        )
    if not reference or Path(reference).name != reference:
        _fail(
            "reference_summary_level must be a non-empty filename token, "
            f"got {reference_summary_level!r}"
        )
    return {
        "dataset_instance": dataset,
        "method": _normal_method(method),
        "seed": _normal_seed(seed),
        "reference_summary_level": reference,
    }


def _cohort_filename(key: Mapping[str, Any]) -> str:
    return (
        f"{key['dataset_instance']}_seed{key['seed']}_"
        f"{key['reference_summary_level']}_{key['method']}.csv.gz"
    )


def _sidecar_path(cohort_path: Path) -> Path:
    suffix = ".csv.gz"
    if not cohort_path.name.endswith(suffix):
        _fail(f"oracle cache cohort must end in {suffix!r}: {cohort_path}")
    base = cohort_path.name[: -len(suffix)]
    return cohort_path.with_name(f"{base}.oracle_provenance.json")


def _sha256_and_bytes(path: Path) -> tuple[str, int]:
    if not path.is_file():
        _fail(f"required provenance source is missing: {path}")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return digest.hexdigest(), size


def _strict_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _fail(f"required provenance source is missing: {path}")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name, value in pairs:
            if name in result:
                _fail(f"duplicate JSON key {name!r} in {path}")
            result[name] = value
        return result

    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle, object_pairs_hook=reject_duplicates)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise OracleCacheProvenanceError(f"invalid JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        _fail(f"expected a JSON object in {path}")
    return value


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.is_file():
        _fail(f"required provenance source is missing: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or ())
            if not columns:
                _fail(f"CSV has no header: {path}")
            if len(columns) != len(set(columns)):
                _fail(f"CSV has duplicate column names: {path}")
            rows = [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        raise OracleCacheProvenanceError(f"invalid CSV file {path}: {exc}") from exc
    return columns, rows


def _as_int(value: Any, field: str) -> int:
    if isinstance(value, bool):
        _fail(f"{field} must be integral, got bool")
    text = str(value).strip()
    try:
        number = float(text)
    except (TypeError, ValueError) as exc:
        raise OracleCacheProvenanceError(
            f"{field} must be integral, got {value!r}"
        ) from exc
    if not math.isfinite(number) or not number.is_integer():
        _fail(f"{field} must be integral, got {value!r}")
    return int(number)


def _as_float(value: Any, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise OracleCacheProvenanceError(
            f"{field} must be finite, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        _fail(f"{field} must be finite, got {value!r}")
    return number


def _as_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    _fail(f"{field} must be boolean, got {value!r}")
    raise AssertionError("unreachable")


def _as_json(value: Any, field: str) -> Any:
    try:
        parsed = json.loads(str(value))
    except (TypeError, json.JSONDecodeError) as exc:
        raise OracleCacheProvenanceError(
            f"{field} is not strict JSON: {value!r}"
        ) from exc
    if field == "generated_target_support" and not isinstance(parsed, list):
        _fail(f"{field} must contain a JSON list")
    if field == "generated_target_counts" and not isinstance(parsed, dict):
        _fail(f"{field} must contain a JSON object")
    return parsed


def _typed_value(field: str, value: Any) -> Any:
    if value is None or str(value).strip() == "":
        if field in _EMPTY_ALLOWED_FIELDS:
            return ""
        _fail(f"required provenance field {field!r} is empty")
    if field in _INTEGER_FIELDS:
        return _as_int(value, field)
    if field in _FLOAT_FIELDS:
        return _as_float(value, field)
    if field in _BOOLEAN_FIELDS:
        return _as_bool(value, field)
    if field in _JSON_FIELDS:
        return _as_json(value, field)
    return str(value).strip()


def _require_columns(
    columns: Iterable[str], required: Iterable[str], *, source: Path
) -> None:
    present = set(columns)
    missing = sorted(set(required) - present)
    if missing:
        _fail(f"{source} is missing required columns: {missing}")


def _row_matches(row: Mapping[str, Any], key: Mapping[str, Any]) -> bool:
    try:
        row_seed = _as_int(row.get("seed"), "seed")
    except OracleCacheProvenanceError:
        return False
    return (
        str(row.get("dataset_instance", "")).strip() == key["dataset_instance"]
        and str(row.get("method", "")).strip().lower() == key["method"]
        and row_seed == key["seed"]
        and str(row.get("reference_summary_level", "")).strip()
        == key["reference_summary_level"]
    )


def _assert_expected_identity(
    row: Mapping[str, Any], key: Mapping[str, Any], label: str
) -> None:
    expected = {
        "dataset_instance": key["dataset_instance"],
        "seed": key["seed"],
        "summary_level": "RAW",
        "reference_summary_level": key["reference_summary_level"],
        "method": key["method"],
        "access": "raw_rows",
        "split_seed": key["seed"],
        "replicate_seed": key["seed"],
        "synthesis_stream": "synthesis",
    }
    for field, wanted in expected.items():
        if field not in row:
            _fail(f"{label} is missing identity field {field!r}")
        observed = _typed_value(field, row[field])
        if field == "method":
            observed = str(observed).lower()
        if observed != wanted:
            _fail(f"{label} has {field}={observed!r}, expected {wanted!r}")


def _consistent_value(
    rows: Iterable[Mapping[str, Any]], field: str, *, label: str
) -> Any:
    typed: list[Any] = []
    for row in rows:
        if field not in row:
            _fail(f"{label} is missing consistency field {field!r}")
        typed.append(_typed_value(field, row[field]))
    first = typed[0]
    if any(value != first for value in typed[1:]):
        _fail(f"{label} has inconsistent {field!r} values: {typed!r}")
    return first


def _oracle_diagnostics(
    model_rows: list[dict[str, str]],
    runtime_row: dict[str, str],
    method: str,
) -> dict[str, Any]:
    rows: list[Mapping[str, Any]] = [*model_rows, runtime_row]
    required = (
        _TABDDPM_REQUIRED_DIAGNOSTICS
        if method == "tabddpm"
        else _SDV_REQUIRED_DIAGNOSTICS
    )
    allowed = set(required)
    if method in {"ctgan", "tvae"}:
        allowed.add("oracle_transform_execution")
    oracle_fields = sorted(
        {
            field
            for row in rows
            for field, value in row.items()
            if field in allowed and str(value or "").strip()
        }
    )
    missing = sorted(set(required) - set(oracle_fields))
    if missing:
        _fail(f"{method} raw-oracle diagnostics are incomplete: {missing}")
    diagnostics = {
        field: _consistent_value(rows, field, label=f"{method} oracle rows")
        for field in oracle_fields
    }
    return diagnostics


def _validate_diagnostics(
    diagnostics: Mapping[str, Any],
    *,
    method: str,
    run_config: Mapping[str, Any],
    synthesis_stream_seed: int,
) -> None:
    if not str(diagnostics["oracle_device"]).lower().startswith("cuda"):
        _fail(f"{method} oracle_device must identify CUDA")
    if diagnostics["oracle_gpu_used"] is not True:
        _fail(f"{method} oracle_gpu_used must be true")

    if method in {"ctgan", "tvae"}:
        epochs = int(diagnostics["oracle_epochs"])
        batch = int(diagnostics["oracle_batch_size"])
        if epochs <= 0 or batch <= 0 or batch % 2:
            _fail(f"invalid {method} epochs/batch diagnostics")
        if method == "ctgan" and batch % 10:
            _fail("CTGAN oracle_batch_size must be divisible by pac=10")
        if (
            _as_int(run_config.get("oracle_epochs"), "run_config.oracle_epochs")
            != epochs
        ):
            _fail("run_config oracle_epochs disagrees with oracle rows")
        configured_batch = run_config.get("oracle_batch_size")
        if (
            str(configured_batch).strip().lower() not in {"", "auto", "none", "null"}
            and _as_int(configured_batch, "run_config.oracle_batch_size") != batch
        ):
            _fail("run_config oracle_batch_size disagrees with oracle rows")
        if not _as_bool(
            run_config.get("oracle_enable_gpu"), "run_config.oracle_enable_gpu"
        ):
            _fail("run_config did not require a GPU oracle")
        transform = diagnostics.get("oracle_transform_execution")
        if transform is not None and transform != "joblib_sequential_in_process":
            _fail(f"unrecognized oracle_transform_execution {transform!r}")
        return

    exact = {
        "oracle_backend": "synthyverse",
        "oracle_upstream": "https://github.com/vanderschaarlab/synthcity",
        "oracle_upstream_commit": "23f322f",
        "oracle_algorithm_reference": "https://github.com/yandex-research/tab-ddpm",
        "oracle_missing_imputation": "median",
        "oracle_training_row_order": "seeded_permutation_before_fit",
    }
    for field, expected in exact.items():
        if diagnostics[field] != expected:
            _fail(f"TabDDPM {field}={diagnostics[field]!r}, expected {expected!r}")
    if not str(diagnostics["oracle_backend_version"]).strip():
        _fail("TabDDPM oracle_backend_version is empty")
    if diagnostics["oracle_conditional_generation"] is not True:
        _fail("TabDDPM oracle_conditional_generation must be true")
    if diagnostics["oracle_full_determinism"] is not True:
        _fail("TabDDPM oracle_full_determinism must be true")
    if int(diagnostics["oracle_training_row_shuffle_seed"]) != synthesis_stream_seed:
        _fail("TabDDPM training-row shuffle seed disagrees with synthesis stream")

    configured = {
        "oracle_training_steps": "tabddpm_training_steps",
        "oracle_batch_size": "tabddpm_batch_size",
        "oracle_num_timesteps": "tabddpm_num_timesteps",
    }
    for diagnostic, config_name in configured.items():
        expected = _as_int(run_config.get(config_name), f"run_config.{config_name}")
        if int(diagnostics[diagnostic]) != expected:
            _fail(f"run_config {config_name} disagrees with oracle rows")
    boolean_config = {
        "oracle_conditional_generation": "tabddpm_conditional_generation",
        "oracle_full_determinism": "tabddpm_full_determinism",
    }
    for diagnostic, config_name in boolean_config.items():
        if _as_bool(
            run_config.get(config_name), f"run_config.{config_name}"
        ) is not bool(diagnostics[diagnostic]):
            _fail(f"run_config {config_name} disagrees with oracle rows")
    if (
        str(run_config.get("tabddpm_missing_imputation", "")).strip()
        != diagnostics["oracle_missing_imputation"]
    ):
        _fail("run_config TabDDPM missing-imputation policy disagrees with oracle rows")
    if (
        str(run_config.get("tabddpm_training_row_order", "")).strip()
        != diagnostics["oracle_training_row_order"]
    ):
        _fail("run_config TabDDPM row-order policy disagrees with oracle rows")
    if not _as_bool(
        run_config.get("tabddpm_require_gpu"), "run_config.tabddpm_require_gpu"
    ):
        _fail("run_config did not require CUDA for TabDDPM")


def _validate_run_config(
    config: Mapping[str, Any], key: Mapping[str, Any], common: Mapping[str, Any]
) -> None:
    methods = config.get("methods")
    if not isinstance(methods, list) or key["method"] not in {
        str(value).strip().lower() for value in methods
    }:
        _fail("run_config methods do not contain the requested oracle")
    levels = config.get("summary_levels")
    if not isinstance(levels, list) or key["reference_summary_level"] not in {
        str(value).strip() for value in levels
    }:
        _fail("run_config summary_levels do not contain the requested reference level")
    for field in ("seeds", "replicate_seeds"):
        values = config.get(field)
        if not isinstance(values, list) or key["seed"] not in {
            _as_int(value, f"run_config.{field}") for value in values
        }:
            _fail(f"run_config {field} do not contain seed {key['seed']}")
    models = config.get("models")
    if not isinstance(models, list) or {
        str(value).strip().lower() for value in models
    } != (_EXPECTED_DOWNSTREAM_MODELS - {"macro_average"}):
        _fail("run_config models do not match the three frozen downstream families")
    if not _as_bool(config.get("include_oracles"), "run_config.include_oracles"):
        _fail("run_config include_oracles must be true")
    if not _as_bool(config.get("save_synthetic"), "run_config.save_synthetic"):
        _fail("run_config save_synthetic must be true")
    if "require_complete_oracles" in config and not _as_bool(
        config.get("require_complete_oracles"), "run_config.require_complete_oracles"
    ):
        _fail("run_config require_complete_oracles must not be false")
    if str(config.get("split_strategy", "")).strip() != common["split_strategy"]:
        _fail("run_config split_strategy disagrees with oracle rows")
    if str(config.get("synthesis_stream", "")).strip() != common["synthesis_stream"]:
        _fail("run_config synthesis_stream disagrees with oracle rows")
    if (
        str(config.get("random_stream_derivation", "")).strip()
        != common["random_stream_derivation"]
    ):
        _fail("run_config random_stream_derivation disagrees with oracle rows")
    streams = config.get("synthesis_stream_seeds")
    if not isinstance(streams, dict) or str(key["seed"]) not in streams:
        _fail("run_config lacks the requested synthesis stream seed")
    configured_stream = _as_int(
        streams[str(key["seed"])], "run_config.synthesis_stream_seeds"
    )
    if configured_stream != common["synthesis_stream_seed"]:
        _fail("run_config synthesis stream seed disagrees with oracle rows")


def _artifact_record(path: Path, source_phase: Path) -> dict[str, Any]:
    sha256, size = _sha256_and_bytes(path)
    try:
        relative = path.relative_to(source_phase).as_posix()
    except ValueError as exc:
        raise OracleCacheProvenanceError(
            f"metadata path is outside source phase: {path}"
        ) from exc
    return {"relative_path": relative, "sha256": sha256, "bytes": size}


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OracleCacheProvenanceError(
            f"provenance payload is not canonical JSON: {exc}"
        ) from exc


def _binding_digest(payload_without_digest: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json_bytes(payload_without_digest)).hexdigest()


def _pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def _write_new_or_identical(path: Path, content: bytes) -> bool:
    """Write atomically; return True only when this call created the file."""
    if path.exists():
        if not path.is_file() or path.read_bytes() != content:
            _fail(f"refusing to replace non-identical cache artifact: {path}")
        return False
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def _validated_source_payload(
    source_phase: Path,
    key: Mapping[str, Any],
) -> tuple[Path, dict[str, Any]]:
    source_phase = source_phase.resolve(strict=True)
    if not source_phase.is_dir():
        _fail(f"source phase is not a directory: {source_phase}")
    cohort = source_phase / "synthetic_samples" / _cohort_filename(key)
    model_path = source_phase / "tables" / "model_metrics.csv"
    runtime_path = source_phase / "tables" / "runtime_metrics.csv"
    config_path = source_phase / "run_config.json"

    model_columns, all_model_rows = _csv_rows(model_path)
    runtime_columns, all_runtime_rows = _csv_rows(runtime_path)
    run_config = _strict_json_object(config_path)
    _require_columns(
        model_columns,
        (
            *_ROW_IDENTITY_FIELDS,
            *_SPLIT_AND_SYNTHESIS_FIELDS,
            *_TARGET_DIAGNOSTIC_FIELDS,
            "downstream_model",
            "evaluation_status",
            "failure_reason",
            "n_train",
            "n_test",
        ),
        source=model_path,
    )
    _require_columns(
        runtime_columns,
        (
            *_ROW_IDENTITY_FIELDS,
            *_SPLIT_AND_SYNTHESIS_FIELDS,
            *_TARGET_DIAGNOSTIC_FIELDS,
            *_RUNTIME_FIELDS,
        ),
        source=runtime_path,
    )

    model_rows = [row for row in all_model_rows if _row_matches(row, key)]
    runtime_rows = [row for row in all_runtime_rows if _row_matches(row, key)]
    if len(model_rows) != 4:
        _fail(
            "expected exactly four oracle model rows for "
            f"{tuple(key.values())}, found {len(model_rows)}"
        )
    observed_models = [
        str(row["downstream_model"]).strip().lower() for row in model_rows
    ]
    if (
        len(set(observed_models)) != 4
        or set(observed_models) != _EXPECTED_DOWNSTREAM_MODELS
    ):
        _fail(
            f"oracle downstream model rows are incomplete or duplicated: {observed_models}"
        )
    if len(runtime_rows) != 1:
        _fail(
            "expected exactly one oracle runtime row for "
            f"{tuple(key.values())}, found {len(runtime_rows)}"
        )
    runtime_row = runtime_rows[0]

    for index, row in enumerate(model_rows):
        label = f"model row {index}"
        _assert_expected_identity(row, key, label)
        if str(row["evaluation_status"]).strip().lower() != "ok":
            _fail(f"{label} evaluation_status is not ok")
        if str(row.get("failure_reason", "")).strip():
            _fail(f"{label} has a non-empty failure_reason")
    _assert_expected_identity(runtime_row, key, "runtime row")
    if str(runtime_row["runtime_status"]).strip().lower() != "ok":
        _fail("oracle runtime_status is not ok")
    runtime_scope = str(runtime_row["runtime_scope"]).strip()
    if runtime_scope not in {
        "in_process_raw_training_and_synthesis",
        "saved_cohort_load",
    }:
        _fail("oracle runtime has neither a raw-training nor verified-cache scope")

    all_rows: list[Mapping[str, Any]] = [*model_rows, runtime_row]
    common = {
        field: _consistent_value(all_rows, field, label="oracle model/runtime rows")
        for field in (*_SPLIT_AND_SYNTHESIS_FIELDS, *_TARGET_DIAGNOSTIC_FIELDS)
    }
    if common["target_support_complete"] is not True:
        _fail("oracle generated target support is incomplete")
    if str(common["target_support_status"]).lower() != "ok":
        _fail("oracle generated target support status is not ok")
    if str(common["target_support_reason"]).strip():
        _fail("oracle generated target support has a non-empty reason")
    if common["split_seed"] != key["seed"] or common["replicate_seed"] != key["seed"]:
        _fail("oracle split/replicate seed disagrees with the requested key")

    n_train = _consistent_value(model_rows, "n_train", label="oracle model rows")
    _consistent_value(model_rows, "n_test", label="oracle model rows")
    n_synthetic = _typed_value("n_synthetic", runtime_row["n_synthetic"])
    if n_synthetic != n_train:
        _fail(
            f"runtime n_synthetic={n_synthetic} does not equal model n_train={n_train}"
        )

    timings = {
        field: _typed_value(field, runtime_row[field])
        for field in _RUNTIME_FIELDS
        if field not in {"runtime_scope", "runtime_status"}
    }
    if any(float(timings[field]) < 0 for field in _FLOAT_FIELDS if field in timings):
        _fail("oracle runtime contains a negative timing")
    if timings["total_seconds"] + 1e-12 < timings["synthetic_acquisition_seconds"]:
        _fail("oracle total runtime is shorter than acquisition runtime")

    _validate_run_config(run_config, key, common)
    diagnostics = _oracle_diagnostics(model_rows, runtime_row, key["method"])
    _validate_diagnostics(
        diagnostics,
        method=key["method"],
        run_config=run_config,
        synthesis_stream_seed=int(common["synthesis_stream_seed"]),
    )

    cohort_sha256, cohort_bytes = _sha256_and_bytes(cohort)
    if cohort_bytes <= 0:
        _fail(f"oracle cohort is empty: {cohort}")
    if runtime_scope == "in_process_raw_training_and_synthesis":
        original_runtime_scope = runtime_scope
        original_acquisition_seconds = timings["synthetic_acquisition_seconds"]
    else:
        cached = {
            field: _consistent_value(
                all_rows, field, label="cached oracle model/runtime rows"
            )
            for field in _CACHE_BINDING_FIELDS
        }
        if cached["oracle_cache_provenance_status"] != ORACLE_CACHE_PROVENANCE_STATUS:
            _fail("cached oracle provenance status is not verified")
        if (
            _require_sha256(
                cached["oracle_cache_source_file_sha256"],
                "oracle_cache_source_file_sha256",
            )
            != cohort_sha256
        ):
            _fail("cached oracle source hash does not match the source cohort")
        if (
            cached["oracle_cache_original_runtime_scope"]
            != "in_process_raw_training_and_synthesis"
        ):
            _fail("cached oracle original runtime scope is invalid")
        original_runtime_scope = cached["oracle_cache_original_runtime_scope"]
        original_acquisition_seconds = _as_float(
            cached["oracle_cache_original_synthetic_acquisition_seconds"],
            "oracle_cache_original_synthetic_acquisition_seconds",
        )
    if original_acquisition_seconds <= 0:
        _fail("original oracle synthetic acquisition time must be positive")
    source_artifacts = {
        "model_metrics": _artifact_record(model_path, source_phase),
        "runtime_metrics": _artifact_record(runtime_path, source_phase),
        "run_config": _artifact_record(config_path, source_phase),
    }
    payload: dict[str, Any] = {
        "schema_version": ORACLE_CACHE_PROVENANCE_SCHEMA_VERSION,
        "status": ORACLE_CACHE_PROVENANCE_STATUS,
        "key": dict(key),
        "cohort": {
            "filename": cohort.name,
            "compressed_sha256": cohort_sha256,
            "compressed_bytes": cohort_bytes,
        },
        "source_phase": source_phase.name,
        "source_artifacts": source_artifacts,
        "split_and_synthesis_metadata": common,
        "raw_oracle_diagnostics": diagnostics,
        "original_runtime": {
            "runtime_scope": original_runtime_scope,
            "synthetic_acquisition_seconds": original_acquisition_seconds,
        },
    }
    payload["binding_sha256"] = _binding_digest(payload)
    return cohort, payload


def stage_oracle_cache(
    source_phase: Path,
    destination_dir: Path,
    dataset_instance: str,
    method: str,
    seed: int,
    reference_summary_level: str = "S4",
) -> tuple[Path, Path]:
    """Copy one verified raw-oracle cohort and write its content-addressed sidecar."""
    key = _normal_key(dataset_instance, method, seed, reference_summary_level)
    source_cohort, payload = _validated_source_payload(Path(source_phase), key)
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        _fail(f"destination is not a directory: {destination}")
    cohort_path = destination / source_cohort.name
    sidecar_path = _sidecar_path(cohort_path)
    sidecar_bytes = _pretty_json_bytes(payload)

    expected_sha = payload["cohort"]["compressed_sha256"]
    expected_bytes = payload["cohort"]["compressed_bytes"]
    created_cohort = False
    if cohort_path.exists():
        observed_sha, observed_bytes = _sha256_and_bytes(cohort_path)
        if (observed_sha, observed_bytes) != (expected_sha, expected_bytes):
            _fail(f"refusing to replace a different staged cohort: {cohort_path}")
    else:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=destination, prefix=f".{cohort_path.name}.", suffix=".tmp"
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(source_cohort, temporary)
            copied_sha, copied_bytes = _sha256_and_bytes(temporary)
            if (copied_sha, copied_bytes) != (expected_sha, expected_bytes):
                _fail("oracle cohort changed while it was being staged")
            os.replace(temporary, cohort_path)
            created_cohort = True
        finally:
            if temporary.exists():
                temporary.unlink()
    try:
        _write_new_or_identical(sidecar_path, sidecar_bytes)
        load_oracle_cache_provenance(
            cohort_path,
            dataset_instance,
            method,
            seed,
            reference_summary_level,
        )
    except Exception:
        if created_cohort and cohort_path.exists() and not sidecar_path.exists():
            cohort_path.unlink()
        raise
    return cohort_path, sidecar_path


def _require_sha256(value: Any, label: str) -> str:
    text = str(value).strip().lower()
    if not _SHA256_RE.fullmatch(text):
        _fail(f"{label} is not a lowercase SHA-256 digest")
    return text


def load_oracle_cache_provenance(
    cohort_path: Path,
    dataset_instance: str,
    method: str,
    seed: int,
    reference_summary_level: str = "S4",
) -> dict[str, Any]:
    """Verify a staged oracle cohort and return flattened training diagnostics."""
    key = _normal_key(dataset_instance, method, seed, reference_summary_level)
    cohort = Path(cohort_path)
    if cohort.name != _cohort_filename(key):
        _fail(
            f"oracle cache filename {cohort.name!r} does not match requested key "
            f"{_cohort_filename(key)!r}"
        )
    sidecar = _sidecar_path(cohort)
    payload = _strict_json_object(sidecar)
    if (
        _as_int(payload.get("schema_version"), "schema_version")
        != ORACLE_CACHE_PROVENANCE_SCHEMA_VERSION
    ):
        _fail("unsupported oracle cache provenance schema")
    if payload.get("status") != ORACLE_CACHE_PROVENANCE_STATUS:
        _fail("oracle cache provenance status is not verified")
    observed_binding = _require_sha256(payload.get("binding_sha256"), "binding_sha256")
    unsigned = dict(payload)
    del unsigned["binding_sha256"]
    if _binding_digest(unsigned) != observed_binding:
        _fail("oracle provenance sidecar payload digest mismatch")
    if payload.get("key") != key:
        _fail(f"oracle provenance key mismatch: {payload.get('key')!r} != {key!r}")

    cohort_record = payload.get("cohort")
    if not isinstance(cohort_record, dict):
        _fail("oracle provenance cohort record is missing")
    if cohort_record.get("filename") != cohort.name:
        _fail("oracle provenance cohort filename mismatch")
    expected_sha = _require_sha256(
        cohort_record.get("compressed_sha256"), "cohort.compressed_sha256"
    )
    expected_bytes = _as_int(
        cohort_record.get("compressed_bytes"), "cohort.compressed_bytes"
    )
    observed_sha, observed_bytes = _sha256_and_bytes(cohort)
    if (observed_sha, observed_bytes) != (expected_sha, expected_bytes):
        _fail("staged oracle cohort hash/byte count does not match its sidecar")

    source_phase_name = payload.get("source_phase")
    if (
        not isinstance(source_phase_name, str)
        or not source_phase_name.strip()
        or Path(source_phase_name).name != source_phase_name
    ):
        _fail("oracle provenance source_phase is missing")
    artifacts = payload.get("source_artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {
        "model_metrics",
        "runtime_metrics",
        "run_config",
    }:
        _fail("oracle provenance source-artifact set is incomplete")
    for name, record in artifacts.items():
        if not isinstance(record, dict):
            _fail(f"source artifact {name!r} is malformed")
        relative = record.get("relative_path")
        if not isinstance(relative, str) or not relative.strip():
            _fail(f"source artifact {name!r} has no relative path")
        relative_path = PurePosixPath(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            _fail(f"source artifact {name!r} has an unsafe relative path")
        _require_sha256(record.get("sha256"), f"source_artifacts.{name}.sha256")
        expected_artifact_bytes = _as_int(
            record.get("bytes"), f"source_artifacts.{name}.bytes"
        )
        if expected_artifact_bytes <= 0:
            _fail(f"source artifact {name!r} has a non-positive byte count")

    metadata = payload.get("split_and_synthesis_metadata")
    if not isinstance(metadata, dict):
        _fail("oracle provenance split/synthesis metadata are missing")
    if _as_int(metadata.get("split_seed"), "split_seed") != key["seed"]:
        _fail("oracle provenance split seed does not match its key")
    if _as_int(metadata.get("replicate_seed"), "replicate_seed") != key["seed"]:
        _fail("oracle provenance replicate seed does not match its key")
    if str(metadata.get("synthesis_stream", "")).strip() != "synthesis":
        _fail("oracle provenance synthesis stream is invalid")

    diagnostics = payload.get("raw_oracle_diagnostics")
    if not isinstance(diagnostics, dict):
        _fail("oracle provenance raw diagnostics are missing")
    required = (
        _TABDDPM_REQUIRED_DIAGNOSTICS
        if key["method"] == "tabddpm"
        else _SDV_REQUIRED_DIAGNOSTICS
    )
    if not set(required).issubset(diagnostics):
        _fail("oracle provenance raw diagnostics are incomplete")
    typed_diagnostics = {
        field: _typed_value(field, value) for field, value in diagnostics.items()
    }

    original_runtime = payload.get("original_runtime")
    if not isinstance(original_runtime, dict):
        _fail("oracle provenance original runtime is missing")
    runtime_scope = str(original_runtime.get("runtime_scope", "")).strip()
    if runtime_scope != "in_process_raw_training_and_synthesis":
        _fail("oracle provenance original runtime scope is invalid")
    acquisition_seconds = _as_float(
        original_runtime.get("synthetic_acquisition_seconds"),
        "original_runtime.synthetic_acquisition_seconds",
    )
    if acquisition_seconds <= 0:
        _fail("oracle provenance original acquisition time must be positive")

    return {
        **typed_diagnostics,
        "oracle_cache_provenance_status": ORACLE_CACHE_PROVENANCE_STATUS,
        "oracle_cache_source_file_sha256": expected_sha,
        "oracle_cache_original_runtime_scope": runtime_scope,
        "oracle_cache_original_synthetic_acquisition_seconds": acquisition_seconds,
    }
