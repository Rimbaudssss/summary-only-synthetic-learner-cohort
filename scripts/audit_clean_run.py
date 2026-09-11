from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from summit_la.randomness import (  # noqa: E402
    STREAM_DERIVATION,
    synthesis_stream_seed,
)
from summit_la.methods import (  # noqa: E402
    CONTROLLED_ABLATION_METHODS,
    EXTERNAL_SUMMARY_ONLY_METHODS,
    LOCAL_SUMMARY_ONLY_METHODS,
    METHOD_ACCESS,
    METHOD_LABELS,
)
from summit_la.generation.external import LEGACY_API_ARTIFACT_SEEDS  # noqa: E402


SEEDS = (0, 1, 2)
LEVELS = ("S1", "S2", "S3", "S4")
DOWNSTREAM_MODELS = ("logistic", "mlp", "lightgbm")
DOWNSTREAM_MODEL_ROWS = (*DOWNSTREAM_MODELS, "macro_average")
LOCAL_METHODS = tuple(LOCAL_SUMMARY_ONLY_METHODS)
CONTROLLED_METHODS = tuple(CONTROLLED_ABLATION_METHODS)
EXTERNAL_METHODS = tuple(EXTERNAL_SUMMARY_ONLY_METHODS)
REPEATED_SUMMARY_METHODS = LOCAL_METHODS + EXTERNAL_METHODS
ALL_SUMMARY_METHODS = LOCAL_METHODS + CONTROLLED_METHODS + EXTERNAL_METHODS
RAW_REFERENCE_METHODS = REPEATED_SUMMARY_METHODS + ("ctgan", "tvae")
TABDDPM_METHODS = ("tabddpm",)
BASE_COLUMNS = ("dataset_instance", "seed", "summary_level", "method")
MODEL_KEY_COLUMNS = (*BASE_COLUMNS, "downstream_model")

# Re-fitting the same seeded logistic evaluator can differ in the final few
# probability bits across multithreaded BLAS reductions.  Keep this exception
# deliberately narrow: only solver-derived floating metrics get a numerical
# reproducibility tolerance.  Cards, split metadata, counts, target support,
# fidelity, disclosure, rank/threshold metrics, and all other fields retain the
# strict cross-phase comparison below.
SOLVER_DERIVED_COMPARISON_COLUMNS: dict[str, frozenset[str]] = {
    "model_metrics.csv": frozenset(
        {"auroc", "auprc", "brier", "ece", "auroc_utility_ratio"}
    ),
    "fairness_metrics.csv": frozenset({"group_ece_mean"}),
    "results_long.csv": frozenset({"auroc", "auprc", "auroc_utility_ratio"}),
}
SOLVER_DERIVED_RTOL = 1e-6
SOLVER_DERIVED_ATOL = 5e-8

TABLE_FILES = (
    "model_metrics.csv",
    "summary_fidelity.csv",
    "numeric_fidelity.csv",
    "dashboard_metrics.csv",
    "fairness_metrics.csv",
    "disclosure_metrics.csv",
    "privacy_metrics.csv",
    "results_long.csv",
    "runtime_metrics.csv",
)

ACCESS_BY_METHOD = dict(METHOD_ACCESS)

ALLOWED_STATUSES = {
    "ok",
    "failed_generation",
    "failed_single_class",
    "failed_target_support",
    "failed_model_training",
}
RECORDED_ORACLE_FAILURES = {"failed_single_class", "failed_target_support"}
HARD_FAILURE_STATUSES = {"failed_generation", "failed_model_training"}
MODEL_METRICS = (
    "auroc",
    "auprc",
    "balanced_accuracy",
    "macro_f1",
    "recall",
    "precision",
    "top10_recall",
    "top20_recall",
    "precision_at_10pct",
    "precision_at_20pct",
    "brier",
    "ece",
    "auroc_utility_ratio",
    "top10_recall_ratio",
)


@dataclass(frozen=True)
class InstanceSpec:
    week: str | int
    train_n: tuple[int, ...]
    test_n: tuple[int, ...]
    train_group_n: int
    test_group_n: int
    groupings: tuple[str, ...]
    table_counts: Mapping[str, int]
    numeric_counts: Mapping[str, tuple[int, ...]]


INSTANCE_SPECS: dict[str, InstanceSpec] = {
    "uci_both_early": InstanceSpec(
        week="uci_both_early",
        train_n=(731, 731, 731),
        test_n=(313, 313, 313),
        train_group_n=463,
        test_group_n=199,
        groupings=(
            "sex",
            "school",
            "address",
            "Medu_band",
            "Fedu_band",
            "sex::school",
            "sex::Medu_band",
            "address::Medu_band",
        ),
        table_counts={"S1": 23, "S2": 45, "S3": 45, "S4": 48},
        numeric_counts={
            "S1": (13, 13, 13),
            "S2": (13, 13, 13),
            "S3": (39, 39, 39),
            "S4": (39, 39, 39),
        },
    ),
    "oulad_week8": InstanceSpec(
        week=8,
        train_n=(18_488, 18_490, 18_489),
        test_n=(7_925, 7_923, 7_924),
        train_group_n=16_818,
        test_group_n=7_209,
        groupings=(
            "gender",
            "disability",
            "highest_education3",
            "imd_band3",
            "age_band",
            "disability::highest_education3",
            "gender::age_band",
            "imd_band3::highest_education3",
        ),
        table_counts={"S1": 12, "S2": 23, "S3": 23, "S4": 26},
        numeric_counts={
            "S1": (18, 18, 18),
            "S2": (18, 18, 18),
            "S3": (54, 54, 54),
            "S4": (54, 54, 54),
        },
    ),
    "mooc_harvardx_day28_50k": InstanceSpec(
        week="mooc_harvardx_day28_50k",
        train_n=(35_000, 35_000, 34_999),
        test_n=(15_000, 15_000, 15_001),
        train_group_n=34_363,
        test_group_n=14_728,
        groupings=(
            "gender",
            "education_level",
            "country_group",
            "age_band",
            "gender::education_level",
            "country_group::education_level",
            "gender::age_band",
        ),
        table_counts={"S1": 7, "S2": 13, "S3": 13, "S4": 16},
        numeric_counts={
            "S1": (2, 2, 2),
            "S2": (2, 2, 2),
            "S3": (6, 6, 6),
            "S4": (6, 6, 6),
        },
    ),
}

FAMILY_INSTANCES = {
    "uci": ("uci_both_early",),
    "oulad": ("oulad_week8",),
    "mooc": ("mooc_harvardx_day28_50k",),
}

# Counts are deliberately fixed to the clean, current processed datasets. Card-level
# checks below independently verify every released table and numeric-moment key.
EXPECTED_ROWS = {
    ("uci", "summary"): {
        "model_metrics.csv": 336,
        "summary_fidelity.csv": 3330,
        "numeric_fidelity.csv": 2223,
        "dashboard_metrics.csv": 648,
        "fairness_metrics.csv": 2016,
        "disclosure_metrics.csv": 81,
        "results_long.csv": 324,
        "runtime_metrics.csv": 84,
    },
    ("oulad", "summary"): {
        "model_metrics.csv": 348,
        "summary_fidelity.csv": 1815,
        "numeric_fidelity.csv": 3240,
        "dashboard_metrics.csv": 672,
        "fairness_metrics.csv": 2088,
        "disclosure_metrics.csv": 84,
        "results_long.csv": 336,
        "runtime_metrics.csv": 87,
    },
    ("mooc", "summary"): {
        "model_metrics.csv": 348,
        "summary_fidelity.csv": 1065,
        "numeric_fidelity.csv": 360,
        "dashboard_metrics.csv": 588,
        "fairness_metrics.csv": 1827,
        "disclosure_metrics.csv": 84,
        "results_long.csv": 336,
        "runtime_metrics.csv": 87,
    },
    ("uci", "raw"): {
        "model_metrics.csv": 144,
        "summary_fidelity.csv": 1584,
        "numeric_fidelity.csv": 1287,
        "dashboard_metrics.csv": 264,
        "fairness_metrics.csv": 864,
        "disclosure_metrics.csv": 33,
        "privacy_metrics.csv": 33,
        "results_long.csv": 132,
        "runtime_metrics.csv": 36,
    },
    ("oulad", "raw"): {
        "model_metrics.csv": 144,
        "summary_fidelity.csv": 858,
        "numeric_fidelity.csv": 1782,
        "dashboard_metrics.csv": 264,
        "fairness_metrics.csv": 864,
        "disclosure_metrics.csv": 33,
        "privacy_metrics.csv": 33,
        "results_long.csv": 132,
        "runtime_metrics.csv": 36,
    },
    ("mooc", "raw"): {
        "model_metrics.csv": 144,
        "summary_fidelity.csv": 528,
        "numeric_fidelity.csv": 198,
        "dashboard_metrics.csv": 231,
        "fairness_metrics.csv": 756,
        "disclosure_metrics.csv": 33,
        "privacy_metrics.csv": 33,
        "results_long.csv": 132,
        "runtime_metrics.csv": 36,
    },
    ("uci", "tabddpm"): {
        "model_metrics.csv": 24,
        "summary_fidelity.csv": 144,
        "numeric_fidelity.csv": 117,
        "dashboard_metrics.csv": 24,
        "fairness_metrics.csv": 144,
        "disclosure_metrics.csv": 3,
        "privacy_metrics.csv": 3,
        "results_long.csv": 12,
        "runtime_metrics.csv": 6,
    },
    ("oulad", "tabddpm"): {
        "model_metrics.csv": 24,
        "summary_fidelity.csv": 78,
        "numeric_fidelity.csv": 162,
        "dashboard_metrics.csv": 24,
        "fairness_metrics.csv": 144,
        "disclosure_metrics.csv": 3,
        "privacy_metrics.csv": 3,
        "results_long.csv": 12,
        "runtime_metrics.csv": 6,
    },
    ("mooc", "tabddpm"): {
        "model_metrics.csv": 24,
        "summary_fidelity.csv": 48,
        "numeric_fidelity.csv": 18,
        "dashboard_metrics.csv": 21,
        "fairness_metrics.csv": 126,
        "disclosure_metrics.csv": 3,
        "privacy_metrics.csv": 3,
        "results_long.csv": 12,
        "runtime_metrics.csv": 6,
    },
}

PRIVACY_NUMERIC_COLUMNS = (
    "exact_train_match_rate",
    "train_record_reproduction_rate",
    "categorical_train_match_rate",
    "categorical_train_reproduction_rate",
    "full_profile_low_support_rate",
    "full_profile_unsupported_rate",
    "dcr_train_p01",
    "dcr_train_p05",
    "dcr_train_median",
    "dcr_privacy_gap_mean",
    "train_closer_rate",
    "raw_train_closer_rate",
    "nndr_train_median",
    "mia_dcr_auc",
    "mia_dcr_advantage",
    "learned_neighbor_mia_auc",
    "learned_neighbor_mia_advantage",
    "learned_neighbor_mia_best_feature_auc",
    "learned_neighbor_mia_best_feature_advantage",
)

PAPER_MAIN_TABLES = (
    "table_01_dataset_task_summary.csv",
    "table_02_main_results_by_method_level.csv",
    "table_03_summit_release_frontier.csv",
    "table_04_raw_oracle_tstr.csv",
    "table_05_exact_privacy_metrics.csv",
    "table_06_downstream_model_robustness.csv",
    "table_07_runtime_metrics.csv",
)

PAPER_MAIN_FIGURES = (
    "fig_01_problem_summary_card.png",
    "fig_02_summary_richness_tradeoff.png",
    "fig_03_method_evidence_matrix.png",
    "fig_04_utility_risk_frontier.png",
    "fig_05_dashboard_fairness_fidelity.png",
    "fig_06_oulad_week8_utility.png",
    "fig_07_raw_oracle_tstr.png",
    "fig_08_exact_empirical_privacy.png",
)


@dataclass(frozen=True)
class PhaseSpec:
    family: str
    kind: str
    directory_names: tuple[str, ...]

    @property
    def instances(self) -> tuple[str, ...]:
        return FAMILY_INSTANCES[self.family]

    @property
    def methods(self) -> tuple[str, ...]:
        if self.kind == "summary":
            controlled = CONTROLLED_METHODS if self.family in {"oulad", "mooc"} else ()
            return LOCAL_METHODS + controlled + EXTERNAL_METHODS
        if self.kind == "tabddpm":
            return TABDDPM_METHODS
        return RAW_REFERENCE_METHODS

    @property
    def levels(self) -> tuple[str, ...]:
        return LEVELS if self.kind == "summary" else ("S4",)

    @property
    def label(self) -> str:
        return f"{self.family}-{self.kind}"


PHASES = tuple(
    PhaseSpec(family, "summary", (f"{family}_summary_grid",))
    for family in ("uci", "oulad", "mooc")
) + tuple(
    PhaseSpec(
        family,
        "raw",
        (f"{family}_s4_raw_references",),
    )
    for family in ("uci", "oulad", "mooc")
) + tuple(
    PhaseSpec(
        family,
        "tabddpm",
        (f"{family}_s4_tabddpm_reference",),
    )
    for family in ("uci", "oulad", "mooc")
)


@dataclass
class AuditReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


@dataclass
class PhaseData:
    spec: PhaseSpec
    path: Path
    config: dict[str, Any]
    cards: dict[tuple[str, int, str], dict[str, Any]]
    tables: dict[str, pd.DataFrame]


def _audit_llm_validation_manifest(root: Path, report: AuditReport) -> None:
    path = root / "llm_validation_manifest.json"
    if not path.is_file():
        report.error(f"LLM provenance: missing validation manifest {path}")
        return
    manifest = _strict_json_file(path, report, "LLM provenance")
    if manifest is None:
        return
    expected_header = {
        "schema_version": 2,
        "replicate_seeds": list(SEEDS),
        "statistical_unit": "learner_disjoint_replicate",
        "api_artifact_seed_role": "legacy_external_generation_provenance_only",
        "expected_files": 27,
        "accepted_files": 27,
    }
    for key, expected in expected_header.items():
        if manifest.get(key) != expected:
            report.error(
                f"LLM provenance: manifest[{key!r}]={manifest.get(key)!r}, "
                f"expected {expected!r}"
            )
    records = manifest.get("records")
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        report.error("LLM provenance: records must be a list of objects")
        return
    expected_records = {
        (instance, provider, seed)
        for instances in FAMILY_INSTANCES.values()
        for instance in instances
        for provider in ("chatgpt", "deepseek", "grok")
        for seed in SEEDS
    }
    observed_records: set[tuple[str, str, int]] = set()
    for index, record in enumerate(records):
        seed = _normal_seed(record.get("replicate_seed"))
        key = (
            str(record.get("dataset_instance", "")),
            str(record.get("provider", "")).strip().lower(),
            -1 if seed is None else seed,
        )
        if key in observed_records:
            report.error(f"LLM provenance: duplicate record {key}")
        observed_records.add(key)
        expected_file = f"{key[0]}_replicate{key[2]}_S4.csv"
        invalid = []
        if key not in expected_records:
            invalid.append("record key")
        if record.get("api_artifact_seed") != LEGACY_API_ARTIFACT_SEEDS.get(key[2]):
            invalid.append("API-artifact seed")
        if record.get("api_artifact_seed_role") != "legacy_external_generation_provenance_only":
            invalid.append("API-artifact seed role")
        if Path(str(record.get("file", ""))).name != expected_file:
            invalid.append("filename")
        if record.get("status") != "accepted":
            invalid.append("status")
        if not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")).lower()):
            invalid.append("SHA-256")
        card_path = (
            root
            / next(
                (spec.directory_names[0] for spec in PHASES if spec.kind == "summary" and key[0] in spec.instances),
                "",
            )
            / "cards"
            / f"{key[0]}_seed{key[2]}_S4.json"
        )
        if card_path.is_file() and record.get("card_sha256") != hashlib.sha256(card_path.read_bytes()).hexdigest():
            invalid.append("Card SHA-256")
        if invalid:
            report.error(
                f"LLM provenance: record {index}/{key} has invalid {', '.join(invalid)}; "
                "the 101/202/303 field is provenance only, never an experimental RNG stream"
            )
    if observed_records != expected_records:
        report.error(
            "LLM provenance: record coverage mismatch; "
            f"missing={_sample_items(expected_records - observed_records)}, "
            f"extra={_sample_items(observed_records - expected_records)}"
        )


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON object key {key!r}")
        out[key] = value
    return out


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_strict_object,
        parse_constant=_reject_json_constant,
    )


def _strict_json_file(path: Path, report: AuditReport, context: str) -> dict[str, Any] | None:
    try:
        value = _strict_json_loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.error(f"{context}: invalid strict JSON in {path}: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(value, dict):
        report.error(f"{context}: JSON root must be an object: {path}")
        return None
    return value


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _as_bool(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, (float, np.floating)) and value in (0.0, 1.0):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _blank(value: Any) -> bool:
    return _is_missing(value) or str(value).strip() == ""


def _normal_level(value: Any) -> str:
    return "" if _is_missing(value) else str(value).strip()


def _normal_seed(value: Any) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    return int(number)


def _base_from_row(row: Mapping[str, Any]) -> tuple[str, int | None, str, str]:
    return (
        str(row.get("dataset_instance", "")),
        _normal_seed(row.get("seed")),
        _normal_level(row.get("summary_level")),
        str(row.get("method", "")).strip().lower(),
    )


def _model_key_from_row(
    row: Mapping[str, Any],
) -> tuple[str, int | None, str, str, str]:
    return (*_base_from_row(row), str(row.get("downstream_model", "")).strip().lower())


def _card_key_from_row(row: Mapping[str, Any]) -> tuple[str, int | None, str]:
    """Resolve the public Card used by a result row.

    Raw-access generators are reported at ``RAW`` but are evaluated against the
    S4 Card.  Keeping this lookup separate from the reported base key prevents
    their fidelity/disclosure rows from silently escaping Card-level checks.
    """

    reference_level = _normal_level(row.get("reference_summary_level"))
    if not reference_level:
        reference_level = _normal_level(row.get("summary_level"))
    return (
        str(row.get("dataset_instance", "")),
        _normal_seed(row.get("seed")),
        reference_level,
    )


def _expected_generated_bases(spec: PhaseSpec) -> set[tuple[str, int, str, str]]:
    bases: set[tuple[str, int, str, str]] = set()
    for instance in spec.instances:
        for seed in SEEDS:
            for level in spec.levels:
                for method in spec.methods:
                    if spec.kind == "summary":
                        if method in EXTERNAL_METHODS and level != "S4":
                            continue
                        if method in CONTROLLED_METHODS and level != "S3":
                            continue
                    reported_level = level if method in ALL_SUMMARY_METHODS else "RAW"
                    bases.add((instance, seed, reported_level, method))
    return bases


def _expected_model_bases(spec: PhaseSpec) -> set[tuple[str, int, str, str]]:
    generated = _expected_generated_bases(spec)
    real = {(instance, seed, "RAW", "real") for instance in spec.instances for seed in SEEDS}
    return generated | real


def _expected_model_keys(
    bases: Iterable[tuple[str, int, str, str]],
    models: Sequence[str] = DOWNSTREAM_MODEL_ROWS,
) -> set[tuple[str, int, str, str, str]]:
    return {(*base, model) for base in bases for model in models}


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sample_items(values: Iterable[Any], limit: int = 5) -> str:
    items = sorted((repr(value) for value in values))
    if len(items) > limit:
        return ", ".join(items[:limit]) + f", ... (+{len(items) - limit})"
    return ", ".join(items)


def _require_columns(
    df: pd.DataFrame,
    columns: Sequence[str],
    report: AuditReport,
    context: str,
) -> bool:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        report.error(f"{context}: missing columns {missing}")
        return False
    return True


def _check_no_duplicate_keys(
    df: pd.DataFrame,
    columns: Sequence[str],
    report: AuditReport,
    context: str,
) -> None:
    if not _require_columns(df, columns, report, context):
        return
    duplicated = df.duplicated(list(columns), keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, list(columns)].head(5).to_dict(orient="records")
        report.error(f"{context}: {int(duplicated.sum())} rows have duplicate natural keys; examples={examples}")


def _check_base_set(
    df: pd.DataFrame,
    expected: set[tuple[str, int, str, str]],
    report: AuditReport,
    context: str,
) -> None:
    if not _require_columns(df, BASE_COLUMNS, report, context):
        return
    observed = {_base_from_row(row) for row in df[list(BASE_COLUMNS)].to_dict(orient="records")}
    missing = expected - observed
    extra = observed - expected
    if missing:
        report.error(f"{context}: missing base combinations: {_sample_items(missing)}")
    if extra:
        report.error(f"{context}: unexpected base combinations: {_sample_items(extra)}")


def _locate_phase(root: Path, spec: PhaseSpec, report: AuditReport) -> Path | None:
    present = [root / name for name in spec.directory_names if (root / name).is_dir()]
    if not present:
        report.error(f"{spec.label}: missing phase directory; expected one of {list(spec.directory_names)}")
        return None
    if len(present) > 1:
        report.error(f"{spec.label}: multiple phase aliases present: {[str(path) for path in present]}")
        return None
    return present[0]


def _audit_config(
    path: Path,
    spec: PhaseSpec,
    oracle_epochs: int,
    report: AuditReport,
) -> dict[str, Any] | None:
    config_path = path / "run_config.json"
    if not config_path.is_file():
        report.error(f"{spec.label}: missing {config_path}")
        return None
    config = _strict_json_file(config_path, report, spec.label)
    if config is None:
        return None

    expected = {
        "dataset": spec.family,
        "summary_levels": list(spec.levels),
        "methods": list(spec.methods),
        "models": list(DOWNSTREAM_MODELS),
        "seeds": list(SEEDS),
        "min_cell": 10,
        "test_size": 0.30,
        "n_synthetic_multiplier": 1.0,
        "include_oracles": spec.kind in {"raw", "tabddpm"},
        "save_synthetic": True,
        "compute_privacy": spec.kind in {"raw", "tabddpm"},
        "oracle_epochs": oracle_epochs,
        "oracle_batch_size": "auto",
        "oracle_enable_gpu": True,
        "split_strategy": "learner_group_disjoint",
        "split_candidate_search": 512,
        "seed_protocol": "prespecified_replicates_with_named_streams",
        "replicate_seeds": list(SEEDS),
        "split_seed_rule": "replicate_seed_identity",
        "synthesis_stream": "synthesis",
        "synthesis_stream_seeds": {
            str(seed): int(synthesis_stream_seed(seed)) for seed in SEEDS
        },
        "random_stream_derivation": STREAM_DERIVATION,
        "card_storage": "verified_sha256_reference",
        "downstream_reporting": "per_model_plus_unweighted_macro_average",
        "privacy_numeric_range_reference": "train_only",
        "privacy_proximity_comparison": "deterministic_equal_row_pools",
        "privacy_learned_neighbor_cv": "stratified_group",
        "privacy_exact_match_scope": "target_categorical_numeric_strict",
        "privacy_categorical_match_scope": "target_and_categorical",
        "runtime_clock": "time.perf_counter",
        "runtime_cached_cohort_policy": "load_time_only_not_original_training_time",
        "numeric_sampling": "stratified_released_quantiles",
        "numeric_feature_typing": "token_and_released_bounds",
        "numeric_missingness": "largest_remainder_exact",
        "ipf_constraint_order": "arity_then_table_name_then_dimensions",
    }
    for key, value in expected.items():
        if config.get(key) != value:
            report.error(f"{spec.label}: run_config[{key!r}]={config.get(key)!r}, expected {value!r}")
    if spec.family == "oulad" and config.get("oulad_weeks") != [8]:
        report.error(
            f"{spec.label}: run_config['oulad_weeks']={config.get('oulad_weeks')!r}, "
            "expected [8]"
        )
    if spec.family == "mooc" and config.get("mooc_followup_days") != 28:
        report.error(
            f"{spec.label}: run_config['mooc_followup_days']="
            f"{config.get('mooc_followup_days')!r}, expected 28"
        )
    reference_dir = config.get("card_reference_dir")
    if _blank(reference_dir):
        report.error(f"{spec.label}: phase must record card_reference_dir for preserved Cards")
    if spec.kind == "tabddpm":
        tabddpm_expected = {
            "tabddpm_training_steps": 5_000,
            "tabddpm_batch_size": 1_024,
            "tabddpm_num_timesteps": 1_000,
            "tabddpm_missing_imputation": "median",
            "tabddpm_conditional_generation": True,
            "tabddpm_full_determinism": True,
            "tabddpm_training_row_order": "seeded_permutation_before_fit",
            "tabddpm_require_gpu": True,
        }
        for key, value in tabddpm_expected.items():
            if config.get(key) != value:
                report.error(
                    f"{spec.label}: run_config[{key!r}]={config.get(key)!r}, expected {value!r}"
                )
    return config


def _expected_card_keys(spec: PhaseSpec) -> set[tuple[str, int, str]]:
    return {
        (instance, seed, level)
        for instance in spec.instances
        for seed in SEEDS
        for level in spec.levels
    }


def _recursive_forbidden_card_keys(value: Any, prefix: str = "") -> list[str]:
    forbidden_names = {
        "_evaluation_release_report",
        "min_cell_raw",
        "raw_min_cell_before_suppression",
        "numeric_raw_min_observed_before_suppression",
    }
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key) in forbidden_names:
                found.append(path)
            found.extend(_recursive_forbidden_card_keys(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_recursive_forbidden_card_keys(child, f"{prefix}[{index}]"))
    return found


def _audit_public_card_release(
    card: Mapping[str, Any],
    instance: str,
    level: str,
    report: AuditReport,
    context: str,
) -> None:
    forbidden = _recursive_forbidden_card_keys(card)
    if forbidden:
        report.error(f"{context}: public card exposes evaluator-only raw minima at {forbidden[:5]}")
    if "person_id" in json.dumps(card, ensure_ascii=False, sort_keys=True):
        report.error(f"{context}: public card exposes the split-only learner identifier")

    policy = card.get("policy", {})
    min_cell = policy.get("min_cell") if isinstance(policy, dict) else None
    if not isinstance(min_cell, int) or isinstance(min_cell, bool) or min_cell != 10:
        report.error(f"{context}: invalid public min_cell={min_cell!r}; expected 10")
        min_cell = 10

    moments = card.get("numeric_moments", [])
    if not isinstance(moments, list):
        report.error(f"{context}: numeric_moments must be a list")
        return
    malformed_moments = [index for index, moment in enumerate(moments) if not isinstance(moment, dict)]
    if malformed_moments:
        report.error(
            f"{context}: numeric_moments contains non-object records at {malformed_moments[:5]}"
        )
    correlation_rows = [
        index
        for index, moment in enumerate(moments)
        if isinstance(moment, dict)
        and _normal_level(moment.get("group_dims")) == "GLOBAL_CORRELATION"
    ]
    if correlation_rows:
        report.error(
            f"{context}: S1-S4 must not contain correlation-extension records; "
            f"indices={correlation_rows[:5]}"
        )
    released_moments = [
        moment
        for moment in moments
        if isinstance(moment, dict) and _normal_level(moment.get("group_dims")) != "GLOBAL_CORRELATION"
    ]
    numeric_fields = ("mean", "std", "q25", "q50", "q75", "min", "max", "missing_rate")
    allowed_dims = {""}
    if level in {"S3", "S4"}:
        allowed_dims.add(str(card.get("target_col", "")))
    for index, moment in enumerate(released_moments):
        group_dims = str(moment.get("group_dims", ""))
        if group_dims not in allowed_dims:
            report.error(
                f"{context}: numeric_moments[{index}] has forbidden {level} "
                f"conditioning scope {group_dims!r}; allowed={sorted(allowed_dims)}"
            )
        n_observed = _normal_seed(moment.get("n_observed"))
        n_group = _normal_seed(moment.get("n"))
        if n_observed is None or n_observed < min_cell:
            report.error(f"{context}: numeric_moments[{index}] n_observed={moment.get('n_observed')!r} < k={min_cell}")
        if n_group is None or n_observed is None or n_group < n_observed:
            report.error(
                f"{context}: numeric_moments[{index}] invalid n/n_observed="
                f"{moment.get('n')!r}/{moment.get('n_observed')!r}"
            )
        numeric_values: dict[str, float] = {}
        for field_name in numeric_fields:
            try:
                number = float(moment.get(field_name))
            except (TypeError, ValueError):
                number = math.nan
            numeric_values[field_name] = number
            if not math.isfinite(number):
                report.error(f"{context}: numeric_moments[{index}].{field_name} is not finite")
        if math.isfinite(numeric_values["std"]) and numeric_values["std"] < 0:
            report.error(f"{context}: numeric_moments[{index}].std is negative")
        if math.isfinite(numeric_values["missing_rate"]) and not 0 <= numeric_values["missing_rate"] <= 1:
            report.error(f"{context}: numeric_moments[{index}].missing_rate is outside [0,1]")
        order = [numeric_values[name] for name in ("min", "q25", "q50", "q75", "max")]
        if all(math.isfinite(value) for value in order) and any(
            left > right + 1e-12 for left, right in zip(order, order[1:])
        ):
            report.error(f"{context}: numeric_moments[{index}] quantiles are not monotone")

    release_report = card.get("release_report")
    if not isinstance(release_report, list) or not all(isinstance(item, dict) for item in release_report):
        report.error(f"{context}: release_report must be a list of objects")
        return
    numeric_reports = [item for item in release_report if item.get("release_type") == "numeric_moment"]
    expected_names = {"numeric_moments::global"}
    if level in {"S3", "S4"}:
        expected_names.add("numeric_moments::target")
    observed_names = {str(item.get("name", "")) for item in numeric_reports}
    if observed_names != expected_names or len(numeric_reports) != len(expected_names):
        report.error(
            f"{context}: numeric release_report mismatch; "
            f"missing={sorted(expected_names - observed_names)}, extra={sorted(observed_names - expected_names)}"
        )

    total_released = 0
    for index, item in enumerate(numeric_reports):
        required = {
            "name",
            "release_type",
            "dims",
            "total_cells",
            "released_cells",
            "suppressed_cells",
            "suppression_rate",
            "min_cell_released",
            "small_cell_count",
            "small_cell_rate",
        }
        missing = required - set(item)
        if missing:
            report.error(f"{context}: numeric release_report[{index}] missing fields {sorted(missing)}")
            continue
        total = _normal_seed(item.get("total_cells"))
        released = _normal_seed(item.get("released_cells"))
        suppressed = _normal_seed(item.get("suppressed_cells"))
        small = _normal_seed(item.get("small_cell_count"))
        minimum = _normal_seed(item.get("min_cell_released"))
        if None in {total, released, suppressed, small, minimum}:
            report.error(f"{context}: numeric release_report[{index}] has non-integral burden counts")
            continue
        assert total is not None and released is not None and suppressed is not None
        assert small is not None and minimum is not None
        if min(total, released, suppressed, small, minimum) < 0:
            report.error(f"{context}: numeric release_report[{index}] has negative burden counts")
        if released + suppressed != total or small != suppressed:
            report.error(f"{context}: numeric release_report[{index}] burden counts do not reconcile")
        if released > 0 and minimum < min_cell:
            report.error(f"{context}: numeric release_report[{index}] min_cell_released={minimum} < {min_cell}")
        if released == 0 and minimum != 0:
            report.error(f"{context}: numeric release_report[{index}] empty release must have min_cell_released=0")
        expected_rate = suppressed / total if total else 0.0
        for rate_name in ("suppression_rate", "small_cell_rate"):
            try:
                rate = float(item.get(rate_name))
            except (TypeError, ValueError):
                rate = math.nan
            if not math.isfinite(rate) or not 0 <= rate <= 1 or not math.isclose(
                rate, expected_rate, rel_tol=1e-12, abs_tol=1e-12
            ):
                report.error(
                    f"{context}: numeric release_report[{index}].{rate_name}={item.get(rate_name)!r}, "
                    f"expected {expected_rate}"
                )
        total_released += released
    if total_released != len(released_moments):
        report.error(
            f"{context}: numeric release burden says {total_released} released moments, "
            f"card contains {len(released_moments)}"
        )


def _audit_card_contract(
    card: Mapping[str, Any],
    card_path: Path,
    key: tuple[str, int, str],
    report: AuditReport,
    context: str,
) -> None:
    """Validate one canonical Card, including the S3/S4 numeric contract."""

    instance, seed, level = key
    instance_spec = INSTANCE_SPECS[instance]
    if card.get("dataset_name") != instance:
        report.error(f"{context}: dataset_name={card.get('dataset_name')!r}, expected {instance!r}")
    if card.get("level") != level:
        report.error(f"{context}: level={card.get('level')!r}, expected {level!r}")
    expected_train_n = instance_spec.train_n[seed]
    if card.get("n") != expected_train_n:
        report.error(f"{context}: n={card.get('n')!r}, expected {expected_train_n}")
    policy = card.get("policy", {})
    if not isinstance(policy, dict) or policy.get("min_cell") != 10:
        report.error(f"{context}: does not record min_cell=10")

    try:
        physical_bytes = card_path.read_bytes()
        canonical_bytes = _canonical_json_bytes(card)
    except Exception as exc:
        report.error(
            f"{context}: cannot validate canonical compact serialization: "
            f"{type(exc).__name__}: {exc}"
        )
    else:
        if physical_bytes != canonical_bytes:
            report.error(
                f"{context}: Card is not canonical compact JSON "
                f"(physical={len(physical_bytes)} bytes, canonical={len(canonical_bytes)} bytes)"
            )

    _audit_public_card_release(card, instance, level, report, context)

    table_map = card.get("tables")
    if not isinstance(table_map, dict):
        report.error(f"{context}: tables must be an object")
    else:
        released_tables = {
            name
            for name, table in table_map.items()
            if isinstance(table, dict)
            and isinstance(table.get("counts"), list)
            and table["counts"]
        }
        expected_table_count = instance_spec.table_counts[level]
        if len(released_tables) != expected_table_count:
            report.error(
                f"{context}: has {len(released_tables)} nonempty tables, "
                f"expected {expected_table_count}"
            )

    moments = card.get("numeric_moments")
    if not isinstance(moments, list):
        # The public-release audit already records this malformed field.
        return
    fidelity_moments = [
        moment
        for moment in moments
        if isinstance(moment, dict)
        and _normal_level(moment.get("group_dims")) != "GLOBAL_CORRELATION"
    ]
    expected_moment_count = instance_spec.numeric_counts[level][seed]
    if len(fidelity_moments) != expected_moment_count:
        report.error(
            f"{context}: has {len(fidelity_moments)} numeric moments, "
            f"expected {expected_moment_count}"
        )

    numeric_cols_value = card.get("numeric_cols")
    if not isinstance(numeric_cols_value, list) or not all(
        isinstance(feature, str) and feature for feature in numeric_cols_value
    ):
        report.error(f"{context}: numeric_cols must be a list of nonempty strings")
        numeric_cols: list[str] = []
    else:
        numeric_cols = list(numeric_cols_value)
        if len(numeric_cols) != len(set(numeric_cols)):
            report.error(f"{context}: numeric_cols contains duplicates")
    expected_global_count = instance_spec.numeric_counts["S1"][seed]
    if len(numeric_cols) != expected_global_count:
        report.error(
            f"{context}: numeric_cols has {len(numeric_cols)} features, "
            f"expected {expected_global_count}"
        )

    target_col = str(card.get("target_col", ""))
    allowed_scopes = {""} if level in {"S1", "S2"} else {"", target_col}
    scoped = {
        scope: [
            moment
            for moment in fidelity_moments
            if _normal_level(moment.get("group_dims")) == scope
        ]
        for scope in allowed_scopes
    }
    unexpected_scopes = {
        _normal_level(moment.get("group_dims"))
        for moment in fidelity_moments
        if _normal_level(moment.get("group_dims")) not in allowed_scopes
    }
    if unexpected_scopes:
        report.error(f"{context}: forbidden numeric conditioning scopes {sorted(unexpected_scopes)}")

    moment_keys = [_moment_key(moment, target_col) for moment in fidelity_moments]
    if len(moment_keys) != len(set(moment_keys)):
        report.error(f"{context}: numeric_moments contains duplicate natural keys")
    global_features = [str(moment.get("feature", "")) for moment in scoped.get("", [])]
    if len(global_features) != len(numeric_cols) or set(global_features) != set(numeric_cols):
        report.error(
            f"{context}: global numeric moments must contain each numeric feature exactly once"
        )

    if level in {"S3", "S4"}:
        target_moments = scoped.get(target_col, [])
        target_table = table_map.get("target", {}) if isinstance(table_map, dict) else {}
        target_counts = target_table.get("counts", []) if isinstance(target_table, dict) else []
        released_targets = {
            _canonical_group_value(row.get(target_col), numeric=True)
            for row in target_counts
            if isinstance(row, dict) and target_col in row
        }
        if len(released_targets) != 2:
            report.error(
                f"{context}: {level} requires exactly two released target values; "
                f"found {len(released_targets)}"
            )
        target_values_by_feature: dict[str, set[tuple[str, Any]]] = {
            feature: set() for feature in numeric_cols
        }
        for moment in target_moments:
            feature = str(moment.get("feature", ""))
            target_values_by_feature.setdefault(feature, set()).add(
                _canonical_group_value(moment.get(target_col), numeric=True)
            )
        bad_features = {
            feature: values
            for feature, values in target_values_by_feature.items()
            if values != released_targets
        }
        if bad_features or len(target_moments) != 2 * len(numeric_cols):
            report.error(
                f"{context}: target-conditioned {level} moments must contain every numeric "
                f"feature once per released target; bad_features={list(bad_features)[:5]}"
            )


def _audit_cards(
    path: Path,
    spec: PhaseSpec,
    report: AuditReport,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    cards_dir = path / "cards"
    expected_keys = _expected_card_keys(spec)
    cards: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not cards_dir.is_dir():
        report.error(f"{spec.label}: missing cards directory {cards_dir}")
        return cards

    expected_paths = {
        cards_dir / f"{instance}_seed{seed}_{level}.json": (instance, seed, level)
        for instance, seed, level in expected_keys
    }
    actual_paths = set(cards_dir.glob("*.json"))
    missing_paths = set(expected_paths) - actual_paths
    extra_paths = actual_paths - set(expected_paths)
    if missing_paths:
        report.error(f"{spec.label}: missing cards: {_sample_items(path.name for path in missing_paths)}")
    if extra_paths:
        report.error(f"{spec.label}: unexpected cards: {_sample_items(path.name for path in extra_paths)}")

    manifest_path = path / "card_references.json"
    manifest_by_key: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not manifest_path.is_file():
        report.error(f"{spec.label}: missing preserved-Card manifest {manifest_path}")
    else:
        try:
            entries = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            report.error(
                f"{spec.label}: invalid preserved-Card manifest: {type(exc).__name__}: {exc}"
            )
            entries = []
        if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
            report.error(f"{spec.label}: preserved-Card manifest must be a list of objects")
            entries = []
        expected_fields = {
            "dataset_instance",
            "split_seed",
            "summary_level",
            "card_path",
            "card_sha256",
            "card_bytes",
        }
        for index, entry in enumerate(entries):
            if set(entry) != expected_fields:
                report.error(
                    f"{spec.label}: preserved-Card entry {index} fields mismatch; "
                    f"missing={sorted(expected_fields - set(entry))}, "
                    f"extra={sorted(set(entry) - expected_fields)}"
                )
            seed = _normal_seed(entry.get("split_seed"))
            key = (
                str(entry.get("dataset_instance", "")),
                -1 if seed is None else seed,
                _normal_level(entry.get("summary_level")),
            )
            if key in manifest_by_key:
                report.error(f"{spec.label}: duplicate preserved-Card entry {key}")
            manifest_by_key[key] = entry
        if set(manifest_by_key) != expected_keys:
            report.error(
                f"{spec.label}: preserved-Card manifest keys mismatch; "
                f"missing={_sample_items(expected_keys - set(manifest_by_key))}, "
                f"extra={_sample_items(set(manifest_by_key) - expected_keys)}"
            )

    for card_path, key in expected_paths.items():
        if not card_path.is_file():
            continue
        card = _strict_json_file(card_path, report, f"{spec.label} card")
        if card is None:
            continue
        cards[key] = card
        canonical = _canonical_json_bytes(card)
        try:
            physical = card_path.read_bytes()
        except Exception as exc:
            report.error(
                f"{spec.label}: cannot read preserved Card bytes at {card_path}: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if physical != canonical:
            report.error(f"{spec.label}: preserved Card {key} is not canonical compact JSON")
        entry = manifest_by_key.get(key)
        if entry is not None:
            expected_relative = f"cards/{card_path.name}"
            if str(entry.get("card_path", "")).replace("\\", "/") != expected_relative:
                report.error(
                    f"{spec.label}: preserved-Card entry {key} points to "
                    f"{entry.get('card_path')!r}, expected {expected_relative!r}"
                )
            if entry.get("card_sha256") != hashlib.sha256(canonical).hexdigest():
                report.error(f"{spec.label}: preserved-Card entry {key} SHA-256 mismatch")
            if _normal_seed(entry.get("card_bytes")) != len(canonical):
                report.error(f"{spec.label}: preserved-Card entry {key} byte count mismatch")
        _audit_card_contract(
            card,
            card_path,
            key,
            report,
            f"{spec.label}: {card_path.name}",
        )
    return cards


def _audit_card_references(
    root: Path,
    path: Path,
    spec: PhaseSpec,
    config: Mapping[str, Any],
    report: AuditReport,
) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Verify raw-phase card manifests and load their canonical summary cards."""

    cards_dir = path / "cards"
    if cards_dir.exists():
        entities = list(cards_dir.rglob("*")) if cards_dir.is_dir() else [cards_dir]
        report.error(
            f"{spec.label}: raw-access phase must not materialize a cards path; "
            f"found {cards_dir} with {len(entities)} nested entities"
        )
    stray_card_files = [
        candidate
        for candidate in path.rglob("*.json")
        if candidate.name not in {"run_config.json", "card_references.json"}
        and re.search(r"_seed\d+_S[1-4]\.json$", candidate.name)
    ]
    if stray_card_files:
        report.error(
            f"{spec.label}: raw-access phase materializes Card-like JSON files outside "
            f"the manifest; examples={_sample_items(item.relative_to(path) for item in stray_card_files)}"
        )

    manifest_path = path / "card_references.json"
    if not manifest_path.is_file():
        report.error(f"{spec.label}: missing card-reference manifest {manifest_path}")
        return {}
    try:
        entries = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        report.error(
            f"{spec.label}: invalid card-reference manifest: {type(exc).__name__}: {exc}"
        )
        return {}
    if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
        report.error(f"{spec.label}: card-reference manifest must be a list of objects")
        return {}

    expected_keys = _expected_card_keys(spec)
    cards: dict[tuple[str, int, str], dict[str, Any]] = {}
    allowed_root = root.resolve()
    canonical_cards_dir = (root / f"{spec.family}_summary_grid" / "cards").resolve()
    configured_reference_dir = str(config.get("card_reference_dir", "")).strip()
    if configured_reference_dir:
        configured_path = Path(configured_reference_dir)
        # Absolute run_config paths can become stale after the staging root is
        # atomically renamed.  The manifest's root-relative path remains the
        # authoritative, portable locator; for an absolute live path we can
        # still require it to name the canonical Card store.
        if configured_path.is_absolute() and configured_path.exists():
            if configured_path.resolve() != canonical_cards_dir:
                report.error(
                    f"{spec.label}: card_reference_dir resolves to {configured_path.resolve()}, "
                    f"expected {canonical_cards_dir}"
                )
    for index, entry in enumerate(entries):
        expected_fields = {
            "dataset_instance",
            "split_seed",
            "summary_level",
            "card_path",
            "card_sha256",
            "card_bytes",
        }
        if set(entry) != expected_fields:
            report.error(
                f"{spec.label}: card reference {index} manifest fields mismatch; "
                f"missing={sorted(expected_fields - set(entry))}, "
                f"extra={sorted(set(entry) - expected_fields)}"
            )
        key = (
            str(entry.get("dataset_instance", "")),
            _normal_seed(entry.get("split_seed")),
            _normal_level(entry.get("summary_level")),
        )
        if key[1] is None:
            report.error(f"{spec.label}: card reference {index} has invalid split_seed")
            continue
        normalized_key = (key[0], int(key[1]), key[2])
        if normalized_key in cards:
            report.error(f"{spec.label}: duplicate card reference {normalized_key}")
            continue
        if normalized_key not in expected_keys:
            report.error(f"{spec.label}: unexpected card-reference key {normalized_key}")
            continue
        relative = str(entry.get("card_path", ""))
        if not relative or Path(relative).is_absolute():
            report.error(
                f"{spec.label}: card reference {normalized_key} must use a nonempty relative card_path"
            )
            continue
        referenced_path = (path / relative).resolve()
        try:
            referenced_path.relative_to(allowed_root)
        except ValueError:
            report.error(
                f"{spec.label}: card reference escapes experiment root: {relative!r}"
            )
            continue
        expected_path = (
            canonical_cards_dir
            / f"{normalized_key[0]}_seed{normalized_key[1]}_{normalized_key[2]}.json"
        ).resolve()
        if referenced_path != expected_path:
            report.error(
                f"{spec.label}: card reference {normalized_key} points to {referenced_path}, "
                f"expected canonical path {expected_path}"
            )
            continue
        if not referenced_path.is_file():
            report.error(f"{spec.label}: referenced card is missing: {referenced_path}")
            continue
        card = _strict_json_file(referenced_path, report, f"{spec.label} card reference")
        if card is None:
            continue
        canonical = _canonical_json_bytes(card)
        try:
            physical = referenced_path.read_bytes()
        except Exception as exc:
            report.error(
                f"{spec.label}: cannot read referenced Card bytes at {referenced_path}: "
                f"{type(exc).__name__}: {exc}"
            )
            continue
        if physical != canonical:
            report.error(
                f"{spec.label}: referenced Card {normalized_key} is not canonical compact JSON"
            )
        observed_hash = hashlib.sha256(canonical).hexdigest()
        if entry.get("card_sha256") != observed_hash:
            report.error(
                f"{spec.label}: card reference {normalized_key} SHA-256 mismatch"
            )
        if _normal_seed(entry.get("card_bytes")) != len(canonical):
            report.error(
                f"{spec.label}: card reference {normalized_key} byte count mismatch"
            )
        _audit_card_contract(
            card,
            referenced_path,
            normalized_key,
            report,
            f"{spec.label}: referenced {referenced_path.name}",
        )
        cards[normalized_key] = card

    observed_keys = set(cards)
    if observed_keys != expected_keys:
        report.error(
            f"{spec.label}: card-reference keys mismatch; "
            f"missing={_sample_items(expected_keys - observed_keys)}, "
            f"extra={_sample_items(observed_keys - expected_keys)}"
        )
    return cards


def _read_tables(
    path: Path,
    spec: PhaseSpec,
    config: Mapping[str, Any],
    report: AuditReport,
) -> dict[str, pd.DataFrame]:
    tables_dir = path / "tables"
    tables: dict[str, pd.DataFrame] = {}
    if not tables_dir.is_dir():
        report.error(f"{spec.label}: missing tables directory {tables_dir}")
        return tables

    privacy_expected = spec.kind == "raw" or (
        spec.kind == "tabddpm" and config.get("compute_privacy") is True
    )
    expected_names = set(
        TABLE_FILES
        if privacy_expected
        else (name for name in TABLE_FILES if name != "privacy_metrics.csv")
    )
    actual_names = {item.name for item in tables_dir.glob("*.csv") if item.is_file()}
    missing = expected_names - actual_names
    extra = actual_names - expected_names
    if missing:
        report.error(f"{spec.label}: missing CSV files: {_sample_items(missing)}")
    if extra:
        report.error(f"{spec.label}: unexpected CSV files: {_sample_items(extra)}")

    for name in sorted(expected_names & actual_names):
        csv_path = tables_dir / name
        try:
            frame = pd.read_csv(csv_path, low_memory=False)
        except Exception as exc:
            report.error(f"{spec.label}/{name}: cannot read CSV: {type(exc).__name__}: {exc}")
            continue
        if any(str(column).startswith("Unnamed:") for column in frame.columns):
            report.error(f"{spec.label}/{name}: contains unnamed index columns")
        tables[name] = frame

    if not privacy_expected and (tables_dir / "privacy_metrics.csv").exists():
        report.error(f"{spec.label}: run_config disables privacy but privacy_metrics.csv is present")
    return tables


def _audit_access_and_week(
    df: pd.DataFrame,
    spec: PhaseSpec,
    report: AuditReport,
    context: str,
) -> None:
    required = (
        "dataset_instance",
        "method",
        "access",
        "week",
        "summary_level",
        "reference_summary_level",
    )
    if not _require_columns(df, required, report, context):
        return
    bad_access = []
    bad_week = []
    bad_level = []
    for index, row in df.iterrows():
        method = str(row["method"]).strip().lower()
        expected_access = ACCESS_BY_METHOD.get(method)
        if expected_access is None or str(row["access"]).strip() != expected_access:
            bad_access.append((int(index), method, row["access"], expected_access))
        instance = str(row["dataset_instance"])
        if instance not in INSTANCE_SPECS:
            bad_week.append((int(index), instance, row["week"], "unknown instance"))
            continue
        expected_week = INSTANCE_SPECS[instance].week
        observed_week = row["week"]
        if isinstance(expected_week, int):
            matches = _normal_seed(observed_week) == expected_week
        else:
            matches = str(observed_week) == expected_week
        if not matches:
            bad_week.append((int(index), instance, observed_week, expected_week))

        reported_level = _normal_level(row["summary_level"])
        reference_level = _normal_level(row["reference_summary_level"])
        if method == "real":
            expected_levels = ("RAW", "RAW")
        elif method in ALL_SUMMARY_METHODS:
            # Summary-only methods retain the Card level even when repeated in
            # the raw-reference/privacy phase.
            expected_reference = reported_level
            expected_levels = (reported_level, expected_reference)
            if reported_level not in spec.levels:
                expected_levels = (spec.levels[0] if len(spec.levels) == 1 else "S1-S4", "same")
        elif method in {"ctgan", "tvae", "tabddpm"}:
            expected_levels = ("RAW", "S4")
        else:
            expected_levels = ("<known method>", "<known reference>")

        valid_level = False
        if method == "real":
            valid_level = (reported_level, reference_level) == ("RAW", "RAW")
        elif method in ALL_SUMMARY_METHODS:
            valid_level = (
                reported_level in spec.levels
                and reference_level == reported_level
            )
        elif method in {"ctgan", "tvae", "tabddpm"}:
            valid_level = (
                reported_level == "RAW"
                and reference_level == "S4"
            )
        if not valid_level:
            bad_level.append(
                (
                    int(index),
                    method,
                    reported_level,
                    reference_level,
                    expected_levels,
                )
            )
    if bad_access:
        report.error(f"{context}: invalid method/access rows; examples={bad_access[:5]}")
    if bad_week:
        report.error(f"{context}: invalid instance/week rows; examples={bad_week[:5]}")
    if bad_level:
        report.error(
            f"{context}: invalid reported/reference summary levels; "
            f"examples={bad_level[:5]}"
        )


def _audit_learner_disjoint_split(
    df: pd.DataFrame,
    spec: PhaseSpec,
    report: AuditReport,
) -> None:
    context = f"{spec.label}/model_metrics.csv learner split"
    required = (
        "dataset_instance",
        "seed",
        "split_strategy",
        "split_group_col",
        "replicate_seed",
        "split_seed",
        "synthesis_stream",
        "synthesis_stream_seed",
        "random_stream_derivation",
        "n_train_groups",
        "n_test_groups",
        "group_overlap_count",
        "train_group_fingerprint",
        "test_group_fingerprint",
        "train_target_positive_rate",
        "test_target_positive_rate",
    )
    if not _require_columns(df, required, report, context):
        return

    fingerprint_pattern = re.compile(r"^[0-9a-f]{64}$")
    fingerprints_by_instance_seed: dict[tuple[str, int], tuple[str, str]] = {}
    for index, row in df.iterrows():
        instance = str(row["dataset_instance"])
        shape = INSTANCE_SPECS.get(instance)
        if shape is None:
            continue
        seed = _normal_seed(row["seed"])
        if seed is None or seed not in SEEDS:
            report.error(f"{context}: row {index} has invalid seed={row['seed']!r}")
            continue
        if str(row["split_strategy"]).strip() != "learner_group_disjoint":
            report.error(f"{context}: row {index} is not learner_group_disjoint")
        if str(row["split_group_col"]).strip() != "person_id":
            report.error(f"{context}: row {index} split_group_col={row['split_group_col']!r}, expected 'person_id'")
        if (
            _normal_seed(row["replicate_seed"]) != seed
            or _normal_seed(row["split_seed"]) != seed
            or str(row["synthesis_stream"]).strip() != "synthesis"
            or _normal_seed(row["synthesis_stream_seed"])
            != synthesis_stream_seed(seed)
            or str(row["random_stream_derivation"]).strip()
            != STREAM_DERIVATION
        ):
            report.error(
                f"{context}: row {index} does not match the canonical named-stream "
                f"contract for replicate={seed}"
            )
        if _normal_seed(row["group_overlap_count"]) != 0:
            report.error(f"{context}: row {index} has nonzero learner overlap")
        observed_groups = (
            _normal_seed(row["n_train_groups"]),
            _normal_seed(row["n_test_groups"]),
        )
        expected_groups = (shape.train_group_n, shape.test_group_n)
        if observed_groups != expected_groups:
            report.error(
                f"{context}: row {index} group counts={observed_groups}, expected={expected_groups}"
            )
        train_fingerprint = str(row["train_group_fingerprint"]).strip()
        test_fingerprint = str(row["test_group_fingerprint"]).strip()
        for column, value in (
            ("train_group_fingerprint", train_fingerprint),
            ("test_group_fingerprint", test_fingerprint),
        ):
            if not fingerprint_pattern.fullmatch(value):
                report.error(f"{context}: row {index} has invalid {column}={row[column]!r}")
        if train_fingerprint == test_fingerprint:
            report.error(
                f"{context}: row {index} has identical train/test group fingerprints"
            )

        split_key = (instance, seed)
        fingerprint_pair = (train_fingerprint, test_fingerprint)
        prior_pair = fingerprints_by_instance_seed.setdefault(split_key, fingerprint_pair)
        if prior_pair != fingerprint_pair:
            report.error(
                f"{context}: {instance}/seed={seed} has inconsistent split fingerprints "
                "across methods or summary levels"
            )
        for column in ("train_target_positive_rate", "test_target_positive_rate"):
            value = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
            if not np.isfinite(value) or not 0 <= float(value) <= 1:
                report.error(f"{context}: row {index} has invalid {column}={row[column]!r}")

def _audit_split_fingerprints_across_phases(
    phases: Mapping[tuple[str, str], PhaseData],
    report: AuditReport,
) -> None:
    """Require one paired learner assignment for every instance/seed across phases."""
    context = "cross-phase learner split"
    required = (
        "dataset_instance",
        "seed",
        "train_group_fingerprint",
        "test_group_fingerprint",
    )
    canonical: dict[tuple[str, int], tuple[tuple[str, str], str]] = {}

    for (family, kind), phase in phases.items():
        model = phase.tables.get("model_metrics.csv")
        if model is None or not set(required).issubset(model.columns):
            # Phase-level validation reports missing model tables/columns.
            continue
        phase_label = f"{family}-{kind}"
        for (instance_value, seed_value), rows in model.groupby(
            ["dataset_instance", "seed"], dropna=False
        ):
            instance = str(instance_value)
            seed = _normal_seed(seed_value)
            if seed is None:
                continue
            pairs = {
                (
                    str(row["train_group_fingerprint"]).strip(),
                    str(row["test_group_fingerprint"]).strip(),
                )
                for row in rows.to_dict(orient="records")
            }
            if len(pairs) != 1:
                # The within-phase check reports the detailed inconsistency.
                continue
            pair = next(iter(pairs))
            key = (instance, seed)
            prior = canonical.get(key)
            if prior is None:
                canonical[key] = (pair, phase_label)
                continue
            prior_pair, prior_phase = prior
            if pair != prior_pair:
                report.error(
                    f"{context}: {instance}/seed={seed} fingerprints differ between "
                    f"{prior_phase} and {phase_label}"
                )


def _audit_one_row_table(
    df: pd.DataFrame,
    expected_bases: set[tuple[str, int, str, str]],
    spec: PhaseSpec,
    report: AuditReport,
    name: str,
) -> None:
    context = f"{spec.label}/{name}"
    _check_no_duplicate_keys(df, BASE_COLUMNS, report, context)
    _check_base_set(df, expected_bases, report, context)
    _audit_access_and_week(df, spec, report, context)


def _audit_model_table(
    df: pd.DataFrame,
    expected_bases: set[tuple[str, int, str, str]],
    spec: PhaseSpec,
    report: AuditReport,
    name: str,
) -> None:
    context = f"{spec.label}/{name}"
    required = (*MODEL_KEY_COLUMNS, "n_downstream_models")
    if not _require_columns(df, required, report, context):
        return
    _check_no_duplicate_keys(df, MODEL_KEY_COLUMNS, report, context)
    _check_base_set(df, expected_bases, report, context)
    _audit_access_and_week(df, spec, report, context)

    expected_keys = _expected_model_keys(expected_bases)
    observed_keys = {
        _model_key_from_row(row)
        for row in df[list(MODEL_KEY_COLUMNS)].to_dict(orient="records")
    }
    missing = expected_keys - observed_keys
    extra = observed_keys - expected_keys
    if missing:
        report.error(f"{context}: missing downstream-model rows: {_sample_items(missing)}")
    if extra:
        report.error(f"{context}: unexpected downstream-model rows: {_sample_items(extra)}")

    for index, row in df.iterrows():
        model = str(row["downstream_model"]).strip().lower()
        observed_n = _normal_seed(row["n_downstream_models"])
        expected_n = len(DOWNSTREAM_MODELS) if model == "macro_average" else 1
        if observed_n != expected_n:
            report.error(
                f"{context}: row {index} n_downstream_models={row['n_downstream_models']!r}, "
                f"expected {expected_n} for {model!r}"
            )


def _audit_macro_rows(
    df: pd.DataFrame,
    spec: PhaseSpec,
    report: AuditReport,
    name: str,
) -> None:
    context = f"{spec.label}/{name}"
    if not _require_columns(df, MODEL_KEY_COLUMNS, report, context):
        return
    for base_values, rows in df.groupby(list(BASE_COLUMNS), dropna=False):
        names = set(rows["downstream_model"].astype(str).str.lower())
        if names != set(DOWNSTREAM_MODEL_ROWS):
            report.error(
                f"{context}: downstream model set mismatch at {base_values}: {sorted(names)}"
            )
            continue
        macro = rows.loc[rows["downstream_model"].astype(str).str.lower().eq("macro_average")]
        sources = rows.loc[rows["downstream_model"].astype(str).str.lower().isin(DOWNSTREAM_MODELS)]
        if len(macro) != 1 or len(sources) != len(DOWNSTREAM_MODELS):
            continue
        for metric in MODEL_METRICS:
            if metric not in rows.columns:
                continue
            expected = pd.to_numeric(sources[metric], errors="coerce").mean()
            observed = pd.to_numeric(macro[metric], errors="coerce").iloc[0]
            if np.isfinite(expected) or np.isfinite(observed):
                if not np.isclose(
                    observed,
                    expected,
                    rtol=1e-10,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    report.error(
                        f"{context}: incorrect unweighted macro {metric} at {base_values}: "
                        f"observed={observed!r}, expected={expected!r}"
                    )


def _status_map(
    model: pd.DataFrame,
    results: pd.DataFrame,
    spec: PhaseSpec,
    report: AuditReport,
) -> dict[tuple[Any, ...], str]:
    status_by_key: dict[tuple[Any, ...], str] = {}
    required = (*MODEL_KEY_COLUMNS, "evaluation_status", "failure_reason")
    if not _require_columns(model, required, report, f"{spec.label}/model_metrics.csv"):
        return status_by_key
    if not _require_columns(results, required, report, f"{spec.label}/results_long.csv"):
        return status_by_key

    model_rows = {
        _model_key_from_row(row): row for row in model.to_dict(orient="records")
    }
    result_rows = {
        _model_key_from_row(row): row for row in results.to_dict(orient="records")
    }
    generated_keys = _expected_model_keys(_expected_generated_bases(spec))

    for key in _expected_model_keys(_expected_model_bases(spec)):
        row = model_rows.get(key)
        if row is None:
            continue
        status = str(row.get("evaluation_status", "")).strip()
        status_by_key[key] = status
        base = key[:4]
        if key[4] == "macro_average":
            status_by_key[base] = status
        reason = row.get("failure_reason")
        if status not in ALLOWED_STATUSES:
            report.error(f"{spec.label}: {key} has unknown evaluation_status={status!r}")
        if status == "ok" and not _blank(reason):
            report.error(f"{spec.label}: {key} is ok but has failure_reason={reason!r}")
        if status != "ok" and _blank(reason):
            report.error(f"{spec.label}: {key} has status={status!r} without failure_reason")
        if base[3] == "real" and status != "ok":
            report.error(f"{spec.label}: raw real upper bound failed at {key}: {reason!r}")
        elif status in HARD_FAILURE_STATUSES:
            report.error(f"{spec.label}: hard experiment failure at {key}: {status}: {reason}")
        elif status in RECORDED_ORACLE_FAILURES:
            if spec.kind not in {"raw", "tabddpm"} or base[3] not in {"ctgan", "tvae", "tabddpm"}:
                report.error(f"{spec.label}: unexpected target-support failure at {key}: {status}: {reason}")
            else:
                report.warn(f"{spec.label}: recorded raw-oracle outcome at {key}: {status}: {reason}")

    for key in generated_keys:
        model_row = model_rows.get(key)
        result_row = result_rows.get(key)
        if model_row is None or result_row is None:
            continue
        model_status = str(model_row.get("evaluation_status", "")).strip()
        result_status = str(result_row.get("evaluation_status", "")).strip()
        if model_status != result_status:
            report.error(f"{spec.label}: model/results status mismatch at {key}: {model_status!r} != {result_status!r}")
        model_reason = "" if _blank(model_row.get("failure_reason")) else str(model_row.get("failure_reason")).strip()
        result_reason = "" if _blank(result_row.get("failure_reason")) else str(result_row.get("failure_reason")).strip()
        if model_reason != result_reason:
            report.error(f"{spec.label}: model/results failure_reason mismatch at {key}")
    return status_by_key


def _canonical_group_value(value: Any, numeric: bool) -> tuple[str, Any]:
    if _is_missing(value):
        return ("missing", None)
    if isinstance(value, np.generic):
        value = value.item()
    if numeric or isinstance(value, (int, float, np.integer, np.floating)):
        try:
            number = float(value)
        except (TypeError, ValueError):
            pass
        else:
            if math.isfinite(number):
                return ("number", int(number) if number.is_integer() else format(number, ".17g"))
    return ("string", str(value))


def _moment_key(record: Mapping[str, Any], target_col: str) -> tuple[Any, ...]:
    group_dims = _normal_level(record.get("group_dims"))
    dims = () if group_dims == "" else tuple(group_dims.split("|"))
    values = tuple(
        (dim, _canonical_group_value(record.get(dim), numeric=dim == target_col))
        for dim in dims
    )
    return (str(record.get("feature", "")), group_dims, values)


def _card_table_names(card: Mapping[str, Any]) -> set[str]:
    tables = card.get("tables", {})
    if not isinstance(tables, dict):
        return set()
    return {
        str(name)
        for name, table in tables.items()
        if isinstance(table, dict) and isinstance(table.get("counts"), list) and table["counts"]
    }


def _card_moment_keys(card: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    target_col = str(card.get("target_col", ""))
    moments = card.get("numeric_moments", [])
    if not isinstance(moments, list):
        return set()
    return {
        _moment_key(moment, target_col)
        for moment in moments
        if isinstance(moment, dict) and _normal_level(moment.get("group_dims")) != "GLOBAL_CORRELATION"
    }


def _audit_summary_fidelity(
    df: pd.DataFrame,
    spec: PhaseSpec,
    cards: Mapping[tuple[str, int, str], Mapping[str, Any]],
    report: AuditReport,
) -> None:
    context = f"{spec.label}/summary_fidelity.csv"
    key_columns = (*BASE_COLUMNS, "table")
    _check_no_duplicate_keys(df, key_columns, report, context)
    _check_base_set(df, _expected_generated_bases(spec), report, context)
    _audit_access_and_week(df, spec, report, context)
    if not _require_columns(df, key_columns, report, context):
        return
    observed: dict[tuple[str, int | None, str, str], set[str]] = {}
    card_key_by_base: dict[tuple[str, int | None, str, str], tuple[str, int | None, str]] = {}
    for row in df.to_dict(orient="records"):
        base = _base_from_row(row)
        observed.setdefault(base, set()).add(str(row["table"]))
        card_key_by_base.setdefault(base, _card_key_from_row(row))
    for base in _expected_generated_bases(spec):
        card = cards.get(card_key_by_base.get(base, base[:3]))
        if card is None or base not in observed:
            continue
        expected = _card_table_names(card)
        actual = observed.get(base, set())
        if actual != expected:
            report.error(
                f"{context}: table-key mismatch at {base}; "
                f"missing={_sample_items(expected - actual)}, extra={_sample_items(actual - expected)}"
            )


def _audit_numeric_fidelity(
    df: pd.DataFrame,
    spec: PhaseSpec,
    cards: Mapping[tuple[str, int, str], Mapping[str, Any]],
    report: AuditReport,
) -> None:
    context = f"{spec.label}/numeric_fidelity.csv"
    required = (*BASE_COLUMNS, "feature", "group_dims")
    _check_base_set(df, _expected_generated_bases(spec), report, context)
    _audit_access_and_week(df, spec, report, context)
    if not _require_columns(df, required, report, context):
        return

    bad_level = df["summary_level"].astype(str).isin(["S1", "S2"])
    conditional = df["group_dims"].fillna("").astype(str).ne("")
    if (bad_level & conditional).any():
        examples = df.loc[bad_level & conditional, list(BASE_COLUMNS) + ["feature", "group_dims"]].head(5)
        report.error(
            f"{context}: S1-S2 contain conditional numeric rows; "
            f"examples={examples.to_dict(orient='records')}"
        )

    observed: dict[tuple[str, int | None, str, str], list[tuple[Any, ...]]] = {}
    card_key_by_base: dict[tuple[str, int | None, str, str], tuple[str, int | None, str]] = {}
    for row in df.to_dict(orient="records"):
        base = _base_from_row(row)
        card_key = _card_key_from_row(row)
        card_key_by_base.setdefault(base, card_key)
        card = cards.get(card_key, {})
        target_col = str(card.get("target_col", ""))
        observed.setdefault(base, []).append(_moment_key(row, target_col))

    for base in _expected_generated_bases(spec):
        card = cards.get(card_key_by_base.get(base, base[:3]))
        if card is None or base not in observed:
            continue
        expected = _card_moment_keys(card)
        actual_list = observed.get(base, [])
        actual = set(actual_list)
        if len(actual_list) != len(actual):
            report.error(f"{context}: duplicate numeric natural keys at {base}: {len(actual_list) - len(actual)} duplicates")
        if actual != expected:
            report.error(
                f"{context}: numeric-moment key mismatch at {base}; "
                f"missing={_sample_items(expected - actual)}, extra={_sample_items(actual - expected)}"
            )


def _audit_grouped_table(
    df: pd.DataFrame,
    spec: PhaseSpec,
    name: str,
    report: AuditReport,
) -> None:
    context = f"{spec.label}/{name}"
    key_columns = (*BASE_COLUMNS, "grouping")
    _check_no_duplicate_keys(df, key_columns, report, context)
    _check_base_set(df, _expected_generated_bases(spec), report, context)
    _audit_access_and_week(df, spec, report, context)
    if not _require_columns(df, key_columns, report, context):
        return
    observed: dict[tuple[str, int | None, str, str], set[str]] = {}
    for row in df.to_dict(orient="records"):
        observed.setdefault(_base_from_row(row), set()).add(str(row["grouping"]))
    for base in _expected_generated_bases(spec):
        if base not in observed:
            continue
        expected = set(INSTANCE_SPECS[base[0]].groupings)
        actual = observed.get(base, set())
        if actual != expected:
            report.error(
                f"{context}: grouping mismatch at {base}; "
                f"missing={_sample_items(expected - actual)}, extra={_sample_items(actual - expected)}"
            )


def _audit_fairness(
    df: pd.DataFrame,
    spec: PhaseSpec,
    status_by_base: Mapping[tuple[Any, ...], str],
    report: AuditReport,
) -> None:
    context = f"{spec.label}/fairness_metrics.csv"
    key_columns = (*MODEL_KEY_COLUMNS, "grouping")
    _check_no_duplicate_keys(df, key_columns, report, context)
    _check_base_set(df, _expected_model_bases(spec), report, context)
    _audit_access_and_week(df, spec, report, context)
    if not _require_columns(df, (*key_columns, "evaluation_status", "failure_reason"), report, context):
        return
    records: dict[tuple[str, int | None, str, str, str], list[dict[str, Any]]] = {}
    for row in df.to_dict(orient="records"):
        records.setdefault(_model_key_from_row(row), []).append(row)

    expected_total = 0
    for base in _expected_model_bases(spec):
        for model_name in DOWNSTREAM_MODELS:
            key = (*base, model_name)
            status = status_by_base.get(key)
            if status is None:
                continue
            rows = records.get(key, [])
            expected_groups = (
                set(INSTANCE_SPECS[base[0]].groupings)
                if status == "ok"
                else {"__not_evaluated__"}
            )
            expected_total += len(expected_groups)
            actual_groups = {str(row.get("grouping", "")) for row in rows}
            if actual_groups != expected_groups or len(rows) != len(expected_groups):
                report.error(
                    f"{context}: status/grouping mismatch at {key}; status={status!r}, "
                    f"expected={sorted(expected_groups)}, actual={sorted(actual_groups)}"
                )
            for row in rows:
                row_status = str(row.get("evaluation_status", "")).strip()
                if row_status != status:
                    report.error(
                        f"{context}: fairness/model status mismatch at {key}: "
                        f"{row_status!r} != {status!r}"
                    )
                if status == "ok" and not _blank(row.get("failure_reason")):
                    report.error(f"{context}: ok fairness row has failure_reason at {key}")
                if status != "ok" and _blank(row.get("failure_reason")):
                    report.error(f"{context}: failed fairness sentinel lacks failure_reason at {key}")
    if len(df) != expected_total:
        report.error(f"{context}: row count {len(df)}, expected {expected_total} from statuses")


def _strict_json_cell(value: Any, report: AuditReport, context: str) -> Any | None:
    if _is_missing(value):
        report.error(f"{context}: missing JSON value")
        return None
    try:
        return _strict_json_loads(str(value))
    except Exception as exc:
        report.error(f"{context}: invalid strict JSON {value!r}: {type(exc).__name__}: {exc}")
        return None


def _audit_target_support(
    model: pd.DataFrame,
    spec: PhaseSpec,
    report: AuditReport,
) -> None:
    context = f"{spec.label}/model_metrics.csv target support"
    required = (
        *BASE_COLUMNS,
        "n_train",
        "evaluation_status",
        "generated_target_nunique",
        "generated_target_support",
        "generated_target_counts",
        "generated_target_positive_rate",
        "generated_target_invalid_count",
        "target_support_complete",
        "target_support_status",
        "target_support_reason",
    )
    if not _require_columns(model, required, report, context):
        return
    generated = model.loc[model["method"].astype(str).str.lower().ne("real")]
    for index, row in generated.iterrows():
        base = _base_from_row(row)
        status = str(row["evaluation_status"]).strip()
        if status == "failed_generation":
            continue
        support = _strict_json_cell(row["generated_target_support"], report, f"{context} {base} support")
        counts = _strict_json_cell(row["generated_target_counts"], report, f"{context} {base} counts")
        if not isinstance(support, list) or not all(isinstance(item, int) and not isinstance(item, bool) for item in support):
            report.error(f"{context} {base}: support must be a JSON integer list, got {support!r}")
            continue
        if not isinstance(counts, dict):
            report.error(f"{context} {base}: counts must be a JSON object, got {counts!r}")
            continue
        try:
            count_values = {int(key): int(value) for key, value in counts.items()}
        except (TypeError, ValueError):
            report.error(f"{context} {base}: invalid target counts {counts!r}")
            continue
        if any(value < 0 for value in count_values.values()):
            report.error(f"{context} {base}: negative target counts {counts!r}")
        if sorted(count_values) != sorted(support):
            report.error(f"{context} {base}: support/count keys disagree: {support!r} vs {counts!r}")
        expected_nunique = len(support)
        observed_nunique = _normal_seed(row["generated_target_nunique"])
        if observed_nunique != expected_nunique:
            report.error(f"{context} {base}: generated_target_nunique={observed_nunique}, expected {expected_nunique}")
        invalid_count = _normal_seed(row["generated_target_invalid_count"])
        if invalid_count != 0:
            report.error(f"{context} {base}: generated_target_invalid_count={invalid_count}, expected 0")
        n_train = _normal_seed(row["n_train"])
        if n_train is not None and sum(count_values.values()) != n_train:
            report.error(f"{context} {base}: target counts sum to {sum(count_values.values())}, n_train={n_train}")
        complete_expected = sorted(support) == [0, 1] and invalid_count == 0
        complete_observed = _as_bool(row["target_support_complete"])
        if complete_observed != complete_expected:
            report.error(f"{context} {base}: target_support_complete={row['target_support_complete']!r}, expected {complete_expected}")
        support_status = str(row["target_support_status"]).strip()
        if support_status != ("ok" if complete_expected else "warning"):
            report.error(f"{context} {base}: target_support_status={support_status!r} inconsistent with support")
        if complete_expected and not _blank(row["target_support_reason"]):
            report.error(f"{context} {base}: complete support has a nonempty reason")
        if not complete_expected and _blank(row["target_support_reason"]):
            report.error(f"{context} {base}: incomplete support lacks a reason")
        if complete_expected and status in RECORDED_ORACLE_FAILURES:
            report.error(f"{context} {base}: complete support conflicts with status={status}")
        if not complete_expected and status not in RECORDED_ORACLE_FAILURES:
            report.error(f"{context} {base}: incomplete support conflicts with status={status}")
        if count_values and n_train:
            positive_rate = pd.to_numeric(pd.Series([row["generated_target_positive_rate"]]), errors="coerce").iloc[0]
            expected_rate = count_values.get(1, 0) / n_train
            if not np.isfinite(positive_rate) or not math.isclose(float(positive_rate), expected_rate, rel_tol=1e-12, abs_tol=1e-12):
                report.error(f"{context} {base}: generated_target_positive_rate={positive_rate}, expected {expected_rate}")


def _audit_sizes(df: pd.DataFrame, spec: PhaseSpec, report: AuditReport, name: str) -> None:
    context = f"{spec.label}/{name} sizes"
    if not _require_columns(df, ("dataset_instance", "seed", "method"), report, context):
        return
    for index, row in df.iterrows():
        instance = str(row["dataset_instance"])
        if instance not in INSTANCE_SPECS:
            continue
        shape = INSTANCE_SPECS[instance]
        seed = _normal_seed(row["seed"])
        if seed is None or seed not in SEEDS:
            report.error(f"{context}: row {index} has invalid seed={row['seed']!r}")
            continue
        train_n = shape.train_n[seed]
        test_n = shape.test_n[seed]
        method = str(row["method"]).strip().lower()
        if name == "model_metrics.csv":
            if not _require_columns(df, ("n_train", "n_test", "evaluation_status"), report, context):
                return
            status = str(row["evaluation_status"]).strip()
            expected_train = 0 if status == "failed_generation" else train_n
            if _normal_seed(row["n_train"]) != expected_train or _normal_seed(row["n_test"]) != test_n:
                report.error(
                    f"{context}: row {index} {instance}/{method} has n_train/n_test="
                    f"{row['n_train']!r}/{row['n_test']!r}, expected {expected_train}/{test_n}"
                )
        elif name == "privacy_metrics.csv":
            required = ("n_train_privacy", "n_test_privacy", "n_syn_privacy")
            if not _require_columns(df, required, report, context):
                return
            actual = tuple(_normal_seed(row[column]) for column in required)
            expected = (train_n, test_n, train_n)
            if actual != expected:
                report.error(f"{context}: row {index} {instance}/{method} sizes={actual}, expected={expected}")


def _mask_for_success(
    df: pd.DataFrame,
    status_by_base: Mapping[tuple[Any, ...], str],
) -> pd.Series:
    has_models = "downstream_model" in df.columns
    return pd.Series(
        [
            status_by_base.get(
                _model_key_from_row(row)
                if has_models and not _blank(row.get("downstream_model"))
                else _base_from_row(row)
            )
            == "ok"
            for row in df.to_dict(orient="records")
        ],
        index=df.index,
        dtype=bool,
    )


def _audit_finite_ranges(
    df: pd.DataFrame,
    mask: pd.Series,
    rules: Mapping[str, tuple[float | None, float | None]],
    report: AuditReport,
    context: str,
) -> None:
    selected = df.loc[mask]
    if selected.empty:
        report.error(f"{context}: no successful rows to validate")
        return
    for column, (lower, upper) in rules.items():
        if column not in selected.columns:
            report.error(f"{context}: missing successful-result metric {column!r}")
            continue
        values = pd.to_numeric(selected[column], errors="coerce")
        finite = np.isfinite(values.to_numpy(dtype=float))
        if not finite.all():
            bad_indices = selected.index[~finite].tolist()[:5]
            report.error(f"{context}: {column} is non-finite on {int((~finite).sum())} successful rows; indices={bad_indices}")
        valid = values.loc[finite]
        tolerance = 1e-12
        if lower is not None:
            below = valid < lower - tolerance
            if below.any():
                report.error(
                    f"{context}: {column} has {int(below.sum())} values below {lower}; "
                    f"min={float(valid.min())}"
                )
        if upper is not None:
            above = valid > upper + tolerance
            if above.any():
                report.error(
                    f"{context}: {column} has {int(above.sum())} values above {upper}; "
                    f"max={float(valid.max())}"
                )


def _audit_successful_metrics(
    tables: Mapping[str, pd.DataFrame],
    spec: PhaseSpec,
    status_by_base: Mapping[tuple[Any, ...], str],
    report: AuditReport,
) -> None:
    probability_rules = {
        name: (0.0, 1.0)
        for name in (
            "auroc",
            "auprc",
            "balanced_accuracy",
            "macro_f1",
            "recall",
            "precision",
            "top10_recall",
            "top20_recall",
            "precision_at_10pct",
            "precision_at_20pct",
            "brier",
            "ece",
        )
    }
    model = tables.get("model_metrics.csv")
    if model is not None and "evaluation_status" in model.columns:
        ok = model["evaluation_status"].astype(str).eq("ok")
        _audit_finite_ranges(model, ok, probability_rules, report, f"{spec.label}/model_metrics.csv successful")
        generated_ok = ok & model["method"].astype(str).str.lower().ne("real")
        _audit_finite_ranges(
            model,
            generated_ok,
            {"auroc_utility_ratio": (-10.0, 10.0), "top10_recall_ratio": (0.0, 10.0)},
            report,
            f"{spec.label}/model_metrics.csv successful utility",
        )

    results = tables.get("results_long.csv")
    if results is not None:
        ok = _mask_for_success(results, status_by_base)
        _audit_finite_ranges(
            results,
            ok,
            {
                "auroc": (0.0, 1.0),
                "auprc": (0.0, 1.0),
                "top10_recall": (0.0, 1.0),
                "auroc_utility_ratio": (-10.0, 10.0),
                "top10_recall_ratio": (0.0, 10.0),
                "dashboard_risk_mae_mean": (0.0, 1.0),
                "rare_combination_exposure_rate": (0.0, 1.0),
                "mean_suppression_rate": (0.0, 1.0),
            },
            report,
            f"{spec.label}/results_long.csv successful",
        )
        # A rank coefficient can be undefined for a constant grouping. Other
        # dashboard quantities remain required and finite; finite correlations
        # are range-checked separately.
        if "dashboard_risk_spearman_mean" not in results.columns:
            report.error(f"{spec.label}/results_long.csv: missing dashboard_risk_spearman_mean")
        else:
            rho = pd.to_numeric(results.loc[ok, "dashboard_risk_spearman_mean"], errors="coerce")
            finite = rho[np.isfinite(rho)]
            if ((finite < -1 - 1e-12) | (finite > 1 + 1e-12)).any():
                report.error(f"{spec.label}/results_long.csv: finite dashboard rank correlations outside [-1,1]")

    summary = tables.get("summary_fidelity.csv")
    if summary is not None:
        _audit_finite_ranges(
            summary,
            _mask_for_success(summary, status_by_base),
            {
                "released_cell_normalized_l1": (0.0, 2.0),
                "released_cell_mae": (0.0, None),
                "released_cell_max_abs_error": (0.0, None),
                "normalized_l1": (0.0, 2.0),
                "cell_mae": (0.0, None),
                "max_abs_error": (0.0, None),
                "released_cells": (1.0, None),
                "released_reference_mass": (0.0, None),
                "released_reference_mass_rate": (0.0, 1.0),
                "synthetic_mass_on_released_keys": (0.0, None),
                "synthetic_mass_on_released_keys_rate": (0.0, 1.0),
            },
            report,
            f"{spec.label}/summary_fidelity.csv successful",
        )

    numeric = tables.get("numeric_fidelity.csv")
    if numeric is not None:
        ok = _mask_for_success(numeric, status_by_base)
        count_columns = ("synthetic_group_n", "synthetic_observed_n")
        required = ("evaluation_status", *count_columns)
        if not _require_columns(numeric, required, report, f"{spec.label}/numeric_fidelity.csv coverage"):
            covered = pd.Series(False, index=numeric.index, dtype=bool)
        else:
            moment_status = numeric["evaluation_status"].fillna("").astype(str)
            group_n = pd.to_numeric(numeric["synthetic_group_n"], errors="coerce")
            observed_n = pd.to_numeric(numeric["synthetic_observed_n"], errors="coerce")
            known_status = moment_status.isin({"evaluated", "empty_synthetic_group", "missing_group_dimension"})
            unknown = ok & ~known_status
            if unknown.any():
                examples = numeric.loc[
                    unknown,
                    list(BASE_COLUMNS) + ["feature", "group_dims", "evaluation_status"],
                ].head(5)
                report.error(
                    f"{spec.label}/numeric_fidelity.csv: {int(unknown.sum())} successful rows have unexplained "
                    f"coverage status; examples={examples.to_dict(orient='records')}"
                )
            valid_counts = (
                np.isfinite(group_n)
                & np.isfinite(observed_n)
                & group_n.ge(0)
                & observed_n.ge(0)
                & group_n.mod(1).eq(0)
                & observed_n.mod(1).eq(0)
                & observed_n.le(group_n)
            )
            bad_counts = ok & ~valid_counts
            if bad_counts.any():
                examples = numeric.loc[
                    bad_counts,
                    list(BASE_COLUMNS) + ["feature", "synthetic_group_n", "synthetic_observed_n"],
                ].head(5)
                report.error(
                    f"{spec.label}/numeric_fidelity.csv: {int(bad_counts.sum())} successful rows have invalid "
                    f"coverage counts; examples={examples.to_dict(orient='records')}"
                )
            empty_status = moment_status.eq("empty_synthetic_group")
            missing_status = moment_status.eq("missing_group_dimension")
            inconsistent_empty = ok & empty_status & (group_n.ne(0) | observed_n.ne(0))
            inconsistent_missing = ok & missing_status & observed_n.ne(0)
            evaluated_empty_group = ok & moment_status.eq("evaluated") & group_n.eq(0)
            inconsistent = inconsistent_empty | inconsistent_missing | evaluated_empty_group
            if inconsistent.any():
                examples = numeric.loc[
                    inconsistent,
                    list(BASE_COLUMNS)
                    + ["feature", "evaluation_status", "synthetic_group_n", "synthetic_observed_n"],
                ].head(5)
                report.error(
                    f"{spec.label}/numeric_fidelity.csv: {int(inconsistent.sum())} successful rows have inconsistent "
                    f"coverage status/counts; examples={examples.to_dict(orient='records')}"
                )
            covered = ok & moment_status.eq("evaluated") & observed_n.gt(0)

            coverage = pd.DataFrame(
                {
                    "dataset_instance": numeric.loc[ok, "dataset_instance"].astype(str),
                    "summary_level": numeric.loc[ok, "summary_level"].astype(str),
                    "method": numeric.loc[ok, "method"].astype(str),
                    "covered": covered.loc[ok].astype(float),
                }
            )
            for (instance, level, method), group in coverage.groupby(
                ["dataset_instance", "summary_level", "method"], dropna=False
            ):
                rate = float(group["covered"].mean())
                missing = int(len(group) - group["covered"].sum())
                if missing:
                    report.warn(
                        f"{spec.label}/numeric_fidelity.csv: {instance}/{level}/{method} numeric_coverage_rate="
                        f"{rate:.6f} ({missing}/{len(group)} released moments uncovered)"
                    )

        _audit_finite_ranges(
            numeric,
            ok,
            {
                "reference_group_n": (1.0, None),
                "reference_observed_n": (10.0, None),
                "synthetic_group_n": (0.0, None),
                "synthetic_observed_n": (0.0, None),
            },
            report,
            f"{spec.label}/numeric_fidelity.csv successful coverage counts",
        )
        _audit_finite_ranges(
            numeric,
            covered,
            {
                "mean_abs_error": (0.0, None),
                "mean_scaled_error": (0.0, None),
                "std_abs_error": (0.0, None),
                "missing_rate_error": (0.0, 1.0),
                "synthetic_group_n": (1.0, None),
                "synthetic_observed_n": (1.0, None),
            },
            report,
            f"{spec.label}/numeric_fidelity.csv covered successful moments",
        )

    dashboard = tables.get("dashboard_metrics.csv")
    if dashboard is not None:
        ok = _mask_for_success(dashboard, status_by_base)
        _audit_finite_ranges(
            dashboard,
            ok,
            {
                "n_groups": (1.0, None),
                "risk_mae": (0.0, 1.0),
                "risk_max_error": (0.0, 1.0),
                "top_group_overlap": (0.0, 1.0),
            },
            report,
            f"{spec.label}/dashboard_metrics.csv successful",
        )
        rank_columns = ("risk_spearman", "risk_kendall")
        if _require_columns(
            dashboard,
            rank_columns,
            report,
            f"{spec.label}/dashboard_metrics.csv rank coverage",
        ):
            spearman = pd.to_numeric(dashboard["risk_spearman"], errors="coerce")
            kendall = pd.to_numeric(dashboard["risk_kendall"], errors="coerce")
            spearman_finite = np.isfinite(spearman)
            kendall_finite = np.isfinite(kendall)
            asymmetric = ok & (spearman_finite != kendall_finite)
            if asymmetric.any():
                examples = dashboard.loc[
                    asymmetric,
                    list(BASE_COLUMNS) + ["grouping", "risk_spearman", "risk_kendall"],
                ].head(5)
                report.error(
                    f"{spec.label}/dashboard_metrics.csv: {int(asymmetric.sum())} successful rows have only one "
                    f"finite rank coefficient; examples={examples.to_dict(orient='records')}"
                )
            rank_covered = ok & spearman_finite & kendall_finite
            if rank_covered.any():
                _audit_finite_ranges(
                    dashboard,
                    rank_covered,
                    {"risk_spearman": (-1.0, 1.0), "risk_kendall": (-1.0, 1.0)},
                    report,
                    f"{spec.label}/dashboard_metrics.csv covered successful ranks",
                )
            coverage = pd.DataFrame(
                {
                    "dataset_instance": dashboard.loc[ok, "dataset_instance"].astype(str),
                    "summary_level": dashboard.loc[ok, "summary_level"].astype(str),
                    "method": dashboard.loc[ok, "method"].astype(str),
                    "covered": rank_covered.loc[ok].astype(float),
                }
            )
            for (instance, level, method), group in coverage.groupby(
                ["dataset_instance", "summary_level", "method"], dropna=False
            ):
                rate = float(group["covered"].mean())
                missing = int(len(group) - group["covered"].sum())
                if missing:
                    report.warn(
                        f"{spec.label}/dashboard_metrics.csv: {instance}/{level}/{method} "
                        f"dashboard_rank_coverage_rate={rate:.6f} "
                        f"({missing}/{len(group)} groupings have undefined rank correlation)"
                    )

    fairness = tables.get("fairness_metrics.csv")
    if fairness is not None:
        ok = _mask_for_success(fairness, status_by_base)
        _audit_finite_ranges(
            fairness,
            ok,
            {
                "n_groups": (1.0, None),
                "fnr_gap": (0.0, 1.0),
                "tpr_gap": (0.0, 1.0),
                "fpr_gap": (0.0, 1.0),
                "worst_group_recall": (0.0, 1.0),
                "group_ece_mean": (0.0, 1.0),
            },
            report,
            f"{spec.label}/fairness_metrics.csv successful",
        )
        generated_ok = ok & fairness["method"].astype(str).str.lower().ne("real")
        _audit_finite_ranges(
            fairness,
            generated_ok,
            {
                "fnr_gap_error": (0.0, 1.0),
                "tpr_gap_error": (0.0, 1.0),
                "worst_group_recall_error": (0.0, 1.0),
                "high_fnr_overlap": (0.0, 1.0),
            },
            report,
            f"{spec.label}/fairness_metrics.csv successful fidelity",
        )
        rank_metric = "fnr_rank_spearman"
        if rank_metric not in fairness.columns:
            report.error(
                f"{spec.label}/fairness_metrics.csv: missing fairness rank metric {rank_metric!r}"
            )
        else:
            rank = pd.to_numeric(fairness[rank_metric], errors="coerce")
            malformed = generated_ok & rank.isna() & ~fairness[rank_metric].map(_blank)
            infinite = generated_ok & np.isinf(rank)
            if malformed.any() or infinite.any():
                bad = malformed | infinite
                examples = fairness.loc[
                    bad,
                    list(BASE_COLUMNS) + ["grouping", rank_metric],
                ].head(5)
                report.error(
                    f"{spec.label}/fairness_metrics.csv: {int(bad.sum())} successful rows have "
                    f"invalid non-missing {rank_metric}; examples={examples.to_dict(orient='records')}"
                )
            rank_covered = generated_ok & np.isfinite(rank)
            if rank_covered.any():
                _audit_finite_ranges(
                    fairness,
                    rank_covered,
                    {rank_metric: (-1.0, 1.0)},
                    report,
                    f"{spec.label}/fairness_metrics.csv covered successful ranks",
                )
            coverage = pd.DataFrame(
                {
                    "dataset_instance": fairness.loc[generated_ok, "dataset_instance"].astype(str),
                    "summary_level": fairness.loc[generated_ok, "summary_level"].astype(str),
                    "method": fairness.loc[generated_ok, "method"].astype(str),
                    "covered": rank_covered.loc[generated_ok].astype(float),
                }
            )
            for (instance, level, method), group in coverage.groupby(
                ["dataset_instance", "summary_level", "method"], dropna=False
            ):
                rate = float(group["covered"].mean())
                missing = int(len(group) - group["covered"].sum())
                if missing:
                    report.warn(
                        f"{spec.label}/fairness_metrics.csv: {instance}/{level}/{method} "
                        f"fairness_rank_coverage_rate={rate:.6f} "
                        f"({missing}/{len(group)} groupings have undefined FNR rank correlation)"
                    )

    privacy = tables.get("privacy_metrics.csv")
    if privacy is not None:
        ok = _mask_for_success(privacy, status_by_base)
        rate_columns = (
            "exact_train_match_rate",
            "exact_test_match_rate",
            "train_record_reproduction_rate",
            "test_record_reproduction_rate",
            "full_profile_low_support_rate",
            "full_profile_unsupported_rate",
            "full_profile_distinct_ratio",
            "dcr_train_zero_rate",
            "dcr_test_zero_rate",
            "train_closer_rate",
            "test_closer_rate",
            "train_test_distance_tie_rate",
            "mia_dcr_auc",
            "mia_dcr_advantage",
            "learned_neighbor_mia_auc",
            "learned_neighbor_mia_advantage",
            "learned_neighbor_mia_best_feature_auc",
            "learned_neighbor_mia_best_feature_advantage",
        )
        distance_columns = (
            "dcr_train_mean",
            "dcr_train_p01",
            "dcr_train_p05",
            "dcr_train_median",
            "dcr_test_mean",
            "dcr_test_p01",
            "dcr_test_p05",
            "dcr_test_median",
            "nndr_train_median",
            "nndr_train_p05",
            "train_to_syn_dcr_mean",
            "test_to_syn_dcr_mean",
        )
        rules = {column: (0.0, 1.0) for column in (*rate_columns, *distance_columns)}
        rules.update(
            {
                "dcr_privacy_gap_mean": (-1.0, 1.0),
                "learned_neighbor_mia_n_candidates": (1.0, None),
                "learned_neighbor_mia_n_features": (1.0, None),
            }
        )
        _audit_finite_ranges(
            privacy,
            ok,
            rules,
            report,
            f"{spec.label}/privacy_metrics.csv successful",
        )


def _audit_disclosure_burden(
    disclosure: pd.DataFrame,
    spec: PhaseSpec,
    cards: Mapping[tuple[str, int, str], Mapping[str, Any]],
    report: AuditReport,
) -> None:
    context = f"{spec.label}/disclosure_metrics.csv"
    required = (
        *BASE_COLUMNS,
        "released_min_cell",
        "raw_min_cell_before_suppression",
        "mean_suppression_rate",
        "max_small_cell_rate",
        "total_suppressed_cells",
        "numeric_moment_report_count",
        "numeric_total_moments",
        "numeric_released_moments",
        "numeric_suppressed_moments",
        "numeric_moment_suppression_rate",
        "numeric_released_min_observed",
        "numeric_raw_min_observed_before_suppression",
        "rare_combination_exposure_rate",
        "unsupported_combination_rate",
        "protected_profile_distinct_ratio",
    )
    if not _require_columns(disclosure, required, report, context):
        return
    _audit_finite_ranges(
        disclosure,
        pd.Series(True, index=disclosure.index),
        {
            "released_min_cell": (10.0, None),
            "raw_min_cell_before_suppression": (0.0, None),
            "mean_suppression_rate": (0.0, 1.0),
            "max_small_cell_rate": (0.0, 1.0),
            "total_suppressed_cells": (0.0, None),
            "numeric_moment_report_count": (1.0, None),
            "numeric_total_moments": (1.0, None),
            "numeric_released_moments": (1.0, None),
            "numeric_suppressed_moments": (0.0, None),
            "numeric_moment_suppression_rate": (0.0, 1.0),
            "numeric_released_min_observed": (10.0, None),
            "numeric_raw_min_observed_before_suppression": (0.0, None),
            "rare_combination_exposure_rate": (0.0, 1.0),
            "unsupported_combination_rate": (0.0, 1.0),
            "protected_profile_distinct_ratio": (0.0, 1.0),
        },
        report,
        f"{context} release burden",
    )
    for row in disclosure.to_dict(orient="records"):
        base = _base_from_row(row)
        card = cards.get(_card_key_from_row(row))
        if card is None:
            continue
        release_reports = [item for item in card.get("release_report", []) if isinstance(item, dict)]
        numeric_reports = [item for item in release_reports if item.get("release_type") == "numeric_moment"]
        expected = {
            "numeric_moment_report_count": len(numeric_reports),
            "numeric_total_moments": sum(int(item.get("total_cells", 0)) for item in numeric_reports),
            "numeric_released_moments": sum(int(item.get("released_cells", 0)) for item in numeric_reports),
            "numeric_suppressed_moments": sum(int(item.get("suppressed_cells", 0)) for item in numeric_reports),
            "total_suppressed_cells": sum(int(item.get("suppressed_cells", 0)) for item in release_reports),
        }
        released_minima = [
            int(item.get("min_cell_released", 0))
            for item in release_reports
            if int(item.get("min_cell_released", 0)) > 0
        ]
        numeric_minima = [
            int(item.get("min_cell_released", 0))
            for item in numeric_reports
            if int(item.get("min_cell_released", 0)) > 0
        ]
        expected["released_min_cell"] = min(released_minima) if released_minima else 0
        expected["numeric_released_min_observed"] = min(numeric_minima) if numeric_minima else 0
        for field_name, expected_value in expected.items():
            observed = _normal_seed(row.get(field_name))
            if observed != expected_value:
                report.error(f"{context}: {base} {field_name}={observed}, expected {expected_value} from card")
        numeric_total = expected["numeric_total_moments"]
        numeric_suppressed = expected["numeric_suppressed_moments"]
        expected_numeric_rate = numeric_suppressed / numeric_total if numeric_total else 0.0
        expected_mean_rate = (
            float(np.mean([float(item.get("suppression_rate", 0.0)) for item in release_reports]))
            if release_reports
            else 0.0
        )
        expected_max_small = (
            max(float(item.get("small_cell_rate", 0.0)) for item in release_reports)
            if release_reports
            else 0.0
        )
        for field_name, expected_value in (
            ("numeric_moment_suppression_rate", expected_numeric_rate),
            ("mean_suppression_rate", expected_mean_rate),
            ("max_small_cell_rate", expected_max_small),
        ):
            try:
                observed = float(row.get(field_name))
            except (TypeError, ValueError):
                observed = math.nan
            if not math.isfinite(observed) or not math.isclose(observed, expected_value, rel_tol=1e-12, abs_tol=1e-12):
                report.error(f"{context}: {base} {field_name}={observed}, expected {expected_value} from card")


def _audit_oracle_diagnostics(
    tables: Mapping[str, pd.DataFrame],
    spec: PhaseSpec,
    oracle_epochs: int,
    report: AuditReport,
) -> None:
    if spec.kind not in {"raw", "tabddpm"}:
        return
    for name in ("model_metrics.csv", "results_long.csv", "disclosure_metrics.csv", "privacy_metrics.csv"):
        df = tables.get(name)
        if df is None or "method" not in df.columns:
            continue
        context = f"{spec.label}/{name} oracle diagnostics"
        method = df["method"].astype(str).str.lower()

        sdv_oracles = df.loc[method.isin(["ctgan", "tvae"])]
        sdv_required = (
            "oracle_epochs",
            "oracle_batch_size",
            "oracle_device",
            "oracle_gpu_used",
            "generated_target_support",
            "generated_target_counts",
            "target_support_complete",
        )
        if not sdv_oracles.empty and _require_columns(sdv_oracles, sdv_required, report, context):
            for _, row in sdv_oracles.iterrows():
                base = _base_from_row(row)
                if _normal_seed(row["oracle_epochs"]) != oracle_epochs:
                    report.error(f"{context}: {base} oracle_epochs={row['oracle_epochs']!r}, expected {oracle_epochs}")
                if _as_bool(row["oracle_gpu_used"]) is not True:
                    report.error(f"{context}: {base} oracle_gpu_used={row['oracle_gpu_used']!r}, expected true")
                if not str(row["oracle_device"]).strip().lower().startswith("cuda"):
                    report.error(f"{context}: {base} oracle_device={row['oracle_device']!r}, expected CUDA")
                expected_batch = 128 if base[0] == "uci_both_early" and base[3] == "tvae" else 500
                if _normal_seed(row["oracle_batch_size"]) != expected_batch:
                    report.error(f"{context}: {base} oracle_batch_size={row['oracle_batch_size']!r}, expected {expected_batch}")
                _strict_json_cell(row["generated_target_support"], report, f"{context} {base} support")
                _strict_json_cell(row["generated_target_counts"], report, f"{context} {base} counts")

        tabddpm = df.loc[method.eq("tabddpm")]
        tabddpm_required = (
            "oracle_backend",
            "oracle_backend_version",
            "oracle_upstream_commit",
            "oracle_training_steps",
            "oracle_batch_size",
            "oracle_num_timesteps",
            "oracle_device",
            "oracle_gpu_used",
            "oracle_missing_imputation",
            "oracle_conditional_generation",
            "oracle_training_row_order",
            "oracle_training_row_shuffle_seed",
            "generated_target_support",
            "generated_target_counts",
            "target_support_complete",
        )
        if tabddpm.empty or not _require_columns(tabddpm, tabddpm_required, report, context):
            continue
        for _, row in tabddpm.iterrows():
            base = _base_from_row(row)
            exact_values = {
                "oracle_backend": "synthyverse",
                "oracle_backend_version": "0.2.6",
                "oracle_upstream_commit": "23f322f",
                "oracle_missing_imputation": "median",
                "oracle_training_row_order": "seeded_permutation_before_fit",
            }
            for column, expected in exact_values.items():
                if str(row[column]).strip() != expected:
                    report.error(f"{context}: {base} {column}={row[column]!r}, expected {expected!r}")
            integer_values = {
                "oracle_training_steps": 5_000,
                "oracle_batch_size": 1_024,
                "oracle_num_timesteps": 1_000,
            }
            for column, expected in integer_values.items():
                if _normal_seed(row[column]) != expected:
                    report.error(f"{context}: {base} {column}={row[column]!r}, expected {expected}")
            if _as_bool(row["oracle_gpu_used"]) is not True:
                report.error(f"{context}: {base} oracle_gpu_used={row['oracle_gpu_used']!r}, expected true")
            if not str(row["oracle_device"]).strip().lower().startswith("cuda"):
                report.error(f"{context}: {base} oracle_device={row['oracle_device']!r}, expected CUDA")
            if _as_bool(row["oracle_conditional_generation"]) is not True:
                report.error(
                    f"{context}: {base} oracle_conditional_generation="
                    f"{row['oracle_conditional_generation']!r}, expected true"
                )
            expected_stream_seed = (
                synthesis_stream_seed(base[1]) if base[1] is not None else None
            )
            if _normal_seed(row["oracle_training_row_shuffle_seed"]) != expected_stream_seed:
                report.error(
                    f"{context}: {base} oracle_training_row_shuffle_seed="
                    f"{row['oracle_training_row_shuffle_seed']!r}, "
                    f"expected synthesis stream seed {expected_stream_seed}"
                )
            _strict_json_cell(row["generated_target_support"], report, f"{context} {base} support")
            _strict_json_cell(row["generated_target_counts"], report, f"{context} {base} counts")


def _audit_privacy(df: pd.DataFrame, spec: PhaseSpec, report: AuditReport) -> None:
    context = f"{spec.label}/privacy_metrics.csv"
    if df.empty:
        report.error(f"{context}: privacy table is empty")
        return
    if not _require_columns(df, PRIVACY_NUMERIC_COLUMNS, report, context):
        return
    numeric = df[list(PRIVACY_NUMERIC_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float))
    if invalid.any():
        locations = np.argwhere(invalid)[:5]
        examples = [(int(row), PRIVACY_NUMERIC_COLUMNS[int(column)]) for row, column in locations]
        report.error(f"{context}: non-finite required privacy metrics; examples={examples}")
    if "learned_neighbor_mia_best_feature" not in df.columns or df["learned_neighbor_mia_best_feature"].map(_blank).any():
        report.error(f"{context}: learned_neighbor_mia_best_feature must be present for every row")
    protocol = {
        "exact_match_scope": "target_categorical_numeric_strict",
        "categorical_match_scope": "target_and_categorical",
        "numeric_range_reference": "train_only",
        "proximity_comparison_scope": "deterministic_equal_row_pools",
        "learned_neighbor_mia_cv": "stratified_group",
    }
    if _require_columns(df, tuple(protocol), report, context):
        for column, expected in protocol.items():
            bad = ~df[column].astype(str).eq(expected)
            if bad.any():
                report.error(
                    f"{context}: {int(bad.sum())} rows have noncanonical {column}; "
                    f"expected {expected!r}"
                )


def _audit_runtime(df: pd.DataFrame, spec: PhaseSpec, report: AuditReport) -> None:
    context = f"{spec.label}/runtime_metrics.csv"
    timing_columns = (
        "synthetic_acquisition_seconds",
        "synthetic_serialization_seconds",
        "fidelity_seconds",
        "privacy_seconds",
        "downstream_seconds",
        "total_seconds",
    )
    required = (*BASE_COLUMNS, "runtime_scope", "runtime_status", *timing_columns)
    if not _require_columns(df, required, report, context):
        return
    allowed_scopes = {
        "real_downstream_reference",
        "in_process_summary_synthesis",
        "external_artifact_load",
        "in_process_raw_training_and_synthesis",
        "saved_cohort_load",
    }
    bad_scopes = ~df["runtime_scope"].astype(str).isin(allowed_scopes)
    if bad_scopes.any():
        report.error(
            f"{context}: unknown runtime_scope values "
            f"{sorted(df.loc[bad_scopes, 'runtime_scope'].astype(str).unique())}"
        )
    bad_status = ~df["runtime_status"].astype(str).eq("ok")
    if bad_status.any():
        report.error(f"{context}: {int(bad_status.sum())} runtime rows are not ok")
    generated = df["method"].astype(str).str.lower().ne("real")
    for column in timing_columns:
        values = pd.to_numeric(df.loc[generated, column], errors="coerce")
        invalid = ~np.isfinite(values) | values.lt(0)
        if invalid.any():
            report.error(
                f"{context}: {column} is missing, non-finite, or negative on "
                f"{int(invalid.sum())} generated cohorts"
            )


def _audit_external_provenance(
    tables: Mapping[str, pd.DataFrame],
    spec: PhaseSpec,
    report: AuditReport,
) -> None:
    provenance_columns = (
        "external_provider",
        "external_replicate_seed",
        "external_api_artifact_seed",
        "external_api_artifact_seed_role",
        "external_file",
        "external_sha256",
    )
    for name, df in tables.items():
        if "method" not in df.columns or not any(
            column in df.columns for column in provenance_columns
        ):
            continue
        context = f"{spec.label}/{name} external artifact provenance"
        if not _require_columns(df, provenance_columns, report, context):
            continue
        methods = df["method"].astype(str).str.lower()
        external = methods.isin(EXTERNAL_METHODS)
        for index, row in df.loc[external].iterrows():
            method = str(row["method"]).strip().lower()
            replicate = _normal_seed(row.get("seed"))
            provider = method.removeprefix("llm_")
            expected_file = (
                f"{row.get('dataset_instance')}_replicate{replicate}_S4.csv"
                if replicate is not None
                else ""
            )
            errors = []
            if str(row.get("external_provider", "")).strip().lower() != provider:
                errors.append("provider")
            if _normal_seed(row.get("external_replicate_seed")) != replicate:
                errors.append("replicate_seed")
            if (
                replicate not in LEGACY_API_ARTIFACT_SEEDS
                or _normal_seed(row.get("external_api_artifact_seed"))
                != LEGACY_API_ARTIFACT_SEEDS.get(replicate)
            ):
                errors.append("api_artifact_seed")
            if str(row.get("external_api_artifact_seed_role", "")).strip() != "legacy_provenance_only":
                errors.append("api_artifact_seed_role")
            if Path(str(row.get("external_file", ""))).name != expected_file:
                errors.append("file")
            if not re.fullmatch(r"[0-9a-f]{64}", str(row.get("external_sha256", "")).strip().lower()):
                errors.append("sha256")
            if errors:
                report.error(
                    f"{context}: row {index} has invalid {', '.join(errors)}; "
                    "101/202/303 are allowed only as legacy external API-artifact provenance"
                )

        non_external = ~external
        for column in provenance_columns:
            populated = non_external & ~df[column].map(_blank)
            if populated.any():
                report.error(
                    f"{context}: {int(populated.sum())} non-LLM rows populate {column}"
                )


def _audit_saved_samples(path: Path, spec: PhaseSpec, report: AuditReport) -> None:
    sample_root = path / "synthetic_samples"
    expected = {
        f"{instance}_seed{seed}_{'S4' if level == 'RAW' else level}_{method}.csv.gz"
        for instance, seed, level, method in _expected_generated_bases(spec)
    }
    if not sample_root.is_dir():
        report.error(f"{spec.label}: missing saved-synthetic directory {sample_root}")
        return
    observed = {item.name for item in sample_root.glob("*.csv.gz") if item.is_file()}
    if observed != expected:
        report.error(
            f"{spec.label}: saved synthetic cohort set mismatch; "
            f"missing={_sample_items(expected - observed)}, "
            f"extra={_sample_items(observed - expected)}"
        )


def _audit_json_cells(tables: Mapping[str, pd.DataFrame], spec: PhaseSpec, report: AuditReport) -> None:
    for name, df in tables.items():
        if "method" not in df.columns:
            continue
        generated = df.loc[df["method"].astype(str).str.lower().ne("real")]
        for column in ("generated_target_support", "generated_target_counts"):
            if column not in generated.columns:
                continue
            for index, value in generated[column].items():
                if _is_missing(value):
                    # Multi-row fidelity tables intentionally do not carry target diagnostics.
                    continue
                _strict_json_cell(value, report, f"{spec.label}/{name} row={index} column={column}")


def _audit_phase(
    root: Path,
    spec: PhaseSpec,
    oracle_epochs: int,
    report: AuditReport,
) -> PhaseData | None:
    path = _locate_phase(root, spec, report)
    if path is None:
        return None
    config = _audit_config(path, spec, oracle_epochs, report) or {}
    cards = (
        _audit_cards(path, spec, report)
        if spec.kind == "summary"
        else _audit_card_references(root, path, spec, config, report)
    )
    tables = _read_tables(path, spec, config, report)
    _audit_saved_samples(path, spec, report)

    expected_rows = dict(EXPECTED_ROWS[(spec.family, spec.kind)])
    for name, expected in expected_rows.items():
        df = tables.get(name)
        if df is not None and len(df) != expected:
            report.error(f"{spec.label}/{name}: row count {len(df)}, expected {expected}")

    model = tables.get("model_metrics.csv")
    results = tables.get("results_long.csv")
    generated_bases = _expected_generated_bases(spec)
    model_bases = _expected_model_bases(spec)
    status_by_base: dict[tuple[Any, ...], str] = {}
    if model is not None:
        _audit_model_table(model, model_bases, spec, report, "model_metrics.csv")
        _audit_macro_rows(model, spec, report, "model_metrics.csv")
        _audit_sizes(model, spec, report, "model_metrics.csv")
        _audit_learner_disjoint_split(model, spec, report)
        _audit_target_support(model, spec, report)
    if results is not None:
        _audit_model_table(results, generated_bases, spec, report, "results_long.csv")
        _audit_macro_rows(results, spec, report, "results_long.csv")
    if model is not None and results is not None:
        status_by_base = _status_map(model, results, spec, report)

    for name in ("disclosure_metrics.csv", "privacy_metrics.csv"):
        df = tables.get(name)
        if df is not None:
            _audit_one_row_table(df, generated_bases, spec, report, name)
    runtime = tables.get("runtime_metrics.csv")
    if runtime is not None:
        _audit_one_row_table(runtime, model_bases, spec, report, "runtime_metrics.csv")
        _audit_runtime(runtime, spec, report)
    disclosure = tables.get("disclosure_metrics.csv")
    if disclosure is not None:
        _audit_disclosure_burden(disclosure, spec, cards, report)
    if spec.kind in {"raw", "tabddpm"} and "privacy_metrics.csv" in tables:
        _audit_privacy(tables["privacy_metrics.csv"], spec, report)
        _audit_sizes(tables["privacy_metrics.csv"], spec, report, "privacy_metrics.csv")

    summary = tables.get("summary_fidelity.csv")
    if summary is not None:
        _audit_summary_fidelity(summary, spec, cards, report)
    numeric = tables.get("numeric_fidelity.csv")
    if numeric is not None:
        _audit_numeric_fidelity(numeric, spec, cards, report)
    dashboard = tables.get("dashboard_metrics.csv")
    if dashboard is not None:
        _audit_grouped_table(dashboard, spec, "dashboard_metrics.csv", report)
    fairness = tables.get("fairness_metrics.csv")
    if fairness is not None:
        _audit_fairness(fairness, spec, status_by_base, report)

    _audit_oracle_diagnostics(tables, spec, oracle_epochs, report)
    _audit_external_provenance(tables, spec, report)
    _audit_json_cells(tables, spec, report)
    if status_by_base:
        _audit_successful_metrics(tables, spec, status_by_base, report)
    return PhaseData(spec=spec, path=path, config=config, cards=cards, tables=tables)


def _key_for_comparison(row: Mapping[str, Any], name: str, target_col: str = "") -> str:
    base = _base_from_row(row)
    downstream_model = (
        str(row.get("downstream_model", "")).strip().lower()
        if name in {"model_metrics.csv", "results_long.csv", "fairness_metrics.csv"}
        else ""
    )
    if name == "summary_fidelity.csv":
        extra: Any = str(row.get("table", ""))
    elif name in {"dashboard_metrics.csv", "fairness_metrics.csv"}:
        extra = str(row.get("grouping", ""))
    elif name == "numeric_fidelity.csv":
        extra = _moment_key(row, target_col)
    else:
        extra = None
    return repr((base, downstream_model, extra))


def _compare_frames(
    summary: pd.DataFrame,
    raw: pd.DataFrame,
    name: str,
    family: str,
    cards: Mapping[tuple[str, int, str], Mapping[str, Any]],
    report: AuditReport,
) -> None:
    summary = summary.loc[
        summary["method"].astype(str).str.lower().isin(REPEATED_SUMMARY_METHODS)
        & summary["summary_level"].astype(str).eq("S4")
    ].copy()
    raw = raw.loc[
        raw["method"].astype(str).str.lower().isin(REPEATED_SUMMARY_METHODS)
        & raw["summary_level"].astype(str).eq("S4")
    ].copy()

    def add_keys(frame: pd.DataFrame) -> pd.DataFrame:
        keys = []
        for row in frame.to_dict(orient="records"):
            base = _base_from_row(row)
            target = str(cards.get(base[:3], {}).get("target_col", ""))
            keys.append(_key_for_comparison(row, name, target))
        frame["__audit_key"] = keys
        return frame

    summary = add_keys(summary)
    raw = add_keys(raw)
    summary_keys = set(summary["__audit_key"])
    raw_keys = set(raw["__audit_key"])
    if summary_keys != raw_keys:
        report.error(
            f"{family} S4 consistency/{name}: key mismatch; "
            f"missing raw={_sample_items(summary_keys - raw_keys)}, extra raw={_sample_items(raw_keys - summary_keys)}"
        )
        return
    if summary["__audit_key"].duplicated().any() or raw["__audit_key"].duplicated().any():
        report.error(f"{family} S4 consistency/{name}: duplicate comparison keys")
        return

    common_columns = sorted((set(summary.columns) & set(raw.columns)) - {"__audit_key"})
    left = summary.set_index("__audit_key")[common_columns].sort_index()
    right = raw.set_index("__audit_key")[common_columns].sort_index()
    solver_columns = sorted(
        set(common_columns) & SOLVER_DERIVED_COMPARISON_COLUMNS.get(name, frozenset())
    )
    strict_columns = [column for column in common_columns if column not in solver_columns]
    try:
        pd.testing.assert_frame_equal(
            left[strict_columns],
            right[strict_columns],
            check_dtype=False,
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )
    except AssertionError as exc:
        detail = str(exc).splitlines()[0] if str(exc) else "values differ"
        report.error(f"{family} S4 consistency/{name}: {detail}")
        return

    accepted_variation: list[str] = []
    for column in solver_columns:
        try:
            pd.testing.assert_series_equal(
                left[column],
                right[column],
                check_dtype=False,
                check_exact=False,
                rtol=SOLVER_DERIVED_RTOL,
                atol=SOLVER_DERIVED_ATOL,
            )
        except AssertionError as exc:
            detail = str(exc).splitlines()[0] if str(exc) else "values differ"
            report.error(f"{family} S4 consistency/{name}/{column}: {detail}")
            return

        try:
            pd.testing.assert_series_equal(
                left[column],
                right[column],
                check_dtype=False,
                check_exact=True,
            )
        except AssertionError:
            left_numeric = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float)
            right_numeric = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(left_numeric) & np.isfinite(right_numeric)
            max_abs = (
                float(np.max(np.abs(left_numeric[finite] - right_numeric[finite])))
                if finite.any()
                else 0.0
            )
            accepted_variation.append(f"{column} (max_abs={max_abs:.3g})")

    if accepted_variation:
        report.warn(
            f"{family} S4 consistency/{name}: accepted bounded solver floating variation in "
            f"{', '.join(accepted_variation)} "
            f"(rtol={SOLVER_DERIVED_RTOL:g}, atol={SOLVER_DERIVED_ATOL:g})"
        )


def _audit_s4_consistency(phases: Mapping[tuple[str, str], PhaseData], report: AuditReport) -> None:
    comparable_tables = (
        "model_metrics.csv",
        "summary_fidelity.csv",
        "numeric_fidelity.csv",
        "dashboard_metrics.csv",
        "fairness_metrics.csv",
        "disclosure_metrics.csv",
        "results_long.csv",
    )
    for family in ("uci", "oulad", "mooc"):
        summary = phases.get((family, "summary"))
        raw = phases.get((family, "raw"))
        if summary is None or raw is None:
            continue
        raw_model = raw.tables.get("model_metrics.csv")
        if raw_model is None or not set(_expected_card_keys(raw.spec)).issubset(raw.cards):
            continue
        if not set(BASE_COLUMNS).issubset(raw_model.columns):
            continue
        raw_model_bases = {
            _base_from_row(row)
            for row in raw_model[list(BASE_COLUMNS)].to_dict(orient="records")
        }
        if raw_model_bases != _expected_model_bases(raw.spec):
            # The phase-level audit already reports precise missing/extra keys.
            # Do not amplify a still-running phase into one consistency error per table.
            continue
        for card_key in _expected_card_keys(raw.spec):
            summary_card = summary.cards.get(card_key)
            raw_card = raw.cards.get(card_key)
            if summary_card is not None and raw_card is not None and summary_card != raw_card:
                report.error(f"{family} S4 consistency: card differs at {card_key}")
        for name in comparable_tables:
            summary_frame = summary.tables.get(name)
            raw_frame = raw.tables.get(name)
            if summary_frame is None or raw_frame is None:
                continue
            if not _require_columns(summary_frame, ("method", "summary_level"), report, f"{family} summary/{name}"):
                continue
            if not _require_columns(raw_frame, ("method", "summary_level"), report, f"{family} raw/{name}"):
                continue
            _compare_frames(summary_frame, raw_frame, name, family, summary.cards, report)

        tabddpm = phases.get((family, "tabddpm"))
        if tabddpm is None:
            continue
        for card_key in _expected_card_keys(tabddpm.spec):
            summary_card = summary.cards.get(card_key)
            tabddpm_card = tabddpm.cards.get(card_key)
            if summary_card is not None and tabddpm_card is not None and summary_card != tabddpm_card:
                report.error(f"{family} S4 consistency: TabDDPM card differs at {card_key}")


CORE_COMPARISON_METRICS: dict[str, tuple[str, ...]] = {
    "model_metrics.csv": (
        "auroc",
        "auprc",
        "top10_recall",
        "auroc_utility_ratio",
        "top10_recall_ratio",
    ),
    "summary_fidelity.csv": ("normalized_l1", "cell_mae", "max_abs_error"),
    "numeric_fidelity.csv": ("mean_scaled_error", "std_abs_error", "missing_rate_error"),
    "dashboard_metrics.csv": ("risk_mae", "risk_spearman", "top_group_overlap"),
    "fairness_metrics.csv": (
        "fnr_gap_error",
        "tpr_gap_error",
        "worst_group_recall_error",
        "fnr_rank_spearman",
        "high_fnr_overlap",
    ),
    "disclosure_metrics.csv": (
        "rare_combination_exposure_rate",
        "unsupported_combination_rate",
        "protected_profile_distinct_ratio",
    ),
}


def _method_free_core_key(
    row: Mapping[str, Any],
    name: str,
    target_col: str,
) -> tuple[Any, ...]:
    instance, seed, level, _ = _base_from_row(row)
    if name == "summary_fidelity.csv":
        extra: Any = str(row.get("table", ""))
    elif name in {"dashboard_metrics.csv", "fairness_metrics.csv"}:
        extra = str(row.get("grouping", ""))
    elif name == "numeric_fidelity.csv":
        extra = _moment_key(row, target_col)
    else:
        extra = None
    downstream_model = (
        str(row.get("downstream_model", "")).strip().lower()
        if name in {"model_metrics.csv", "fairness_metrics.csv"}
        else ""
    )
    return (instance, seed, level, downstream_model, extra)


def _audit_summit_not_ipf(phases: Mapping[tuple[str, str], PhaseData], report: AuditReport) -> None:
    for family in ("uci", "oulad", "mooc"):
        phase = phases.get((family, "summary"))
        if phase is None:
            continue
        for instance in phase.spec.instances:
            comparisons = 0
            differences = 0
            for name, metric_names in CORE_COMPARISON_METRICS.items():
                frame = phase.tables.get(name)
                if frame is None or not set(BASE_COLUMNS).issubset(frame.columns):
                    continue
                selected = frame.loc[
                    frame["dataset_instance"].astype(str).eq(instance)
                    & frame["summary_level"].astype(str).eq("S4")
                    & frame["method"].astype(str).str.lower().isin(["ipf", "summit"])
                ]
                if selected.empty:
                    continue
                by_method: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {"ipf": {}, "summit": {}}
                for row in selected.to_dict(orient="records"):
                    method = str(row.get("method", "")).lower()
                    base = _base_from_row(row)
                    target_col = str(phase.cards.get(base[:3], {}).get("target_col", ""))
                    key = _method_free_core_key(row, name, target_col)
                    by_method[method][key] = row
                ipf_keys = set(by_method["ipf"])
                summit_keys = set(by_method["summit"])
                if ipf_keys != summit_keys:
                    report.error(
                        f"{family}/{instance} S4 SUMMIT-vs-IPF {name}: key mismatch; "
                        f"missing summit={_sample_items(ipf_keys - summit_keys)}, "
                        f"extra summit={_sample_items(summit_keys - ipf_keys)}"
                    )
                    continue
                for key in ipf_keys:
                    ipf_row = by_method["ipf"][key]
                    summit_row = by_method["summit"][key]
                    for metric in metric_names:
                        if metric not in ipf_row or metric not in summit_row:
                            continue
                        try:
                            ipf_value = float(ipf_row[metric])
                            summit_value = float(summit_row[metric])
                        except (TypeError, ValueError):
                            continue
                        if not (math.isfinite(ipf_value) and math.isfinite(summit_value)):
                            continue
                        comparisons += 1
                        if not math.isclose(ipf_value, summit_value, rel_tol=1e-12, abs_tol=1e-12):
                            differences += 1
            if comparisons == 0:
                report.error(f"{family}/{instance} S4 SUMMIT-vs-IPF: no finite paired core metrics")
            elif differences == 0:
                report.error(
                    f"{family}/{instance} S4 SUMMIT-vs-IPF: all {comparisons} paired core results are identical"
                )


def _audit_png(path: Path, report: AuditReport, context: str) -> None:
    try:
        data = path.read_bytes()
    except Exception as exc:
        report.error(f"{context}: cannot read image: {type(exc).__name__}: {exc}")
        return
    if len(data) < 1024:
        report.error(f"{context}: PNG is unexpectedly small ({len(data)} bytes)")
        return
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or len(data) < 24:
        report.error(f"{context}: invalid PNG signature/IHDR")
        return
    width, height = struct.unpack(">II", data[16:24])
    if width < 100 or height < 100:
        report.error(f"{context}: implausible PNG dimensions {width}x{height}")


def _expected_paper_synthetic_combinations() -> set[tuple[str, str, str]]:
    combinations: set[tuple[str, str, str]] = set()
    for family in ("UCI", "OULAD", "MOOC"):
        combinations.update(
            (family, method, level)
            for method in LOCAL_METHODS
            for level in LEVELS
        )
        combinations.update(
            (family, method, "S4") for method in EXTERNAL_METHODS
        )
        if family in {"OULAD", "MOOC"}:
            combinations.update(
                (family, method, "S3") for method in CONTROLLED_METHODS
            )
        combinations.update(
            (family, method, "RAW")
            for method in ("ctgan", "tvae", "tabddpm")
        )
    return combinations


def _audit_paper_table_values(
    frame: pd.DataFrame,
    name: str,
    report: AuditReport,
) -> None:
    context = f"paper/main_tables/{name}"
    if frame.empty:
        report.error(f"{context}: table is empty")
        return
    if name == "table_01_dataset_task_summary.csv":
        required = ("dataset_family", "dataset_instance", "week", "n_train", "n_test", "auroc_raw", "top10_recall_raw")
        if not _require_columns(frame, required, report, context):
            return
        _check_no_duplicate_keys(frame, ("dataset_family", "dataset_instance", "week"), report, context)
        expected_instances = set(INSTANCE_SPECS)
        observed_instances = set(frame["dataset_instance"].astype(str))
        if observed_instances != expected_instances or len(frame) != len(expected_instances):
            report.error(
                f"{context}: dataset instances mismatch; missing={sorted(expected_instances - observed_instances)}, "
                f"extra={sorted(observed_instances - expected_instances)}"
            )
        _audit_finite_ranges(
            frame,
            pd.Series(True, index=frame.index),
            {
                "n_train": (1.0, None),
                "n_test": (1.0, None),
                "auroc_raw": (0.0, 1.0),
                "top10_recall_raw": (0.0, 1.0),
            },
            report,
            context,
        )
        return

    keys_by_name = {
        "table_02_main_results_by_method_level.csv": ("dataset_family", "method", "summary_level", "metric"),
        "table_03_summit_release_frontier.csv": ("dataset_family", "summary_level", "metric"),
        "table_04_raw_oracle_tstr.csv": (
            "dataset_family",
            "method",
            "method_label",
            "access",
            "summary_level",
            "metric",
        ),
        "table_05_exact_privacy_metrics.csv": ("dataset_family", "method", "summary_level", "metric"),
        "table_06_downstream_model_robustness.csv": (
            "dataset_family",
            "method",
            "summary_level",
            "downstream_model",
            "metric",
        ),
        "table_07_runtime_metrics.csv": (
            "dataset_family",
            "run",
            "method",
            "summary_level",
            "runtime_scope",
            "metric",
        ),
    }
    key_columns = keys_by_name[name]
    required = (*key_columns, "mean", "ci95", "n")
    if not _require_columns(frame, required, report, context):
        return
    _check_no_duplicate_keys(frame, key_columns, report, context)
    families = set(frame["dataset_family"].dropna().astype(str))
    if families != {"UCI", "OULAD", "MOOC"}:
        report.error(f"{context}: dataset families={sorted(families)}, expected UCI/OULAD/MOOC")

    n_values = pd.to_numeric(frame["n"], errors="coerce")
    means = pd.to_numeric(frame["mean"], errors="coerce")
    cis = pd.to_numeric(frame["ci95"], errors="coerce")
    positive = n_values > 0
    invalid_positive = positive & (~np.isfinite(means) | ~np.isfinite(cis) | (cis < 0))
    if invalid_positive.any():
        report.error(f"{context}: {int(invalid_positive.sum())} rows with n>0 have invalid mean/ci95")
    invalid_n = ~np.isfinite(n_values) | (n_values < 0) | (n_values > 3) | (np.floor(n_values) != n_values)
    if invalid_n.any():
        report.error(f"{context}: {int(invalid_n.sum())} rows have invalid replicate n")
    rank_metric = frame["metric"].astype(str).isin({"risk_spearman", "risk_kendall"})
    oulad_published = frame["dataset_family"].astype(str).eq("OULAD") & positive & ~rank_metric
    if not oulad_published.any():
        report.error(f"{context}: no published OULAD aggregate rows")
    elif n_values.loc[oulad_published].ne(3).any():
        bad = frame.loc[oulad_published & n_values.ne(3), list(key_columns) + ["n"]].head(5)
        report.error(
            f"{context}: OULAD family aggregates must use three paired seeds (n=3); "
            f"examples={bad.to_dict(orient='records')}"
        )
    if name == "table_02_main_results_by_method_level.csv":
        expected_coverage = _expected_paper_synthetic_combinations()
        observed_combinations = set(
            frame[["dataset_family", "method", "summary_level"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if observed_combinations != expected_coverage:
            report.error(
                f"{context}: must contain exactly {len(expected_coverage)} synthetic "
                "family/method/level combinations; "
                f"missing={_sample_items(expected_coverage - observed_combinations)}, "
                f"extra={_sample_items(observed_combinations - expected_coverage)}"
            )
        for coverage_metric in (
            "numeric_coverage_rate",
            "dashboard_rank_coverage_rate",
            "fairness_rank_coverage_rate",
        ):
            coverage = frame.loc[frame["metric"].astype(str).eq(coverage_metric)].copy()
            observed_coverage = set(
                coverage[["dataset_family", "method", "summary_level"]]
                .astype(str)
                .itertuples(index=False, name=None)
            )
            if observed_coverage != expected_coverage or len(coverage) != len(expected_coverage):
                report.error(
                    f"{context}: synthetic {coverage_metric} rows are incomplete; "
                    f"missing={_sample_items(expected_coverage - observed_coverage)}, "
                    f"extra={_sample_items(observed_coverage - expected_coverage)}"
                )
            coverage_mean = pd.to_numeric(coverage["mean"], errors="coerce")
            coverage_n = pd.to_numeric(coverage["n"], errors="coerce")
            bad_coverage = (
                ~np.isfinite(coverage_mean)
                | coverage_mean.lt(-1e-12)
                | coverage_mean.gt(1 + 1e-12)
                | coverage_n.ne(3)
            )
            if bad_coverage.any():
                examples = coverage.loc[
                    bad_coverage,
                    ["dataset_family", "method", "summary_level", "mean", "n"],
                ].head(5)
                report.error(
                    f"{context}: synthetic {coverage_metric} must be finite, within [0,1], "
                    f"and aggregate three seeds; "
                    f"examples={examples.to_dict(orient='records')}"
                )
    if name == "table_04_raw_oracle_tstr.csv":
        oracle_methods = ("real", "summit", *EXTERNAL_METHODS, "ctgan", "tvae", "tabddpm")
        expected_oracles = {
            (
                family,
                method,
                "S4" if method in ("summit", *EXTERNAL_METHODS) else "RAW",
            )
            for family in ("UCI", "OULAD", "MOOC")
            for method in oracle_methods
        }
        observed_oracles = set(
            frame[["dataset_family", "method", "summary_level"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if observed_oracles != expected_oracles:
            report.error(
                f"{context}: raw-oracle coverage mismatch; "
                f"missing={_sample_items(expected_oracles - observed_oracles)}, "
                f"extra={_sample_items(observed_oracles - expected_oracles)}"
            )
        expected_access = frame["method"].astype(str).map(ACCESS_BY_METHOD)
        bad_access = frame["access"].astype(str).ne(expected_access)
        if bad_access.any():
            report.error(
                f"{context}: invalid access labels; "
                f"examples={frame.loc[bad_access, ['dataset_family', 'method', 'access']].head(5).to_dict(orient='records')}"
            )
        expected_labels = frame["method"].astype(str).map(METHOD_LABELS)
        bad_labels = frame["method_label"].astype(str).ne(expected_labels)
        if bad_labels.any():
            report.error(
                f"{context}: invalid method labels; "
                f"examples={frame.loc[bad_labels, ['method', 'method_label']].head(5).to_dict(orient='records')}"
            )
    if name == "table_05_exact_privacy_metrics.csv":
        expected_privacy = {
            (family, method, "S4")
            for family in ("UCI", "OULAD", "MOOC")
            for method in REPEATED_SUMMARY_METHODS
        } | {
            (family, method, "RAW")
            for family in ("UCI", "OULAD", "MOOC")
            for method in ("ctgan", "tvae", "tabddpm")
        }
        observed_privacy = set(
            frame[["dataset_family", "method", "summary_level"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if observed_privacy != expected_privacy:
            report.error(
                f"{context}: exact-privacy coverage mismatch; "
                f"missing={_sample_items(expected_privacy - observed_privacy)}, "
                f"extra={_sample_items(observed_privacy - expected_privacy)}"
            )
    if name == "table_06_downstream_model_robustness.csv":
        expected_base = _expected_paper_synthetic_combinations() | {
            (family, "real", "RAW") for family in ("UCI", "OULAD", "MOOC")
        }
        expected_rows = {
            (*base, model_name)
            for base in expected_base
            for model_name in DOWNSTREAM_MODELS
        }
        observed_rows = set(
            frame[["dataset_family", "method", "summary_level", "downstream_model"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        if observed_rows != expected_rows:
            report.error(
                f"{context}: downstream-model coverage mismatch; "
                f"missing={_sample_items(expected_rows - observed_rows)}, "
                f"extra={_sample_items(observed_rows - expected_rows)}"
            )
    if name == "table_07_runtime_metrics.csv":
        allowed_scopes = {
            "real_downstream_reference",
            "in_process_summary_synthesis",
            "external_artifact_load",
            "in_process_raw_training_and_synthesis",
            "saved_cohort_load",
        }
        scopes = set(frame["runtime_scope"].dropna().astype(str))
        if not scopes or not scopes.issubset(allowed_scopes):
            report.error(
                f"{context}: invalid runtime scopes; observed={sorted(scopes)}, "
                f"allowed={sorted(allowed_scopes)}"
            )


def _audit_supplemental_coverage(
    analysis: pd.DataFrame,
    analysis_name: str,
    report: AuditReport,
) -> None:
    context = f"paper: {analysis_name}"
    if not _require_columns(
        analysis,
        ("dataset_family", "dataset_instance", "week", "seed", "method", "summary_level"),
        report,
        context,
    ):
        return

    natural_key = ("dataset_family", "dataset_instance", "week", "seed", "summary_level", "method")
    expected_combinations = _expected_paper_synthetic_combinations()
    expected_rows = len(expected_combinations) * len(SEEDS)
    if len(analysis) != expected_rows:
        report.error(
            f"{context}: expected exactly {expected_rows} synthetic base rows, "
            f"found {len(analysis)}"
        )
    _check_no_duplicate_keys(analysis, natural_key, report, context)
    if "run" in analysis.columns:
        report.error(f"{context}: run must not be part of the merged synthetic analysis frame")

    method = analysis["method"].astype(str)
    real = method.eq("real")
    if real.any():
        report.error(f"{context}: real/RAW rows must not appear in the synthetic analysis frame")

    observed_combinations = set(
        analysis[["dataset_family", "method", "summary_level"]]
        .astype(str)
        .itertuples(index=False, name=None)
    )
    if observed_combinations != expected_combinations:
        report.error(
            f"{context}: synthetic combinations mismatch; "
            f"missing={_sample_items(expected_combinations - observed_combinations)}, "
            f"extra={_sample_items(observed_combinations - expected_combinations)}"
        )

    main_s4 = method.isin(REPEATED_SUMMARY_METHODS) & analysis["summary_level"].astype(str).eq("S4")
    expected_main_s4_rows = (
        len(("UCI", "OULAD", "MOOC"))
        * len(REPEATED_SUMMARY_METHODS)
        * len(SEEDS)
    )
    for metric in ("auroc_utility_ratio", "normalized_l1", "exact_train_match_rate"):
        if metric not in analysis.columns:
            report.error(f"{context} lacks required merged S4 metric {metric}")
            continue
        values = pd.to_numeric(analysis.loc[main_s4, metric], errors="coerce")
        if len(values) != expected_main_s4_rows or not np.isfinite(values).all():
            report.error(
                f"{context}: all {expected_main_s4_rows} main-method S4 rows must have "
                f"finite {metric}; "
                f"rows={len(values)}, finite={int(np.isfinite(values).sum())}"
            )

    for coverage_metric in (
        "numeric_coverage_rate",
        "dashboard_rank_coverage_rate",
        "fairness_rank_coverage_rate",
    ):
        if coverage_metric not in analysis.columns:
            report.error(f"{context} lacks {coverage_metric}")
            continue
        coverage = pd.to_numeric(analysis[coverage_metric], errors="coerce")
        bad_synthetic = ~real & (
            ~np.isfinite(coverage) | coverage.lt(-1e-12) | coverage.gt(1 + 1e-12)
        )
        if bad_synthetic.any():
            report.error(
                f"{context} has {int(bad_synthetic.sum())} non-finite/out-of-range synthetic "
                f"{coverage_metric} values"
            )


def _audit_paper(root: Path, report: AuditReport) -> None:
    paper = root / "paper"
    if not paper.is_dir():
        report.error(f"paper: missing paper directory {paper}")
        return
    main_tables = paper / "main_tables"
    main_figures = paper / "main_figures"
    if not main_tables.is_dir():
        report.error(f"paper: missing main_tables directory {main_tables}")
    if not main_figures.is_dir():
        report.error(f"paper: missing main_figures directory {main_figures}")

    if main_tables.is_dir():
        for name in PAPER_MAIN_TABLES:
            csv_path = main_tables / name
            markdown_path = csv_path.with_suffix(".md")
            if not csv_path.is_file():
                report.error(f"paper: missing main table {csv_path}")
                continue
            try:
                frame = pd.read_csv(csv_path, low_memory=False)
            except Exception as exc:
                report.error(f"paper/main_tables/{name}: cannot read CSV: {type(exc).__name__}: {exc}")
            else:
                _audit_paper_table_values(frame, name, report)
            if not markdown_path.is_file() or markdown_path.stat().st_size < 20:
                report.error(f"paper: missing or empty Markdown main table {markdown_path}")

    if main_figures.is_dir():
        for name in PAPER_MAIN_FIGURES:
            figure_path = main_figures / name
            if not figure_path.is_file():
                report.error(f"paper: missing main figure {figure_path}")
                continue
            _audit_png(figure_path, report, f"paper/main_figures/{name}")

    analysis_path = paper / "supp_tables" / "supp_table_01_all_analysis_rows.csv"
    if not analysis_path.is_file():
        report.error(f"paper: missing analysis table {analysis_path}")
    else:
        try:
            analysis = pd.read_csv(analysis_path, low_memory=False)
        except Exception as exc:
            report.error(f"paper: cannot read {analysis_path}: {type(exc).__name__}: {exc}")
        else:
            _audit_supplemental_coverage(analysis, analysis_path.name, report)


def _print_report(
    root: Path,
    phases: Mapping[tuple[str, str], PhaseData],
    report: AuditReport,
    specs: Sequence[PhaseSpec] = PHASES,
) -> None:
    print(f"Clean-run audit: {root}")
    for spec in specs:
        data = phases.get((spec.family, spec.kind))
        if data is None:
            print(f"  [MISSING] {spec.label}")
            continue
        counts = ", ".join(f"{name}={len(frame)}" for name, frame in sorted(data.tables.items()))
        print(f"  [READ] {spec.label}: cards={len(data.cards)}; {counts}")
    for warning in report.warnings:
        print(f"[WARN] {warning}")
    for error in report.errors:
        print(f"[FAIL] {error}")
    if report.errors:
        print(f"AUDIT FAILED: {len(report.errors)} hard failure(s), {len(report.warnings)} warning(s)")
    else:
        print(f"AUDIT PASSED: 0 hard failures, {len(report.warnings)} warning(s)")


def _select_phase_specs(
    *,
    summary_only: bool,
    privacy_only: bool,
) -> tuple[PhaseSpec, ...]:
    if summary_only:
        return tuple(spec for spec in PHASES if spec.kind == "summary")
    if privacy_only:
        return tuple(spec for spec in PHASES if spec.kind in {"summary", "raw"})
    return PHASES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only structural and semantic audit for a clean three-seed SUMMIT-LA run."
    )
    parser.add_argument("run_root", type=Path, help="Root containing the clean experiment phase directories.")
    parser.add_argument("--oracle-epochs", type=int, default=300, help="Expected fixed CTGAN/TVAE epoch count.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--summary-only",
        action="store_true",
        help="Audit the three S1-S4 summary-grid phases without requiring raw references or paper artifacts.",
    )
    mode.add_argument(
        "--privacy-only",
        action="store_true",
        help=(
            "Audit the three summary-grid and three S4 raw/privacy phases, including "
            "cross-phase consistency, without requiring TabDDPM or paper artifacts."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.run_root.expanduser().resolve()
    selected_specs = _select_phase_specs(
        summary_only=args.summary_only,
        privacy_only=args.privacy_only,
    )
    report = AuditReport()
    if not root.is_dir():
        report.error(f"run root does not exist or is not a directory: {root}")
        _print_report(root, {}, report, selected_specs)
        return 1
    if args.oracle_epochs <= 0:
        report.error(f"--oracle-epochs must be positive, got {args.oracle_epochs}")
        _print_report(root, {}, report, selected_specs)
        return 1

    _audit_llm_validation_manifest(root, report)
    phases: dict[tuple[str, str], PhaseData] = {}
    for spec in selected_specs:
        data = _audit_phase(root, spec, args.oracle_epochs, report)
        if data is not None:
            phases[(spec.family, spec.kind)] = data
    _audit_split_fingerprints_across_phases(phases, report)
    if not args.summary_only:
        _audit_s4_consistency(phases, report)
    _audit_summit_not_ipf(phases, report)
    if not args.summary_only and not args.privacy_only:
        _audit_paper(root, report)
    _print_report(root, phases, report, selected_specs)
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
