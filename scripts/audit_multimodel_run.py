from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.card_reference_integrity import (
    MANIFEST_FIELDS,
    canonical_card_path,
    canonical_json_bytes,
    expected_card_keys,
    portable_config_paths,
    portable_relative_path,
    read_strict_json,
)
from summit_la.generation.external import LEGACY_API_ARTIFACT_SEEDS
from summit_la.randomness import (
    STREAM_DERIVATION,
    synthesis_stream_seed,
)

SEEDS = (0, 1, 2)
MODELS = ("logistic", "mlp", "lightgbm")
MODEL_ROWS = (*MODELS, "macro_average")
LEVELS = ("S1", "S2", "S3", "S4")
DEFAULT_ORACLE_EPOCHS = 300
DEFAULT_TABDDPM_TRAINING_STEPS = 5_000
DEFAULT_TABDDPM_BATCH_SIZE = 1_024
DEFAULT_TABDDPM_NUM_TIMESTEPS = 1_000
DEFAULT_PRIVACY_BATCH_SIZE = 1_024
LOCAL_METHODS = (
    "independent",
    "outcome_conditioned",
    "ipf",
    "conditional_moments",
    "censored_entropy",
    "summit",
)
NUMERIC_ATTRIBUTION_METHOD = "summit_numeric_ablation"
LLM_METHODS = ("llm_chatgpt", "llm_deepseek", "llm_grok")
RAW_METHODS = (*LOCAL_METHODS, *LLM_METHODS, "ctgan", "tvae")
METRICS = (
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
class Phase:
    family: str
    instance: str
    directory: str
    kind: str
    methods: tuple[str, ...]


PHASES = (
    Phase(
        "uci",
        "uci_both_early",
        "uci_summary_grid",
        "summary",
        (*LOCAL_METHODS, *LLM_METHODS),
    ),
    Phase(
        "oulad",
        "oulad_week8",
        "oulad_summary_grid",
        "summary",
        (*LOCAL_METHODS, NUMERIC_ATTRIBUTION_METHOD, *LLM_METHODS),
    ),
    Phase(
        "mooc",
        "mooc_harvardx_day28_50k",
        "mooc_summary_grid",
        "summary",
        (*LOCAL_METHODS, NUMERIC_ATTRIBUTION_METHOD, *LLM_METHODS),
    ),
    Phase("uci", "uci_both_early", "uci_s4_raw_references", "raw", RAW_METHODS),
    Phase("oulad", "oulad_week8", "oulad_s4_raw_references", "raw", RAW_METHODS),
    Phase(
        "mooc", "mooc_harvardx_day28_50k", "mooc_s4_raw_references", "raw", RAW_METHODS
    ),
    Phase("uci", "uci_both_early", "uci_s4_tabddpm_reference", "tabddpm", ("tabddpm",)),
    Phase(
        "oulad", "oulad_week8", "oulad_s4_tabddpm_reference", "tabddpm", ("tabddpm",)
    ),
    Phase(
        "mooc",
        "mooc_harvardx_day28_50k",
        "mooc_s4_tabddpm_reference",
        "tabddpm",
        ("tabddpm",),
    ),
)


class Audit:
    def __init__(self) -> None:
        self.errors: list[str] = []

    def check(self, condition: bool, message: str) -> None:
        if not condition:
            self.errors.append(message)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generated_keys(phase: Phase) -> set[tuple[int, str, str, str]]:
    keys: set[tuple[int, str, str, str]] = set()
    if phase.kind == "summary":
        for seed in SEEDS:
            for level in LEVELS:
                for method in phase.methods:
                    if method in LLM_METHODS and level != "S4":
                        continue
                    if method == NUMERIC_ATTRIBUTION_METHOD and level != "S3":
                        continue
                    keys.add((seed, level, level, method))
    else:
        for seed in SEEDS:
            for method in phase.methods:
                reported = "S4" if method in (*LOCAL_METHODS, *LLM_METHODS) else "RAW"
                keys.add((seed, reported, "S4", method))
    return keys


def _row_key(row: pd.Series) -> tuple[int, str, str, str]:
    return (
        int(row["seed"]),
        str(row["summary_level"]),
        str(row["reference_summary_level"]),
        str(row["method"]),
    )


def _read_table(path: Path, audit: Audit) -> pd.DataFrame:
    audit.check(path.is_file(), f"missing table: {path}")
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
        audit.errors.append(f"cannot read {path}: {exc}")
        return pd.DataFrame()


def _audit_config(
    root: Path,
    phase: Phase,
    audit: Audit,
    *,
    require_portable_paths: bool = True,
    oracle_epochs: int = DEFAULT_ORACLE_EPOCHS,
    tabddpm_training_steps: int = DEFAULT_TABDDPM_TRAINING_STEPS,
    tabddpm_batch_size: int = DEFAULT_TABDDPM_BATCH_SIZE,
    tabddpm_num_timesteps: int = DEFAULT_TABDDPM_NUM_TIMESTEPS,
    privacy_batch_size: int = DEFAULT_PRIVACY_BATCH_SIZE,
) -> dict:
    path = root / "run_config.json"
    audit.check(path.is_file(), f"{phase.directory}: missing run_config.json")
    if not path.is_file():
        return {}
    config = json.loads(path.read_text(encoding="utf-8"))
    expected_levels = list(LEVELS) if phase.kind == "summary" else ["S4"]
    expected = {
        "dataset": phase.family,
        "summary_levels": expected_levels,
        "methods": list(phase.methods),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "replicate_seeds": list(SEEDS),
        "seed_protocol": "prespecified_replicates_with_named_streams",
        "split_seed_rule": "replicate_seed_identity",
        "synthesis_stream": "synthesis",
        "synthesis_stream_seeds": {
            str(seed): int(synthesis_stream_seed(seed)) for seed in SEEDS
        },
        "random_stream_derivation": STREAM_DERIVATION,
        "min_cell": 10,
        "test_size": 0.3,
        "save_synthetic": True,
        "downstream_reporting": "per_model_plus_unweighted_macro_average",
        "split_strategy": "learner_group_disjoint",
    }
    if require_portable_paths:
        output_dir, card_reference_dir = portable_config_paths(phase)
        expected.update(
            {
                "output_dir": output_dir,
                "card_reference_dir": card_reference_dir,
            }
        )
    if phase.kind in {"raw", "tabddpm"}:
        expected.update(
            {
                "include_oracles": True,
                "privacy_batch_size": privacy_batch_size,
                "oracle_enable_gpu": True,
            }
        )
    if phase.kind == "raw":
        expected.update(
            {
                "oracle_epochs": oracle_epochs,
                "oracle_batch_size": "auto",
            }
        )
    if phase.kind == "tabddpm":
        expected.update(
            {
                "tabddpm_training_steps": tabddpm_training_steps,
                "tabddpm_batch_size": tabddpm_batch_size,
                "tabddpm_num_timesteps": tabddpm_num_timesteps,
                "tabddpm_missing_imputation": "median",
                "tabddpm_conditional_generation": True,
                "tabddpm_full_determinism": True,
                "tabddpm_training_row_order": "seeded_permutation_before_fit",
                "tabddpm_require_gpu": True,
            }
        )
    for key, value in expected.items():
        audit.check(
            config.get(key) == value,
            f"{phase.directory}: run_config[{key!r}]={config.get(key)!r}, expected {value!r}",
        )
    audit.check(
        bool(config.get("compute_privacy")) == (phase.kind in {"raw", "tabddpm"}),
        f"{phase.directory}: compute_privacy does not match phase",
    )
    audit.check(
        config.get("privacy_numeric_range_reference") == "train_only",
        f"{phase.directory}: privacy numeric ranges are not train-only",
    )
    audit.check(
        config.get("privacy_proximity_comparison") == "deterministic_equal_row_pools",
        f"{phase.directory}: privacy proximity comparison is not size-balanced",
    )
    audit.check(
        config.get("privacy_learned_neighbor_cv") == "stratified_group",
        f"{phase.directory}: privacy attack CV is not learner-group-aware",
    )
    return config


def _audit_split_metadata(df: pd.DataFrame, phase: Phase, audit: Audit) -> None:
    required = {
        "split_strategy",
        "group_overlap_count",
        "train_group_fingerprint",
        "test_group_fingerprint",
        "replicate_seed",
        "split_seed",
        "synthesis_stream",
        "synthesis_stream_seed",
        "random_stream_derivation",
    }
    audit.check(
        required.issubset(df.columns), f"{phase.directory}: missing split metadata"
    )
    if not required.issubset(df.columns):
        return
    audit.check(
        df["split_strategy"].astype(str).eq("learner_group_disjoint").all(),
        f"{phase.directory}: non learner-disjoint row",
    )
    overlap = pd.to_numeric(df["group_overlap_count"], errors="coerce")
    audit.check(overlap.eq(0).all(), f"{phase.directory}: learner overlap is nonzero")
    for seed, rows in df.groupby("seed"):
        replicate = int(seed)
        audit.check(
            pd.to_numeric(rows["replicate_seed"], errors="coerce").eq(replicate).all()
            and pd.to_numeric(rows["split_seed"], errors="coerce").eq(replicate).all(),
            f"{phase.directory}: replicate/split seed mismatch for replicate={replicate}",
        )
        audit.check(
            rows["synthesis_stream"].astype(str).eq("synthesis").all()
            and pd.to_numeric(rows["synthesis_stream_seed"], errors="coerce")
            .eq(synthesis_stream_seed(replicate))
            .all()
            and rows["random_stream_derivation"]
            .astype(str)
            .eq(STREAM_DERIVATION)
            .all(),
            f"{phase.directory}: named synthesis stream mismatch for replicate={replicate}",
        )
        audit.check(
            rows["train_group_fingerprint"].astype(str).nunique() == 1
            and rows["test_group_fingerprint"].astype(str).nunique() == 1,
            f"{phase.directory}: inconsistent fingerprints for seed={seed}",
        )


def _audit_macro_rows(model: pd.DataFrame, phase: Phase, audit: Audit) -> None:
    key_cols = ["seed", "summary_level", "reference_summary_level", "method"]
    for key, rows in model.groupby(key_cols, dropna=False):
        names = set(rows["downstream_model"].astype(str))
        audit.check(
            names == set(MODEL_ROWS),
            f"{phase.directory}: model set mismatch at {key}: {sorted(names)}",
        )
        macro = rows[rows["downstream_model"].astype(str).eq("macro_average")]
        sources = rows[rows["downstream_model"].astype(str).isin(MODELS)]
        if len(macro) != 1 or len(sources) != 3:
            continue
        for metric in METRICS:
            if metric not in rows.columns:
                continue
            expected = pd.to_numeric(sources[metric], errors="coerce").mean()
            observed = pd.to_numeric(macro[metric], errors="coerce").iloc[0]
            if np.isfinite(expected) or np.isfinite(observed):
                audit.check(
                    bool(
                        np.isclose(
                            observed, expected, rtol=1e-10, atol=1e-12, equal_nan=True
                        )
                    ),
                    f"{phase.directory}: incorrect macro {metric} at {key}",
                )


def _audit_cached_oracle_provenance(
    rows: pd.DataFrame,
    phase: Phase,
    audit: Audit,
) -> None:
    """Validate the content-addressed provenance restored with cached oracles."""

    if "synthetic_source" not in rows.columns:
        return
    cached = rows.loc[rows["synthetic_source"].astype(str).eq("saved_cohort")]
    if cached.empty:
        return

    required = {
        "oracle_cache_provenance_status",
        "oracle_cache_source_file_sha256",
        "synthetic_input_sha256",
        "oracle_cache_original_runtime_scope",
        "oracle_cache_original_synthetic_acquisition_seconds",
    }
    audit.check(
        required.issubset(cached.columns),
        f"{phase.directory}: cached raw-oracle provenance metadata incomplete",
    )
    if not required.issubset(cached.columns):
        return

    audit.check(
        cached["oracle_cache_provenance_status"]
        .astype(str)
        .eq("verified_content_addressed_sidecar")
        .all(),
        f"{phase.directory}: cached raw-oracle provenance status mismatch",
    )
    source_hash = (
        cached["oracle_cache_source_file_sha256"].astype(str).str.strip().str.lower()
    )
    input_hash = cached["synthetic_input_sha256"].astype(str).str.strip().str.lower()
    valid_hash = source_hash.str.fullmatch(
        r"[0-9a-f]{64}", na=False
    ) & input_hash.str.fullmatch(r"[0-9a-f]{64}", na=False)
    audit.check(
        bool(valid_hash.all() and source_hash.eq(input_hash).all()),
        f"{phase.directory}: cached raw-oracle source hash mismatch",
    )
    audit.check(
        cached["oracle_cache_original_runtime_scope"]
        .astype(str)
        .eq("in_process_raw_training_and_synthesis")
        .all(),
        f"{phase.directory}: cached raw-oracle original runtime scope mismatch",
    )
    original_seconds = pd.to_numeric(
        cached["oracle_cache_original_synthetic_acquisition_seconds"],
        errors="coerce",
    )
    audit.check(
        bool(
            np.isfinite(original_seconds.to_numpy(dtype=float)).all()
            and original_seconds.gt(0).all()
        ),
        f"{phase.directory}: cached raw-oracle original training/synthesis runtime invalid",
    )


def _audit_oracle_metadata(
    model: pd.DataFrame,
    phase: Phase,
    audit: Audit,
    *,
    oracle_epochs: int,
    tabddpm_training_steps: int,
    tabddpm_batch_size: int,
    tabddpm_num_timesteps: int,
) -> None:
    if phase.kind == "raw":
        rows = model[model["method"].astype(str).isin({"ctgan", "tvae"})]
        required = {
            "oracle_epochs",
            "oracle_batch_size",
            "oracle_device",
            "oracle_gpu_used",
        }
        audit.check(
            required.issubset(rows.columns),
            f"{phase.directory}: raw-oracle metadata incomplete",
        )
        if not required.issubset(rows.columns):
            return
        epochs = pd.to_numeric(rows["oracle_epochs"], errors="coerce")
        audit.check(
            epochs.eq(oracle_epochs).all(),
            f"{phase.directory}: raw-oracle epoch mismatch",
        )
        device = rows["oracle_device"].astype(str).str.lower()
        gpu = rows["oracle_gpu_used"].astype(str).str.lower()
        audit.check(
            device.str.startswith("cuda").all(),
            f"{phase.directory}: raw oracle was not GPU-trained",
        )
        audit.check(
            gpu.isin({"true", "1"}).all(),
            f"{phase.directory}: raw oracle GPU flag is false",
        )
        batch = pd.to_numeric(rows["oracle_batch_size"], errors="coerce")
        expected_batch = np.where(
            rows["method"].astype(str).eq("tvae") & (phase.family == "uci"),
            128,
            500,
        )
        audit.check(
            np.array_equal(batch.to_numpy(), expected_batch),
            f"{phase.directory}: raw-oracle resolved batch size mismatch",
        )
        _audit_cached_oracle_provenance(rows, phase, audit)
    elif phase.kind == "tabddpm":
        rows = model[model["method"].astype(str).eq("tabddpm")]
        audit.check(not rows.empty, f"{phase.directory}: missing TabDDPM model rows")
        if rows.empty:
            return
        required = {
            "oracle_training_steps",
            "oracle_batch_size",
            "oracle_num_timesteps",
            "oracle_device",
            "oracle_gpu_used",
            "oracle_missing_imputation",
            "oracle_conditional_generation",
            "oracle_training_row_order",
            "oracle_training_row_shuffle_seed",
        }
        audit.check(
            required.issubset(rows.columns),
            f"{phase.directory}: TabDDPM metadata incomplete",
        )
        if not required.issubset(rows.columns):
            return
        exact_numeric = {
            "oracle_training_steps": tabddpm_training_steps,
            "oracle_batch_size": tabddpm_batch_size,
            "oracle_num_timesteps": tabddpm_num_timesteps,
        }
        for column, expected in exact_numeric.items():
            values = pd.to_numeric(rows[column], errors="coerce")
            audit.check(
                values.eq(expected).all(), f"{phase.directory}: {column} mismatch"
            )
        audit.check(
            rows["oracle_device"].astype(str).str.lower().str.startswith("cuda").all()
            and rows["oracle_gpu_used"]
            .astype(str)
            .str.lower()
            .isin({"true", "1"})
            .all(),
            f"{phase.directory}: TabDDPM was not GPU-trained",
        )
        audit.check(
            rows["oracle_missing_imputation"].astype(str).eq("median").all()
            and rows["oracle_conditional_generation"]
            .astype(str)
            .str.lower()
            .isin({"true", "1"})
            .all()
            and rows["oracle_training_row_order"]
            .astype(str)
            .eq("seeded_permutation_before_fit")
            .all(),
            f"{phase.directory}: TabDDPM protocol metadata mismatch",
        )
        for seed, seed_rows in rows.groupby("seed"):
            shuffle_seed = pd.to_numeric(
                seed_rows["oracle_training_row_shuffle_seed"], errors="coerce"
            )
            audit.check(
                shuffle_seed.eq(synthesis_stream_seed(int(seed))).all(),
                f"{phase.directory}: TabDDPM shuffle stream mismatch for replicate={seed}",
            )
        _audit_cached_oracle_provenance(rows, phase, audit)


def _audit_saved_samples(
    root: Path, phase: Phase, keys: set[tuple[int, str, str, str]], audit: Audit
) -> None:
    sample_root = root / "synthetic_samples"
    expected = {
        f"{phase.instance}_seed{seed}_{reference}_{method}.csv.gz"
        for seed, _, reference, method in keys
    }
    observed = (
        {path.name for path in sample_root.glob("*.csv.gz")}
        if sample_root.is_dir()
        else set()
    )
    audit.check(
        observed == expected,
        f"{phase.directory}: synthetic file set mismatch; missing={sorted(expected - observed)}, extra={sorted(observed - expected)}",
    )


def _audit_card_references(
    card_root: Path,
    phase_root: Path,
    phase: Phase,
    audit: Audit,
) -> None:
    """Require a complete, portable, content-addressed Card manifest per phase."""

    manifest_path = phase_root / "card_references.json"
    audit.check(
        manifest_path.is_file(),
        f"{phase.directory}: missing card_references.json",
    )
    if not manifest_path.is_file():
        return
    try:
        entries = read_strict_json(manifest_path)
    except Exception as exc:
        audit.errors.append(
            f"{phase.directory}: invalid strict card_references.json: "
            f"{type(exc).__name__}: {exc}"
        )
        return
    if not isinstance(entries, list) or not all(
        isinstance(entry, dict) for entry in entries
    ):
        audit.errors.append(
            f"{phase.directory}: card_references.json must be a list of objects"
        )
        return

    allowed_root = card_root.resolve()
    expected = expected_card_keys(phase.instance, phase.kind, seeds=SEEDS)
    observed: set[tuple[str, int, str]] = set()
    for index, entry in enumerate(entries):
        context = f"{phase.directory}: Card reference {index}"
        if set(entry) != MANIFEST_FIELDS:
            audit.errors.append(
                f"{context} fields mismatch; "
                f"missing={sorted(MANIFEST_FIELDS - set(entry))}, "
                f"extra={sorted(set(entry) - MANIFEST_FIELDS)}"
            )
        seed = entry.get("split_seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            audit.errors.append(f"{context} has invalid split_seed={seed!r}")
            continue
        key = (
            str(entry.get("dataset_instance", "")),
            seed,
            str(entry.get("summary_level", "")),
        )
        if key in observed:
            audit.errors.append(f"{context} duplicates key {key}")
            continue
        observed.add(key)
        if key not in expected:
            audit.errors.append(f"{context} has unexpected key {key}")
            continue

        relative = entry.get("card_path")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
        ):
            audit.errors.append(f"{context} must use a nonempty relative card_path")
            continue
        expected_path = canonical_card_path(card_root, phase.family, key)
        expected_relative = portable_relative_path(expected_path, phase_root)
        normalized_relative = relative.replace("\\", "/")
        if normalized_relative != expected_relative:
            audit.errors.append(
                f"{context} uses noncanonical card_path={relative!r}, "
                f"expected {expected_relative!r}"
            )

        referenced_path = (phase_root / relative).resolve()
        try:
            referenced_path.relative_to(allowed_root)
        except ValueError:
            audit.errors.append(f"{context} escapes experiment Card root: {relative!r}")
            continue
        if referenced_path != expected_path:
            audit.errors.append(
                f"{context} resolves to {referenced_path}, expected {expected_path}"
            )
            continue
        if not referenced_path.is_file() or referenced_path.is_symlink():
            audit.errors.append(
                f"{context} does not resolve to a plain Card file: {referenced_path}"
            )
            continue
        try:
            card = read_strict_json(referenced_path)
        except Exception as exc:
            audit.errors.append(
                f"{context} references invalid strict JSON: {type(exc).__name__}: {exc}"
            )
            continue
        if not isinstance(card, dict):
            audit.errors.append(f"{context} Card root is not an object")
            continue
        physical = referenced_path.read_bytes()
        try:
            canonical = canonical_json_bytes(card)
        except (TypeError, ValueError) as exc:
            audit.errors.append(f"{context} Card is not canonicalizable: {exc}")
            continue
        if physical != canonical:
            audit.errors.append(
                f"{context} referenced Card is not canonical compact JSON"
            )
        observed_hash = hashlib.sha256(physical).hexdigest()
        if entry.get("card_sha256") != observed_hash:
            audit.errors.append(f"{context} SHA-256 mismatch")
        card_bytes = entry.get("card_bytes")
        if (
            isinstance(card_bytes, bool)
            or not isinstance(card_bytes, int)
            or card_bytes != len(physical)
        ):
            audit.errors.append(
                f"{context} byte count mismatch: "
                f"manifest={card_bytes!r}, actual={len(physical)}"
            )

    if observed != expected:
        audit.errors.append(
            f"{phase.directory}: Card-reference coverage mismatch; "
            f"missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )

    if phase.kind == "summary":
        cards_dir = phase_root / "cards"
        expected_files = {
            f"{instance}_seed{seed}_{level}.json" for instance, seed, level in expected
        }
        observed_files = (
            {path.name for path in cards_dir.glob("*.json")}
            if cards_dir.is_dir()
            else set()
        )
        audit.check(
            observed_files == expected_files,
            f"{phase.directory}: Card file set mismatch; "
            f"missing={sorted(expected_files - observed_files)}, "
            f"extra={sorted(observed_files - expected_files)}",
        )
    else:
        audit.check(
            not (phase_root / "cards").exists(),
            f"{phase.directory}: raw-reference phase must not materialize cards/",
        )


def _audit_cards(main_root: Path, audit: Audit) -> None:
    manifest_path = main_root / "preserved_cards.json"
    audit.check(manifest_path.is_file(), "missing preserved_cards.json")
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit.check(
        len(manifest) == 36,
        f"preserved Card manifest has {len(manifest)} entries, expected 36",
    )
    for entry in manifest:
        path = main_root / str(entry["run"]) / "cards" / str(entry["file"])
        audit.check(path.is_file(), f"missing preserved Card: {path}")
        if path.is_file():
            audit.check(
                _sha256(path) == entry["sha256"], f"preserved Card changed: {path}"
            )

    llm_manifest_path = main_root / "llm_validation_manifest.json"
    audit.check(llm_manifest_path.is_file(), "missing llm_validation_manifest.json")
    if llm_manifest_path.is_file():
        llm_manifest = json.loads(llm_manifest_path.read_text(encoding="utf-8"))
        records = llm_manifest.get("records", [])
        audit.check(
            llm_manifest.get("schema_version") == 2
            and llm_manifest.get("expected_files") == 27
            and llm_manifest.get("accepted_files") == 27
            and llm_manifest.get("replicate_seeds") == list(SEEDS)
            and llm_manifest.get("statistical_unit") == "learner_disjoint_replicate"
            and len(records) == 27,
            "LLM validation manifest is incomplete",
        )
        observed: set[tuple[str, str, int]] = set()
        phase_by_instance = {
            phase.instance: phase.directory
            for phase in PHASES
            if phase.kind == "summary"
        }
        for record in records:
            try:
                instance = str(record["dataset_instance"])
                provider = str(record["provider"])
                replicate = int(record["replicate_seed"])
            except (KeyError, TypeError, ValueError):
                audit.errors.append(
                    "LLM validation manifest contains an invalid record key"
                )
                continue
            observed.add((instance, provider, replicate))
            expected_name = f"{instance}_replicate{replicate}_S4.csv"
            audit.check(
                Path(str(record.get("file", ""))).name == expected_name,
                f"LLM manifest uses a noncanonical filename for {instance}/{provider}/{replicate}",
            )
            audit.check(
                record.get("api_artifact_seed")
                == LEGACY_API_ARTIFACT_SEEDS.get(replicate)
                and record.get("api_artifact_seed_role")
                == "legacy_external_generation_provenance_only",
                f"LLM manifest lost API artifact provenance for {instance}/{provider}/{replicate}",
            )
            phase_name = phase_by_instance.get(instance)
            card_path = (
                main_root
                / str(phase_name)
                / "cards"
                / f"{instance}_seed{replicate}_S4.json"
            )
            if card_path.is_file():
                audit.check(
                    record.get("card_sha256") == _sha256(card_path),
                    f"LLM manifest Card hash mismatch for {instance}/{provider}/{replicate}",
                )
        expected_records = {
            (phase.instance, provider, replicate)
            for phase in PHASES
            if phase.kind == "summary"
            for provider in ("chatgpt", "deepseek", "grok")
            for replicate in SEEDS
        }
        audit.check(
            observed == expected_records,
            "LLM validation manifest replicate set is incomplete",
        )


def _audit_phase(
    main_root: Path,
    phase: Phase,
    audit: Audit,
    *,
    card_root: Path | None = None,
    oracle_epochs: int = DEFAULT_ORACLE_EPOCHS,
    tabddpm_training_steps: int = DEFAULT_TABDDPM_TRAINING_STEPS,
    tabddpm_batch_size: int = DEFAULT_TABDDPM_BATCH_SIZE,
    tabddpm_num_timesteps: int = DEFAULT_TABDDPM_NUM_TIMESTEPS,
    privacy_batch_size: int = DEFAULT_PRIVACY_BATCH_SIZE,
) -> None:
    root = main_root / phase.directory
    audit.check(root.is_dir(), f"missing phase directory: {root}")
    if not root.is_dir():
        return
    isolated_phase_work = main_root.name == ".phase_work"
    effective_card_root = (
        card_root.resolve()
        if card_root is not None
        else (
            main_root.parent.resolve() if isolated_phase_work else main_root.resolve()
        )
    )
    _audit_config(
        root,
        phase,
        audit,
        require_portable_paths=not isolated_phase_work,
        oracle_epochs=oracle_epochs,
        tabddpm_training_steps=tabddpm_training_steps,
        tabddpm_batch_size=tabddpm_batch_size,
        tabddpm_num_timesteps=tabddpm_num_timesteps,
        privacy_batch_size=privacy_batch_size,
    )
    _audit_card_references(effective_card_root, root, phase, audit)
    tables = root / "tables"
    model = _read_table(tables / "model_metrics.csv", audit)
    results = _read_table(tables / "results_long.csv", audit)
    disclosure = _read_table(tables / "disclosure_metrics.csv", audit)
    runtime = _read_table(tables / "runtime_metrics.csv", audit)
    expected = _generated_keys(phase)

    required_model = {
        "dataset_instance",
        "seed",
        "summary_level",
        "reference_summary_level",
        "method",
        "downstream_model",
        "evaluation_status",
    }
    audit.check(
        required_model.issubset(model.columns),
        f"{phase.directory}: model schema incomplete",
    )
    if required_model.issubset(model.columns):
        audit.check(
            model["dataset_instance"].astype(str).eq(phase.instance).all(),
            f"{phase.directory}: wrong instance",
        )
        audit.check(
            model["evaluation_status"].astype(str).eq("ok").all(),
            f"{phase.directory}: failed model rows present",
        )
        generated = model[model["method"].astype(str).ne("real")]
        observed = {_row_key(row) for _, row in generated.iterrows()}
        audit.check(
            observed == expected,
            f"{phase.directory}: generated model cohort set mismatch",
        )
        real = model[model["method"].astype(str).eq("real")]
        audit.check(
            len(real) == len(SEEDS) * len(MODEL_ROWS),
            f"{phase.directory}: real row count={len(real)}, expected 12",
        )
        audit.check(
            len(generated) == len(expected) * len(MODEL_ROWS),
            f"{phase.directory}: generated model row count mismatch",
        )
        _audit_macro_rows(model, phase, audit)
        _audit_split_metadata(model, phase, audit)
        _audit_oracle_metadata(
            model,
            phase,
            audit,
            oracle_epochs=oracle_epochs,
            tabddpm_training_steps=tabddpm_training_steps,
            tabddpm_batch_size=tabddpm_batch_size,
            tabddpm_num_timesteps=tabddpm_num_timesteps,
        )
        probability_columns = [
            name
            for name in METRICS
            if name in model.columns
            and name not in {"auroc_utility_ratio", "top10_recall_ratio"}
        ]
        for column in probability_columns:
            values = pd.to_numeric(model[column], errors="coerce")
            audit.check(
                values.notna().all() and values.between(0, 1).all(),
                f"{phase.directory}: invalid {column}",
            )

    required_result = required_model
    audit.check(
        required_result.issubset(results.columns),
        f"{phase.directory}: results schema incomplete",
    )
    if required_result.issubset(results.columns):
        observed_results = {_row_key(row) for _, row in results.iterrows()}
        audit.check(
            observed_results == expected,
            f"{phase.directory}: results cohort set mismatch",
        )
        audit.check(
            len(results) == len(expected) * len(MODEL_ROWS),
            f"{phase.directory}: results row count mismatch",
        )
        audit.check(
            results["evaluation_status"].astype(str).eq("ok").all(),
            f"{phase.directory}: failed result rows present",
        )

    one_row_required = {"seed", "summary_level", "reference_summary_level", "method"}
    audit.check(
        one_row_required.issubset(disclosure.columns),
        f"{phase.directory}: disclosure schema incomplete",
    )
    if one_row_required.issubset(disclosure.columns):
        observed_disclosure = {_row_key(row) for _, row in disclosure.iterrows()}
        audit.check(
            observed_disclosure == expected and len(disclosure) == len(expected),
            f"{phase.directory}: disclosure cohort rows mismatch",
        )

    if phase.kind in {"raw", "tabddpm"}:
        privacy = _read_table(tables / "privacy_metrics.csv", audit)
        if one_row_required.issubset(privacy.columns):
            observed_privacy = {_row_key(row) for _, row in privacy.iterrows()}
            audit.check(
                observed_privacy == expected and len(privacy) == len(expected),
                f"{phase.directory}: privacy cohort rows mismatch",
            )
            for column in (
                "mia_dcr_auc",
                "learned_neighbor_mia_auc",
                "exact_train_match_rate",
                "train_record_reproduction_rate",
                "categorical_train_match_rate",
                "categorical_train_reproduction_rate",
            ):
                audit.check(
                    column in privacy.columns,
                    f"{phase.directory}: missing privacy metric {column}",
                )
                if column in privacy.columns:
                    values = pd.to_numeric(privacy[column], errors="coerce")
                    audit.check(
                        values.notna().all() and values.between(0, 1).all(),
                        f"{phase.directory}: invalid privacy metric {column}",
                    )
            for column, expected_value in (
                ("exact_match_scope", "target_categorical_numeric_strict"),
                ("categorical_match_scope", "target_and_categorical"),
                ("numeric_range_reference", "train_only"),
                ("proximity_comparison_scope", "deterministic_equal_row_pools"),
                ("learned_neighbor_mia_cv", "stratified_group"),
            ):
                audit.check(
                    column in privacy.columns
                    and privacy[column].astype(str).eq(expected_value).all(),
                    f"{phase.directory}: invalid privacy protocol field {column}",
                )

    audit.check(
        one_row_required.issubset(runtime.columns),
        f"{phase.directory}: runtime schema incomplete",
    )
    if one_row_required.issubset(runtime.columns):
        generated_runtime = runtime[runtime["method"].astype(str).ne("real")]
        observed_runtime = {_row_key(row) for _, row in generated_runtime.iterrows()}
        audit.check(
            observed_runtime == expected and len(generated_runtime) == len(expected),
            f"{phase.directory}: runtime cohort rows mismatch",
        )
        real_runtime = runtime[runtime["method"].astype(str).eq("real")]
        audit.check(
            len(real_runtime) == len(SEEDS),
            f"{phase.directory}: real runtime row count mismatch",
        )
        for column in (
            "synthetic_acquisition_seconds",
            "synthetic_serialization_seconds",
            "fidelity_seconds",
            "privacy_seconds",
            "downstream_seconds",
            "total_seconds",
        ):
            audit.check(
                column in runtime.columns,
                f"{phase.directory}: missing runtime metric {column}",
            )
            if column in runtime.columns:
                generated_values = pd.to_numeric(
                    generated_runtime[column], errors="coerce"
                )
                audit.check(
                    generated_values.notna().all() and generated_values.ge(0).all(),
                    f"{phase.directory}: invalid runtime metric {column}",
                )

    for table_name in (
        "summary_fidelity.csv",
        "numeric_fidelity.csv",
        "dashboard_metrics.csv",
        "fairness_metrics.csv",
    ):
        frame = _read_table(tables / table_name, audit)
        if frame.empty:
            continue
        generated = frame[frame["method"].astype(str).ne("real")]
        observed = {_row_key(row) for _, row in generated.iterrows()}
        audit.check(
            observed == expected,
            f"{phase.directory}: {table_name} cohort coverage mismatch",
        )

    llm_model = (
        model[model.get("method", pd.Series(dtype=str)).astype(str).isin(LLM_METHODS)]
        if not model.empty
        else pd.DataFrame()
    )
    if not llm_model.empty:
        for column in (
            "external_provider",
            "external_replicate_seed",
            "external_api_artifact_seed",
            "external_api_artifact_seed_role",
            "external_file",
            "external_sha256",
        ):
            audit.check(
                column in llm_model.columns and llm_model[column].notna().all(),
                f"{phase.directory}: missing LLM provenance {column}",
            )
        required_llm = {
            "seed",
            "dataset_instance",
            "external_replicate_seed",
            "external_api_artifact_seed",
            "external_api_artifact_seed_role",
            "external_file",
        }
        if (
            required_llm.issubset(llm_model.columns)
            and llm_model[list(required_llm)].notna().all().all()
        ):
            for _, row in llm_model.iterrows():
                replicate = int(row["seed"])
                expected_file = f"{row['dataset_instance']}_replicate{replicate}_S4.csv"
                audit.check(
                    int(row["external_replicate_seed"]) == replicate
                    and int(row["external_api_artifact_seed"])
                    == LEGACY_API_ARTIFACT_SEEDS[replicate]
                    and str(row["external_api_artifact_seed_role"])
                    == "legacy_provenance_only"
                    and Path(str(row["external_file"])).name == expected_file,
                    f"{phase.directory}: invalid LLM replicate provenance at row {row.name}",
                )

    _audit_saved_samples(root, phase, expected, audit)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit the canonical three-seed multimodel experiment."
    )
    parser.add_argument("root")
    parser.add_argument(
        "--phase",
        nargs="+",
        choices=tuple(phase.directory for phase in PHASES),
        help=(
            "Audit only the named phase directories. This is the exact completion "
            "gate used by the resumable runner."
        ),
    )
    parser.add_argument(
        "--skip-global-metadata",
        action="store_true",
        help="Skip preserved-Card and LLM-manifest checks for an isolated phase work root.",
    )
    parser.add_argument(
        "--card-root",
        type=Path,
        help=(
            "Experiment root containing the canonical summary Card phases. "
            "Only needed for an isolated phase-work audit outside root."
        ),
    )
    parser.add_argument("--oracle-epochs", type=int, default=DEFAULT_ORACLE_EPOCHS)
    parser.add_argument(
        "--tabddpm-training-steps",
        type=int,
        default=DEFAULT_TABDDPM_TRAINING_STEPS,
    )
    parser.add_argument(
        "--tabddpm-batch-size",
        type=int,
        default=DEFAULT_TABDDPM_BATCH_SIZE,
    )
    parser.add_argument(
        "--tabddpm-num-timesteps",
        type=int,
        default=DEFAULT_TABDDPM_NUM_TIMESTEPS,
    )
    parser.add_argument(
        "--privacy-batch-size",
        type=int,
        default=DEFAULT_PRIVACY_BATCH_SIZE,
    )
    args = parser.parse_args()
    if args.skip_global_metadata and not args.phase:
        parser.error("--skip-global-metadata is valid only with --phase")
    if args.card_root is not None and not args.phase:
        parser.error("--card-root is valid only with --phase")
    positive_parameters = {
        "--oracle-epochs": args.oracle_epochs,
        "--tabddpm-training-steps": args.tabddpm_training_steps,
        "--tabddpm-batch-size": args.tabddpm_batch_size,
        "--tabddpm-num-timesteps": args.tabddpm_num_timesteps,
        "--privacy-batch-size": args.privacy_batch_size,
    }
    invalid_parameters = [
        name for name, value in positive_parameters.items() if value <= 0
    ]
    if invalid_parameters:
        parser.error(f"positive integers required for: {', '.join(invalid_parameters)}")
    root = Path(args.root).resolve()
    card_root = args.card_root.resolve() if args.card_root is not None else None
    audit = Audit()
    audit.check(root.is_dir(), f"result root does not exist: {root}")
    if root.is_dir():
        if not args.skip_global_metadata:
            _audit_cards(root, audit)
        selected = (
            tuple(phase for phase in PHASES if phase.directory in set(args.phase))
            if args.phase
            else PHASES
        )
        for phase in selected:
            _audit_phase(
                root,
                phase,
                audit,
                card_root=card_root,
                oracle_epochs=args.oracle_epochs,
                tabddpm_training_steps=args.tabddpm_training_steps,
                tabddpm_batch_size=args.tabddpm_batch_size,
                tabddpm_num_timesteps=args.tabddpm_num_timesteps,
                privacy_batch_size=args.privacy_batch_size,
            )
        if not args.phase:
            required_paper = (
                "table_01_dataset_task_summary.csv",
                "table_02_main_results_by_method_level.csv",
                "table_03_summit_release_frontier.csv",
                "table_04_raw_oracle_tstr.csv",
                "table_05_exact_privacy_metrics.csv",
                "table_06_downstream_model_robustness.csv",
                "table_07_runtime_metrics.csv",
            )
            for name in required_paper:
                audit.check(
                    (root / "reports" / "main_tables" / name).is_file(),
                    f"missing paper table: {name}",
                )

    if audit.errors:
        print(f"AUDIT FAILED: {len(audit.errors)} error(s)")
        for error in audit.errors:
            print(f"- {error}")
        return 1
    scope = f"phase(s) {', '.join(args.phase)}" if args.phase else "full run"
    print(
        "AUDIT PASSED: "
        f"{scope}; 3 seeds, 3 downstream models, macro averages, all-method "
        "privacy, scoped runtimes, LLM cohorts, and saved synthetic cohorts are complete."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
