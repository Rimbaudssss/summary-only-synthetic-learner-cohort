from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from summit_la.config import DisclosurePolicy, ExperimentConfig
from summit_la.data.loaders import (
    load_processed,
    maybe_prepare_dataset,
    read_synthetic_cohort,
)
from summit_la.data.process_mooc import FOLLOWUP_DAYS
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.metrics import (
    aggregate_records,
    dashboard_fidelity,
    disclosure_metrics,
    fairness_summary_and_fidelity,
    numeric_moment_fidelity,
    summary_fidelity,
)
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.evaluation.privacy import exact_privacy_metrics
from summit_la.generation.baselines import make_generator
from summit_la.generation.cache_provenance import load_oracle_cache_provenance
from summit_la.generation.external import load_llm_synthetic
from summit_la.generation.ipf import IPF_CONSTRAINT_ORDER, SUPPRESSION_HANDLING
from summit_la.generation.numeric import (
    NUMERIC_FEATURE_TYPING,
    NUMERIC_MISSINGNESS,
    NUMERIC_SAMPLING,
    SUMMIT_NUMERIC_ACTIVATION_EFFECT,
    SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES,
    SUMMIT_NUMERIC_SAMPLING,
    SUMMIT_NUMERIC_STRONG_EFFECT,
    SUMMIT_NUMERIC_WEAK_MODE_STRENGTH,
)
from summit_la.generation.outcome import (
    SUMMIT_OUTCOME_CANDIDATE_DRAWS,
    SUMMIT_OUTCOME_CATEGORY_C,
    SUMMIT_OUTCOME_COMPILATION,
    SUMMIT_OUTCOME_LATENT_ANCHOR,
    SUMMIT_OUTCOME_MIN_CLASS_SUPPORT,
    SUMMIT_OUTCOME_NUMERIC_CONSTRAINT_WEIGHT,
    SUMMIT_OUTCOME_NUMERIC_WEIGHT,
    SUMMIT_OUTCOME_SAMPLE_SIZE_PRIOR,
)
from summit_la.generation.raw_oracles import (
    OracleUnavailable,
    generate_raw_oracle,
    target_support_diagnostics,
)
from summit_la.methods import (
    CONTROLLED_ABLATION_METHODS,
    EXTERNAL_SUMMARY_ONLY_METHODS,
    LOCAL_SUMMARY_ONLY_METHODS,
    PUBLIC_GENERATION_METHODS,
    RAW_GENERATOR_METHODS,
    SUMMARY_LEVELS,
    SUMMARY_ONLY_METHODS,
)
from summit_la.randomness import (
    STREAM_DERIVATION,
    SYNTHESIS_STREAM,
    synthesis_stream_seed,
)
from summit_la.summary.card import build_summary_card
from summit_la.visualization.plots import make_all_figures

SUMMARY_ONLY_METHOD_SET = frozenset(SUMMARY_ONLY_METHODS)
CONTROLLED_ABLATION_METHOD_SET = frozenset(CONTROLLED_ABLATION_METHODS)
LOCAL_SUMMARY_ONLY_METHOD_SET = frozenset(
    (*LOCAL_SUMMARY_ONLY_METHODS, *CONTROLLED_ABLATION_METHODS)
)
EXTERNAL_SUMMARY_ONLY_METHOD_SET = frozenset(EXTERNAL_SUMMARY_ONLY_METHODS)
RAW_ORACLE_METHODS = frozenset(RAW_GENERATOR_METHODS)
PUBLIC_METHODS = list(PUBLIC_GENERATION_METHODS)
DEFAULT_DOWNSTREAM_MODELS = ("logistic", "mlp", "lightgbm")
MODEL_METRIC_KEYS = (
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


def reported_summary_level(method: str, reference_level: str) -> str:
    """Separate a generator's access level from its card comparison slot."""

    return reference_level if method.lower() in SUMMARY_ONLY_METHOD_SET else "RAW"


def _method_is_eligible(method: str, dataset_instance: str, level: str) -> bool:
    """Return whether a requested method belongs in this prespecified cell."""

    method_key = method.lower()
    if method_key in CONTROLLED_ABLATION_METHOD_SET:
        return level == "S3" and str(dataset_instance).startswith(("oulad_", "mooc_"))
    if method_key in EXTERNAL_SUMMARY_ONLY_METHOD_SET:
        return level == "S4"
    return True


def _raise_required_oracle_failure(
    method: str,
    require_complete_oracles: bool,
    exc: BaseException,
) -> None:
    """Abort a publication run as soon as a required raw oracle fails."""

    if require_complete_oracles and method.lower() in RAW_ORACLE_METHODS:
        raise RuntimeError(
            f"Required raw oracle {method.lower()!r} failed; refusing to continue "
            "with an incomplete raw-reference grid."
        ) from exc


def _replicate_stream_metadata(replicate_seed: int) -> Dict[str, object]:
    """Describe the public replicate and its isolated synthesis child stream."""

    child_seed = synthesis_stream_seed(replicate_seed)
    replicate = int(replicate_seed)
    return {
        "replicate_seed": replicate,
        # Retain the established learner partitions and their Summary Cards.
        "split_seed": replicate,
        "synthesis_stream": SYNTHESIS_STREAM,
        "synthesis_stream_seed": int(child_seed),
        "random_stream_derivation": STREAM_DERIVATION,
    }


def _random_stream_config(replicate_seeds: List[int]) -> Dict[str, object]:
    """Return the versioned random-stream contract stored with every run."""

    replicates = [int(seed) for seed in replicate_seeds]
    return {
        "seed_protocol": "prespecified_replicates_with_named_streams",
        "replicate_seeds": replicates,
        "split_seed_rule": "replicate_seed_identity",
        "synthesis_stream": SYNTHESIS_STREAM,
        "synthesis_stream_seeds": {
            str(seed): int(synthesis_stream_seed(seed)) for seed in replicates
        },
        "random_stream_derivation": STREAM_DERIVATION,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SUMMIT-LA experiments.")
    p.add_argument("--dataset", choices=["toy", "uci", "oulad", "mooc"], required=True)
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--processed_data_dir", default="data/processed")
    p.add_argument("--output_dir", default="outputs/run")
    p.add_argument(
        "--card_reference_dir",
        default=None,
        help=(
            "Optional canonical cards directory. When set, cards are verified "
            "against this directory and only a SHA-256 manifest is written in "
            "the current phase."
        ),
    )
    p.add_argument("--download", action="store_true")
    p.add_argument("--process", action="store_true")
    p.add_argument("--uci_subject", choices=["mat", "por", "both"], default="both")
    p.add_argument("--uci_task", choices=["early", "gradeinformed"], default="early")
    p.add_argument(
        "--oulad_weeks",
        nargs="+",
        type=int,
        choices=[8],
        default=[8],
        help="Fixed prospective OULAD landmark; only week 8 is maintained.",
    )
    p.add_argument("--mooc_sample_n", type=int, default=50_000)
    p.add_argument("--mooc_seed", type=int, default=42)
    p.add_argument("--sample_max_rows", type=int, default=None, help="Optional row cap during OULAD processing/debugging.")
    p.add_argument(
        "--summary_levels",
        nargs="+",
        choices=SUMMARY_LEVELS,
        default=list(SUMMARY_LEVELS),
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=PUBLIC_METHODS,
        default=list(LOCAL_SUMMARY_ONLY_METHODS),
    )
    p.add_argument(
        "--include_oracles",
        action="store_true",
        help="Allow raw-row CTGAN/TVAE/TabDDPM references when their packages are installed.",
    )
    p.add_argument(
        "--require_complete_oracles",
        action="store_true",
        help=(
            "Fail immediately if a requested CTGAN, TVAE, or TabDDPM cohort cannot "
            "be generated or loaded. Use for publication runs."
        ),
    )
    p.add_argument("--oracle_epochs", type=int, default=300)
    p.add_argument(
        "--oracle_batch_size",
        type=int,
        default=None,
        help="CTGAN/TVAE batch size. Default: auto (TVAE uses <=128 when training rows <2000).",
    )
    p.add_argument("--tabddpm_training_steps", type=int, default=5_000)
    p.add_argument("--tabddpm_batch_size", type=int, default=1_024)
    p.add_argument("--tabddpm_num_timesteps", type=int, default=1_000)
    p.add_argument(
        "--models",
        nargs="+",
        choices=["logistic", "mlp", "lightgbm", "xgboost", "rf", "hgb"],
        default=list(DEFAULT_DOWNSTREAM_MODELS),
        help=(
            "Downstream learners evaluated independently. The canonical design "
            "uses logistic, mlp, and lightgbm and also reports their macro-average."
        ),
    )
    p.add_argument(
        "--model",
        choices=["logistic", "mlp", "lightgbm", "xgboost", "rf", "hgb"],
        default=None,
        help="Deprecated single-model alias; when supplied it overrides --models.",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0],
        help=(
            "Replicate seeds. Each seed fixes the learner split and deterministically "
            "derives an isolated named synthesis stream."
        ),
    )
    p.add_argument("--test_size", type=float, default=0.30)
    p.add_argument("--min_cell", type=int, default=10)
    p.add_argument("--n_synthetic_multiplier", type=float, default=1.0)
    p.add_argument("--save_synthetic", action="store_true")
    p.add_argument(
        "--synthetic_input_dir",
        default=None,
        help=(
            "Load previously saved synthetic CSV.GZ cohorts instead of fitting or "
            "generating them. Missing files are reported as failed_generation."
        ),
    )
    p.add_argument(
        "--synthetic_cache_dir",
        default=None,
        help=(
            "Reuse a saved cohort when its canonical CSV.GZ exists, otherwise "
            "generate normally. Unlike --synthetic_input_dir, cache misses are allowed."
        ),
    )
    p.add_argument(
        "--llm_root",
        default="LLM/synthetic_data",
        help="Root containing validated ChatGPT, DeepSeek, and Grok S4 cohorts.",
    )
    p.add_argument("--make_plots", action="store_true")
    p.add_argument("--no_coarsen", action="store_true")
    p.add_argument("--compute_privacy", action="store_true", help="Compute exact full-data empirical privacy metrics.")
    p.add_argument("--privacy_batch_size", type=int, default=128, help="Batch size for exact privacy distance computation.")
    return p.parse_args()


def _coerce_to_spec_columns(df: pd.DataFrame, spec) -> pd.DataFrame:
    out = df.copy()
    for col in spec.categorical_cols:
        if col not in out:
            out[col] = "__MISSING__"
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        if col not in out:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")
    target = pd.to_numeric(out[spec.target_col], errors="coerce").round()
    out[spec.target_col] = target.astype(int) if target.notna().all() else target.astype("Int64")
    return out[[spec.target_col, *spec.categorical_cols, *spec.numeric_cols]].copy()


def _group_fingerprint(values: pd.Series) -> str:
    canonical = "\n".join(sorted(values.astype(str).unique().tolist()))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _split(
    df: pd.DataFrame,
    spec,
    seed: int,
    test_size: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    group_col = getattr(spec, "split_group_col", None)
    requires_group_split = str(spec.name).startswith(("uci_", "oulad_", "mooc_"))
    if requires_group_split and (not group_col or group_col not in df.columns):
        raise ValueError(
            f"{spec.name} requires learner-disjoint splitting, but its processed data has no "
            "valid split_group_col. Reprocess the dataset with the current code before running."
        )

    if group_col:
        train, test = binary_group_train_test_split(
            df,
            target_col=spec.target_col,
            group_col=group_col,
            test_size=test_size,
            seed=seed,
            positive_label=spec.positive_label,
        )
        train_groups = train[group_col]
        test_groups = test[group_col]
        overlap = set(train_groups.astype(str)).intersection(test_groups.astype(str))
        strategy = "learner_group_disjoint"
    else:
        strat = df[spec.target_col] if df[spec.target_col].nunique() > 1 else None
        train, test = train_test_split(
            df,
            test_size=test_size,
            random_state=seed,
            stratify=strat,
        )
        train = train.reset_index(drop=True)
        test = test.reset_index(drop=True)
        train_groups = train[spec.id_col]
        test_groups = test[spec.id_col]
        overlap = set()
        strategy = "row_stratified"

    if overlap:
        raise RuntimeError(
            f"learner-disjoint split invariant failed for {spec.name}: "
            f"{len(overlap)} groups overlap"
        )
    diagnostics = {
        "split_strategy": strategy,
        "split_group_col": group_col or spec.id_col,
        "split_seed": int(seed),
        "n_train_groups": int(train_groups.nunique(dropna=False)),
        "n_test_groups": int(test_groups.nunique(dropna=False)),
        "group_overlap_count": 0,
        "train_group_fingerprint": _group_fingerprint(train_groups),
        "test_group_fingerprint": _group_fingerprint(test_groups),
        "train_target_positive_rate": float(
            (train[spec.target_col].astype(int) == int(spec.positive_label)).mean()
        ),
        "test_target_positive_rate": float(
            (test[spec.target_col].astype(int) == int(spec.positive_label)).mean()
        ),
    }
    return train, test, diagnostics


def _prepare_output_dirs(output_dir: Path, *, create_card_dir: bool = True) -> Dict[str, Path]:
    dirs = {
        "root": output_dir,
        "cards": output_dir / "cards",
        "synthetic": output_dir / "synthetic_samples",
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for name, d in dirs.items():
        if name == "cards" and not create_card_dir:
            continue
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _record_card_reference(
    output_root: Path,
    reference_path: Path,
    card,
    dataset_instance: str,
    seed: int,
) -> None:
    """Record a verified canonical card without copying it into this phase."""

    if not reference_path.is_file():
        raise FileNotFoundError(f"canonical card does not exist: {reference_path}")
    referenced = type(card).load(reference_path)
    if referenced.canonical_bytes() != card.canonical_bytes():
        raise RuntimeError(
            "canonical card differs from the card rebuilt for "
            f"{dataset_instance}, seed={seed}, level={card.level}"
        )

    manifest_path = output_root / "card_references.json"
    if manifest_path.exists():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise RuntimeError(f"invalid card-reference manifest: {manifest_path}")
    else:
        entries = []
    entry = {
        "dataset_instance": dataset_instance,
        "split_seed": int(seed),
        "summary_level": str(card.level),
        "card_path": Path(
            os.path.relpath(reference_path.resolve(), output_root.resolve())
        ).as_posix(),
        "card_sha256": card.canonical_sha256(),
        "card_bytes": len(card.canonical_bytes()),
    }
    natural_key = (
        entry["dataset_instance"],
        entry["split_seed"],
        entry["summary_level"],
    )
    retained = [
        item
        for item in entries
        if (
            item.get("dataset_instance"),
            item.get("split_seed"),
            item.get("summary_level"),
        )
        != natural_key
    ]
    retained.append(entry)
    retained.sort(
        key=lambda item: (
            str(item["dataset_instance"]),
            int(item["split_seed"]),
            str(item["summary_level"]),
        )
    )
    manifest_path.write_text(
        json.dumps(
            retained,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _failed_model_row(
    extra: Dict,
    n_train: int,
    n_test: int,
    status: str,
    reason: str,
) -> Dict:
    return {
        **extra,
        "n_train": n_train,
        "n_test": n_test,
        "evaluation_status": status,
        "failure_reason": reason,
    }


def _failed_fairness_row(extra: Dict, status: str, reason: str) -> Dict:
    return {
        **extra,
        "grouping": "__not_evaluated__",
        "n_groups": np.nan,
        "evaluation_status": status,
        "failure_reason": reason,
    }


def _record_mean_or_nan(records: List[Dict], key: str) -> float:
    values = np.asarray([record.get(key, np.nan) for record in records], dtype=float)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if len(finite) else np.nan


def _compact_result_row(
    extra: Dict,
    model_metrics: Dict,
    dash: List[Dict],
    disc: Dict,
    status: str,
    reason: str = "",
) -> Dict:
    return {
        **extra,
        "evaluation_status": status,
        "failure_reason": reason,
        "auroc": model_metrics.get("auroc", np.nan),
        "auprc": model_metrics.get("auprc", np.nan),
        "top10_recall": model_metrics.get("top10_recall", np.nan),
        "auroc_utility_ratio": model_metrics.get("auroc_utility_ratio", np.nan),
        "top10_recall_ratio": model_metrics.get("top10_recall_ratio", np.nan),
        "dashboard_risk_spearman_mean": _record_mean_or_nan(dash, "risk_spearman"),
        "dashboard_risk_mae_mean": _record_mean_or_nan(dash, "risk_mae"),
        "rare_combination_exposure_rate": disc.get("rare_combination_exposure_rate", np.nan),
        "mean_suppression_rate": disc.get("mean_suppression_rate", np.nan),
    }


def _selected_downstream_models(args: argparse.Namespace) -> List[str]:
    requested = [args.model] if args.model else list(args.models)
    models = list(dict.fromkeys(str(name).lower() for name in requested))
    if not models:
        raise ValueError("at least one downstream model is required")
    return models


def _macro_model_row(
    rows: List[Dict],
    extra: Dict,
    *,
    n_train: int,
    n_test: int,
) -> Dict:
    """Macro-average downstream metrics while retaining per-model source rows."""

    out = {
        **extra,
        "downstream_model": "macro_average",
        "n_downstream_models": int(len(rows)),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "evaluation_status": "ok",
        "failure_reason": "",
    }
    for key in MODEL_METRIC_KEYS:
        values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
        finite = values[np.isfinite(values)]
        out[key] = float(finite.mean()) if len(finite) else np.nan
    return out


def _synthetic_path(
    root: str | Path,
    dataset_instance: str,
    seed: int,
    level: str,
    method: str,
) -> Path:
    return Path(root) / f"{dataset_instance}_seed{seed}_{level}_{method}.csv.gz"


def run_one_dataset_instance(
    df: pd.DataFrame,
    spec,
    dataset_instance: str,
    args: argparse.Namespace,
    dirs: Dict[str, Path],
) -> None:
    all_model_rows: List[Dict] = []
    all_summary_rows: List[Dict] = []
    all_numeric_rows: List[Dict] = []
    all_dashboard_rows: List[Dict] = []
    all_fairness_rows: List[Dict] = []
    all_disclosure_rows: List[Dict] = []
    all_privacy_rows: List[Dict] = []
    all_result_rows: List[Dict] = []
    all_runtime_rows: List[Dict] = []

    downstream_models = _selected_downstream_models(args)
    for replicate_seed in args.seeds:
        seed = int(replicate_seed)
        stream_metadata = _replicate_stream_metadata(seed)
        synthesis_child_seed = int(stream_metadata["synthesis_stream_seed"])
        train_raw, test_raw, split_diagnostics = _split(
            df,
            spec,
            seed=seed,
            test_size=args.test_size,
        )
        privacy_train_groups = None
        privacy_test_groups = None
        if spec.split_group_col:
            privacy_train_groups = train_raw[spec.split_group_col].reset_index(drop=True).copy()
            privacy_test_groups = test_raw[spec.split_group_col].reset_index(drop=True).copy()
        train_raw = _coerce_to_spec_columns(train_raw, spec)
        test_raw = _coerce_to_spec_columns(test_raw, spec)
        seed_diagnostics = {
            **split_diagnostics,
            **stream_metadata,
        }

        # Each downstream learner gets its own raw-data reference on the exact
        # same learner-disjoint split. Macro rows are descriptive averages, not
        # a fourth trained learner.
        real_by_model: Dict[str, Tuple[Dict, np.ndarray]] = {}
        real_metric_rows: List[Dict] = []
        real_runtime_start = time.perf_counter()
        real_base = {
            "dataset_instance": dataset_instance,
            "week": spec.week if spec.week is not None else dataset_instance,
            "seed": seed,
            "summary_level": "RAW",
            "reference_summary_level": "RAW",
            "method": "real",
            "access": "raw_rows",
            **seed_diagnostics,
        }
        for downstream_model in downstream_models:
            _, real_metrics, real_y_score = train_and_evaluate(
                train_raw,
                test_raw,
                spec,
                downstream_model,
                random_state=seed,
            )
            real_by_model[downstream_model] = (dict(real_metrics), real_y_score)
            real_metrics.update(
                {
                    **real_base,
                    "downstream_model": downstream_model,
                    "n_downstream_models": 1,
                    "n_train": len(train_raw),
                    "n_test": len(test_raw),
                    "evaluation_status": "ok",
                    "failure_reason": "",
                }
            )
            real_metric_rows.append(real_metrics)
            all_model_rows.append(real_metrics)
            fair_real = fairness_summary_and_fidelity(
                test_raw,
                real_y_score,
                None,
                spec,
                min_group_n=args.min_cell,
            )
            all_fairness_rows.extend(
                aggregate_records(
                    fair_real,
                    {
                        **real_base,
                        "downstream_model": downstream_model,
                        "evaluation_status": "ok",
                        "failure_reason": "",
                    },
                )
            )
        all_model_rows.append(
            _macro_model_row(
                real_metric_rows,
                real_base,
                n_train=len(train_raw),
                n_test=len(test_raw),
            )
        )
        all_runtime_rows.append(
            {
                **real_base,
                "runtime_scope": "real_downstream_reference",
                "synthetic_acquisition_seconds": np.nan,
                "synthetic_serialization_seconds": np.nan,
                "fidelity_seconds": np.nan,
                "privacy_seconds": np.nan,
                "downstream_seconds": float(time.perf_counter() - real_runtime_start),
                "total_seconds": float(time.perf_counter() - real_runtime_start),
                "n_synthetic": np.nan,
                "runtime_status": "ok",
            }
        )

        for level in args.summary_levels:
            print(f"[INFO] {dataset_instance} seed={seed} level={level}", file=sys.stderr, flush=True)
            policy = DisclosurePolicy(
                min_cell=args.min_cell,
                suppress_small_cells=True,
                coarsen_low_frequency_categories=not args.no_coarsen,
            )
            card, train_released_frame = build_summary_card(train_raw, spec, level=level, policy=policy)
            card_name = f"{dataset_instance}_seed{seed}_{level}.json"
            if args.card_reference_dir:
                _record_card_reference(
                    dirs["root"],
                    Path(args.card_reference_dir) / card_name,
                    card,
                    dataset_instance,
                    seed,
                )
            else:
                card.save(dirs["cards"] / card_name)
            n_syn = max(1, int(round(len(train_raw) * args.n_synthetic_multiplier)))

            for method in args.methods:
                method = method.lower()
                if not _method_is_eligible(method, dataset_instance, level):
                    continue
                print(f"[INFO] running method={method} level={level} seed={seed}", file=sys.stderr, flush=True)
                if method in RAW_ORACLE_METHODS and not args.include_oracles:
                    continue

                access = "summary_only" if method in SUMMARY_ONLY_METHOD_SET else "raw_rows"
                reported_level = reported_summary_level(method, level)
                extra = {
                    "dataset_instance": dataset_instance,
                    "week": spec.week if spec.week is not None else dataset_instance,
                    "seed": seed,
                    "summary_level": reported_level,
                    "reference_summary_level": level,
                    "method": method,
                    "access": access,
                    **seed_diagnostics,
                }
                method_runtime_start = time.perf_counter()
                acquisition_start = time.perf_counter()
                runtime_scope = "unknown"
                cached_oracle_sidecar: Path | None = None
                try:
                    cache_root = args.synthetic_input_dir or args.synthetic_cache_dir
                    cached_path = (
                        _synthetic_path(
                            cache_root,
                            dataset_instance,
                            seed,
                            level,
                            method,
                        )
                        if cache_root
                        else None
                    )
                    if method in EXTERNAL_SUMMARY_ONLY_METHOD_SET:
                        runtime_scope = "external_artifact_load"
                        syn = load_llm_synthetic(
                            args.llm_root,
                            dataset_instance,
                            method.removeprefix("llm_"),
                            seed,
                            card,
                        )
                    elif cached_path is not None and cached_path.is_file():
                        runtime_scope = "saved_cohort_load"
                        syn = read_synthetic_cohort(cached_path)
                        syn.attrs["cache_diagnostics"] = {
                            "synthetic_source": "saved_cohort",
                            "synthetic_input_file": cached_path.name,
                            "synthetic_input_sha256": hashlib.sha256(
                                cached_path.read_bytes()
                            ).hexdigest(),
                            "cached_artifact_materialization": "exact_byte_copy",
                        }
                        if method in RAW_ORACLE_METHODS:
                            oracle_diagnostics = load_oracle_cache_provenance(
                                cached_path,
                                dataset_instance=dataset_instance,
                                seed=seed,
                                reference_summary_level=level,
                                method=method,
                            )
                            syn.attrs["oracle_diagnostics"] = oracle_diagnostics
                            cached_oracle_sidecar = cached_path.with_name(
                                cached_path.name.removesuffix(".csv.gz")
                                + ".oracle_provenance.json"
                            )
                    elif args.synthetic_input_dir:
                        if cached_path is None:
                            raise RuntimeError("synthetic input path resolution failed")
                        if not cached_path.is_file():
                            raise FileNotFoundError(
                                f"missing cached synthetic cohort: {cached_path}"
                            )
                    elif method in LOCAL_SUMMARY_ONLY_METHOD_SET:
                        runtime_scope = "in_process_summary_synthesis"
                        gen = make_generator(method, card, seed=synthesis_child_seed)
                        syn = gen.generate(n=n_syn)
                    elif method == "tabddpm":
                        runtime_scope = "in_process_raw_training_and_synthesis"
                        syn = generate_raw_oracle(
                            method,
                            train_raw,
                            spec,
                            n=n_syn,
                            seed=synthesis_child_seed,
                            tabddpm_training_steps=args.tabddpm_training_steps,
                            tabddpm_batch_size=args.tabddpm_batch_size,
                            tabddpm_num_timesteps=args.tabddpm_num_timesteps,
                        )
                    elif method in RAW_ORACLE_METHODS:
                        runtime_scope = "in_process_raw_training_and_synthesis"
                        syn = generate_raw_oracle(
                            method,
                            train_raw,
                            spec,
                            n=n_syn,
                            seed=synthesis_child_seed,
                            epochs=args.oracle_epochs,
                            batch_size=args.oracle_batch_size,
                        )
                    else:
                        print(f"[WARN] Unknown method '{method}', skipping.", file=sys.stderr)
                        continue
                    synthetic_acquisition_seconds = float(time.perf_counter() - acquisition_start)
                except OracleUnavailable as exc:
                    _raise_required_oracle_failure(
                        method,
                        args.require_complete_oracles,
                        exc,
                    )
                    print(f"[WARN] Oracle {method} unavailable: {exc}", file=sys.stderr)
                    reason = f"{type(exc).__name__}: {exc}"
                    for downstream_model in [*downstream_models, "macro_average"]:
                        failure_extra = {
                            **extra,
                            "downstream_model": downstream_model,
                            "n_downstream_models": (
                                len(downstream_models)
                                if downstream_model == "macro_average"
                                else 1
                            ),
                        }
                        all_model_rows.append(
                            _failed_model_row(
                                failure_extra,
                                0,
                                len(test_raw),
                                "failed_generation",
                                reason,
                            )
                        )
                        all_fairness_rows.append(
                            _failed_fairness_row(
                                failure_extra,
                                "failed_generation",
                                reason,
                            )
                        )
                        all_result_rows.append(
                            _compact_result_row(
                                failure_extra,
                                {},
                                [],
                                {},
                                "failed_generation",
                                reason,
                            )
                        )
                    continue
                except Exception as exc:
                    _raise_required_oracle_failure(
                        method,
                        args.require_complete_oracles,
                        exc,
                    )
                    print(f"[WARN] Method {method} failed for {dataset_instance}, seed={seed}, level={level}: {exc}", file=sys.stderr)
                    reason = f"{type(exc).__name__}: {exc}"
                    for downstream_model in [*downstream_models, "macro_average"]:
                        failure_extra = {
                            **extra,
                            "downstream_model": downstream_model,
                            "n_downstream_models": (
                                len(downstream_models)
                                if downstream_model == "macro_average"
                                else 1
                            ),
                        }
                        all_model_rows.append(
                            _failed_model_row(
                                failure_extra,
                                0,
                                len(test_raw),
                                "failed_generation",
                                reason,
                            )
                        )
                        all_fairness_rows.append(
                            _failed_fairness_row(
                                failure_extra,
                                "failed_generation",
                                reason,
                            )
                        )
                        all_result_rows.append(
                            _compact_result_row(
                                failure_extra,
                                {},
                                [],
                                {},
                                "failed_generation",
                                reason,
                            )
                        )
                    continue

                source_diagnostics = {
                    key: value
                    for attr_name in (
                        "oracle_diagnostics",
                        "external_diagnostics",
                        "cache_diagnostics",
                        "generator_diagnostics",
                    )
                    for key, value in syn.attrs.get(attr_name, {}).items()
                }
                syn = _coerce_to_spec_columns(syn, spec)
                quality_extra = {
                    **extra,
                    **target_support_diagnostics(train_raw, syn, spec),
                    **source_diagnostics,
                }
                if args.save_synthetic:
                    serialization_start = time.perf_counter()
                    syn_path = _synthetic_path(
                        dirs["synthetic"],
                        dataset_instance,
                        seed,
                        level,
                        method,
                    )
                    if runtime_scope == "saved_cohort_load" and cached_path is not None:
                        if cached_path.resolve() != syn_path.resolve():
                            shutil.copy2(cached_path, syn_path)
                        if cached_oracle_sidecar is not None:
                            output_sidecar = syn_path.with_name(
                                syn_path.name.removesuffix(".csv.gz")
                                + ".oracle_provenance.json"
                            )
                            if cached_oracle_sidecar.resolve() != output_sidecar.resolve():
                                shutil.copy2(cached_oracle_sidecar, output_sidecar)
                    else:
                        syn.to_csv(syn_path, index=False, compression="gzip")
                    synthetic_serialization_seconds = float(time.perf_counter() - serialization_start)
                else:
                    synthetic_serialization_seconds = 0.0

                # Summary and numerical fidelity.
                fidelity_start = time.perf_counter()
                all_summary_rows.extend(aggregate_records(summary_fidelity(syn, card), extra))
                all_numeric_rows.extend(aggregate_records(numeric_moment_fidelity(syn, card), extra))

                # Dashboard fidelity against raw training rows, because Summary Card represents the institutional cohort.
                dash = dashboard_fidelity(train_raw, syn, spec, min_group_n=args.min_cell)
                all_dashboard_rows.extend(aggregate_records(dash, extra))

                # Disclosure diagnostics.
                disc = disclosure_metrics(train_raw, syn, card, spec, min_cell=args.min_cell)
                disc.update(quality_extra)
                all_disclosure_rows.append(disc)
                fidelity_seconds = float(time.perf_counter() - fidelity_start)

                privacy_seconds = 0.0
                if args.compute_privacy:
                    privacy_start = time.perf_counter()
                    privacy = exact_privacy_metrics(
                        train_raw,
                        test_raw,
                        syn,
                        spec,
                        card=card,
                        min_cell=args.min_cell,
                        batch_size=args.privacy_batch_size,
                        seed=seed,
                        train_groups=privacy_train_groups,
                        test_groups=privacy_test_groups,
                    )
                    if spec.split_group_col:
                        observed_group_counts = (
                            int(privacy["learned_neighbor_mia_n_train_groups"]),
                            int(privacy["learned_neighbor_mia_n_test_groups"]),
                        )
                        expected_group_counts = (
                            int(split_diagnostics["n_train_groups"]),
                            int(split_diagnostics["n_test_groups"]),
                        )
                        if observed_group_counts != expected_group_counts:
                            raise RuntimeError(
                                "privacy learner-group counts do not match the split "
                                f"diagnostics: observed={observed_group_counts}, "
                                f"expected={expected_group_counts}"
                            )
                    privacy.update(quality_extra)
                    all_privacy_rows.append(privacy)
                    privacy_seconds = float(time.perf_counter() - privacy_start)

                # TSTR/prototype-to-real utility.
                if quality_extra["generated_target_nunique"] < 2:
                    status = "failed_single_class"
                    reason = (
                        "TSTR requires at least two generated target classes; "
                        f"observed support {quality_extra['generated_target_support']}"
                    )
                elif not quality_extra["target_support_complete"]:
                    status = "failed_target_support"
                    reason = quality_extra["target_support_reason"]
                else:
                    status = "ok"
                    reason = ""

                if status != "ok":
                    print(f"[WARN] Model training not evaluated for {method} {level}: {reason}", file=sys.stderr)
                    for downstream_model in [*downstream_models, "macro_average"]:
                        failure_extra = {
                            **quality_extra,
                            "downstream_model": downstream_model,
                            "n_downstream_models": (
                                len(downstream_models)
                                if downstream_model == "macro_average"
                                else 1
                            ),
                        }
                        all_model_rows.append(
                            _failed_model_row(
                                failure_extra,
                                len(syn),
                                len(test_raw),
                                status,
                                reason,
                            )
                        )
                        all_fairness_rows.append(
                            _failed_fairness_row(failure_extra, status, reason)
                        )
                        all_result_rows.append(
                            _compact_result_row(
                                failure_extra,
                                {},
                                dash,
                                disc,
                                status,
                                reason,
                            )
                        )
                    all_runtime_rows.append(
                        {
                            **quality_extra,
                            "runtime_scope": runtime_scope,
                            "synthetic_acquisition_seconds": synthetic_acquisition_seconds,
                            "synthetic_serialization_seconds": synthetic_serialization_seconds,
                            "fidelity_seconds": fidelity_seconds,
                            "privacy_seconds": privacy_seconds,
                            "downstream_seconds": 0.0,
                            "total_seconds": float(time.perf_counter() - method_runtime_start),
                            "n_synthetic": int(len(syn)),
                            "runtime_status": status,
                        }
                    )
                    continue

                successful_model_rows: List[Dict] = []
                downstream_start = time.perf_counter()
                for downstream_model in downstream_models:
                    model_extra = {
                        **quality_extra,
                        "downstream_model": downstream_model,
                        "n_downstream_models": 1,
                    }
                    try:
                        _, model_metrics, y_score = train_and_evaluate(
                            syn,
                            test_raw,
                            spec,
                            downstream_model,
                            random_state=seed,
                        )
                    except Exception as exc:
                        model_reason = f"{type(exc).__name__}: {exc}"
                        print(
                            f"[WARN] {downstream_model} failed for {method} {level}: "
                            f"{model_reason}",
                            file=sys.stderr,
                        )
                        all_model_rows.append(
                            _failed_model_row(
                                model_extra,
                                len(syn),
                                len(test_raw),
                                "failed_model_training",
                                model_reason,
                            )
                        )
                        all_fairness_rows.append(
                            _failed_fairness_row(
                                model_extra,
                                "failed_model_training",
                                model_reason,
                            )
                        )
                        all_result_rows.append(
                            _compact_result_row(
                                model_extra,
                                {},
                                dash,
                                disc,
                                "failed_model_training",
                                model_reason,
                            )
                        )
                        continue

                    real_metrics, real_y_score = real_by_model[downstream_model]
                    if (
                        np.isfinite(real_metrics.get("auroc", np.nan))
                        and real_metrics.get("auroc", 0) > 0.5
                    ):
                        model_metrics["auroc_utility_ratio"] = (
                            model_metrics.get("auroc", np.nan) - 0.5
                        ) / (real_metrics["auroc"] - 0.5)
                    else:
                        model_metrics["auroc_utility_ratio"] = np.nan
                    if (
                        np.isfinite(real_metrics.get("top10_recall", np.nan))
                        and real_metrics.get("top10_recall", 0) > 0
                    ):
                        model_metrics["top10_recall_ratio"] = (
                            model_metrics.get("top10_recall", np.nan)
                            / real_metrics["top10_recall"]
                        )
                    else:
                        model_metrics["top10_recall_ratio"] = np.nan
                    model_metrics.update(model_extra)
                    model_metrics["n_train"] = len(syn)
                    model_metrics["n_test"] = len(test_raw)
                    model_metrics["evaluation_status"] = "ok"
                    model_metrics["failure_reason"] = ""
                    successful_model_rows.append(model_metrics)
                    all_model_rows.append(model_metrics)

                    fair = fairness_summary_and_fidelity(
                        test_raw,
                        y_score,
                        real_y_score,
                        spec,
                        min_group_n=args.min_cell,
                    )
                    all_fairness_rows.extend(
                        aggregate_records(
                            fair,
                            {
                                **model_extra,
                                "evaluation_status": "ok",
                                "failure_reason": "",
                            },
                        )
                    )
                    all_result_rows.append(
                        _compact_result_row(
                            model_extra,
                            model_metrics,
                            dash,
                            disc,
                            "ok",
                        )
                    )
                downstream_seconds = float(time.perf_counter() - downstream_start)
                all_runtime_rows.append(
                    {
                        **quality_extra,
                        "runtime_scope": runtime_scope,
                        "synthetic_acquisition_seconds": synthetic_acquisition_seconds,
                        "synthetic_serialization_seconds": synthetic_serialization_seconds,
                        "fidelity_seconds": fidelity_seconds,
                        "privacy_seconds": privacy_seconds,
                        "downstream_seconds": downstream_seconds,
                        "total_seconds": float(time.perf_counter() - method_runtime_start),
                        "n_synthetic": int(len(syn)),
                        "runtime_status": (
                            "ok"
                            if len(successful_model_rows) == len(downstream_models)
                            else "failed_incomplete_downstream"
                        ),
                    }
                )

                macro_extra = {
                    **quality_extra,
                    "downstream_model": "macro_average",
                    "n_downstream_models": len(downstream_models),
                }
                if len(successful_model_rows) == len(downstream_models):
                    macro_model = _macro_model_row(
                        successful_model_rows,
                        quality_extra,
                        n_train=len(syn),
                        n_test=len(test_raw),
                    )
                    all_model_rows.append(macro_model)
                    all_result_rows.append(
                        _compact_result_row(
                            macro_extra,
                            macro_model,
                            dash,
                            disc,
                            "ok",
                        )
                    )
                else:
                    macro_reason = (
                        "macro-average requires every requested downstream learner; "
                        f"successful={len(successful_model_rows)}/{len(downstream_models)}"
                    )
                    all_model_rows.append(
                        _failed_model_row(
                            macro_extra,
                            len(syn),
                            len(test_raw),
                            "failed_incomplete_macro_average",
                            macro_reason,
                        )
                    )
                    all_result_rows.append(
                        _compact_result_row(
                            macro_extra,
                            {},
                            dash,
                            disc,
                            "failed_incomplete_macro_average",
                            macro_reason,
                        )
                    )

    _append_tables(dirs["tables"], {
        "model_metrics.csv": pd.DataFrame(all_model_rows),
        "summary_fidelity.csv": pd.DataFrame(all_summary_rows),
        "numeric_fidelity.csv": pd.DataFrame(all_numeric_rows),
        "dashboard_metrics.csv": pd.DataFrame(all_dashboard_rows),
        "fairness_metrics.csv": pd.DataFrame(all_fairness_rows),
        "disclosure_metrics.csv": pd.DataFrame(all_disclosure_rows),
        "privacy_metrics.csv": pd.DataFrame(all_privacy_rows),
        "runtime_metrics.csv": pd.DataFrame(all_runtime_rows),
        "results_long.csv": pd.DataFrame(all_result_rows),
    })


def _append_tables(tables_dir: Path, tables: Dict[str, pd.DataFrame]) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = tables_dir / name
        if df.empty:
            continue
        if path.exists():
            old = pd.read_csv(path)
            if "dataset_instance" in old.columns and "dataset_instance" in df.columns:
                replacing = set(df["dataset_instance"].astype(str).unique())
                old = old[~old["dataset_instance"].astype(str).isin(replacing)]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    downstream_models = _selected_downstream_models(args)
    output_dir = Path(args.output_dir)
    dirs = _prepare_output_dirs(
        output_dir,
        create_card_dir=not bool(args.card_reference_dir),
    )
    config = ExperimentConfig(
        dataset=args.dataset,
        summary_levels=args.summary_levels,
        methods=args.methods,
        models=downstream_models,
        seeds=args.seeds,
        min_cell=args.min_cell,
        test_size=args.test_size,
        n_synthetic_multiplier=args.n_synthetic_multiplier,
        output_dir=str(output_dir),
        include_oracles=args.include_oracles,
        save_synthetic=args.save_synthetic,
        compute_privacy=args.compute_privacy,
    )
    run_config = config.to_dict()
    run_config.update(
        {
            "oracle_epochs": args.oracle_epochs,
            "oracle_batch_size": args.oracle_batch_size if args.oracle_batch_size is not None else "auto",
            "oracle_enable_gpu": True,
            "require_complete_oracles": bool(args.require_complete_oracles),
            "tabddpm_training_steps": args.tabddpm_training_steps,
            "tabddpm_batch_size": args.tabddpm_batch_size,
            "tabddpm_num_timesteps": args.tabddpm_num_timesteps,
            "tabddpm_missing_imputation": "median",
            "tabddpm_conditional_generation": True,
            "tabddpm_full_determinism": True,
            "tabddpm_training_row_order": "seeded_permutation_before_fit",
            "tabddpm_require_gpu": True,
            "split_strategy": (
                "learner_group_disjoint"
                if args.dataset in {"uci", "oulad", "mooc"}
                else "row_stratified"
            ),
            "split_candidate_search": 512,
            **_random_stream_config(args.seeds),
            "card_storage": (
                "verified_sha256_reference"
                if args.card_reference_dir
                else "canonical_compact_json"
            ),
            "card_reference_dir": args.card_reference_dir or "",
            "downstream_reporting": "per_model_plus_unweighted_macro_average",
            "synthetic_input_dir": args.synthetic_input_dir or "",
            "synthetic_cache_dir": args.synthetic_cache_dir or "",
            "raw_oracle_cache_provenance": (
                "required_content_addressed_sidecar"
                if (
                    (args.synthetic_input_dir or args.synthetic_cache_dir)
                    and any(
                        method.lower() in RAW_ORACLE_METHODS
                        for method in args.methods
                    )
                )
                else "not_applicable"
            ),
            "cached_artifact_materialization": "exact_byte_copy",
            "llm_root": args.llm_root,
            "privacy_batch_size": int(args.privacy_batch_size),
            "privacy_numeric_range_reference": "train_only",
            "privacy_proximity_comparison": "deterministic_equal_row_pools",
            "privacy_learned_neighbor_cv": "stratified_group",
            "privacy_exact_match_scope": "target_categorical_numeric_strict",
            "privacy_categorical_match_scope": "target_and_categorical",
            "runtime_clock": "time.perf_counter",
            "runtime_cached_cohort_policy": "load_time_only_not_original_training_time",
            "numeric_sampling": NUMERIC_SAMPLING,
            "numeric_feature_typing": NUMERIC_FEATURE_TYPING,
            "numeric_missingness": NUMERIC_MISSINGNESS,
            "summit_numeric_sampling": SUMMIT_NUMERIC_SAMPLING,
            "summit_numeric_activation_effect": SUMMIT_NUMERIC_ACTIVATION_EFFECT,
            "summit_numeric_strong_effect": SUMMIT_NUMERIC_STRONG_EFFECT,
            "summit_numeric_max_active_features": SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES,
            "summit_numeric_weak_mode_strength": SUMMIT_NUMERIC_WEAK_MODE_STRENGTH,
            "summit_outcome_compilation": SUMMIT_OUTCOME_COMPILATION,
            "summit_outcome_min_class_support": SUMMIT_OUTCOME_MIN_CLASS_SUPPORT,
            "summit_outcome_numeric_weight": SUMMIT_OUTCOME_NUMERIC_WEIGHT,
            "summit_outcome_numeric_constraint_weight": SUMMIT_OUTCOME_NUMERIC_CONSTRAINT_WEIGHT,
            "summit_outcome_sample_size_prior": SUMMIT_OUTCOME_SAMPLE_SIZE_PRIOR,
            "summit_outcome_latent_anchor": SUMMIT_OUTCOME_LATENT_ANCHOR,
            "summit_outcome_category_c": SUMMIT_OUTCOME_CATEGORY_C,
            "summit_outcome_candidate_draws": SUMMIT_OUTCOME_CANDIDATE_DRAWS,
            "ipf_constraint_order": IPF_CONSTRAINT_ORDER,
            "suppression_handling": SUPPRESSION_HANDLING,
            "oulad_weeks": [int(week) for week in args.oulad_weeks] if args.dataset == "oulad" else [],
            "mooc_followup_days": FOLLOWUP_DAYS if args.dataset == "mooc" else None,
        }
    )
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2, ensure_ascii=False)

    datasets = maybe_prepare_dataset(
        dataset=args.dataset,
        raw_dir=args.raw_data_dir,
        processed_dir=args.processed_data_dir,
        download=args.download,
        process=args.process,
        uci_subject=args.uci_subject,
        uci_task=args.uci_task,
        oulad_weeks=args.oulad_weeks,
        sample_max_rows=args.sample_max_rows,
        mooc_sample_n=args.mooc_sample_n,
        mooc_seed=args.mooc_seed,
    )

    for csv_path, meta_path in datasets:
        df, spec = load_processed(csv_path, meta_path)
        run_one_dataset_instance(df, spec, spec.name, args, dirs)

    if args.make_plots:
        make_all_figures(dirs["tables"], dirs["figures"])
    print(f"Done. Outputs written to {output_dir}")


if __name__ == "__main__":
    main()
