"""Diagnose boosted-tree transfer on frozen SUMMIT-LA S4 cohorts.

The script is read-only with respect to ``outputs/main``. It compares
target-conditioned feature dependence in the real training split and the
matching synthetic cohort, then tests whether simple LightGBM regularization
closes the synthetic-to-real gap.
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
from sklearn.model_selection import train_test_split

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.data.loaders import load_processed, maybe_prepare_dataset
from summit_la.evaluation.modeling import make_pipeline, train_and_evaluate


DATASETS = {
    "uci": ("uci_both_early", "uci_summary_grid"),
    "oulad": ("oulad_week8", "oulad_summary_grid"),
    "mooc": ("mooc_harvardx_day28_50k", "mooc_summary_grid"),
}
SEEDS = (0, 1, 2)


def _processed(dataset: str):
    paths = maybe_prepare_dataset(
        dataset=dataset,
        raw_dir="data/raw",
        processed_dir="data/processed",
        uci_subject="both",
        uci_task="early",
        oulad_weeks=(8,),
        mooc_sample_n=50_000,
        mooc_seed=42,
    )
    return load_processed(*paths[0])


def _numeric_effect(frame: pd.DataFrame, target: str, columns: list[str]) -> pd.Series:
    effects = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        zero = values[frame[target].astype(int) == 0].dropna()
        one = values[frame[target].astype(int) == 1].dropna()
        pooled = np.sqrt((zero.var(ddof=1) + one.var(ddof=1)) / 2.0)
        effects[column] = (one.mean() - zero.mean()) / pooled if pooled > 0 else 0.0
    return pd.Series(effects, dtype=float)


def _categorical_target_effect(
    frame: pd.DataFrame,
    target: str,
    columns: list[str],
) -> pd.Series:
    target_values = frame[target].astype(str).fillna("__MISSING__")
    return pd.Series(
        {
            column: normalized_mutual_info_score(
                frame[column].astype(str).fillna("__MISSING__"),
                target_values,
            )
            for column in columns
        },
        dtype=float,
    )


def _within_target_numeric_dependence(
    frame: pd.DataFrame,
    target: str,
    columns: list[str],
) -> pd.Series:
    values = {}
    for label in (0, 1):
        subset = frame.loc[frame[target].astype(int) == label, columns].apply(
            pd.to_numeric,
            errors="coerce",
        )
        corr = subset.corr(method="spearman")
        for left, right in combinations(columns, 2):
            values[f"{label}::{left}::{right}"] = corr.loc[left, right]
    return pd.Series(values, dtype=float).fillna(0.0)


def _within_target_categorical_dependence(
    frame: pd.DataFrame,
    target: str,
    columns: list[str],
) -> pd.Series:
    values = {}
    for label in (0, 1):
        subset = frame.loc[frame[target].astype(int) == label]
        for left, right in combinations(columns, 2):
            values[f"{label}::{left}::{right}"] = normalized_mutual_info_score(
                subset[left].astype(str).fillna("__MISSING__"),
                subset[right].astype(str).fillna("__MISSING__"),
            )
    return pd.Series(values, dtype=float).fillna(0.0)


def _rank_correlation(real: pd.Series, synthetic: pd.Series) -> float:
    aligned = pd.concat([real.rename("real"), synthetic.rename("synthetic")], axis=1).dropna()
    if len(aligned) < 2 or aligned.nunique().min() < 2:
        return float("nan")
    return float(aligned.corr(method="spearman").iloc[0, 1])


def _dependency_row(real: pd.DataFrame, synthetic: pd.DataFrame, spec, dataset: str, seed: int) -> dict:
    target = spec.target_col
    real_num_effect = _numeric_effect(real, target, spec.numeric_cols)
    syn_num_effect = _numeric_effect(synthetic, target, spec.numeric_cols)
    real_cat_effect = _categorical_target_effect(real, target, spec.categorical_cols)
    syn_cat_effect = _categorical_target_effect(synthetic, target, spec.categorical_cols)
    real_num_dep = _within_target_numeric_dependence(real, target, spec.numeric_cols)
    syn_num_dep = _within_target_numeric_dependence(synthetic, target, spec.numeric_cols)
    real_cat_dep = _within_target_categorical_dependence(real, target, spec.categorical_cols)
    syn_cat_dep = _within_target_categorical_dependence(synthetic, target, spec.categorical_cols)
    return {
        "dataset": dataset.upper(),
        "seed": seed,
        "numeric_target_effect_rank_corr": _rank_correlation(real_num_effect, syn_num_effect),
        "numeric_target_effect_mae": float((real_num_effect - syn_num_effect).abs().mean()),
        "categorical_target_effect_rank_corr": _rank_correlation(real_cat_effect, syn_cat_effect),
        "categorical_target_effect_mae": float((real_cat_effect - syn_cat_effect).abs().mean()),
        "real_within_target_numeric_abs_dependence": float(real_num_dep.abs().mean()),
        "synthetic_within_target_numeric_abs_dependence": float(syn_num_dep.abs().mean()),
        "within_target_numeric_dependence_mae": float((real_num_dep - syn_num_dep).abs().mean()),
        "within_target_numeric_dependence_rank_corr": _rank_correlation(real_num_dep, syn_num_dep),
        "real_within_target_categorical_dependence": float(real_cat_dep.mean()),
        "synthetic_within_target_categorical_dependence": float(syn_cat_dep.mean()),
        "within_target_categorical_dependence_mae": float((real_cat_dep - syn_cat_dep).abs().mean()),
        "within_target_categorical_dependence_rank_corr": _rank_correlation(real_cat_dep, syn_cat_dep),
    }


def _lightgbm_auc(train: pd.DataFrame, test: pd.DataFrame, spec, seed: int, variant: str) -> float:
    pipeline = make_pipeline(spec, model_name="lightgbm", random_state=seed)
    if variant == "unweighted":
        pipeline.set_params(model__class_weight=None)
    elif variant == "shallow_regularized":
        pipeline.set_params(
            model__num_leaves=7,
            model__max_depth=3,
            model__min_child_samples=100,
            model__reg_alpha=0.1,
            model__reg_lambda=1.0,
        )
    features = spec.categorical_cols + spec.numeric_cols
    pipeline.fit(train[features], train[spec.target_col].astype(int))
    scores = pipeline.predict_proba(test[features])[:, 1]
    return float(roc_auc_score(test[spec.target_col].astype(int), scores))


def main() -> None:
    dependency_rows = []
    model_rows = []
    effect_rows = []
    pair_rows = []
    root = REPOSITORY_ROOT / "outputs" / "main"
    for dataset, (instance, run) in DATASETS.items():
        frame, spec = _processed(dataset)
        for seed in SEEDS:
            real_train, real_test, _ = _split(frame, spec, seed=seed, test_size=0.30)
            real_train = _coerce_to_spec_columns(real_train, spec)
            real_test = _coerce_to_spec_columns(real_test, spec)
            path = root / run / "synthetic_samples" / f"{instance}_seed{seed}_S4_summit.csv.gz"
            synthetic = _coerce_to_spec_columns(pd.read_csv(path), spec)
            dependency_rows.append(_dependency_row(real_train, synthetic, spec, dataset, seed))
            for feature in spec.numeric_cols:
                real_effect = _numeric_effect(real_train, spec.target_col, [feature])[feature]
                synthetic_effect = _numeric_effect(synthetic, spec.target_col, [feature])[feature]
                effect_rows.append(
                    {
                        "dataset": dataset.upper(),
                        "seed": seed,
                        "feature_type": "numeric",
                        "feature": feature,
                        "real_effect": real_effect,
                        "synthetic_effect": synthetic_effect,
                        "absolute_error": abs(real_effect - synthetic_effect),
                    }
                )
            for feature in spec.categorical_cols:
                real_effect = _categorical_target_effect(
                    real_train,
                    spec.target_col,
                    [feature],
                )[feature]
                synthetic_effect = _categorical_target_effect(
                    synthetic,
                    spec.target_col,
                    [feature],
                )[feature]
                effect_rows.append(
                    {
                        "dataset": dataset.upper(),
                        "seed": seed,
                        "feature_type": "categorical",
                        "feature": feature,
                        "real_effect": real_effect,
                        "synthetic_effect": synthetic_effect,
                        "absolute_error": abs(real_effect - synthetic_effect),
                    }
                )
            for feature_type, real_dep, syn_dep in (
                (
                    "numeric",
                    _within_target_numeric_dependence(real_train, spec.target_col, spec.numeric_cols),
                    _within_target_numeric_dependence(synthetic, spec.target_col, spec.numeric_cols),
                ),
                (
                    "categorical",
                    _within_target_categorical_dependence(real_train, spec.target_col, spec.categorical_cols),
                    _within_target_categorical_dependence(synthetic, spec.target_col, spec.categorical_cols),
                ),
            ):
                for pair in real_dep.index:
                    pair_rows.append(
                        {
                            "dataset": dataset.upper(),
                            "seed": seed,
                            "feature_type": feature_type,
                            "pair": pair,
                            "real_dependence": real_dep[pair],
                            "synthetic_dependence": syn_dep[pair],
                            "absolute_error": abs(real_dep[pair] - syn_dep[pair]),
                        }
                    )

            synthetic_train, synthetic_test = train_test_split(
                synthetic,
                test_size=0.30,
                random_state=seed,
                stratify=synthetic[spec.target_col].astype(int),
            )
            for model_name in ("logistic", "mlp", "lightgbm"):
                _, in_domain, _ = train_and_evaluate(
                    synthetic_train,
                    synthetic_test,
                    spec,
                    model_name=model_name,
                    random_state=seed,
                )
                _, transfer, _ = train_and_evaluate(
                    synthetic,
                    real_test,
                    spec,
                    model_name=model_name,
                    random_state=seed,
                )
                model_rows.append(
                    {
                        "dataset": dataset.upper(),
                        "seed": seed,
                        "model": model_name,
                        "variant": "canonical",
                        "synthetic_holdout_auroc": in_domain["auroc"],
                        "real_test_auroc": transfer["auroc"],
                        "transfer_gap": in_domain["auroc"] - transfer["auroc"],
                    }
                )
            for variant in ("unweighted", "shallow_regularized"):
                model_rows.append(
                    {
                        "dataset": dataset.upper(),
                        "seed": seed,
                        "model": "lightgbm",
                        "variant": variant,
                        "synthetic_holdout_auroc": _lightgbm_auc(
                            synthetic_train,
                            synthetic_test,
                            spec,
                            seed,
                            variant,
                        ),
                        "real_test_auroc": _lightgbm_auc(
                            synthetic,
                            real_test,
                            spec,
                            seed,
                            variant,
                        ),
                    }
                )
                model_rows[-1]["transfer_gap"] = (
                    model_rows[-1]["synthetic_holdout_auroc"]
                    - model_rows[-1]["real_test_auroc"]
                )

    dependencies = pd.DataFrame(dependency_rows)
    models = pd.DataFrame(model_rows)
    effects = pd.DataFrame(effect_rows)
    pairs = pd.DataFrame(pair_rows)
    dependencies.to_csv(REPOSITORY_ROOT / "tests" / "tree_dependency_diagnostic.csv", index=False)
    models.to_csv(REPOSITORY_ROOT / "tests" / "tree_transfer_diagnostic.csv", index=False)
    effects.to_csv(REPOSITORY_ROOT / "tests" / "tree_target_effect_diagnostic.csv", index=False)
    pairs.to_csv(REPOSITORY_ROOT / "tests" / "tree_pair_dependence_diagnostic.csv", index=False)
    print("DEPENDENCIES")
    print(dependencies.groupby("dataset").mean(numeric_only=True).round(4).to_string())
    print("\nMODEL TRANSFER")
    print(
        models.groupby(["dataset", "model", "variant"])[
            ["synthetic_holdout_auroc", "real_test_auroc", "transfer_gap"]
        ].mean().round(4).to_string()
    )
    print("\nLARGEST TARGET-EFFECT ERRORS")
    effect_summary = effects.groupby(
        ["dataset", "feature_type", "feature"],
        as_index=False,
    )[["real_effect", "synthetic_effect", "absolute_error"]].mean()
    print(
        effect_summary.sort_values(
            ["dataset", "absolute_error"],
            ascending=[True, False],
        ).groupby("dataset").head(6).round(4).to_string(index=False)
    )
    print("\nLARGEST WITHIN-TARGET DEPENDENCE ERRORS")
    pair_summary = pairs.groupby(
        ["dataset", "feature_type", "pair"],
        as_index=False,
    )[["real_dependence", "synthetic_dependence", "absolute_error"]].mean()
    print(
        pair_summary.sort_values(
            ["dataset", "absolute_error"],
            ascending=[True, False],
        ).groupby("dataset").head(8).round(4).to_string(index=False)
    )


if __name__ == "__main__":
    main()
