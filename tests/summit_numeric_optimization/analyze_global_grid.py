from __future__ import annotations

from pathlib import Path

import pandas as pd

from tests.summit_numeric_optimization.experimental_numeric import PROTOTYPES


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "tests" / "summit_numeric_optimization" / "results"
DEVELOPMENT_STEMS = (
    "global_grid_development",
    "global_grid_development_refined",
)
PAPER_STEM = "global_grid_paper_confirmation"

# One gate is applied to every configuration across all three datasets. No
# dataset-specific parameter choice or threshold is permitted.
MIN_DATASET_MACRO_AUROC_DELTA = 0.01
MIN_LIGHTGBM_AUROC_DELTA = 0.02
MIN_LR_MLP_AUROC_DELTA = -0.005

FULL_METRICS = (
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


def _deduplicated(stems: tuple[str, ...], suffix: str, keys: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(RESULTS / f"{stem}_{suffix}.csv") for stem in stems]
    return pd.concat(frames, ignore_index=True).drop_duplicates(keys, keep="last")


def development_ranking() -> pd.DataFrame:
    metrics = _deduplicated(
        DEVELOPMENT_STEMS,
        "metrics",
        ["dataset", "split_seed", "variant", "downstream_model"],
    )
    fidelity = _deduplicated(
        DEVELOPMENT_STEMS,
        "numeric_fidelity",
        ["dataset", "split_seed", "variant"],
    )
    model_means = (
        metrics.groupby(["dataset", "variant", "downstream_model"], as_index=False)
        .agg(auroc=("auroc", "mean"))
    )
    current = model_means.loc[
        model_means["variant"].eq("current"),
        ["dataset", "downstream_model", "auroc"],
    ].rename(columns={"auroc": "current_auroc"})
    work = model_means.merge(current, on=["dataset", "downstream_model"])
    work["auroc_delta"] = work["auroc"] - work["current_auroc"]

    rows: list[dict[str, object]] = []
    for variant, group in work.loc[~work["variant"].eq("current")].groupby("variant"):
        prototype = PROTOTYPES[variant]
        macro = group.groupby("dataset").agg(
            auroc=("auroc", "mean"),
            delta=("auroc_delta", "mean"),
        )
        lightgbm = group.loc[group["downstream_model"].eq("lightgbm"), "auroc_delta"]
        lr_mlp = group.loc[
            group["downstream_model"].isin(["logistic", "mlp"]),
            "auroc_delta",
        ]
        errors = (
            fidelity.loc[fidelity["variant"].eq(variant)]
            .groupby("dataset")["mean_scaled_error"]
            .mean()
        )
        passes = bool(
            macro["delta"].ge(MIN_DATASET_MACRO_AUROC_DELTA).all()
            and lightgbm.ge(MIN_LIGHTGBM_AUROC_DELTA).all()
            and lr_mlp.ge(MIN_LR_MLP_AUROC_DELTA).all()
        )
        rows.append(
            {
                "variant": variant,
                "activation_effect": prototype.activation_effect,
                "strong_effect": prototype.strong_effect,
                "max_active_features": prototype.max_active_features,
                "weak_mode_strength": prototype.weak_mode_strength,
                "correction_strength": prototype.correction_strength,
                "use_global_bounds": prototype.use_global_bounds,
                "mean_macro_auroc": macro["auroc"].mean(),
                "mean_macro_auroc_delta": macro["delta"].mean(),
                "min_dataset_macro_auroc_delta": macro["delta"].min(),
                "min_lightgbm_auroc_delta": lightgbm.min(),
                "min_lr_mlp_auroc_delta": lr_mlp.min(),
                "mean_numeric_error": errors.mean(),
                "max_dataset_numeric_error": errors.max(),
                "passes_global_gate": passes,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["passes_global_gate", "mean_numeric_error", "mean_macro_auroc_delta"],
        ascending=[False, True, False],
    )


def paper_comparison() -> pd.DataFrame:
    metrics = pd.read_csv(RESULTS / f"{PAPER_STEM}_metrics.csv")
    fidelity = pd.read_csv(RESULTS / f"{PAPER_STEM}_numeric_fidelity.csv")
    utility = (
        metrics.groupby(["dataset", "variant"], as_index=False)[list(FULL_METRICS)]
        .mean()
    )
    numeric = (
        fidelity.groupby(["dataset", "variant"], as_index=False)["mean_scaled_error"]
        .mean()
    )
    return utility.merge(numeric, on=["dataset", "variant"], how="left")


def main() -> None:
    ranking = development_ranking()
    comparison = paper_comparison()
    ranking.to_csv(RESULTS / "global_parameter_development_ranking.csv", index=False)
    comparison.to_csv(RESULTS / "global_parameter_paper_comparison.csv", index=False)
    print(ranking.to_string(index=False))
    print()
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
