from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLES = ROOT / "outputs" / "main" / "paper" / "main_tables"
DEFAULT_RAW_MODEL = (
    ROOT / "outputs" / "main" / "paper" / "supp_tables" / "raw_model_metrics.csv"
)
DEFAULT_RAW_PRIVACY = (
    ROOT / "outputs" / "main" / "paper" / "supp_tables" / "raw_privacy_metrics.csv"
)
DEFAULT_ALERT_OVERLAP = (
    ROOT
    / "tests"
    / "alert_list_overlap"
    / "results"
    / "alert_overlap_macro_summary.csv"
)
DEFAULT_SELECTION_SUMMARY = (
    ROOT / "tests" / "pipeline_selection_transfer" / "results" / "selection_summary.csv"
)
DEFAULT_OUTPUT = ROOT / "paper" / "lak2027" / "draft" / "figures"
DEFAULT_DATA = ROOT / "paper" / "lak2027" / "figure_data"
CARD_DIRS = {
    "UCI": ROOT / "outputs" / "main" / "uci_summary_grid" / "cards",
    "OULAD": ROOT / "outputs" / "main" / "oulad_summary_grid" / "cards",
    "MOOC": ROOT / "outputs" / "main" / "mooc_summary_grid" / "cards",
}

DATASETS = ["UCI", "OULAD", "MOOC"]
LEVELS = ["S1", "S2", "S3", "S4"]
MODELS = ["logistic", "mlp", "lightgbm"]

INK = "#20252B"
MUTED = "#66717D"
GRID = "#DCE2E7"
LIGHT = "#F6F8FA"
INSTITUTION = "#DCEAF4"
EXTERNAL = "#EDF7F4"
CARD = "#FFF2CC"
SUMMARY = "#16857A"
RAW = "#68737D"
REAL = "#111111"
LEVEL_COLORS = {
    "S1": "#B6BDC5",
    "S2": "#3B78A8",
    "S3": "#1B9E77",
    "S4": "#8C6BB1",
}
MODEL_STYLE = {
    "logistic": ("#0072B2", "o", "LR"),
    "mlp": ("#009E73", "s", "MLP"),
    "lightgbm": ("#D55E00", "^", "LightGBM"),
}
DATASET_STYLE = {
    "UCI": ("#275D82", "o"),
    "OULAD": ("#D97706", "s"),
    "MOOC": ("#16857A", "^"),
}

MAIN_FIGURE_STEMS = [
    "fig_01_governed_workflow",
    "fig_02_information_capability_frontier",
    "fig_03_intersection_cost_benefit",
    "fig_04_compiler_mechanism_check",
    "fig_05_access_class_benchmark",
]
SUPPLEMENTARY_FIGURE_STEMS = [
    "supp_fig_01_full_capability_trajectories",
    "supp_fig_02_numeric_evidence_attribution",
    "supp_fig_03_empirical_privacy_diagnostics",
    "supp_fig_04_alert_list_agreement",
]
LEGACY_FIGURE_STEMS = [
    "fig_03_release_consequences",
    "fig_04_compiler_ablation",
    "fig_04_access_class_benchmark",
    "supp_fig_03_compiler_mechanism_check",
    "supp_fig_04_access_class_benchmark",
    "supp_fig_04_empirical_privacy_diagnostics",
    "supp_fig_05_alert_list_agreement",
    "supp_fig_01_empirical_privacy_diagnostics",
    "supp_fig_02_same_card_generator_comparison",
    "fig_02_minimum_release_frontier",
    "fig_03_numeric_evidence_attribution",
    "fig_04_same_card_generator_comparison",
    "fig_05_development_decisions",
    "fig_03_development_decisions",
    "fig_04_predictive_vs_audit_sufficiency",
    "fig_05_compiler_robustness",
    "supp_fig_01_operational_release_diagnostics",
    "supp_fig_02_empirical_privacy_diagnostics",
    "supp_fig_03_access_class_benchmark",
]
LEGACY_DATA_FILES = [
    "fig_01_release_ladder.csv",
    "fig_02_s3_top10_recall_ratio.csv",
    "fig_03_release_consequences.csv",
    "fig_04_compiler_ablation.csv",
    "fig_04b_numeric_evidence_attribution.csv",
    "fig_04_access_class_benchmark.csv",
    "supp_fig_03_compiler_mechanism_check.csv",
    "supp_fig_04_access_class_benchmark.csv",
    "supp_fig_04_empirical_privacy_diagnostics.csv",
    "supp_fig_05_alert_list_agreement.csv",
    "supp_fig_01_empirical_privacy_diagnostics.csv",
    "supp_fig_02_same_card_generator_comparison.csv",
    "fig_02_minimum_release_frontier.csv",
    "fig_03_numeric_evidence_attribution.csv",
    "fig_04_same_card_generator_comparison.csv",
    "fig_05a_alert_list_overlap.csv",
    "fig_05b_pipeline_selection_regret.csv",
    "fig_02_information_capability_frontier.csv",
    "fig_02_s3_capacity_recall_ratio.csv",
    "fig_03a_alert_list_overlap.csv",
    "fig_03b_pipeline_selection_regret.csv",
    "fig_04_predictive_vs_audit_sufficiency.csv",
    "fig_05_compiler_robustness.csv",
    "supp_fig_01_operational_release_diagnostics.csv",
    "supp_fig_02_empirical_privacy_diagnostics.csv",
    "supp_fig_03_access_class_benchmark.csv",
]
EXPECTED_DATA_FILES = [
    "fig_01_workflow_contract.csv",
    "fig_02a_predictive_transfer.csv",
    "fig_02b_capacity_prioritization.csv",
    "fig_02c_pipeline_selection_regret.csv",
    "fig_03_intersection_cost_benefit.csv",
    "fig_04_compiler_mechanism_check.csv",
    "fig_05_access_class_benchmark.csv",
    "supp_fig_01_full_capability_trajectories.csv",
    "supp_fig_02_numeric_evidence_attribution.csv",
    "supp_fig_03_empirical_privacy_diagnostics.csv",
    "supp_fig_04_alert_list_agreement.csv",
]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.titlesize": 10.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.8,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def read_table(tables_dir: Path, name: str) -> pd.DataFrame:
    path = tables_dir / name
    if not path.exists():
        raise FileNotFoundError(f"Missing publication table: {path}")
    return pd.read_csv(path)


def require_rows(df: pd.DataFrame, expected: int, description: str) -> None:
    if len(df) != expected:
        raise ValueError(f"Expected {expected} rows for {description}, found {len(df)}")


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(
        output_dir / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.035
    )
    plt.close(fig)


def remove_legacy_outputs(output_dir: Path, data_dir: Path) -> None:
    """Remove only artifacts produced by the superseded figure system."""
    for stem in LEGACY_FIGURE_STEMS:
        for suffix in (".pdf", ".png"):
            path = output_dir / f"{stem}{suffix}"
            if path.exists():
                path.unlink()
    for name in LEGACY_DATA_FILES:
        path = data_dir / name
        if path.exists():
            path.unlink()


def validate_figure_manifest(output_dir: Path) -> None:
    expected = set(MAIN_FIGURE_STEMS + SUPPLEMENTARY_FIGURE_STEMS)
    for suffix in (".pdf", ".png"):
        actual = {
            path.stem
            for path in output_dir.glob(f"*{suffix}")
            if path.stem.startswith(("fig_", "supp_fig_"))
        }
        if actual != expected:
            missing = sorted(expected.difference(actual))
            unexpected = sorted(actual.difference(expected))
            raise ValueError(
                f"Figure manifest mismatch for {suffix}: "
                f"missing={missing}, unexpected={unexpected}"
            )
        empty = [
            str(output_dir / f"{stem}{suffix}")
            for stem in expected
            if (output_dir / f"{stem}{suffix}").stat().st_size == 0
        ]
        if empty:
            raise ValueError(f"Empty figure artifacts for {suffix}: {empty}")


def validate_data_manifest(data_dir: Path) -> None:
    expected = set(EXPECTED_DATA_FILES)
    actual = {
        path.name
        for path in data_dir.glob("*.csv")
        if path.name.startswith(("fig_", "supp_fig_"))
    }
    if actual != expected:
        missing = sorted(expected.difference(actual))
        unexpected = sorted(actual.difference(expected))
        raise ValueError(
            f"Figure-data manifest mismatch: missing={missing}, unexpected={unexpected}"
        )
    empty = [
        str(data_dir / name)
        for name in expected
        if (data_dir / name).stat().st_size == 0
    ]
    if empty:
        raise ValueError(f"Empty figure-data artifacts: {empty}")


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.4,
        fontweight="bold",
        color=INK,
    )


def clean_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str = INK,
    fontsize: float = 8.2,
    weight: str = "normal",
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=0.9,
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=ax.transAxes,
        clip_on=False,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        linespacing=1.15,
    )


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = INK,
    style: str = "-",
    width: float = 1.15,
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "linewidth": width,
            "linestyle": style,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
    )


def figure_governed_workflow(output_dir: Path, data_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.90, 1.95))
    ax.set_axis_off()

    ax.add_patch(
        Rectangle(
            (0.015, 0.10), 0.45, 0.82, transform=ax.transAxes,
            facecolor=INSTITUTION, edgecolor="none"
        )
    )
    ax.add_patch(
        Rectangle(
            (0.50, 0.10), 0.485, 0.82, transform=ax.transAxes,
            facecolor=EXTERNAL, edgecolor="none"
        )
    )
    ax.plot(
        [0.482, 0.482], [0.10, 0.92], transform=ax.transAxes,
        color=INK, linewidth=1.0, linestyle=(0, (3, 3))
    )
    ax.text(
        0.035, 0.84, "INSTITUTION", transform=ax.transAxes,
        fontsize=8.5, fontweight="bold", color="#2E5C80"
    )
    ax.text(
        0.52, 0.84, "EXTERNAL SANDBOX", transform=ax.transAxes,
        fontsize=8.5, fontweight="bold", color=SUMMARY
    )
    ax.text(
        0.482, 0.035, "governance boundary", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7.0, color=MUTED
    )

    box(ax, (0.040, 0.52), 0.135, 0.19, "Learner\nrecords", "white", weight="bold")
    box(ax, (0.235, 0.52), 0.155, 0.19, "Task + card\npublisher", CARD, weight="bold")
    arrow(ax, (0.175, 0.615), (0.235, 0.615), color="#2E5C80")
    ax.text(
        0.215, 0.745, "task contract fixed internally",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=6.4, color="#2E5C80"
    )

    box(ax, (0.555, 0.52), 0.135, 0.19, "Versioned\nSummary Card", CARD, weight="bold")
    box(
        ax, (0.760, 0.52), 0.175, 0.19,
        "Synthetic sandbox\n+ candidate pipeline", "white",
        edgecolor=SUMMARY, fontsize=7.5, weight="bold"
    )
    arrow(ax, (0.390, 0.615), (0.555, 0.615), color="#9A6A00", width=1.35)
    arrow(ax, (0.690, 0.615), (0.760, 0.615), color=SUMMARY)
    ax.text(
        0.482, 0.665, "OUT: aggregate card", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7.0, color="#815A00",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}
    )

    box(
        ax, (0.125, 0.18), 0.220, 0.17,
        "Protected real holdout\nlearner-disjoint evaluation", "white",
        edgecolor="#2E5C80", fontsize=7.4, weight="bold"
    )
    arrow(ax, (0.845, 0.52), (0.345, 0.265), color="#2E5C80", width=1.35)
    ax.text(
        0.58, 0.365, "IN: pipeline specification", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7.0, color="#2E5C80",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8}
    )
    ax.text(
        0.055, 0.115, "Learner rows and predictions stay inside",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=6.7, color="#2E5C80", fontweight="bold"
    )
    workflow_data = pd.DataFrame(
        {
            "stage": [
                "LA task contract",
                "training learner records",
                "task and card publisher",
                "versioned Summary Card",
                "candidate pipeline",
                "protected real holdout",
            ],
            "zone": [
                "institution",
                "institution",
                "institution",
                "external",
                "external",
                "institution",
            ],
            "crosses_boundary": [
                False,
                False,
                False,
                True,
                True,
                False,
            ],
            "boundary_payload": [
                "learner unit, eligibility, landmark, target, split, groups, capacity",
                "none",
                "aggregate summaries only",
                "versioned aggregate contract",
                "candidate pipeline specification",
                "none",
            ],
        }
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    workflow_data.to_csv(data_dir / "fig_01_workflow_contract.csv", index=False)
    save_figure(fig, output_dir, "fig_01_governed_workflow")


def filter_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    out = df[df["metric"].eq(metric)].copy()
    for col in ("mean", "ci95", "n"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def capacity_recall_ratios(raw_model: pd.DataFrame) -> pd.DataFrame:
    """Pair every release tier with Real recall while preserving the split unit."""

    required = {
        "run",
        "dataset_family",
        "seed",
        "summary_level",
        "method",
        "downstream_model",
        "evaluation_status",
        "top10_recall",
        "top20_recall",
        "test_group_fingerprint",
    }
    missing = sorted(required.difference(raw_model.columns))
    if missing:
        raise ValueError(f"Raw model metrics are missing capacity fields: {missing}")
    shared = (
        raw_model["run"].astype(str).str.contains("summary_grid", regex=False)
        & raw_model["dataset_family"].isin(DATASETS)
        & raw_model["downstream_model"].isin(MODELS)
        & raw_model["evaluation_status"].eq("ok")
    )
    synthetic = raw_model[
        shared
        & raw_model["method"].eq("summit")
        & raw_model["summary_level"].isin(LEVELS)
    ].copy()
    real = raw_model[
        shared & raw_model["method"].eq("real") & raw_model["summary_level"].eq("RAW")
    ].copy()
    real_keys = ["dataset_family", "seed", "downstream_model"]
    synthetic_keys = [*real_keys, "summary_level"]
    synthetic = synthetic.drop_duplicates(synthetic_keys, keep="first")
    real = real.drop_duplicates(real_keys, keep="first")
    require_rows(synthetic, 108, "S1--S4 SUMMIT-LA capacity rows")
    require_rows(real, 27, "paired Real capacity rows")
    paired = synthetic.merge(
        real[
            [
                *real_keys,
                "top10_recall",
                "top20_recall",
                "test_group_fingerprint",
            ]
        ],
        on=real_keys,
        how="inner",
        validate="many_to_one",
        suffixes=("_synthetic", "_real"),
    )
    require_rows(paired, 108, "paired S1--S4/Real capacity rows")
    if (
        not paired["test_group_fingerprint_synthetic"]
        .astype(str)
        .equals(paired["test_group_fingerprint_real"].astype(str))
    ):
        raise ValueError("Synthetic and Real capacity rows do not use identical holdouts")

    rows: list[dict[str, float | int | str]] = []
    for capacity, metric in ((0.10, "top10_recall"), (0.20, "top20_recall")):
        numerator = pd.to_numeric(paired[f"{metric}_synthetic"], errors="raise")
        denominator = pd.to_numeric(paired[f"{metric}_real"], errors="raise")
        if (denominator <= 0.0).any():
            raise ValueError(f"Real {metric} must be positive")
        working = paired[synthetic_keys].copy()
        working["ratio"] = numerator / denominator
        by_seed = working.groupby(
            ["dataset_family", "summary_level", "seed"], as_index=False
        )["ratio"].mean()
        for dataset in DATASETS:
            for level in LEVELS:
                values = by_seed.loc[
                    by_seed["dataset_family"].eq(dataset)
                    & by_seed["summary_level"].eq(level),
                    "ratio",
                ].to_numpy(float)
                if len(values) != 3 or not np.isfinite(values).all():
                    raise ValueError(
                        f"{dataset} {level} {metric} lacks three finite replicates"
                    )
                rows.append(
                    {
                        "dataset_family": dataset,
                        "summary_level": level,
                        "review_capacity": capacity,
                        "metric": f"{metric}_ratio",
                        "mean": float(values.mean()),
                        "std": float(values.std(ddof=1)),
                        "ci95": float(1.96 * values.std(ddof=1) / np.sqrt(3.0)),
                        "minimum": float(values.min()),
                        "maximum": float(values.max()),
                        "n": 3,
                    }
                )
    return pd.DataFrame(rows)


def pipeline_selection_regret(selection_summary: pd.DataFrame) -> pd.DataFrame:
    """Validate the complete S1--S4 synthetic-only pipeline-choice result."""

    required = {
        "dataset",
        "summary_level",
        "metric",
        "mean",
        "sd",
        "minimum",
        "maximum",
        "n_replicates",
    }
    missing = sorted(required.difference(selection_summary.columns))
    if missing:
        raise ValueError(f"Pipeline-selection summary is missing columns: {missing}")
    regret = selection_summary[
        selection_summary["dataset"].isin(DATASETS)
        & selection_summary["summary_level"].isin(LEVELS)
        & selection_summary["metric"].eq("selection_regret")
    ].copy()
    require_rows(regret, 12, "S1--S4 pipeline-selection regret")
    for column in ("mean", "sd", "minimum", "maximum", "n_replicates"):
        regret[column] = pd.to_numeric(regret[column], errors="raise")
    if regret.duplicated(["dataset", "summary_level"]).any():
        raise ValueError("Pipeline-selection summary has duplicate design cells")
    expected = {(dataset, level) for dataset in DATASETS for level in LEVELS}
    actual = set(
        regret[["dataset", "summary_level"]].itertuples(index=False, name=None)
    )
    if actual != expected or not (regret["n_replicates"] == 3).all():
        raise ValueError("Pipeline-selection summary is not the complete three-replicate grid")
    if not (
        (regret[["mean", "minimum", "maximum"]] >= 0.0).all(axis=None)
        and regret["mean"].between(regret["minimum"], regret["maximum"]).all()
    ):
        raise ValueError("Pipeline-selection regret values or ranges are invalid")
    regret["ci95"] = 1.96 * regret["sd"] / np.sqrt(regret["n_replicates"])
    regret["practical_loss_guide"] = 0.01
    regret["source_metric"] = "selection_regret"
    dataset_order = {value: index for index, value in enumerate(DATASETS)}
    level_order = {value: index for index, value in enumerate(LEVELS)}
    regret["_dataset_order"] = regret["dataset"].map(dataset_order)
    regret["_level_order"] = regret["summary_level"].map(level_order)
    return regret.sort_values(["_dataset_order", "_level_order"]).drop(
        columns=["_dataset_order", "_level_order"]
    ).reset_index(drop=True)


def figure_minimum_release(
    table6: pd.DataFrame,
    table4: pd.DataFrame,
    table3: pd.DataFrame,
    raw_model: pd.DataFrame,
    selection_summary: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    """Show how the full S1--S4 ladder supports three development capabilities."""

    model_data = filter_metric(table6, "auroc")
    model_data = model_data[
        model_data["method"].eq("summit")
        & model_data["summary_level"].isin(LEVELS)
        & model_data["downstream_model"].isin(MODELS)
    ].copy()
    require_rows(model_data, 36, "SUMMIT-LA release-tier AUROC")

    seed_column = "replicate_seed" if "replicate_seed" in raw_model.columns else "seed"
    auc_seed = raw_model[
        raw_model["run"].astype(str).str.contains("summary_grid", regex=False)
        & raw_model["dataset_family"].isin(DATASETS)
        & raw_model["summary_level"].isin(LEVELS)
        & raw_model["method"].eq("summit")
        & raw_model["downstream_model"].isin(MODELS)
        & raw_model["evaluation_status"].eq("ok")
    ].copy()
    auc_seed[seed_column] = pd.to_numeric(
        auc_seed[seed_column], errors="raise"
    ).astype(int)
    auc_seed["auroc"] = pd.to_numeric(auc_seed["auroc"], errors="raise")
    auc_seed = auc_seed.drop_duplicates(
        ["dataset_family", "summary_level", seed_column, "downstream_model"],
        keep="first",
    )
    require_rows(auc_seed, 108, "S1--S4 model/seed AUROC")
    macro_seed = auc_seed.groupby(
        ["dataset_family", "summary_level", seed_column], as_index=False
    )["auroc"].mean()
    predictive = (
        macro_seed.groupby(["dataset_family", "summary_level"])["auroc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    predictive["ci95"] = 1.96 * predictive["std"] / np.sqrt(predictive["n"])
    model_ranges = (
        model_data.groupby(["dataset_family", "summary_level"])["mean"]
        .agg(model_min="min", model_max="max")
        .reset_index()
    )
    predictive = predictive.merge(
        model_ranges,
        on=["dataset_family", "summary_level"],
        how="left",
        validate="one_to_one",
    )
    real = filter_metric(table4, "auroc")
    real = real[real["method"].eq("real")][
        ["dataset_family", "mean", "ci95"]
    ].rename(columns={"mean": "real_macro", "ci95": "real_ci95"})
    require_rows(real, 3, "Real macro AUROC")
    predictive = predictive.merge(
        real, on="dataset_family", how="left", validate="many_to_one"
    )

    capacity = capacity_recall_ratios(raw_model)
    capacity = capacity[
        np.isclose(capacity["review_capacity"], 0.10)
    ].copy()
    require_rows(capacity, 12, "S1--S4 top-decile recall ratios")

    # Cross-check the independently published dashboard aggregate.
    published_capacity = table3[
        table3["dataset_family"].isin(DATASETS)
        & table3["summary_level"].isin(LEVELS)
        & table3["metric"].eq("top10_recall_ratio")
    ][["dataset_family", "summary_level", "mean"]].copy()
    require_rows(published_capacity, 12, "published top-decile recall ratios")
    capacity_check = capacity.merge(
        published_capacity,
        on=["dataset_family", "summary_level"],
        how="inner",
        suffixes=("_paired", "_published"),
        validate="one_to_one",
    )
    if not np.allclose(
        capacity_check["mean_paired"],
        capacity_check["mean_published"],
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("Paired and published top-decile recall ratios disagree")

    regret = pipeline_selection_regret(selection_summary)

    data_dir.mkdir(parents=True, exist_ok=True)
    predictive.to_csv(data_dir / "fig_02a_predictive_transfer.csv", index=False)
    capacity.to_csv(data_dir / "fig_02b_capacity_prioritization.csv", index=False)
    regret.to_csv(data_dir / "fig_02c_pipeline_selection_regret.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(6.90, 2.45))
    x = np.arange(len(LEVELS), dtype=float)

    ax = axes[0]
    panel_label(ax, "A", x=-0.12, y=1.04)
    ax.axhline(0.5, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.85)
    for dataset in DATASETS:
        color, marker = DATASET_STYLE[dataset]
        rows = (
            predictive[predictive["dataset_family"].eq(dataset)]
            .set_index("summary_level")
            .loc[LEVELS]
        )
        means = rows["mean"].to_numpy(float)
        cis = rows["ci95"].to_numpy(float)
        ax.vlines(
            x,
            rows["model_min"].to_numpy(float),
            rows["model_max"].to_numpy(float),
            color=color,
            linewidth=4.6,
            alpha=0.18,
            zorder=1,
        )
        ax.plot(
            x,
            means,
            color=color,
            marker=marker,
            markersize=4.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            label=dataset,
            zorder=3,
        )
        ax.errorbar(
            x,
            means,
            yerr=cis,
            fmt="none",
            ecolor=color,
            elinewidth=0.65,
            capsize=1.4,
            alpha=0.65,
            zorder=2,
        )
    ax.set_title("Predictive model transfer", loc="left", fontweight="bold", pad=5)
    ax.set_ylabel("Macro TSTR AUROC")
    ax.set_ylim(0.42, 0.85)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax.text(
        0.02, 0.505, "chance", transform=ax.get_yaxis_transform(),
        ha="left", va="bottom", fontsize=6.3, color=MUTED
    )
    clean_axis(ax)

    ax = axes[1]
    panel_label(ax, "B", x=-0.12, y=1.04)
    ax.axhline(1.0, color=RAW, linestyle=(0, (3, 2)), linewidth=0.85)
    for dataset in DATASETS:
        color, marker = DATASET_STYLE[dataset]
        rows = (
            capacity[capacity["dataset_family"].eq(dataset)]
            .set_index("summary_level")
            .loc[LEVELS]
        )
        means = rows["mean"].to_numpy(float)
        ax.plot(
            x,
            means,
            color=color,
            marker=marker,
            markersize=4.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            zorder=3,
        )
        ax.errorbar(
            x,
            means,
            yerr=rows["ci95"].to_numpy(float),
            fmt="none",
            ecolor=color,
            elinewidth=0.65,
            capsize=1.4,
            alpha=0.65,
            zorder=2,
        )
    ax.set_title("10% capacity prioritization", loc="left", fontweight="bold", pad=5)
    ax.set_ylabel("Recall@10% / Real")
    ax.set_ylim(0.25, 1.06)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.text(
        2.98, 1.005, "Real", ha="right", va="bottom", fontsize=6.3, color=RAW
    )
    clean_axis(ax)

    ax = axes[2]
    panel_label(ax, "C", x=-0.12, y=1.04)
    ax.axhspan(0.0, 0.01, color=EXTERNAL, alpha=0.85, linewidth=0)
    ax.axhline(0.01, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.85)
    for dataset in DATASETS:
        color, marker = DATASET_STYLE[dataset]
        rows = (
            regret[regret["dataset"].eq(dataset)]
            .set_index("summary_level")
            .loc[LEVELS]
        )
        means = rows["mean"].to_numpy(float)
        lower = np.minimum(
            rows["ci95"].to_numpy(float),
            np.maximum(means, 0.0),
        )
        upper = rows["ci95"].to_numpy(float)
        ax.plot(
            x,
            means,
            color=color,
            marker=marker,
            markersize=4.6,
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            zorder=3,
        )
        ax.errorbar(
            x,
            means,
            yerr=np.vstack([lower, upper]),
            fmt="none",
            ecolor=color,
            elinewidth=0.65,
            capsize=1.4,
            alpha=0.65,
            zorder=2,
        )
    ax.set_title("Pipeline-development choice", loc="left", fontweight="bold", pad=5)
    ax.set_ylabel("Selection regret (AUROC)")
    ax.set_ylim(0.0, 0.056)
    ax.set_yticks([0.0, 0.01, 0.03, 0.05])
    ax.set_yticklabels(["0", ".01", ".03", ".05"])
    ax.text(
        2.98, 0.0107, ".01 guide", ha="right", va="bottom",
        fontsize=6.3, color=MUTED
    )
    clean_axis(ax)

    for ax in axes:
        ax.set_xticks(x, LEVELS)
        ax.set_xlim(-0.20, 3.20)
        ax.set_xlabel("Aggregate information tier")
        ax.axvspan(1.72, 2.28, color=LEVEL_COLORS["S3"], alpha=0.06, linewidth=0)

    handles = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[dataset][0],
            marker=DATASET_STYLE[dataset][1],
            markeredgecolor="white",
            markeredgewidth=0.5,
            linewidth=1.5,
            markersize=4.8,
            label=dataset,
        )
        for dataset in DATASETS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.50, 1.005),
        columnspacing=1.25,
    )
    fig.text(
        0.995,
        0.012,
        "Points are three-replicate means; thin whiskers are nominal 95% intervals. "
        "Panel A bands span LR/MLP/LightGBM means.",
        ha="right",
        va="bottom",
        fontsize=6.15,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.078, right=0.995, top=0.84, bottom=0.19, wspace=0.32
    )
    save_figure(fig, output_dir, "fig_02_information_capability_frontier")


def supplementary_operational_release_diagnostics(
    table3: pd.DataFrame,
    raw_model: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    metric_specs = [
        (
            "Recall@20% / Real",
            "top20_recall_ratio",
            1.0,
            "higher is better",
            (0.38, 1.08),
        ),
        (
            "Group-risk rank Spearman",
            "risk_spearman",
            1.0,
            "higher is better",
            (-0.32, 1.08),
        ),
        (
            "FNR-gap error vs Real",
            "fnr_gap_error",
            0.0,
            "lower is better",
            (-0.015, 0.36),
        ),
        (
            "Low-support combination exposure\n(log scale)",
            "rare_combination_exposure_rate",
            0.0,
            "lower is better",
            (0.0045, 0.45),
        ),
    ]
    metrics = [spec[1] for spec in metric_specs[1:]]
    plot_data = table3[
        table3["dataset_family"].isin(DATASETS)
        & table3["summary_level"].isin(LEVELS)
        & table3["metric"].isin(metrics)
    ].copy()
    recall20 = capacity_recall_ratios(raw_model)
    recall20 = recall20[np.isclose(recall20["review_capacity"], 0.20)].copy()
    recall20["metric"] = "top20_recall_ratio"
    recall20 = recall20[
        ["dataset_family", "summary_level", "metric", "mean", "ci95", "n"]
    ]
    plot_data = pd.concat([plot_data, recall20], ignore_index=True)
    require_rows(plot_data, 48, "S1--S4 operational and diagnostic release profile")
    for column in ("mean", "ci95", "n"):
        plot_data[column] = pd.to_numeric(plot_data[column], errors="raise")
    plot_data = plot_data.sort_values(["metric", "dataset_family", "summary_level"])
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_data.to_csv(
        data_dir / "supp_fig_01_full_capability_trajectories.csv", index=False
    )

    x = np.arange(len(LEVELS), dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(6.90, 4.30), sharex=True)
    for idx, (ax, (title, metric, reference, direction, ylim)) in enumerate(
        zip(axes.flat, metric_specs)
    ):
        panel_label(ax, chr(ord("A") + idx), x=-0.075, y=1.04)
        ax.axvspan(1.72, 2.28, color=LEVEL_COLORS["S3"], alpha=0.095, linewidth=0)
        ax.axvspan(2.72, 3.28, color=LEVEL_COLORS["S4"], alpha=0.075, linewidth=0)
        if metric == "rare_combination_exposure_rate":
            ax.set_yscale("log")
        else:
            ax.axhline(reference, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.85)
        subset = plot_data[plot_data["metric"].eq(metric)]
        for dataset in DATASETS:
            color, marker = DATASET_STYLE[dataset]
            rows = (
                subset[subset["dataset_family"].eq(dataset)]
                .set_index("summary_level")
                .loc[LEVELS]
            )
            means = rows["mean"].to_numpy(float)
            cis = rows["ci95"].to_numpy(float)
            lower = np.minimum(cis, np.maximum(means - ylim[0], 0.0))
            upper = np.minimum(cis, np.maximum(ylim[1] - means, 0.0))
            ax.plot(
                x,
                means,
                color=color,
                marker=marker,
                markersize=4.4,
                linewidth=1.45,
                markeredgecolor="white",
                markeredgewidth=0.45,
                label=dataset,
                zorder=3,
            )
            ax.errorbar(
                x,
                means,
                yerr=np.vstack([lower, upper]),
                fmt="none",
                ecolor=color,
                elinewidth=0.65,
                capsize=1.35,
                alpha=0.52,
                zorder=2,
            )
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xlim(-0.20, 3.20)
        ax.set_ylim(*ylim)
        ax.set_xticks(x, LEVELS)
        ax.text(
            0.99,
            0.04,
            direction,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.7,
            color=MUTED,
        )
        clean_axis(ax)
        if idx >= 2:
            tick_labels = ax.get_xticklabels()
            tick_labels[2].set_color(LEVEL_COLORS["S3"])
            tick_labels[2].set_fontweight("bold")
            tick_labels[3].set_color(LEVEL_COLORS["S4"])
            tick_labels[3].set_fontweight("bold")
        if idx == 0:
            ax.text(
                3.15,
                reference,
                "Real",
                ha="right",
                va="bottom",
                fontsize=6.6,
                color=MUTED,
            )
        elif idx == 1:
            ax.text(
                3.15,
                reference,
                "perfect rank",
                ha="right",
                va="bottom",
                fontsize=6.6,
                color=MUTED,
            )

    handles = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[dataset][0],
            marker=DATASET_STYLE[dataset][1],
            markeredgecolor="white",
            markeredgewidth=0.45,
            linewidth=1.45,
            markersize=4.6,
            label=dataset,
        )
        for dataset in DATASETS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.50, 1.002),
        columnspacing=1.35,
    )
    fig.text(
        0.50,
        0.015,
        "Nested Summary Card release tier",
        ha="center",
        va="bottom",
        fontsize=8.8,
    )
    fig.text(
        0.40,
        0.928,
        "S3  quantitative outcome link",
        ha="center",
        va="top",
        fontsize=6.9,
        color=LEVEL_COLORS["S3"],
        fontweight="bold",
    )
    fig.text(
        0.70,
        0.928,
        "S4  intersection detail",
        ha="center",
        va="top",
        fontsize=6.9,
        color=LEVEL_COLORS["S4"],
        fontweight="bold",
    )
    fig.subplots_adjust(
        left=0.075, right=0.995, top=0.82, bottom=0.105, hspace=0.31, wspace=0.19
    )
    save_figure(fig, output_dir, "supp_fig_01_full_capability_trajectories")


def released_entry_counts() -> pd.DataFrame:
    """Count released card entries from each card's audited release report."""

    rows: list[dict[str, float | int | str]] = []
    for dataset in DATASETS:
        card_dir = CARD_DIRS[dataset]
        for level in LEVELS:
            paths = sorted(card_dir.glob(f"*_{level}.json"))
            if len(paths) != 3:
                raise ValueError(
                    f"{dataset} {level} must have three cards, found {len(paths)}"
                )
            values: list[float] = []
            for path in paths:
                payload = json.loads(path.read_text(encoding="utf-8"))
                report = payload.get("release_report")
                if not isinstance(report, list) or not report:
                    raise ValueError(f"Card lacks release_report: {path}")
                released = [entry.get("released_cells") for entry in report]
                if any(not isinstance(value, int) or value < 0 for value in released):
                    raise ValueError(f"Card has invalid released_cells: {path}")
                values.append(float(sum(released)))
            array = np.asarray(values, dtype=float)
            rows.append(
                {
                    "dataset_family": dataset,
                    "summary_level": level,
                    "metric": "released_entry_count",
                    "mean": float(array.mean()),
                    "std": float(array.std(ddof=1)),
                    "ci95": float(1.96 * array.std(ddof=1) / np.sqrt(3.0)),
                    "minimum": float(array.min()),
                    "maximum": float(array.max()),
                    "n": 3,
                    "source": "sum(release_report.released_cells)",
                }
            )
    return pd.DataFrame(rows)


def figure_intersection_cost_benefit(
    table3: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    """Show what S4 buys, and costs, after predictive discrimination saturates."""

    diagnostic_metrics = ["fnr_gap_error", "rare_combination_exposure_rate"]
    diagnostics = table3[
        table3["dataset_family"].isin(DATASETS)
        & table3["summary_level"].isin(["S3", "S4"])
        & table3["metric"].isin(diagnostic_metrics)
    ].copy()
    require_rows(diagnostics, 12, "S3--S4 audit/support contrast")
    for column in ("mean", "ci95", "n"):
        diagnostics[column] = pd.to_numeric(diagnostics[column], errors="raise")
    diagnostics["source"] = "audited publication aggregate"

    burden = released_entry_counts()
    burden = burden[burden["summary_level"].isin(["S3", "S4"])].copy()
    require_rows(burden, 6, "S3--S4 released-entry burden")

    export_columns = [
        "dataset_family",
        "summary_level",
        "metric",
        "mean",
        "ci95",
        "n",
        "source",
    ]
    export = pd.concat(
        [diagnostics[export_columns], burden[export_columns]], ignore_index=True
    ).sort_values(["metric", "dataset_family", "summary_level"])
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(
        data_dir / "fig_03_intersection_cost_benefit.csv", index=False
    )

    metric_specs = [
        (
            "FNR-gap fidelity",
            "fnr_gap_error",
            "Error vs Real (lower is better)",
            (0.07, 0.225),
            False,
        ),
        (
            "Low-support combination\nexposure",
            "rare_combination_exposure_rate",
            "Exposure rate (lower is better)",
            (0.004, 0.46),
            True,
        ),
        (
            "Release burden",
            "released_entry_count",
            "Released card entries",
            (100.0, 360.0),
            False,
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.90, 2.70))
    y_positions = np.arange(len(DATASETS))[::-1]
    for panel_index, (ax, (title, metric, xlabel, xlim, log_scale)) in enumerate(
        zip(axes, metric_specs)
    ):
        panel_label(ax, chr(ord("A") + panel_index), x=-0.13, y=1.04)
        if log_scale:
            ax.set_xscale("log")
        subset = export[export["metric"].eq(metric)]
        for y, dataset in zip(y_positions, DATASETS):
            pair = (
                subset[subset["dataset_family"].eq(dataset)]
                .set_index("summary_level")
                .loc[["S3", "S4"]]
            )
            means = pair["mean"].to_numpy(float)
            cis = pair["ci95"].to_numpy(float)
            ax.plot(means, [y, y], color="#AEB7BF", linewidth=1.35, zorder=1)
            for level_index, level in enumerate(("S3", "S4")):
                mean = means[level_index]
                ci95 = cis[level_index]
                lower = min(ci95, max(mean - xlim[0], 0.0))
                upper = min(ci95, max(xlim[1] - mean, 0.0))
                if log_scale:
                    lower = min(ci95, mean * 0.90)
                ax.errorbar(
                    mean,
                    y,
                    xerr=np.array([[lower], [upper]]),
                    fmt="o" if level == "S3" else "D",
                    markersize=5.0,
                    markerfacecolor=(
                        LEVEL_COLORS[level] if level == "S3" else "white"
                    ),
                    markeredgecolor=LEVEL_COLORS[level],
                    markeredgewidth=1.0,
                    ecolor=LEVEL_COLORS[level],
                    elinewidth=0.7,
                    capsize=1.5,
                    zorder=3,
                )
            if metric == "released_entry_count":
                delta = means[1] - means[0]
                ax.text(
                    means[1] + 6,
                    y + 0.16,
                    f"+{delta:.0f}",
                    ha="left",
                    va="center",
                    fontsize=6.2,
                    color=MUTED,
                )
            else:
                delta = means[1] - means[0]
                label_x = max(means) * (1.07 if log_scale else 1.0)
                if not log_scale:
                    label_x += (xlim[1] - xlim[0]) * 0.018
                ax.text(
                    label_x,
                    y + 0.16,
                    f"{delta:+.3f}".replace("+0.", "+.").replace("-0.", "-."),
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color=MUTED,
                )
        ax.set_title(
            title,
            loc="left",
            fontweight="bold",
            fontsize=8.2,
            linespacing=1.0,
            pad=5,
        )
        ax.set_xlabel(xlabel)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.52, 2.52)
        ax.set_yticks(y_positions, DATASETS)
        clean_axis(ax, grid_axis="x")

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=LEVEL_COLORS["S3"],
            markeredgecolor=LEVEL_COLORS["S3"],
            linewidth=0,
            markersize=5,
            label="S3 quantitative profile",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            markerfacecolor="white",
            markeredgecolor=LEVEL_COLORS["S4"],
            linewidth=0,
            markersize=5,
            label="S4 + intersection detail",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.005),
        columnspacing=1.4,
    )
    fig.text(
        0.50,
        0.018,
        "S3→S4 adds little AUROC (UCI +.005; OULAD −.002; MOOC +.000). "
        "Points are three-replicate means; whiskers are nominal 95% intervals.",
        ha="center",
        va="bottom",
        fontsize=6.15,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.085, right=0.99, top=0.72, bottom=0.25, wspace=0.34
    )
    save_figure(fig, output_dir, "fig_03_intersection_cost_benefit")


def s3_macro_from_seed_rows(raw_model: pd.DataFrame) -> pd.DataFrame:
    rows = raw_model[
        raw_model["run"].astype(str).str.contains("summary_grid", regex=False)
        & raw_model["method"].eq("summit")
        & raw_model["summary_level"].eq("S3")
        & raw_model["downstream_model"].isin(MODELS)
        & raw_model["evaluation_status"].eq("ok")
    ].copy()
    rows = rows.drop_duplicates(
        ["dataset_family", "seed", "downstream_model"], keep="first"
    )
    require_rows(rows, 27, "S3 SUMMIT-LA seed/model rows")
    per_seed = rows.groupby(["dataset_family", "seed"], as_index=False)["auroc"].mean()
    stats = (
        per_seed.groupby("dataset_family")["auroc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    stats["ci95"] = 1.96 * stats["std"] / np.sqrt(stats["n"])
    stats["method"] = "summit_s3"
    stats["method_label"] = "SUMMIT-LA (S3)"
    stats["access"] = "summary_only"
    stats["summary_level"] = "S3"
    stats["metric"] = "auroc"
    return stats[
        [
            "dataset_family",
            "method",
            "method_label",
            "access",
            "summary_level",
            "metric",
            "mean",
            "ci95",
            "n",
        ]
    ]


def figure_access_benchmark(
    table4: pd.DataFrame,
    table6: pd.DataFrame,
    raw_model: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    macro = filter_metric(table4, "auroc")
    macro = pd.concat([macro, s3_macro_from_seed_rows(raw_model)], ignore_index=True)
    method_order = [
        "summit_s3",
        "summit",
        "llm_chatgpt",
        "llm_deepseek",
        "llm_grok",
        "real",
        "ctgan",
        "tvae",
        "tabddpm",
    ]
    macro = macro[macro["method"].isin(method_order)].copy()
    require_rows(macro, 27, "access-class macro AUROC")

    per_model = filter_metric(table6, "auroc")
    s3_per_model = per_model[
        per_model["method"].eq("summit")
        & per_model["summary_level"].eq("S3")
        & per_model["downstream_model"].isin(MODELS)
    ].copy()
    s3_per_model["method"] = "summit_s3"
    per_model = per_model[
        per_model["method"].isin(
            [method for method in method_order if method != "summit_s3"]
        )
        & per_model["downstream_model"].isin(MODELS)
        & (
            (
                per_model["method"].isin(
                    ["summit", "llm_chatgpt", "llm_deepseek", "llm_grok"]
                )
                & per_model["summary_level"].eq("S4")
            )
            | (
                per_model["method"].isin(["real", "ctgan", "tvae", "tabddpm"])
                & per_model["summary_level"].eq("RAW")
            )
        )
    ].copy()
    per_model = pd.concat([per_model, s3_per_model], ignore_index=True)
    require_rows(per_model, 81, "access-class per-model AUROC")
    model_range = per_model.groupby(["dataset_family", "method"], as_index=False)[
        "mean"
    ].agg(model_min="min", model_max="max")
    export = macro.merge(model_range, on=["dataset_family", "method"], how="left")
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "fig_05_access_class_benchmark.csv", index=False)

    labels = {
        "summit_s3": "SUMMIT-LA (S3)",
        "summit": "SUMMIT-LA (S4)",
        "llm_chatgpt": "ChatGPT (GPT-5.6 xhigh)",
        "llm_deepseek": "DeepSeek (v4 pro)",
        "llm_grok": "Grok (4.6 expert)",
        "real": "Real training",
        "ctgan": "CTGAN",
        "tvae": "TVAE",
        "tabddpm": "TabDDPM",
    }
    y_positions = np.arange(len(method_order))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(6.90, 3.52), sharey=True)
    for idx, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        panel_label(ax, chr(ord("A") + idx))
        ax.axhspan(3.5, 8.5, color=EXTERNAL, alpha=0.85, linewidth=0)
        ax.axhspan(-0.5, 3.5, color="#F1F3F5", alpha=0.9, linewidth=0)
        ax.axvline(0.5, color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
        dataset_rows = export[export["dataset_family"].eq(dataset)].set_index("method")
        for ypos, method in zip(y_positions, method_order):
            row = dataset_rows.loc[method]
            access = str(row["access"])
            if method == "real":
                color, marker, face = REAL, "*", REAL
                size = 50
            elif method == "summit_s3":
                color, marker, face = LEVEL_COLORS["S3"], "D", LEVEL_COLORS["S3"]
                size = 31
            elif method == "summit":
                color, marker, face = LEVEL_COLORS["S4"], "D", LEVEL_COLORS["S4"]
                size = 31
            elif access == "summary_only":
                color, marker, face = SUMMARY, "o", "white"
                size = 29
            else:
                color, marker, face = RAW, "o", RAW
                size = 27
            ax.plot(
                [row["model_min"], row["model_max"]],
                [ypos, ypos],
                color=color,
                alpha=0.34,
                linewidth=4.0,
                solid_capstyle="round",
                zorder=1,
            )
            ax.errorbar(
                row["mean"],
                ypos,
                xerr=row["ci95"],
                fmt="none",
                ecolor=color,
                elinewidth=0.85,
                capsize=1.7,
                zorder=2,
            )
            ax.scatter(
                [row["mean"]],
                [ypos],
                marker=marker,
                s=size,
                facecolor=face,
                edgecolor=color,
                linewidth=1.1,
                zorder=3,
            )

        ax.set_xlim(0.45, 0.86)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8])
        ax.set_title(dataset, loc="left", fontweight="bold", pad=5)
        ax.set_xlabel("Macro AUROC")
        ax.set_yticks(y_positions)
        if idx == 0:
            tick_labels = [labels[m] for m in method_order]
            tick_texts = ax.set_yticklabels(tick_labels)
            tick_texts[0].set_fontweight("bold")
            tick_texts[1].set_fontweight("bold")
            tick_texts[5].set_fontweight("bold")
            ax.text(
                -0.97,
                6.0,
                "SUMMARY\nCARD ONLY",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=6.2,
                fontweight="bold",
                color=SUMMARY,
                linespacing=0.95,
            )
            ax.text(
                -0.97,
                1.5,
                "LEARNER-ROW\nACCESS",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=6.2,
                fontweight="bold",
                color=RAW,
                linespacing=0.95,
            )
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        clean_axis(ax, grid_axis="x")
        ax.axhline(3.5, color="white", linewidth=1.3)

    fig.text(
        0.5,
        0.955,
        "Dot = model-family macro mean   |   band = LR/MLP/LightGBM range   |   whisker = mean ± 1.96 SE",
        ha="center",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )
    fig.subplots_adjust(left=0.245, right=0.995, top=0.86, bottom=0.155, wspace=0.10)
    save_figure(fig, output_dir, "fig_05_access_class_benchmark")


def prepare_development_decision_data(
    alert_summary: pd.DataFrame,
    selection_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate queue-agreement and all-tier pipeline-selection summaries."""
    summary_columns = {"mean", "sd", "minimum", "maximum", "n_replicates"}
    alert_required = {
        "dataset",
        "dataset_key",
        "dataset_instance",
        "summary_level",
        "review_capacity",
        "metric",
        *summary_columns,
    }
    selection_required = {
        "dataset",
        "summary_level",
        "metric",
        *summary_columns,
    }
    missing_alert = sorted(alert_required.difference(alert_summary.columns))
    missing_selection = sorted(selection_required.difference(selection_summary.columns))
    if missing_alert:
        raise ValueError(f"Alert-overlap summary is missing columns: {missing_alert}")
    if missing_selection:
        raise ValueError(
            f"Pipeline-selection summary is missing columns: {missing_selection}"
        )

    alert = alert_summary.copy()
    selection = selection_summary.copy()
    numeric_columns = ["mean", "sd", "minimum", "maximum", "n_replicates"]
    for frame, label in ((alert, "alert-overlap"), (selection, "pipeline-selection")):
        for column in numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[numeric_columns].to_numpy(float)).all():
            raise ValueError(f"{label} summary contains non-finite numeric values")

    alert["review_capacity"] = pd.to_numeric(alert["review_capacity"], errors="raise")
    alert_keys = [
        "dataset",
        "dataset_key",
        "dataset_instance",
        "summary_level",
        "review_capacity",
    ]
    overlap = alert[
        alert["dataset"].isin(DATASETS)
        & alert["summary_level"].isin(LEVELS)
        & alert["review_capacity"].isin([0.1, 0.2])
        & alert["metric"].eq("equal_size_overlap")
    ].copy()
    chance = alert[
        alert["dataset"].isin(DATASETS)
        & alert["summary_level"].isin(LEVELS)
        & alert["review_capacity"].isin([0.1, 0.2])
        & alert["metric"].eq("chance_overlap_exact")
    ][alert_keys + ["mean"]].rename(columns={"mean": "chance_overlap_exact"})
    require_rows(overlap, 24, "S1--S4 alert-list overlap at two capacities")
    require_rows(chance, 24, "finite-sample alert-list chance baselines")
    if overlap.duplicated(alert_keys).any() or chance.duplicated(alert_keys).any():
        raise ValueError("Alert-overlap summary has duplicate design cells")
    expected_alert = {
        (dataset, level, capacity)
        for dataset in DATASETS
        for level in LEVELS
        for capacity in (0.1, 0.2)
    }
    actual_alert = set(
        overlap[["dataset", "summary_level", "review_capacity"]].itertuples(
            index=False, name=None
        )
    )
    if actual_alert != expected_alert:
        raise ValueError(
            "Alert-overlap summary does not contain the complete frozen design"
        )
    overlap = overlap.merge(chance, on=alert_keys, how="left", validate="one_to_one")
    if overlap["chance_overlap_exact"].isna().any():
        raise ValueError(
            "Alert-overlap chance baseline is missing for at least one cell"
        )
    if not (overlap["n_replicates"] == 3).all():
        raise ValueError(
            "Queue agreement requires exactly three replicates per cell"
        )
    if not (
        overlap["mean"].between(0.0, 1.0)
        & overlap["minimum"].between(0.0, 1.0)
        & overlap["maximum"].between(0.0, 1.0)
        & overlap["mean"].between(overlap["minimum"], overlap["maximum"])
    ).all():
        raise ValueError("Alert-list overlap values or ranges are invalid")
    if not (
        (overlap["chance_overlap_exact"] - overlap["review_capacity"]).abs() <= 0.01
    ).all():
        raise ValueError(
            "Finite-sample alert-list chance is inconsistent with review capacity"
        )
    overlap["plot_chance_q"] = overlap["review_capacity"]
    overlap["source_metric"] = "equal_size_overlap"
    overlap = overlap.sort_values(
        ["review_capacity", "dataset", "summary_level"],
        key=lambda series: (
            series.map({value: index for index, value in enumerate(DATASETS)})
            if series.name == "dataset"
            else series.map({value: index for index, value in enumerate(LEVELS)})
            if series.name == "summary_level"
            else series
        ),
    ).reset_index(drop=True)

    regret = pipeline_selection_regret(selection_summary)
    return overlap, regret


def supplementary_alert_list_agreement(
    alert_summary: pd.DataFrame,
    selection_summary: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    """Report agreement with Real-trained queues as a secondary diagnostic."""

    overlap, _ = prepare_development_decision_data(
        alert_summary, selection_summary
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    overlap.to_csv(
        data_dir / "supp_fig_04_alert_list_agreement.csv", index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.90, 2.25), sharey=True)
    x = np.arange(len(LEVELS), dtype=float)
    for panel_index, (ax, capacity) in enumerate(zip(axes, (0.1, 0.2))):
        panel_label(ax, chr(ord("A") + panel_index), x=-0.09, y=1.04)
        ax.axhline(
            capacity,
            color=MUTED,
            linestyle=(0, (3, 2)),
            linewidth=0.9,
            zorder=0,
        )
        capacity_rows = overlap[np.isclose(overlap["review_capacity"], capacity)]
        for dataset in DATASETS:
            color, marker = DATASET_STYLE[dataset]
            rows = (
                capacity_rows[capacity_rows["dataset"].eq(dataset)]
                .set_index("summary_level")
                .loc[LEVELS]
            )
            means = rows["mean"].to_numpy(float)
            lower = means - rows["minimum"].to_numpy(float)
            upper = rows["maximum"].to_numpy(float) - means
            ax.plot(
                x,
                means,
                color=color,
                marker=marker,
                markerfacecolor="white",
                markeredgewidth=0.9,
                linewidth=1.45,
                markersize=4.5,
                zorder=3,
            )
            ax.errorbar(
                x,
                means,
                yerr=np.vstack([lower, upper]),
                fmt="none",
                ecolor=color,
                elinewidth=0.65,
                capsize=1.4,
                alpha=0.55,
                zorder=2,
            )
        ax.text(
            3.04,
            capacity + 0.015,
            f"chance = {capacity:.1f}",
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=MUTED,
        )
        ax.set_title(
            f"{capacity:.0%} review capacity", loc="left", fontweight="bold", pad=5
        )
        ax.set_xticks(x, LEVELS)
        ax.set_xlim(-0.22, 3.22)
        ax.set_ylim(0.0, 0.86)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("Aggregate information tier")
        clean_axis(ax)
    axes[0].set_ylabel("Overlap with paired Real-trained queue")

    handles = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[dataset][0],
            marker=DATASET_STYLE[dataset][1],
            markerfacecolor="white",
            linewidth=1.4,
            markersize=4.8,
            label=dataset,
        )
        for dataset in DATASETS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.50, 1.005),
        columnspacing=1.2,
    )
    fig.text(
        0.995,
        0.015,
        "Queue agreement is not learner utility: the Real-trained queue is a comparator, not ground truth. "
        "Markers are three-replicate means; whiskers are observed ranges.",
        ha="right",
        va="bottom",
        fontsize=6.25,
        color=MUTED,
    )
    fig.subplots_adjust(
        left=0.10, right=0.995, top=0.82, bottom=0.21, wspace=0.13
    )
    save_figure(fig, output_dir, "supp_fig_04_alert_list_agreement")


def figure_compiler_evidence(
    raw_model: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    method_order = [
        "independent",
        "outcome_conditioned",
        "ipf",
        "conditional_moments",
        "censored_entropy",
        "summit",
    ]
    labels = {
        "independent": "Independent marginals",
        "outcome_conditioned": "Y-conditioned independent",
        "ipf": "IPF + global moments",
        "conditional_moments": "IPF + target moments",
        "censored_entropy": "Censored projection + global",
        "summit": "SUMMIT-LA",
    }
    required_columns = {
        "run",
        "dataset_family",
        "summary_level",
        "method",
        "downstream_model",
        "evaluation_status",
        "auroc",
        "split_seed",
        "train_group_fingerprint",
        "test_group_fingerprint",
        "summit_outcome_compiler_active",
        "summit_outcome_numeric_evidence_enabled",
    }
    missing_columns = sorted(required_columns.difference(raw_model.columns))
    if missing_columns:
        raise ValueError(
            "raw_model_metrics.csv is missing compiler-evidence audit columns: "
            + ", ".join(missing_columns)
        )

    seed_column = "replicate_seed" if "replicate_seed" in raw_model.columns else "seed"
    if seed_column not in raw_model.columns:
        raise ValueError("raw_model_metrics.csv must contain replicate_seed or seed")

    def normalize_replicate_seed(frame: pd.DataFrame, description: str) -> pd.DataFrame:
        normalized = frame.copy()
        values = pd.to_numeric(normalized[seed_column], errors="raise")
        if not np.all(np.isfinite(values)) or not np.all(values == np.floor(values)):
            raise ValueError(f"{description} contains non-integral replicate seeds")
        normalized["_replicate_seed"] = values.astype(int)
        if seed_column == "replicate_seed" and "seed" in normalized.columns:
            legacy = pd.to_numeric(normalized["seed"], errors="coerce")
            comparable = legacy.notna()
            if comparable.any() and not np.array_equal(
                legacy.loc[comparable].astype(int).to_numpy(),
                normalized.loc[comparable, "_replicate_seed"].to_numpy(),
            ):
                raise ValueError(
                    f"{description} has inconsistent seed and replicate_seed values"
                )
        return normalized

    def require_exact_design(
        frame: pd.DataFrame,
        key_columns: list[str],
        expected_keys: set[tuple[object, ...]],
        description: str,
    ) -> None:
        duplicate_mask = frame.duplicated(key_columns, keep=False)
        if duplicate_mask.any():
            duplicates = (
                frame.loc[duplicate_mask, key_columns]
                .drop_duplicates()
                .head(6)
                .to_dict("records")
            )
            raise ValueError(f"Duplicate {description} rows: {duplicates}")
        observed_keys = set(frame[key_columns].itertuples(index=False, name=None))
        missing = sorted(expected_keys.difference(observed_keys))
        unexpected = sorted(observed_keys.difference(expected_keys))
        if missing or unexpected:
            raise ValueError(
                f"Incomplete {description}: missing={missing[:6]}, "
                f"unexpected={unexpected[:6]}"
            )
        if not frame["evaluation_status"].eq("ok").all():
            failures = (
                frame.loc[~frame["evaluation_status"].eq("ok"), key_columns]
                .head(6)
                .to_dict("records")
            )
            raise ValueError(f"Non-ok {description} rows: {failures}")

    def strict_boolean(series: pd.Series, description: str) -> pd.Series:
        normalized = series.astype(str).str.strip().str.lower()
        truth_map = {
            "true": True,
            "1": True,
            "1.0": True,
            "false": False,
            "0": False,
            "0.0": False,
        }
        invalid = ~normalized.isin(truth_map)
        if invalid.any():
            values = sorted(normalized.loc[invalid].unique().tolist())
            raise ValueError(f"Invalid Boolean values for {description}: {values}")
        return normalized.map(truth_map).astype(bool)

    summary_grid = (
        raw_model["run"].astype(str).str.contains("summary_grid", regex=False)
    )
    rows = raw_model[
        summary_grid
        & raw_model["dataset_family"].isin(DATASETS)
        & raw_model["summary_level"].eq("S4")
        & raw_model["method"].isin(method_order)
        & raw_model["downstream_model"].isin(MODELS)
    ].copy()
    rows = normalize_replicate_seed(rows, "S4 same-card comparison")
    s4_key_columns = [
        "dataset_family",
        "_replicate_seed",
        "method",
        "downstream_model",
    ]
    expected_s4_keys = {
        (dataset, seed, method, model)
        for dataset in DATASETS
        for seed in (0, 1, 2)
        for method in method_order
        for model in MODELS
    }
    require_exact_design(
        rows,
        s4_key_columns,
        expected_s4_keys,
        "S4 same-card compiler-ablation",
    )
    require_rows(rows, 162, "S4 compiler-ablation seed/model rows")
    rows["auroc"] = pd.to_numeric(rows["auroc"], errors="raise")

    by_model = (
        rows.groupby(["dataset_family", "method", "downstream_model"])["auroc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    by_model["ci95"] = 1.96 * by_model["std"] / np.sqrt(by_model["n"])
    per_seed_macro = rows.groupby(
        ["dataset_family", "method", "_replicate_seed"], as_index=False
    )["auroc"].mean()
    macro = (
        per_seed_macro.groupby(["dataset_family", "method"])["auroc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    macro["ci95"] = 1.96 * macro["std"] / np.sqrt(macro["n"])
    macro["downstream_model"] = "macro"
    export = pd.concat(
        [
            by_model[
                ["dataset_family", "method", "downstream_model", "mean", "ci95", "n"]
            ],
            macro[
                ["dataset_family", "method", "downstream_model", "mean", "ci95", "n"]
            ],
        ],
        ignore_index=True,
    )
    export["method_label"] = export["method"].map(labels)
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "fig_04_compiler_mechanism_check.csv", index=False)

    attribution_methods = ["summit", "summit_numeric_ablation"]
    attribution = raw_model[
        summary_grid
        & raw_model["dataset_family"].isin(["OULAD", "MOOC"])
        & raw_model["summary_level"].eq("S3")
        & raw_model["method"].isin(attribution_methods)
        & raw_model["downstream_model"].isin(MODELS)
    ].copy()
    attribution = normalize_replicate_seed(
        attribution, "S3 numeric-evidence attribution"
    )
    attribution_key_columns = [
        "dataset_family",
        "_replicate_seed",
        "method",
        "downstream_model",
    ]
    expected_attribution_keys = {
        (dataset, seed, method, model)
        for dataset in ("OULAD", "MOOC")
        for seed in (0, 1, 2)
        for method in attribution_methods
        for model in MODELS
    }
    require_exact_design(
        attribution,
        attribution_key_columns,
        expected_attribution_keys,
        "S3 numeric-evidence attribution",
    )
    require_rows(
        attribution[attribution["method"].eq("summit_numeric_ablation")],
        18,
        "S3 numeric-evidence-off seed/model rows",
    )
    require_rows(
        attribution[attribution["method"].eq("summit")],
        18,
        "S3 full SUMMIT-LA eligible seed/model rows",
    )
    attribution["auroc"] = pd.to_numeric(attribution["auroc"], errors="raise")

    compiler_active = strict_boolean(
        attribution["summit_outcome_compiler_active"],
        "S3 attribution compiler status",
    )
    if not compiler_active.all():
        bad = attribution.loc[
            ~compiler_active,
            ["dataset_family", "_replicate_seed", "method", "downstream_model"],
        ].to_dict("records")
        raise ValueError(
            "The controlled attribution requires the joint compiler to remain "
            f"active in both conditions: {bad[:6]}"
        )
    numeric_enabled = strict_boolean(
        attribution["summit_outcome_numeric_evidence_enabled"],
        "S3 attribution numeric-evidence status",
    )
    expected_numeric_enabled = attribution["method"].eq("summit")
    if not np.array_equal(
        numeric_enabled.to_numpy(), expected_numeric_enabled.to_numpy()
    ):
        bad = attribution.loc[
            numeric_enabled.ne(expected_numeric_enabled),
            ["dataset_family", "_replicate_seed", "method", "downstream_model"],
        ].to_dict("records")
        raise ValueError(
            "Numeric evidence must be enabled only for full SUMMIT-LA in the "
            f"controlled attribution: {bad[:6]}"
        )

    pairing_columns = [
        "split_seed",
        "train_group_fingerprint",
        "test_group_fingerprint",
    ]
    pairing_groups = attribution.groupby(
        ["dataset_family", "_replicate_seed", "downstream_model"],
        observed=True,
    )
    for column in pairing_columns:
        inconsistent = pairing_groups[column].nunique(dropna=False).ne(1)
        if inconsistent.any():
            keys = inconsistent[inconsistent].index.tolist()[:6]
            raise ValueError(
                f"Controlled attribution is not paired on {column}: {keys}"
            )
    split_seeds = pd.to_numeric(attribution["split_seed"], errors="raise").astype(int)
    if not np.array_equal(
        split_seeds.to_numpy(), attribution["_replicate_seed"].to_numpy()
    ):
        raise ValueError(
            "Controlled attribution split_seed must equal the public replicate seed"
        )

    uci_full = raw_model[
        summary_grid
        & raw_model["dataset_family"].eq("UCI")
        & raw_model["summary_level"].eq("S3")
        & raw_model["method"].eq("summit")
        & raw_model["downstream_model"].isin(MODELS)
    ].copy()
    uci_full = normalize_replicate_seed(uci_full, "UCI S3 support fallback")
    expected_uci_keys = {
        ("UCI", seed, "summit", model) for seed in (0, 1, 2) for model in MODELS
    }
    require_exact_design(
        uci_full,
        attribution_key_columns,
        expected_uci_keys,
        "UCI S3 support-fallback audit",
    )
    if strict_boolean(
        uci_full["summit_outcome_compiler_active"],
        "UCI S3 compiler status",
    ).any():
        raise ValueError(
            "UCI cannot be labeled N.A.: the S3 compiler is active in at least one row"
        )
    uci_off = raw_model[
        summary_grid
        & raw_model["dataset_family"].eq("UCI")
        & raw_model["summary_level"].eq("S3")
        & raw_model["method"].eq("summit_numeric_ablation")
    ]
    if not uci_off.empty:
        raise ValueError(
            "UCI summit_numeric_ablation rows must not be generated because the "
            "joint compiler is inactive under the support gate"
        )

    pair_keys = ["dataset_family", "_replicate_seed", "downstream_model"]
    numeric_off = attribution[attribution["method"].eq("summit_numeric_ablation")][
        pair_keys + ["auroc"]
    ].rename(columns={"auroc": "numeric_off_auroc"})
    full = attribution[attribution["method"].eq("summit")][
        pair_keys + ["auroc"]
    ].rename(columns={"auroc": "full_auroc"})
    paired = numeric_off.merge(full, on=pair_keys, how="inner", validate="one_to_one")
    require_rows(paired, 18, "paired S3 numeric-attribution rows")
    paired["paired_delta"] = paired["full_auroc"] - paired["numeric_off_auroc"]

    macro_pairs = paired.groupby(["dataset_family", "_replicate_seed"], as_index=False)[
        ["numeric_off_auroc", "full_auroc", "paired_delta"]
    ].mean()
    macro_pairs["downstream_model"] = "macro"
    plot_pairs = pd.concat([paired, macro_pairs], ignore_index=True)
    attribution_stats = (
        plot_pairs.groupby(["dataset_family", "downstream_model"], observed=True)
        .agg(
            numeric_off_mean=("numeric_off_auroc", "mean"),
            numeric_off_std=("numeric_off_auroc", "std"),
            full_mean=("full_auroc", "mean"),
            full_std=("full_auroc", "std"),
            paired_delta_mean=("paired_delta", "mean"),
            paired_delta_std=("paired_delta", "std"),
            n_pairs=("paired_delta", "count"),
        )
        .reset_index()
    )
    if not attribution_stats["n_pairs"].eq(3).all():
            raise ValueError(
                "Every numeric-attribution estimate must contain three paired replicates"
            )
    root_n = np.sqrt(attribution_stats["n_pairs"])
    attribution_stats["numeric_off_ci95"] = (
        1.96 * attribution_stats["numeric_off_std"] / root_n
    )
    attribution_stats["full_ci95"] = 1.96 * attribution_stats["full_std"] / root_n
    attribution_stats["paired_delta_ci95"] = (
        1.96 * attribution_stats["paired_delta_std"] / root_n
    )
    attribution_stats["paired_delta_lower"] = (
        attribution_stats["paired_delta_mean"] - attribution_stats["paired_delta_ci95"]
    )
    attribution_stats["paired_delta_upper"] = (
        attribution_stats["paired_delta_mean"] + attribution_stats["paired_delta_ci95"]
    )
    attribution_export = plot_pairs.merge(
        attribution_stats.drop(
            columns=["numeric_off_std", "full_std", "paired_delta_std"]
        ),
        on=["dataset_family", "downstream_model"],
        how="left",
        validate="many_to_one",
    ).rename(columns={"_replicate_seed": "replicate_seed"})
    model_rank = {model: index for index, model in enumerate(MODELS + ["macro"])}
    dataset_rank = {dataset: index for index, dataset in enumerate(["OULAD", "MOOC"])}
    attribution_export["_dataset_rank"] = attribution_export["dataset_family"].map(
        dataset_rank
    )
    attribution_export["_model_rank"] = attribution_export["downstream_model"].map(
        model_rank
    )
    attribution_export = attribution_export.sort_values(
        ["_dataset_rank", "_model_rank", "replicate_seed"]
    ).drop(columns=["_dataset_rank", "_model_rank"])
    attribution_export.to_csv(
        data_dir / "supp_fig_02_numeric_evidence_attribution.csv", index=False
    )

    cmap = LinearSegmentedColormap.from_list(
        "lak_teal",
        ["#F3F5F6", "#D5E7E4", "#77B7AF", "#116E67"],
    )
    supp_fig = plt.figure(figsize=(6.90, 2.35))
    top_grid = supp_fig.add_gridspec(
        1,
        3,
        left=0.275,
        right=0.995,
        bottom=0.18,
        top=0.76,
        wspace=0.16,
    )
    axes = [supp_fig.add_subplot(top_grid[0, index]) for index in range(3)]
    image_handle = None
    for idx, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        dataset_rows = by_model[by_model["dataset_family"].eq(dataset)]
        matrix = np.array(
            [
                [
                    float(
                        dataset_rows[
                            dataset_rows["method"].eq(method)
                            & dataset_rows["downstream_model"].eq(model)
                        ].iloc[0]["mean"]
                    )
                    for model in MODELS
                ]
                for method in method_order
            ]
        )
        image_handle = ax.imshow(matrix, cmap=cmap, vmin=0.45, vmax=0.82, aspect="auto")
        for row_idx in range(matrix.shape[0]):
            for col_idx in range(matrix.shape[1]):
                value = matrix[row_idx, col_idx]
                ax.text(
                    col_idx,
                    row_idx,
                    f"{value:.3f}".lstrip("0"),
                    ha="center",
                    va="center",
                    fontsize=7.25,
                    color="white" if value >= 0.70 else INK,
                    fontweight="bold" if row_idx == len(method_order) - 1 else "normal",
                )
        ax.add_patch(
            Rectangle(
                (-0.49, len(method_order) - 1.49),
                len(MODELS) - 0.02,
                0.98,
                fill=False,
                edgecolor=SUMMARY,
                linewidth=1.45,
                clip_on=False,
            )
        )
        ax.axhline(len(method_order) - 1.5, color="white", linewidth=2.0)
        ax.set_title(dataset, fontweight="bold", pad=8)
        ax.set_xticks(
            np.arange(len(MODELS)), [MODEL_STYLE[model][2] for model in MODELS]
        )
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_yticks(np.arange(len(method_order)))
        if idx == 0:
            tick_text = ax.set_yticklabels([labels[method] for method in method_order])
            tick_text[-1].set_fontweight("bold")
            tick_text[-1].set_color(SUMMARY)
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(method_order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.15)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    assert image_handle is not None
    colorbar_ax = supp_fig.add_axes([0.80, 0.085, 0.17, 0.028])
    colorbar = supp_fig.colorbar(
        image_handle, cax=colorbar_ax, orientation="horizontal"
    )
    colorbar.set_ticks([0.5, 0.6, 0.7, 0.8])
    colorbar.ax.tick_params(labelsize=6.8, length=2, pad=1)
    colorbar.set_label("AUROC", fontsize=7.1, labelpad=1)
    supp_fig.text(
        0.012,
        0.975,
        "Same released information, different compiler",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
    )
    supp_fig.text(
        0.012,
        0.905,
        "Fixed S4 Summary Card -- compilation rule varies",
        ha="left",
        va="top",
        fontsize=7.4,
        color=MUTED,
    )

    save_figure(
        supp_fig,
        output_dir,
        "fig_04_compiler_mechanism_check",
    )

    fig = plt.figure(figsize=(6.90, 3.00))
    bottom_grid = fig.add_gridspec(
        1,
        2,
        left=0.082,
        right=0.995,
        bottom=0.16,
        top=0.73,
        wspace=0.14,
    )
    bottom_axes = [fig.add_subplot(bottom_grid[0, index]) for index in range(2)]
    category_order = MODELS + ["macro"]
    category_labels = [MODEL_STYLE[model][2] for model in MODELS] + ["Macro"]
    x_positions = np.arange(len(category_order), dtype=float)

    lower_candidates: list[float] = []
    upper_candidates: list[float] = []
    for _, stat_row in attribution_stats.iterrows():
        lower_candidates.extend(
            [
                float(stat_row["numeric_off_mean"] - stat_row["numeric_off_ci95"]),
                float(stat_row["full_mean"] - stat_row["full_ci95"]),
            ]
        )
        upper_candidates.extend(
            [
                float(stat_row["numeric_off_mean"] + stat_row["numeric_off_ci95"]),
                float(stat_row["full_mean"] + stat_row["full_ci95"]),
            ]
        )
    y_min = min(0.48, np.floor((min(lower_candidates) - 0.025) * 20.0) / 20.0)
    y_max = max(0.84, np.ceil((max(upper_candidates) + 0.095) * 20.0) / 20.0)

    def compact_signed(value: float) -> str:
        return f"{value:+.3f}".replace("+0.", "+.").replace("-0.", "-.")

    def compact_auroc(value: float) -> str:
        return f"{value:.3f}".lstrip("0")

    for panel_index, (ax, dataset) in enumerate(zip(bottom_axes, ["OULAD", "MOOC"])):
        panel_label(ax, chr(ord("A") + panel_index), x=-0.08, y=1.04)
        dataset_pairs = plot_pairs[plot_pairs["dataset_family"].eq(dataset)]
        dataset_stats = (
            attribution_stats[attribution_stats["dataset_family"].eq(dataset)]
            .set_index("downstream_model")
            .loc[category_order]
        )
        ax.axhline(0.5, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.8)
        ax.axvspan(2.55, 3.45, color=LEVEL_COLORS["S3"], alpha=0.075, linewidth=0)
        for category_index, category in enumerate(category_order):
            seed_rows = dataset_pairs[
                dataset_pairs["downstream_model"].eq(category)
            ].sort_values("_replicate_seed")
            for _, seed_row in seed_rows.iterrows():
                ax.plot(
                    [category_index - 0.11, category_index + 0.11],
                    [seed_row["numeric_off_auroc"], seed_row["full_auroc"]],
                    color="#A9B2BB",
                    linewidth=0.60,
                    alpha=0.42,
                    zorder=1,
                )
                ax.scatter(
                    [category_index - 0.11, category_index + 0.11],
                    [seed_row["numeric_off_auroc"], seed_row["full_auroc"]],
                    s=7,
                    facecolors=["white", SUMMARY],
                    edgecolors=[RAW, SUMMARY],
                    linewidths=0.45,
                    alpha=0.58,
                    zorder=2,
                )
            stat = dataset_stats.loc[category]
            marker = "D" if category == "macro" else "o"
            ax.plot(
                [category_index - 0.11, category_index + 0.11],
                [stat["numeric_off_mean"], stat["full_mean"]],
                color=INK,
                linewidth=1.05,
                zorder=3,
            )
            ax.errorbar(
                category_index - 0.11,
                stat["numeric_off_mean"],
                yerr=stat["numeric_off_ci95"],
                fmt=marker,
                markersize=4.1,
                markerfacecolor="white",
                markeredgecolor=RAW,
                markeredgewidth=0.9,
                ecolor=RAW,
                elinewidth=0.75,
                capsize=1.5,
                zorder=4,
            )
            ax.errorbar(
                category_index + 0.11,
                stat["full_mean"],
                yerr=stat["full_ci95"],
                fmt=marker,
                markersize=4.1,
                markerfacecolor=SUMMARY,
                markeredgecolor=SUMMARY,
                markeredgewidth=0.9,
                ecolor=SUMMARY,
                elinewidth=0.75,
                capsize=1.5,
                zorder=5,
            )
            ax.text(
                category_index,
                y_max - 0.010,
                (
                    f"{compact_auroc(stat['numeric_off_mean'])} -> "
                    f"{compact_auroc(stat['full_mean'])}\n"
                    f"Delta {compact_signed(stat['paired_delta_mean'])}"
                ),
                ha="center",
                va="top",
                fontsize=6.4,
                linespacing=1.08,
                color=INK,
                fontweight="bold" if category == "macro" else "normal",
                zorder=6,
            )
        ax.set_title(dataset, loc="left", fontweight="bold", pad=4)
        ax.set_xlim(-0.42, 3.42)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(x_positions, category_labels)
        macro_tick = ax.get_xticklabels()[-1]
        macro_tick.set_color(SUMMARY)
        macro_tick.set_fontweight("bold")
        clean_axis(ax)
    bottom_axes[0].set_ylabel("S3 train-synthetic / test-real AUROC")
    bottom_axes[1].tick_params(axis="y", labelleft=False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=RAW,
            color=RAW,
            linewidth=0,
            markersize=4.5,
            label="Numeric evidence off",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor=SUMMARY,
            markeredgecolor=SUMMARY,
            color=SUMMARY,
            linewidth=0,
            markersize=4.5,
            label="Full SUMMIT-LA",
        ),
    ]
    fig.text(
        0.012,
        0.985,
        "Controlled numeric-evidence attribution",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.text(
        0.012,
        0.925,
        "Same S3 card and joint compiler; only numeric evidence changes",
        ha="left",
        va="top",
        fontsize=7.2,
        color=MUTED,
    )
    fig.text(
        0.995,
        0.925,
        "UCI: N.A. (support gate keeps the joint compiler inactive)",
        ha="right",
        va="top",
        fontsize=6.9,
        color=MUTED,
        style="italic",
    )
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.995, 0.995),
        columnspacing=1.15,
        handletextpad=0.45,
    )
    fig.text(
        0.995,
        0.018,
        "Labels show off->full AUROC and paired Delta; whiskers are nominal 95% intervals and faint links are paired replicates (n = 3).",
        ha="right",
        va="bottom",
        fontsize=6.6,
        color=MUTED,
    )
    save_figure(fig, output_dir, "supp_fig_02_numeric_evidence_attribution")


def figure_empirical_privacy(
    table5: pd.DataFrame,
    raw_privacy: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    method_order = [
        "summit",
        "censored_entropy",
        "conditional_moments",
        "ipf",
        "outcome_conditioned",
        "independent",
        "llm_chatgpt",
        "llm_deepseek",
        "llm_grok",
        "ctgan",
        "tvae",
        "tabddpm",
    ]
    labels = {
        "summit": "SUMMIT-LA",
        "censored_entropy": "Censored entropy",
        "conditional_moments": "Conditional moments",
        "ipf": "IPF",
        "outcome_conditioned": "Y-conditioned",
        "independent": "Independent",
        "llm_chatgpt": "ChatGPT",
        "llm_deepseek": "DeepSeek",
        "llm_grok": "Grok",
        "ctgan": "CTGAN",
        "tvae": "TVAE",
        "tabddpm": "TabDDPM",
    }
    metrics = ["exact_train_match_rate", "mia_dcr_auc", "whitebox_mia_auc"]
    aggregate = table5[
        table5["dataset_family"].isin(DATASETS)
        & table5["method"].isin(method_order)
        & table5["metric"].isin(metrics)
        & (
            (table5["method"].isin(method_order[:9]) & table5["summary_level"].eq("S4"))
            | (
                table5["method"].isin(method_order[9:])
                & table5["summary_level"].eq("RAW")
            )
        )
    ].copy()
    require_rows(aggregate, 108, "complete empirical privacy panel")
    for column in ("mean", "ci95", "n"):
        aggregate[column] = pd.to_numeric(aggregate[column], errors="raise")

    seed_rows = raw_privacy[
        raw_privacy["dataset_family"].isin(DATASETS)
        & raw_privacy["method"].isin(method_order)
        & (
            (
                raw_privacy["method"].isin(method_order[:9])
                & raw_privacy["summary_level"].eq("S4")
            )
            | (
                raw_privacy["method"].isin(method_order[9:])
                & raw_privacy["summary_level"].eq("RAW")
            )
        )
    ].copy()
    seed_rows = seed_rows.drop_duplicates(
        ["dataset_family", "seed", "method"], keep="first"
    )
    require_rows(seed_rows, 108, "privacy seed rows")
    export = aggregate.copy()
    export["method_label"] = export["method"].map(labels)
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(
        data_dir / "supp_fig_03_empirical_privacy_diagnostics.csv", index=False
    )

    panel_specs = [
        (
            "Exact modeled-profile\ncollision with training\ncohort",
            "exact_train_match_rate",
            100.0,
            "Synthetic profiles colliding with training cohort (%)",
        ),
        (
            "Nearest-synthetic\nDCR attack",
            "mia_dcr_auc",
            1.0,
            "MIA AUROC",
        ),
        (
            "Group-CV learned\nneighbor/card attack",
            "whitebox_mia_auc",
            1.0,
            "MIA AUROC",
        ),
    ]
    y_base = np.arange(len(method_order))[::-1].astype(float)
    dataset_offsets = {"UCI": 0.17, "OULAD": 0.0, "MOOC": -0.17}
    fig, axes = plt.subplots(1, 3, figsize=(6.90, 4.55), sharey=True)
    for panel_idx, (ax, (title, metric, scale, xlabel)) in enumerate(
        zip(axes, panel_specs)
    ):
        panel_label(ax, chr(ord("A") + panel_idx), x=-0.10, y=1.04)
        ax.axhspan(5.5, 11.5, color=EXTERNAL, alpha=0.85, linewidth=0)
        ax.axhspan(2.5, 5.5, color="#F3F8F7", alpha=0.95, linewidth=0)
        ax.axhspan(-0.5, 2.5, color="#F1F3F5", alpha=0.95, linewidth=0)
        if metric != "exact_train_match_rate":
            ax.axvline(0.5, color=MUTED, linestyle=(0, (3, 2)), linewidth=0.85)
        for dataset in DATASETS:
            color, marker = DATASET_STYLE[dataset]
            offset = dataset_offsets[dataset]
            for method_idx, method in enumerate(method_order):
                ypos = y_base[method_idx] + offset
                mean_row = aggregate[
                    aggregate["dataset_family"].eq(dataset)
                    & aggregate["method"].eq(method)
                    & aggregate["metric"].eq(metric)
                ]
                require_rows(mean_row, 1, f"{dataset} {method} {metric}")
                mean = float(mean_row.iloc[0]["mean"]) * scale
                ci = float(mean_row.iloc[0]["ci95"]) * scale
                raw_values = (
                    pd.to_numeric(
                        seed_rows[
                            seed_rows["dataset_family"].eq(dataset)
                            & seed_rows["method"].eq(method)
                        ][metric],
                        errors="raise",
                    ).to_numpy(float)
                    * scale
                )
                ax.scatter(
                    raw_values,
                    np.full(raw_values.shape, ypos),
                    marker=marker,
                    s=7,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.18,
                    zorder=1,
                )
                ax.errorbar(
                    mean,
                    ypos,
                    xerr=ci,
                    fmt="none",
                    ecolor=color,
                    elinewidth=0.7,
                    capsize=1.25,
                    alpha=0.75,
                    zorder=2,
                )
                ax.scatter(
                    [mean],
                    [ypos],
                    marker=marker,
                    s=24,
                    facecolor="white",
                    edgecolor=color,
                    linewidth=1.0,
                    zorder=3,
                )
        ax.axhline(5.5, color="white", linewidth=1.5)
        ax.axhline(2.5, color="white", linewidth=1.5)
        ax.set_title(
            title,
            loc="center",
            fontweight="bold",
            fontsize=8.0,
            linespacing=1.05,
            pad=7,
        )
        ax.set_xlabel(xlabel)
        ax.set_yticks(y_base)
        if panel_idx == 0:
            tick_text = ax.set_yticklabels([labels[method] for method in method_order])
            tick_text[0].set_fontweight("bold")
            ax.text(
                0.985,
                0.985,
                "local summary-only",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=6.5,
                color=SUMMARY,
            )
            ax.text(
                0.985,
                0.465,
                "LLM summary-only",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=6.5,
                color=SUMMARY,
            )
            ax.text(
                0.985,
                0.055,
                "raw-row",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.5,
                color=RAW,
            )
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        clean_axis(ax, grid_axis="x")
        if metric == "exact_train_match_rate":
            ax.set_xscale("symlog", linthresh=0.001, linscale=0.7)
            ax.set_xlim(-0.00025, 6.0)
            ax.set_xticks([0.0, 0.001, 0.01, 0.1, 1.0, 5.0])
            ax.set_xticklabels(["0", ".001", ".01", ".1", "1", "5"])
        else:
            ax.set_xlim(0.47, 0.82)
            ax.set_xticks([0.5, 0.6, 0.7, 0.8])
            ax.text(
                0.505,
                0.015,
                "chance",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="bottom",
                fontsize=6.5,
                color=MUTED,
            )

    handles = [
        Line2D(
            [0],
            [0],
            color=DATASET_STYLE[dataset][0],
            marker=DATASET_STYLE[dataset][1],
            markerfacecolor="white",
            linewidth=0,
            markersize=5.2,
            label=dataset,
        )
        for dataset in DATASETS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.52, 1.005),
        columnspacing=1.3,
    )
    fig.subplots_adjust(left=0.255, right=0.995, top=0.81, bottom=0.13, wspace=0.13)
    save_figure(fig, output_dir, "supp_fig_03_empirical_privacy_diagnostics")


def build(
    tables_dir: Path,
    raw_model_path: Path,
    raw_privacy_path: Path,
    alert_overlap_path: Path,
    selection_summary_path: Path,
    output_dir: Path,
    data_dir: Path,
) -> None:
    configure_style()
    table3 = read_table(tables_dir, "table_03_summit_release_frontier.csv")
    table4 = read_table(tables_dir, "table_04_raw_oracle_tstr.csv")
    table5 = read_table(tables_dir, "table_05_exact_privacy_metrics.csv")
    table6 = read_table(tables_dir, "table_06_downstream_model_robustness.csv")
    raw_model = pd.read_csv(raw_model_path)
    raw_privacy = pd.read_csv(raw_privacy_path)
    alert_summary = pd.read_csv(alert_overlap_path)
    selection_summary = pd.read_csv(selection_summary_path)
    figure_governed_workflow(output_dir, data_dir)
    figure_minimum_release(
        table6,
        table4,
        table3,
        raw_model,
        selection_summary,
        output_dir,
        data_dir,
    )
    figure_intersection_cost_benefit(
        table3,
        output_dir,
        data_dir,
    )
    figure_compiler_evidence(raw_model, output_dir, data_dir)
    supplementary_operational_release_diagnostics(
        table3, raw_model, output_dir, data_dir
    )
    figure_access_benchmark(table4, table6, raw_model, output_dir, data_dir)
    figure_empirical_privacy(table5, raw_privacy, output_dir, data_dir)
    supplementary_alert_list_agreement(
        alert_summary,
        selection_summary,
        output_dir,
        data_dir,
    )
    remove_legacy_outputs(output_dir, data_dir)
    validate_figure_manifest(output_dir)
    validate_data_manifest(data_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build LAK 2027 manuscript figures from audited publication tables."
    )
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--raw-model", type=Path, default=DEFAULT_RAW_MODEL)
    parser.add_argument("--raw-privacy", type=Path, default=DEFAULT_RAW_PRIVACY)
    parser.add_argument("--alert-overlap", type=Path, default=DEFAULT_ALERT_OVERLAP)
    parser.add_argument(
        "--selection-summary", type=Path, default=DEFAULT_SELECTION_SUMMARY
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(
        args.tables_dir.resolve(),
        args.raw_model.resolve(),
        args.raw_privacy.resolve(),
        args.alert_overlap.resolve(),
        args.selection_summary.resolve(),
        args.output_dir.resolve(),
        args.data_dir.resolve(),
    )
    print(f"Wrote LAK 2027 figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
