from __future__ import annotations

import argparse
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
DEFAULT_RAW_MODEL = ROOT / "outputs" / "main" / "paper" / "supp_tables" / "raw_model_metrics.csv"
DEFAULT_RAW_PRIVACY = ROOT / "outputs" / "main" / "paper" / "supp_tables" / "raw_privacy_metrics.csv"
DEFAULT_OUTPUT = ROOT / "paper" / "lak2027" / "draft" / "figures"
DEFAULT_DATA = ROOT / "paper" / "lak2027" / "figure_data"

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
    "fig_02_minimum_release_frontier",
    "fig_03_numeric_evidence_attribution",
    "fig_04_same_card_generator_comparison",
    "fig_05_access_class_benchmark",
]
SUPPLEMENTARY_FIGURE_STEMS = [
    "supp_fig_01_operational_release_diagnostics",
    "supp_fig_02_empirical_privacy_diagnostics",
]
LEGACY_FIGURE_STEMS = [
    "fig_03_release_consequences",
    "fig_04_compiler_ablation",
    "fig_04_access_class_benchmark",
    "supp_fig_01_empirical_privacy_diagnostics",
    "supp_fig_02_same_card_generator_comparison",
    "supp_fig_03_empirical_privacy_diagnostics",
]
LEGACY_DATA_FILES = [
    "fig_01_release_ladder.csv",
    "fig_03_release_consequences.csv",
    "fig_04_compiler_ablation.csv",
    "fig_04b_numeric_evidence_attribution.csv",
    "fig_04_access_class_benchmark.csv",
    "supp_fig_01_empirical_privacy_diagnostics.csv",
    "supp_fig_02_same_card_generator_comparison.csv",
    "supp_fig_03_empirical_privacy_diagnostics.csv",
]
EXPECTED_DATA_FILES = [
    "fig_01_workflow_contract.csv",
    "fig_02_minimum_release_frontier.csv",
    "fig_02_s3_top10_recall_ratio.csv",
    "fig_03_numeric_evidence_attribution.csv",
    "fig_04_same_card_generator_comparison.csv",
    "fig_05_access_class_benchmark.csv",
    "supp_fig_01_operational_release_diagnostics.csv",
    "supp_fig_02_empirical_privacy_diagnostics.csv",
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
    fig.savefig(output_dir / f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.035)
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
            f"Figure-data manifest mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    empty = [str(data_dir / name) for name in expected if (data_dir / name).stat().st_size == 0]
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
    fig, ax = plt.subplots(figsize=(6.90, 2.45))
    ax.set_axis_off()

    ax.add_patch(
        Rectangle((0.015, 0.10), 0.34, 0.82, transform=ax.transAxes, facecolor=INSTITUTION, edgecolor="none")
    )
    ax.add_patch(
        Rectangle((0.39, 0.10), 0.595, 0.82, transform=ax.transAxes, facecolor=EXTERNAL, edgecolor="none")
    )
    ax.plot([0.372, 0.372], [0.10, 0.92], transform=ax.transAxes, color=INK, linewidth=1.0, linestyle=(0, (3, 3)))
    ax.text(0.035, 0.86, "INSTITUTION", transform=ax.transAxes, fontsize=8.3, fontweight="bold", color="#2E5C80")
    ax.text(0.41, 0.86, "EXTERNAL PROTOTYPING", transform=ax.transAxes, fontsize=8.3, fontweight="bold", color=SUMMARY)
    ax.text(0.372, 0.045, "governance boundary", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.3, color=MUTED)

    box(ax, (0.035, 0.57), 0.125, 0.17, "Historical\nlearner rows", "white", weight="bold")
    box(ax, (0.205, 0.57), 0.125, 0.17, "Card\npublisher", CARD, weight="bold")
    box(ax, (0.42, 0.57), 0.135, 0.17, "Versioned\nSummary Card", CARD, weight="bold")
    box(ax, (0.60, 0.57), 0.115, 0.17, "SUMMIT-LA\ncompiler", "white", edgecolor=SUMMARY, weight="bold")
    box(ax, (0.76, 0.57), 0.13, 0.17, "Synthetic\ntraining cohort", "white", edgecolor=SUMMARY, fontsize=7.7, weight="bold")
    box(ax, (0.885, 0.35), 0.085, 0.19, "LR\nMLP\nLightGBM", "white", edgecolor=SUMMARY, fontsize=7.4, weight="bold")

    arrow(ax, (0.16, 0.655), (0.205, 0.655))
    arrow(ax, (0.33, 0.655), (0.42, 0.655), color="#9A6A00")
    arrow(ax, (0.555, 0.655), (0.60, 0.655), color=SUMMARY)
    arrow(ax, (0.715, 0.655), (0.76, 0.655), color=SUMMARY)
    arrow(ax, (0.89, 0.63), (0.91, 0.54), color=SUMMARY)
    ax.text(0.372, 0.715, "aggregates only", transform=ax.transAxes, ha="center", fontsize=7.0, color="#815A00", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})

    box(ax, (0.055, 0.18), 0.255, 0.16, "Protected real holdout\nlearner-disjoint evaluation", "white", edgecolor="#2E5C80", fontsize=7.7, weight="bold")
    box(ax, (0.47, 0.15), 0.21, 0.14, "Aggregate results\nutility | ranking | group audit", "white", edgecolor="#2E5C80", fontsize=7.0)
    arrow(ax, (0.905, 0.445), (0.31, 0.28), color="#2E5C80")
    ax.text(0.64, 0.395, "candidate pipeline specification", transform=ax.transAxes, ha="center", va="bottom", fontsize=6.9, color="#2E5C80", bbox={"facecolor": EXTERNAL, "edgecolor": "none", "pad": 0.4})
    arrow(ax, (0.31, 0.215), (0.47, 0.215), color="#2E5C80", style="--")
    workflow_data = pd.DataFrame(
        {
            "stage": [
                "historical learner rows",
                "card publisher",
                "versioned Summary Card",
                "SUMMIT-LA compiler",
                "synthetic training cohort",
                "candidate pipeline",
                "protected real holdout",
                "aggregate evaluation",
            ],
            "zone": [
                "institution",
                "institution",
                "external",
                "external",
                "external",
                "external",
                "institution",
                "external",
            ],
            "crosses_boundary": [False, False, True, False, False, True, False, True],
            "boundary_payload": [
                "none",
                "aggregate summaries only",
                "versioned aggregate contract",
                "none",
                "none",
                "candidate pipeline specification",
                "none",
                "aggregate utility and audit results",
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


def figure_minimum_release(
    table6: pd.DataFrame,
    table4: pd.DataFrame,
    table3: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    data = filter_metric(table6, "auroc")
    data = data[
        data["method"].eq("summit")
        & data["summary_level"].isin(LEVELS)
        & data["downstream_model"].isin(MODELS)
    ].copy()
    require_rows(data, 36, "SUMMIT-LA release-tier AUROC")

    real = filter_metric(table4, "auroc")
    real = real[real["method"].eq("real")][["dataset_family", "mean", "ci95"]].copy()
    require_rows(real, 3, "Real macro AUROC")

    export = data.merge(real.rename(columns={"mean": "real_macro", "ci95": "real_ci95"}), on="dataset_family", how="left")
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "fig_02_minimum_release_frontier.csv", index=False)

    recall = table3[
        table3["dataset_family"].isin(DATASETS)
        & table3["summary_level"].eq("S3")
        & table3["metric"].eq("top10_recall_ratio")
    ].copy()
    require_rows(recall, 3, "S3 top-decile recall relative to Real")
    for column in ("mean", "ci95", "n"):
        recall[column] = pd.to_numeric(recall[column], errors="raise")
    recall = recall.set_index("dataset_family").loc[DATASETS].reset_index()
    recall.to_csv(data_dir / "fig_02_s3_top10_recall_ratio.csv", index=False)

    fig = plt.figure(figsize=(6.90, 3.65))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[3.0, 0.9],
        left=0.08,
        right=0.995,
        top=0.82,
        bottom=0.12,
        hspace=0.62,
        wspace=0.10,
    )
    axes: list[plt.Axes] = []
    for index in range(3):
        axes.append(
            fig.add_subplot(
                grid[0, index],
                sharey=axes[0] if axes else None,
            )
        )
    x = np.arange(4, dtype=float)
    for index, (ax, dataset) in enumerate(zip(axes, DATASETS)):
        panel_label(ax, chr(ord("A") + index))
        ax.axvspan(1.72, 2.28, color=LEVEL_COLORS["S3"], alpha=0.10, linewidth=0)
        ax.axhline(0.5, color=MUTED, linestyle=(0, (2, 2)), linewidth=0.8)
        real_row = real[real["dataset_family"].eq(dataset)].iloc[0]
        ax.axhspan(
            real_row["mean"] - real_row["ci95"],
            real_row["mean"] + real_row["ci95"],
            color=RAW,
            alpha=0.10,
            linewidth=0,
        )
        ax.axhline(real_row["mean"], color=RAW, linestyle=(0, (4, 2)), linewidth=1.0)

        dataset_rows = data[data["dataset_family"].eq(dataset)]
        for model in MODELS:
            color, marker, label = MODEL_STYLE[model]
            model_rows = dataset_rows[dataset_rows["downstream_model"].eq(model)].set_index("summary_level").loc[LEVELS]
            means = model_rows["mean"].to_numpy(float)
            cis = model_rows["ci95"].to_numpy(float)
            ax.plot(x, means, color=color, marker=marker, markersize=4.5, linewidth=1.45, label=label, zorder=3)
            ax.errorbar(x, means, yerr=cis, fmt="none", ecolor=color, elinewidth=0.65, capsize=1.4, alpha=0.50, zorder=2)

        macro = (
            dataset_rows.groupby("summary_level", observed=True)["mean"]
            .mean()
            .reindex(LEVELS)
            .to_numpy(float)
        )
        ax.scatter(x, macro, marker="D", s=22, facecolor="white", edgecolor=INK, linewidth=0.9, zorder=5)
        ax.set_title(dataset, loc="left", fontweight="bold", pad=5)
        ax.set_xticks(x, ["S1", "S2", "S3", "S4"])
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(0.42, 0.86)
        clean_axis(ax)
        if index == 0:
            ax.set_ylabel("Train-synthetic / test-real AUROC")
            ax.text(0.01, 0.515, "chance", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=6.9, va="bottom")
        else:
            ax.tick_params(axis="y", labelleft=False)
        if index == 0:
            ax.text(2.0, 0.845, "minimum\nrobust tier", ha="center", va="top", fontsize=6.8, color=LEVEL_COLORS["S3"], fontweight="bold")
            ax.text(3.0, 0.435, "audit\nextension", ha="center", va="bottom", fontsize=6.6, color=LEVEL_COLORS["S4"])
        ax.text(3.22, real_row["mean"], "Real", ha="right", va="bottom", fontsize=6.8, color=RAW)

    recall_ax = fig.add_subplot(grid[1, :])
    panel_label(recall_ax, "D", x=-0.033, y=1.10)
    recall_ax.axhline(1.0, color=RAW, linestyle=(0, (4, 2)), linewidth=0.9)
    recall_x = np.arange(len(DATASETS), dtype=float)
    for x_value, (_, row) in zip(recall_x, recall.iterrows()):
        dataset = str(row["dataset_family"])
        color, marker = DATASET_STYLE[dataset]
        mean = float(row["mean"])
        ci95 = float(row["ci95"])
        recall_ax.errorbar(
            x_value,
            mean,
            yerr=ci95,
            fmt=marker,
            markersize=4.6,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.45,
            ecolor=color,
            elinewidth=0.75,
            capsize=1.5,
            zorder=3,
        )
        recall_ax.text(
            x_value + 0.11,
            mean,
            f"{mean:.3f}".lstrip("0"),
            ha="left",
            va="center",
            fontsize=6.7,
            color=color,
        )
    recall_ax.set_title("S3 top-decile recall relative to Real training", loc="left", fontweight="bold", pad=4)
    recall_ax.set_xlim(-0.35, 2.35)
    recall_ax.set_ylim(0.80, 1.02)
    recall_ax.set_yticks([0.85, 0.90, 0.95, 1.00])
    recall_ax.set_xticks(recall_x, DATASETS)
    recall_ax.set_ylabel("Recall / Real")
    recall_ax.text(2.32, 1.0, "Real", ha="right", va="bottom", fontsize=6.6, color=RAW)
    clean_axis(recall_ax)

    handles = [
        Line2D([0], [0], color=MODEL_STYLE[m][0], marker=MODEL_STYLE[m][1], linewidth=1.4, markersize=4.5, label=MODEL_STYLE[m][2])
        for m in MODELS
    ]
    handles.append(Line2D([0], [0], color=INK, marker="D", markerfacecolor="white", linewidth=0, markersize=4.5, label="model mean"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995), columnspacing=1.2, handlelength=1.7)
    axes[1].set_xlabel("Nested Summary Card release tier", labelpad=3)
    save_figure(fig, output_dir, "fig_02_minimum_release_frontier")


def supplementary_operational_release_diagnostics(
    table3: pd.DataFrame,
    output_dir: Path,
    data_dir: Path,
) -> None:
    metric_specs = [
        ("Top-decile recall / Real", "top10_recall_ratio", 1.0, "higher is better", (0.38, 1.08)),
        ("Group-risk rank Spearman", "risk_spearman", 1.0, "higher is better", (-0.32, 1.08)),
        ("FNR-gap error vs Real", "fnr_gap_error", 0.0, "lower is better", (-0.015, 0.36)),
        ("Rare-profile exposure (log scale)", "rare_combination_exposure_rate", 0.0, "lower is better", (0.0045, 0.45)),
    ]
    metrics = [spec[1] for spec in metric_specs]
    plot_data = table3[
        table3["dataset_family"].isin(DATASETS)
        & table3["summary_level"].isin(LEVELS)
        & table3["metric"].isin(metrics)
    ].copy()
    require_rows(plot_data, 48, "S1--S4 operational and diagnostic release profile")
    for column in ("mean", "ci95", "n"):
        plot_data[column] = pd.to_numeric(plot_data[column], errors="raise")
    plot_data = plot_data.sort_values(["metric", "dataset_family", "summary_level"])
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_data.to_csv(data_dir / "supp_fig_01_operational_release_diagnostics.csv", index=False)

    x = np.arange(len(LEVELS), dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(6.90, 4.10), sharex=True)
    for idx, (ax, (title, metric, reference, direction, ylim)) in enumerate(zip(axes.flat, metric_specs)):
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
            rows = subset[subset["dataset_family"].eq(dataset)].set_index("summary_level").loc[LEVELS]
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
        ax.text(0.99, 0.04, direction, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.7, color=MUTED)
        clean_axis(ax)
        if idx >= 2:
            tick_labels = ax.get_xticklabels()
            tick_labels[2].set_color(LEVEL_COLORS["S3"])
            tick_labels[2].set_fontweight("bold")
            tick_labels[3].set_color(LEVEL_COLORS["S4"])
            tick_labels[3].set_fontweight("bold")
        if idx == 0:
            ax.text(3.15, reference, "Real", ha="right", va="bottom", fontsize=6.6, color=MUTED)
        elif idx == 1:
            ax.text(3.15, reference, "perfect rank", ha="right", va="bottom", fontsize=6.6, color=MUTED)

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
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.50, 1.005), columnspacing=1.35)
    fig.text(0.50, 0.015, "Nested Summary Card release tier", ha="center", va="bottom", fontsize=8.8)
    fig.text(0.735, 0.965, "S3  minimum robust tier", ha="center", va="top", fontsize=6.9, color=LEVEL_COLORS["S3"], fontweight="bold")
    fig.text(0.892, 0.965, "S4  audit extension", ha="center", va="top", fontsize=6.9, color=LEVEL_COLORS["S4"], fontweight="bold")
    fig.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.105, hspace=0.31, wspace=0.19)
    save_figure(fig, output_dir, "supp_fig_01_operational_release_diagnostics")


def s3_macro_from_seed_rows(raw_model: pd.DataFrame) -> pd.DataFrame:
    rows = raw_model[
        raw_model["run"].astype(str).str.contains("summary_grid", regex=False)
        & raw_model["method"].eq("summit")
        & raw_model["summary_level"].eq("S3")
        & raw_model["downstream_model"].isin(MODELS)
        & raw_model["evaluation_status"].eq("ok")
    ].copy()
    rows = rows.drop_duplicates(["dataset_family", "seed", "downstream_model"], keep="first")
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
    return stats[["dataset_family", "method", "method_label", "access", "summary_level", "metric", "mean", "ci95", "n"]]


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
        per_model["method"].isin([method for method in method_order if method != "summit_s3"])
        & per_model["downstream_model"].isin(MODELS)
        & (
            (per_model["method"].isin(["summit", "llm_chatgpt", "llm_deepseek", "llm_grok"]) & per_model["summary_level"].eq("S4"))
            | (per_model["method"].isin(["real", "ctgan", "tvae", "tabddpm"]) & per_model["summary_level"].eq("RAW"))
        )
    ].copy()
    per_model = pd.concat([per_model, s3_per_model], ignore_index=True)
    require_rows(per_model, 81, "access-class per-model AUROC")
    model_range = per_model.groupby(["dataset_family", "method"], as_index=False)["mean"].agg(model_min="min", model_max="max")
    export = macro.merge(model_range, on=["dataset_family", "method"], how="left")
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "fig_05_access_class_benchmark.csv", index=False)

    labels = {
        "summit_s3": "SUMMIT-LA (S3)",
        "summit": "SUMMIT-LA (S4)",
        "llm_chatgpt": "ChatGPT",
        "llm_deepseek": "DeepSeek",
        "llm_grok": "Grok",
        "real": "Real training",
        "ctgan": "CTGAN",
        "tvae": "TVAE",
        "tabddpm": "TabDDPM",
    }
    y_positions = np.arange(len(method_order))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(6.90, 3.40), sharey=True)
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
            ax.plot([row["model_min"], row["model_max"]], [ypos, ypos], color=color, alpha=0.34, linewidth=4.0, solid_capstyle="round", zorder=1)
            ax.errorbar(row["mean"], ypos, xerr=row["ci95"], fmt="none", ecolor=color, elinewidth=0.85, capsize=1.7, zorder=2)
            ax.scatter([row["mean"]], [ypos], marker=marker, s=size, facecolor=face, edgecolor=color, linewidth=1.1, zorder=3)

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
        else:
            ax.tick_params(axis="y", labelleft=False, length=0)
        clean_axis(ax, grid_axis="x")
        ax.axhline(3.5, color="white", linewidth=1.3)

    fig.text(0.5, 0.955, "Band = LR/MLP/LightGBM range   |   whisker = nominal 95% interval over three splits", ha="center", va="top", fontsize=7.2, color=MUTED)
    fig.subplots_adjust(left=0.23, right=0.995, top=0.86, bottom=0.16, wspace=0.10)
    save_figure(fig, output_dir, "fig_05_access_class_benchmark")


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

    summary_grid = raw_model["run"].astype(str).str.contains(
        "summary_grid", regex=False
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
    per_seed_macro = (
        rows.groupby(
            ["dataset_family", "method", "_replicate_seed"], as_index=False
        )["auroc"]
        .mean()
    )
    macro = (
        per_seed_macro.groupby(["dataset_family", "method"])["auroc"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    macro["ci95"] = 1.96 * macro["std"] / np.sqrt(macro["n"])
    macro["downstream_model"] = "macro"
    export = pd.concat(
        [
            by_model[["dataset_family", "method", "downstream_model", "mean", "ci95", "n"]],
            macro[["dataset_family", "method", "downstream_model", "mean", "ci95", "n"]],
        ],
        ignore_index=True,
    )
    export["method_label"] = export["method"].map(labels)
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "fig_04_same_card_generator_comparison.csv", index=False)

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
        ("UCI", seed, "summit", model)
        for seed in (0, 1, 2)
        for model in MODELS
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
    numeric_off = attribution[
        attribution["method"].eq("summit_numeric_ablation")
    ][pair_keys + ["auroc"]].rename(columns={"auroc": "numeric_off_auroc"})
    full = attribution[attribution["method"].eq("summit")][
        pair_keys + ["auroc"]
    ].rename(columns={"auroc": "full_auroc"})
    paired = numeric_off.merge(full, on=pair_keys, how="inner", validate="one_to_one")
    require_rows(paired, 18, "paired S3 numeric-attribution rows")
    paired["paired_delta"] = paired["full_auroc"] - paired["numeric_off_auroc"]

    macro_pairs = paired.groupby(
        ["dataset_family", "_replicate_seed"], as_index=False
    )[["numeric_off_auroc", "full_auroc", "paired_delta"]].mean()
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
        raise ValueError("Every Figure 3 estimate must contain three paired replicates")
    root_n = np.sqrt(attribution_stats["n_pairs"])
    attribution_stats["numeric_off_ci95"] = (
        1.96 * attribution_stats["numeric_off_std"] / root_n
    )
    attribution_stats["full_ci95"] = (
        1.96 * attribution_stats["full_std"] / root_n
    )
    attribution_stats["paired_delta_ci95"] = (
        1.96 * attribution_stats["paired_delta_std"] / root_n
    )
    attribution_stats["paired_delta_lower"] = (
        attribution_stats["paired_delta_mean"]
        - attribution_stats["paired_delta_ci95"]
    )
    attribution_stats["paired_delta_upper"] = (
        attribution_stats["paired_delta_mean"]
        + attribution_stats["paired_delta_ci95"]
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
    dataset_rank = {
        dataset: index for index, dataset in enumerate(["OULAD", "MOOC"])
    }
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
        data_dir / "fig_03_numeric_evidence_attribution.csv", index=False
    )

    cmap = LinearSegmentedColormap.from_list(
        "lak_teal",
        ["#F3F5F6", "#D5E7E4", "#77B7AF", "#116E67"],
    )
    supp_fig = plt.figure(figsize=(6.90, 2.75))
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
        ax.set_xticks(np.arange(len(MODELS)), [MODEL_STYLE[model][2] for model in MODELS])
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
    colorbar = supp_fig.colorbar(image_handle, cax=colorbar_ax, orientation="horizontal")
    colorbar.set_ticks([0.5, 0.6, 0.7, 0.8])
    colorbar.ax.tick_params(labelsize=6.8, length=2, pad=1)
    colorbar.set_label("AUROC", fontsize=7.1, labelpad=1)
    supp_fig.text(
        0.012,
        0.975,
        "Same-card generator comparison",
        ha="left",
        va="top",
        fontsize=9.5,
        fontweight="bold",
    )
    supp_fig.text(
        0.012,
        0.905,
        "Fixed S4 Summary Card -- generator varies",
        ha="left",
        va="top",
        fontsize=7.4,
        color=MUTED,
    )

    save_figure(
        supp_fig,
        output_dir,
        "fig_04_same_card_generator_comparison",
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
        ax.axvspan(
            2.55, 3.45, color=LEVEL_COLORS["S3"], alpha=0.075, linewidth=0
        )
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
    save_figure(fig, output_dir, "fig_03_numeric_evidence_attribution")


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
            | (table5["method"].isin(method_order[9:]) & table5["summary_level"].eq("RAW"))
        )
    ].copy()
    require_rows(aggregate, 108, "complete empirical privacy panel")
    for column in ("mean", "ci95", "n"):
        aggregate[column] = pd.to_numeric(aggregate[column], errors="raise")

    seed_rows = raw_privacy[
        raw_privacy["dataset_family"].isin(DATASETS)
        & raw_privacy["method"].isin(method_order)
        & (
            (raw_privacy["method"].isin(method_order[:9]) & raw_privacy["summary_level"].eq("S4"))
            | (raw_privacy["method"].isin(method_order[9:]) & raw_privacy["summary_level"].eq("RAW"))
        )
    ].copy()
    seed_rows = seed_rows.drop_duplicates(["dataset_family", "seed", "method"], keep="first")
    require_rows(seed_rows, 108, "privacy seed rows")
    export = aggregate.copy()
    export["method_label"] = export["method"].map(labels)
    data_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(data_dir / "supp_fig_02_empirical_privacy_diagnostics.csv", index=False)

    panel_specs = [
        ("Exact train-row match", "exact_train_match_rate", 100.0, "Synthetic rows matching train (%)"),
        ("DCR membership attack", "mia_dcr_auc", 1.0, "Attack AUROC"),
        ("White-box membership attack", "whitebox_mia_auc", 1.0, "Attack AUROC"),
    ]
    y_base = np.arange(len(method_order))[::-1].astype(float)
    dataset_offsets = {"UCI": 0.17, "OULAD": 0.0, "MOOC": -0.17}
    fig, axes = plt.subplots(1, 3, figsize=(6.90, 4.55), sharey=True)
    for panel_idx, (ax, (title, metric, scale, xlabel)) in enumerate(zip(axes, panel_specs)):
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
                raw_values = pd.to_numeric(
                    seed_rows[
                        seed_rows["dataset_family"].eq(dataset)
                        & seed_rows["method"].eq(method)
                    ][metric],
                    errors="raise",
                ).to_numpy(float) * scale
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
        ax.set_title(title, loc="left", fontweight="bold", pad=5)
        ax.set_xlabel(xlabel)
        ax.set_yticks(y_base)
        if panel_idx == 0:
            tick_text = ax.set_yticklabels([labels[method] for method in method_order])
            tick_text[0].set_fontweight("bold")
            ax.text(0.985, 0.985, "local summary-only", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=SUMMARY)
            ax.text(0.985, 0.465, "LLM summary-only", transform=ax.transAxes, ha="right", va="center", fontsize=6.5, color=SUMMARY)
            ax.text(0.985, 0.055, "raw-row", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=RAW)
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
            ax.text(0.505, 0.015, "chance", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=6.5, color=MUTED)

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
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.52, 1.005), columnspacing=1.3)
    fig.subplots_adjust(left=0.255, right=0.995, top=0.89, bottom=0.13, wspace=0.13)
    save_figure(fig, output_dir, "supp_fig_02_empirical_privacy_diagnostics")


def build(
    tables_dir: Path,
    raw_model_path: Path,
    raw_privacy_path: Path,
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
    figure_governed_workflow(output_dir, data_dir)
    figure_minimum_release(table6, table4, table3, output_dir, data_dir)
    supplementary_operational_release_diagnostics(table3, output_dir, data_dir)
    figure_compiler_evidence(raw_model, output_dir, data_dir)
    figure_access_benchmark(table4, table6, raw_model, output_dir, data_dir)
    figure_empirical_privacy(table5, raw_privacy, output_dir, data_dir)
    remove_legacy_outputs(output_dir, data_dir)
    validate_figure_manifest(output_dir)
    validate_data_manifest(data_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build LAK 2027 manuscript figures from audited publication tables.")
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--raw-model", type=Path, default=DEFAULT_RAW_MODEL)
    parser.add_argument("--raw-privacy", type=Path, default=DEFAULT_RAW_PRIVACY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build(
        args.tables_dir.resolve(),
        args.raw_model.resolve(),
        args.raw_privacy.resolve(),
        args.output_dir.resolve(),
        args.data_dir.resolve(),
    )
    print(f"Wrote LAK 2027 figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
