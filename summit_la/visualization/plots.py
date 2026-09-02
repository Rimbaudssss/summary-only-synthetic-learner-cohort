from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from summit_la.methods import RAW_GENERATOR_METHODS


def _save(fig, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_problem_setting(out_dir: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    boxes = [
        (0.05, 0.55, "Institution\nraw learner records\n(not released)"),
        (0.33, 0.55, "Aggregate\nSummary Card"),
        (0.60, 0.55, "SUMMIT-LA\nsummary-only generator"),
        (0.83, 0.55, "Synthetic\nlearner cohort"),
        (0.60, 0.18, "LA use cases\nearly warning\nfairness audit\ndashboard simulation"),
    ]
    for x, y, txt in boxes:
        ax.text(x, y, txt, ha="center", va="center", fontsize=11, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="black"))
    arrows = [((0.18, 0.55), (0.27, 0.55)), ((0.45, 0.55), (0.52, 0.55)), ((0.70, 0.55), (0.77, 0.55)), ((0.83, 0.47), (0.66, 0.25))]
    for xy1, xy2 in arrows:
        ax.annotate("", xy=xy2, xytext=xy1, arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(0.32, 0.73, "release", ha="center", fontsize=9)
    ax.text(0.25, 0.28, "In the simulation study, raw rows are used only for evaluation\nand for raw-access oracle references.", fontsize=10, ha="left")
    _save(fig, Path(out_dir) / "fig_01_problem_setting.png")


def fig_summary_levels(out_dir: str | Path) -> None:
    levels = ["S1", "S2", "S3", "S4"]
    labels = [
        "one-way\nmarginals",
        "+ group ×\noutcome",
        "+ conditional\nnumeric moments",
        "+ selected\nintersections",
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.axis("off")
    xs = np.linspace(0.12, 0.88, len(levels))
    for i, (x, lvl, lab) in enumerate(zip(xs, levels, labels)):
        ax.text(x, 0.62, lvl, ha="center", va="center", fontsize=16, bbox=dict(boxstyle="circle,pad=0.5", fc="white", ec="black"))
        ax.text(x, 0.35, lab, ha="center", va="center", fontsize=11)
        if i < len(levels) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.08, 0.62), xytext=(x + 0.08, 0.62), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(0.5, 0.12, "More analytic structure  →  higher disclosure/governance burden", ha="center", fontsize=11)
    _save(fig, Path(out_dir) / "fig_02_summary_levels.png")


def fig_summary_fidelity_heatmap(summary_fidelity: pd.DataFrame, out_dir: str | Path) -> None:
    if summary_fidelity.empty:
        return
    df = summary_fidelity.copy()
    if "method" not in df or "table" not in df:
        return
    pivot = df.pivot_table(index="table", columns="method", values="normalized_l1", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(pivot.columns)), max(5, 0.25 * len(pivot.index))))
    im = ax.imshow(pivot.fillna(0).values, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Summary fidelity: normalized L1 error")
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(fig, Path(out_dir) / "fig_03_summary_fidelity_heatmap.png")


def fig_tstr_across_weeks(model_metrics: pd.DataFrame, out_dir: str | Path, metric: str = "top10_recall") -> None:
    if model_metrics.empty or metric not in model_metrics:
        return
    df = model_metrics.copy()
    if "week" not in df:
        df["week"] = df.get("dataset_instance", "all")
    fig, ax = plt.subplots(figsize=(9, 5))
    for (method, level), g in df.groupby(["method", "summary_level"], dropna=False):
        if method in RAW_GENERATOR_METHODS:
            continue
        agg = g.groupby("week", dropna=False)[metric].mean().reset_index()
        ax.plot(agg["week"].astype(str), agg[metric], marker="o", label=f"{method}-{level}")
    ax.set_xlabel("Prediction week / dataset instance")
    ax.set_ylabel(metric)
    ax.set_title(f"Prototype-to-real utility across weeks ({metric})")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, Path(out_dir) / "fig_04_tstr_across_weeks.png")


def fig_fairness_scatter(fairness_metrics: pd.DataFrame, out_dir: str | Path) -> None:
    if fairness_metrics.empty or "fnr_gap" not in fairness_metrics:
        return
    df = fairness_metrics.copy()
    if "fnr_gap_error" not in df:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for (method, level), g in df.groupby(["method", "summary_level"], dropna=False):
        if method == "real":
            continue
        ax.scatter(g["fnr_gap"], g["fnr_gap_error"], label=f"{method}-{level}", alpha=0.7)
    ax.set_xlabel("Synthetic-trained model FNR gap")
    ax.set_ylabel("Absolute FNR-gap error vs real-data model")
    ax.set_title("Fairness insight fidelity")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, Path(out_dir) / "fig_05_fairness_scatter.png")


def fig_utility_risk_frontier(model_metrics: pd.DataFrame, disclosure_metrics: pd.DataFrame, out_dir: str | Path) -> None:
    if model_metrics.empty or disclosure_metrics.empty:
        return
    util = model_metrics.groupby(["dataset_instance", "seed", "method", "summary_level"], dropna=False)["top10_recall"].mean().reset_index()
    risk = disclosure_metrics.groupby(["dataset_instance", "seed", "method", "summary_level"], dropna=False)["rare_combination_exposure_rate"].mean().reset_index()
    df = util.merge(risk, on=["dataset_instance", "seed", "method", "summary_level"], how="inner")
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for (method, level), g in df.groupby(["method", "summary_level"], dropna=False):
        ax.scatter(g["rare_combination_exposure_rate"], g["top10_recall"], label=f"{method}-{level}", alpha=0.75)
    ax.set_xlabel("Rare-combination exposure rate")
    ax.set_ylabel("Top-10% recall")
    ax.set_title("Utility-risk frontier")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, Path(out_dir) / "fig_06_utility_risk_frontier.png")


def fig_high_risk_group_ranking(dashboard_metrics: pd.DataFrame, out_dir: str | Path) -> None:
    if dashboard_metrics.empty or "risk_spearman" not in dashboard_metrics:
        return
    df = dashboard_metrics.copy()
    agg = df.groupby(["method", "summary_level"], dropna=False)["risk_spearman"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{m}\n{s}" for m, s in agg.index]
    ax.bar(np.arange(len(agg)), agg.values)
    ax.set_xticks(np.arange(len(agg)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylim(-1.0, 1.0)
    ax.set_ylabel("Mean Spearman correlation")
    ax.set_title("High-risk group ranking fidelity")
    _save(fig, Path(out_dir) / "fig_07_high_risk_group_ranking.png")


def fig_disclosure_impact(disclosure_metrics: pd.DataFrame, out_dir: str | Path) -> None:
    if disclosure_metrics.empty:
        return
    df = disclosure_metrics.copy()
    agg = df.groupby(["summary_level", "method"], dropna=False)[["mean_suppression_rate", "rare_combination_exposure_rate"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    for method, g in agg.groupby("method"):
        ax.plot(g["summary_level"].astype(str), g["rare_combination_exposure_rate"], marker="o", label=method)
    ax.set_xlabel("Summary level")
    ax.set_ylabel("Rare-combination exposure rate")
    ax.set_title("Disclosure impact across summary levels")
    ax.legend(fontsize=8)
    _save(fig, Path(out_dir) / "fig_08_disclosure_impact.png")


def fig_dashboard_example(dashboard_metrics: pd.DataFrame, out_dir: str | Path) -> None:
    if dashboard_metrics.empty or "risk_mae" not in dashboard_metrics:
        return
    df = dashboard_metrics.copy()
    agg = df.groupby(["method", "summary_level"], dropna=False)["risk_mae"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [f"{m}\n{s}" for m, s in agg.index]
    ax.bar(np.arange(len(agg)), agg.values)
    ax.set_xticks(np.arange(len(agg)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Group risk-rate MAE")
    ax.set_title("Dashboard-level group risk fidelity")
    _save(fig, Path(out_dir) / "fig_09_dashboard_example.png")


def make_all_figures(tables_dir: str | Path, figures_dir: str | Path) -> None:
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_problem_setting(figures_dir)
    fig_summary_levels(figures_dir)

    def read(name: str) -> pd.DataFrame:
        path = tables_dir / name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    summary_f = read("summary_fidelity.csv")
    model_m = read("model_metrics.csv")
    fairness_m = read("fairness_metrics.csv")
    disclosure_m = read("disclosure_metrics.csv")
    dashboard_m = read("dashboard_metrics.csv")
    fig_summary_fidelity_heatmap(summary_f, figures_dir)
    fig_tstr_across_weeks(model_m, figures_dir)
    fig_fairness_scatter(fairness_m, figures_dir)
    fig_utility_risk_frontier(model_m, disclosure_m, figures_dir)
    fig_high_risk_group_ranking(dashboard_m, figures_dir)
    fig_disclosure_impact(disclosure_m, figures_dir)
    fig_dashboard_example(dashboard_m, figures_dir)
