"""Build the revised RQ3 decision figures and table from retained experiment data.

No model fitting is performed.  Replicate summaries use sample SD, and paired
recall ratios are formed within the same model and real holdout before averaging.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/figure_data"
RAW = ROOT / "outputs/main/reports/supp_tables"
DATASETS = ["UCI", "OULAD", "MOOC"]
LEVELS = ["S1", "S2", "S3", "S4"]
MODELS = ["logistic", "mlp", "lightgbm"]
COLORS = {"S1": "#8C969F", "S2": "#3B78A8", "S3": "#16857A", "S4": "#8C6BB1"}
INK = "#263238"
MUTED = "#697680"
GRID = "#E5E9EC"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2, "legend.fontsize": 7.2,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#ADB6BD", "axes.linewidth": .6,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 350,
    })


def validate_grid(frame: pd.DataFrame, metrics: list[str], capacities: bool = False) -> None:
    columns = ["dataset", "summary_level", "metric"]
    expected = {(d, s, m) for d in DATASETS for s in LEVELS for m in metrics}
    if capacities:
        columns.append("review_capacity")
        expected = {(*row, q) for row in expected for q in (.1, .2)}
    actual = set(frame[columns].itertuples(index=False, name=None))
    if actual != expected or frame.duplicated(columns).any():
        raise ValueError(f"Incomplete or duplicated grid for {metrics}")
    if not (frame["n_replicates"] == 3).all():
        raise ValueError("Every cell must contain three learner-disjoint replicates")
    if not np.isfinite(frame[["mean", "sd"]]).all().all() or (frame.sd < 0).any():
        raise ValueError("Non-finite mean or invalid sample SD")


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.55)
    ax.tick_params(length=2.5, width=.55)
    ax.set_xticks(np.arange(4), LEVELS)
    ax.set_xlim(-.30, 3.30)


def panel(ax: plt.Axes, letter: str, dataset: str | None = None) -> None:
    ax.text(-.12, 1.02, letter, transform=ax.transAxes,
            fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    if dataset is not None:
        ax.set_title(dataset, fontweight="bold", pad=8)


def tier_series(ax: plt.Axes, rows: pd.DataFrame, *, offset: float = 0,
                marker: str = "o", linestyle: str = "-", fill: bool = True) -> None:
    rows = rows.set_index("summary_level").loc[LEVELS]
    x = np.arange(4) + offset
    ax.plot(x, rows["mean"], color=MUTED, linestyle=linestyle, linewidth=.9, zorder=2)
    for i, level in enumerate(LEVELS):
        row = rows.loc[level]
        ax.errorbar(x[i], row["mean"], yerr=row["sd"], fmt=marker,
                    color=COLORS[level], markerfacecolor=COLORS[level] if fill else "white",
                    markeredgewidth=.9, markersize=4.6, elinewidth=.8,
                    capsize=2.0, capthick=.7, zorder=3)


def save_figure(fig: plt.Figure, output: Path, name: str, caption: str) -> None:
    destination = output / "figures"
    label = {"fig_04_development_decisions": "fig:rq3-development-decisions",
             "supp_fig_04_group_diagnostics": "fig:rq3-group-diagnostics"}[name]
    for suffix in ("pdf", "png"):
        fig.savefig(destination / f"{name}.{suffix}", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)
    (destination / f"{name}.txt").write_text(caption + "\n", encoding="utf-8")
    (destination / f"{name}.tex").write_text(
        "\\begin{figure}[!htbp]\n\\centering\n"
        + f"\\includegraphics[width=\\linewidth]{{figures/{name}.pdf}}\n"
        + "\\caption{" + caption + "}\n"
        + f"\\label{{{label}}}\n"
        + "\\end{figure}\n", encoding="utf-8")


def build_decision_figure(output: Path) -> None:
    regret = pd.read_csv(SOURCE / "fig_02c_pipeline_selection_regret.csv")
    overlap = pd.read_csv(SOURCE / "supp_fig_03_alert_list_agreement.csv")
    validate_grid(regret, ["selection_regret"])
    validate_grid(overlap, ["equal_size_overlap"], capacities=True)
    regret["source_file"] = "results/figure_data/fig_02c_pipeline_selection_regret.csv"
    overlap["source_file"] = "results/figure_data/supp_fig_03_alert_list_agreement.csv"
    retained_columns = ["dataset", "summary_level", "metric", "mean", "sd",
                        "minimum", "maximum", "n_replicates", "review_capacity",
                        "chance_overlap_exact", "source_file"]
    combined = pd.concat([regret, overlap], ignore_index=True)
    combined[retained_columns].to_csv(output / "data/fig_04_development_decisions.csv", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.65))
    for col, dataset in enumerate(DATASETS):
        top, bottom = axes[:, col]
        tier_series(top, regret[regret.dataset.eq(dataset)])
        top.axhline(0, color=MUTED, linewidth=.7, linestyle=(0, (2, 2)), zorder=1)
        top.set_ylim(-.008, .103)
        top.set_yticks([0, .025, .050, .075, .100], ["0", ".025", ".050", ".075", ".100"])
        panel(top, chr(65 + col), dataset)
        for capacity, offset, marker, style, fill in ((.1, -.05, "o", "-", True),
                                                     (.2, .05, "s", "--", False)):
            rows = overlap[overlap.dataset.eq(dataset) & overlap.review_capacity.eq(capacity)]
            tier_series(bottom, rows, offset=offset, marker=marker, linestyle=style, fill=fill)
            chance = rows.chance_overlap_exact.unique()
            if len(chance) != 1:
                raise ValueError("Chance baseline changed with Summary Card profile")
            bottom.axhline(chance[0], color="#B3BCC3", linestyle=(0, (1, 2)), linewidth=.7)
        bottom.set_ylim(0, 1.02)
        bottom.set_yticks([0, .2, .4, .6, .8, 1.0])
        panel(bottom, chr(68 + col))
        bottom.set_xlabel("Summary Card profile")
        for ax in (top, bottom):
            clean_axis(ax)
    axes[0, 0].set_ylabel("Selection regret (AUROC) ↓")
    axes[1, 0].set_ylabel("Overlap with Real-trained queue ↑")
    legend = [Line2D([0], [0], color=MUTED, marker="o", linewidth=.9,
                     markersize=4.4, label="10% review capacity"),
              Line2D([0], [0], color=MUTED, marker="s", markerfacecolor="white",
                     linestyle="--", linewidth=.9, markersize=4.4, label="20% review capacity"),
              Line2D([0], [0], color="#B3BCC3", linestyle=(0, (1, 2)),
                     linewidth=.8, label="Random-queue overlap")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.52, .005),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.2)
    fig.subplots_adjust(left=.096, right=.995, top=.95, bottom=.16, hspace=.39, wspace=.28)
    caption = (
        "RQ3: model-selection cost and learner-prioritisation agreement for SUMMIT across S1--S4. "
        "(A--C) Selection regret is the real-holdout AUROC difference between the best of 12 "
        "candidate pipelines and the candidate selected by three-fold synthetic-only cross-validation; "
        "zero indicates no observed performance loss from this choice. "
        "(D--F) Queue overlap is $|A_{\\mathrm{syn}}\\cap A_{\\mathrm{Real}}|/k$ for equally sized "
        "top-$q$ lists on the same real holdout, where $k=\\lceil qn\\rceil$ and $n$ counts "
        "holdout learner-course records. "
        "Circles and squares use 10\\% and 20\\% review capacity; dotted lines show the exact "
        "random-queue expectation $k/n$. Queue scores are averaged across LR, MLP and LightGBM "
        "within each replicate. Points show means and whiskers one sample standard deviation "
        "over three learner-disjoint replicates."
    )
    save_figure(fig, output, "fig_04_development_decisions", caption)


def recall_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW / "raw_model_metrics.csv", low_memory=False)
    common = (raw.run.astype(str).str.contains("summary_grid", regex=False)
              & raw.dataset_family.isin(DATASETS) & raw.downstream_model.isin(MODELS)
              & raw.evaluation_status.eq("ok"))
    synthetic = raw[common & raw.method.eq("summit") & raw.summary_level.isin(LEVELS)].copy()
    real = raw[common & raw.method.eq("real") & raw.summary_level.eq("RAW")].copy()
    keys = ["dataset_family", "seed", "downstream_model"]
    syn_keys = [*keys, "summary_level"]
    synthetic = synthetic.drop_duplicates(syn_keys)
    real = real.drop_duplicates(keys)
    if len(synthetic) != 108 or len(real) != 27:
        raise ValueError("Expected 108 synthetic and 27 Real model/replicate rows")
    columns = ["top10_recall", "top20_recall", "test_group_fingerprint"]
    paired = synthetic.merge(real[[*keys, *columns]], on=keys, validate="many_to_one",
                             suffixes=("_synthetic", "_real"))
    if not paired.test_group_fingerprint_synthetic.equals(paired.test_group_fingerprint_real):
        raise ValueError("Recall ratio cohorts do not share the identical holdout")
    synthetic_rows = paired[syn_keys].copy()
    real_rows = real[keys].copy()
    real_rows["summary_level"] = "Real"
    for metric in ("top10_recall", "top20_recall"):
        if not paired[f"{metric}_real"].gt(0).all():
            raise ValueError("Cannot form recall ratio with a zero Real denominator")
        synthetic_rows[metric] = paired[f"{metric}_synthetic"]
        synthetic_rows[f"{metric}_ratio"] = paired[f"{metric}_synthetic"] / paired[f"{metric}_real"]
        real_rows[metric] = real[metric]
        real_rows[f"{metric}_ratio"] = 1.
    metrics = ["top10_recall", "top20_recall", "top10_recall_ratio", "top20_recall_ratio"]
    by_seed = (pd.concat([synthetic_rows, real_rows], ignore_index=True)
               .groupby(["dataset_family", "summary_level", "seed"], as_index=False)[metrics].mean()
               .rename(columns={"dataset_family": "dataset"}))
    if len(by_seed) != 45:
        raise ValueError("Expected 45 three-model macro replicate rows")
    long = by_seed.melt(id_vars=["dataset", "summary_level", "seed"], value_vars=metrics,
                        var_name="metric", value_name="value")
    summary = long.groupby(["dataset", "summary_level", "metric"], as_index=False).agg(
        mean=("value", "mean"), sd=("value", "std"), n_replicates=("value", "count"),
        minimum=("value", "min"), maximum=("value", "max"))
    published = pd.read_csv(SOURCE / "supp_fig_05_capacity_prioritization.csv")
    check = summary.merge(published, left_on=["dataset", "summary_level", "metric"],
                          right_on=["dataset_family", "summary_level", "metric"],
                          validate="one_to_one", suffixes=("_new", "_published"))
    if len(check) != 24 or not np.allclose(check.mean_new, check.mean_published, atol=1e-12, rtol=0):
        raise ValueError("Recomputed paired recall ratios differ from published values")
    if not np.allclose(check.sd, check["std"], atol=1e-12, rtol=0):
        raise ValueError("Recomputed paired sample SD differs from published values")
    return summary, by_seed


def format_score(summary: pd.DataFrame, dataset: str, level: str, metric: str) -> str:
    row = summary[summary.dataset.eq(dataset) & summary.summary_level.eq(level) & summary.metric.eq(metric)].iloc[0]
    if level == "Real" and metric.endswith("ratio"):
        return "$1.000$"
    return f"${row['mean']:.3f} \\pm {row['sd']:.3f}$"


def build_recall_table(output: Path) -> None:
    summary, by_seed = recall_rows()
    summary.to_csv(output / "data/table_03_development_decisions.csv", index=False)
    by_seed.to_csv(output / "data/table_03_development_decisions_by_seed.csv", index=False)
    caption = (
        "RQ3: risk-case capture for SUMMIT and Real training at fixed review capacity. "
        "Recall@10\\% and Recall@20\\% are the "
        "fractions of positive-outcome learner-course records captured in the highest-scored 10\\% and 20\\% "
        "of the real holdout. Ratios divide synthetic-trained recall by Real-trained recall for "
        "the same model and holdout before averaging LR, MLP and LightGBM within each replicate. "
        "Entries are means $\\pm$ sample standard deviations over three learner-disjoint replicates; "
        "Real ratios equal one by definition. A ratio of one denotes equal risk-case capture, "
        "whereas agreement on prioritised records is evaluated separately in "
        "Figure~\\ref{fig:rq3-development-decisions}."
    )
    lines = ["\\begin{table}[!htbp]", "\\caption{" + caption + "}",
             "\\label{tab:rq3-prioritisation}", "\\centering", "\\small",
             "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.10}",
             "\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
             r"Dataset & Training & Recall@10\% & Recall@20\% & 10\% / Real & 20\% / Real \\",
             "\\midrule"]
    for dataset_index, dataset in enumerate(DATASETS):
        if dataset_index:
            lines.append("\\addlinespace[3pt]")
        for row_index, level in enumerate(["Real", *LEVELS]):
            scores = [format_score(summary, dataset, level, metric) for metric in
                      ["top10_recall", "top20_recall", "top10_recall_ratio", "top20_recall_ratio"]]
            lines.append(" & ".join([dataset if row_index == 0 else "", level, *scores]) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (output / "tables/table_03_development_decisions.tex").write_text("\n".join(lines), encoding="utf-8")
    (output / "tables/table_03_development_decisions.txt").write_text(caption + "\n", encoding="utf-8")


def build_group_figure(output: Path) -> None:
    metrics = ["risk_spearman", "fnr_gap_error", "rare_combination_exposure_rate"]
    raw = pd.read_csv(RAW / "supp_table_01_all_analysis_rows.csv")
    selected = raw[raw.dataset_family.isin(DATASETS) & raw.method.eq("summit")
                   & raw.summary_level.isin(LEVELS)].copy().rename(columns={"dataset_family": "dataset"})
    if len(selected) != 36 or selected.duplicated(["dataset", "summary_level", "seed"]).any():
        raise ValueError("Expected 36 unique group-diagnostic replicate rows")
    by_seed = selected[["dataset", "summary_level", "seed", *metrics,
                        "dashboard_rank_coverage_rate", "fairness_rank_coverage_rate"]]
    by_seed.to_csv(output / "data/supp_fig_04_group_diagnostics_by_seed.csv", index=False)
    long = by_seed.melt(id_vars=["dataset", "summary_level", "seed"], value_vars=metrics,
                        var_name="metric", value_name="value")
    summary = long.groupby(["dataset", "summary_level", "metric"], as_index=False).agg(
        mean=("value", "mean"), sd=("value", "std"), n_replicates=("value", "count"),
        minimum=("value", "min"), maximum=("value", "max"))
    validate_grid(summary, metrics)
    reference = pd.read_csv(SOURCE / "supp_fig_01_full_capability_trajectories.csv")
    check = summary.merge(reference, left_on=["dataset", "summary_level", "metric"],
                          right_on=["dataset_family", "summary_level", "metric"],
                          validate="one_to_one", suffixes=("_new", "_published"))
    if len(check) != 36 or not np.allclose(check.mean_new, check.mean_published, atol=1e-12, rtol=0):
        raise ValueError("Group diagnostic mean differs from existing figure data")
    if not np.allclose(1.96 * check.sd / np.sqrt(3), check.ci95, atol=1e-12, rtol=0):
        raise ValueError("Recomputed group SD does not reproduce published intervals")
    summary.to_csv(output / "data/supp_fig_04_group_diagnostics.csv", index=False)

    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.05))
    labels = ["Group-risk rank correlation ↑", "FNR-gap error vs Real ↓", "Low-support combination rate"]
    limits = [(-.60, 1.07), (0, .35), (0, .405)]
    ticks = [[-.5, 0, .5, 1], [0, .1, .2, .3], [0, .1, .2, .3, .4]]
    for row, metric in enumerate(metrics):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            rows = summary[summary.dataset.eq(dataset) & summary.metric.eq(metric)]
            tier_series(ax, rows)
            if row == 0:
                ax.axhline(0, color=MUTED, linewidth=.7, linestyle=(0, (2, 2)), zorder=1)
            ax.set_ylim(limits[row])
            ax.set_yticks(ticks[row])
            panel(ax, chr(65 + row * 3 + col), dataset if row == 0 else None)
            clean_axis(ax)
            if col == 0:
                ax.set_ylabel(labels[row])
            if row == 2:
                ax.set_xlabel("Summary Card profile")
    fig.subplots_adjust(left=.095, right=.995, top=.965, bottom=.085, hspace=.42, wspace=.29)
    caption = (
        "Selected group and support diagnostics for SUMMIT across S1--S4. "
        "(A--C) Spearman correlation between synthetic- and real-cohort group outcome-rate rankings. "
        "(D--F) Absolute error in the between-group false-negative-rate gap relative to Real-trained "
        "predictions on the same real holdout, using a probability threshold of 0.5. "
        "The first two diagnostics average the available protected-attribute and selected "
        "intersectional groupings within each replicate; FNR errors also average the three "
        "downstream models. (G--I) Fraction of synthetic records whose protected-attribute/outcome "
        "combination has fewer than ten supporting real development records, including combinations "
        "absent from that cohort. This frequency is a support diagnostic, not an attack success rate. "
        "Points and whiskers show means and one sample standard deviation over three "
        "learner-disjoint replicates."
    )
    save_figure(fig, output, "supp_fig_04_group_diagnostics", caption)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revised")
    args = parser.parse_args()
    output = args.output.resolve()
    for directory in ("figures", "tables", "data"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    configure_style()
    build_decision_figure(output)
    build_recall_table(output)
    build_group_figure(output)
    source_paths = [SOURCE / "fig_02c_pipeline_selection_regret.csv",
                    SOURCE / "supp_fig_03_alert_list_agreement.csv",
                    SOURCE / "supp_fig_05_capacity_prioritization.csv",
                    SOURCE / "supp_fig_01_full_capability_trajectories.csv",
                    RAW / "raw_model_metrics.csv", RAW / "supp_table_01_all_analysis_rows.csv"]
    manifest = {"builder": "scripts/build_rq3_decisions.py", "n_replicates": 3,
                "uncertainty": "sample standard deviation (ddof=1)",
                "inputs": [{"path": str(path.relative_to(ROOT)).replace("\\", "/"),
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in source_paths]}
    (output / "data/rq3_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Validated and built RQ3 decision figure, capacity table and supplementary group figure.")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
