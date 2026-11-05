"""Render main-text RQ3 assets from frozen, measured development results.

This script performs no training.  Regret and queue agreement retain published
three-seed summaries; recall is recomputed from paired model/holdout records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/figure_data"
RAW_MODELS = ROOT / "outputs/main/reports/supp_tables/raw_model_metrics.csv"
DATASETS = ["UCI", "OULAD", "MOOC"]
DISPLAY = {"UCI": "UCI", "OULAD": "OULAD", "MOOC": "HarvardX"}
LEVELS = ["S1", "S2", "S3", "S4"]
MODELS = ["logistic", "mlp", "lightgbm"]
COLORS = {"S1": "#93A0AA", "S2": "#4F79A7", "S3": "#218B82", "S4": "#8A72A6"}
INK = "#23333D"
MUTED = "#697680"
GRID = "#E5EBEF"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.6,
        "legend.fontsize": 7.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": "#ADB6BD", "axes.linewidth": .6,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 350,
    })


def validate_summary(frame: pd.DataFrame, metric: str, capacities: bool = False) -> None:
    keys = ["dataset", "summary_level", "metric"]
    expected = {(d, level, metric) for d in DATASETS for level in LEVELS}
    if capacities:
        keys.append("review_capacity")
        expected = {(*row, q) for row in expected for q in (.1, .2)}
    if frame.duplicated(keys).any() or set(frame[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Incomplete or duplicate design for {metric}")
    if not frame.n_replicates.eq(3).all():
        raise ValueError("Every summary must retain three measured seeds")
    if not np.isfinite(frame[["mean", "sd"]]).all().all() or frame.sd.lt(0).any():
        raise ValueError("Invalid summary mean or sample SD")


def build_figure(output: Path) -> None:
    regret_path = SOURCE / "fig_02c_pipeline_selection_regret.csv"
    overlap_path = SOURCE / "supp_fig_03_alert_list_agreement.csv"
    regret = pd.read_csv(regret_path)
    overlap = pd.read_csv(overlap_path)
    validate_summary(regret, "selection_regret")
    validate_summary(overlap, "equal_size_overlap", capacities=True)
    if not overlap["mean"].between(0, 1).all():
        raise ValueError("Overlap lies outside [0,1]")
    regret["source_file"] = regret_path.relative_to(ROOT).as_posix()
    overlap["source_file"] = overlap_path.relative_to(ROOT).as_posix()
    regret.to_csv(output / "data/main_rq3_selection_regret.csv", index=False)
    overlap.to_csv(output / "data/main_rq3_queue_overlap.csv", index=False)

    fig = plt.figure(figsize=(7.1, 4.0))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.45, 1.0],
                           left=.074, right=.990, top=.910, bottom=.205,
                           hspace=.65, wspace=.25)
    cmap = LinearSegmentedColormap.from_list(
        "queue_overlap", ["#F5F8FA", "#DCE8ED", "#B6D0D9", "#82AAB9", "#4A7E90"])
    normalizer = Normalize(0, 1)

    def luminance(rgb: tuple[float, ...]) -> float:
        linear = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in rgb[:3]]
        return .2126 * linear[0] + .7152 * linear[1] + .0722 * linear[2]

    ink_luminance = luminance(to_rgb(INK))

    for col, dataset in enumerate(DATASETS):
        ax = fig.add_subplot(grid[0, col])
        rows = regret[regret.dataset.eq(dataset)].set_index("summary_level").loc[LEVELS]
        for index, level in enumerate(LEVELS):
            row = rows.loc[level]
            ax.errorbar(row["mean"], index, xerr=row["sd"], fmt="o",
                        color=COLORS[level], markersize=4.4, markeredgewidth=.7,
                        elinewidth=.9, capsize=2.0, capthick=.7, zorder=3)
            ax.text(.148, index, f"{row['mean']:.4f}", ha="right", va="center",
                    fontsize=7.4, color=INK)
        ax.set_title(f"{chr(65 + col)}  {DISPLAY[dataset]}", loc="left",
                     fontsize=8.6, fontweight="normal", pad=8)
        ax.text(.994, 1.043, "Mean", transform=ax.transAxes, ha="right",
                fontsize=7.2, color=MUTED)
        ax.set_yticks(np.arange(4), LEVELS)
        ax.set_ylim(3.5, -.5)



        ax.set_xlim(-.006, .150)
        ax.set_xticks([0, .050, .100], ["0", ".05", ".10"])
        ax.axvline(0, color=MUTED, linestyle=(0, (2, 2)), linewidth=.7, zorder=1)
        ax.axvline(.116, ymin=.07, ymax=.93, color=GRID, linewidth=.6, zorder=1)
        ax.grid(axis="x", color=GRID, linewidth=.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_bounds(0, .100)
        ax.tick_params(axis="y", length=0, pad=4)
        ax.tick_params(axis="x", length=2.0, width=.5)
        ax.set_xlabel("Selection regret (AUROC) ↓", labelpad=5, fontsize=7.7)

        heat = fig.add_subplot(grid[1, col])
        means = overlap[overlap.dataset.eq(dataset)].pivot(index="review_capacity", columns="summary_level", values="mean").loc[[.1, .2], LEVELS]
        deviations = overlap[overlap.dataset.eq(dataset)].pivot(index="review_capacity", columns="summary_level", values="sd").loc[[.1, .2], LEVELS]
        heat.imshow(means.to_numpy(), cmap=cmap, norm=normalizer, aspect="auto")
        for row in range(2):
            for column in range(4):
                value, sd = means.iat[row, column], deviations.iat[row, column]
                background = luminance(cmap(normalizer(value)))
                dark_contrast = (background + .05) / (ink_luminance + .05)
                white_contrast = 1.05 / (background + .05)
                text_color = "white" if white_contrast > dark_contrast else INK
                heat.text(column, row - .105, f"{value:.3f}", ha="center", va="center",
                          fontsize=7.8, color=text_color)
                heat.text(column, row + .220, f"± {sd:.3f}", ha="center", va="center",
                          fontsize=6.9, color=text_color)
        heat.set_title(f"{chr(68 + col)}  {DISPLAY[dataset]}", loc="left",
                       fontsize=8.6, fontweight="normal", pad=7)
        heat.set_xticks(np.arange(4), LEVELS)
        heat.set_yticks([0, 1], ["10%", "20%"])
        if col == 0:
            heat.set_ylabel("Review capacity", labelpad=6)
        heat.tick_params(axis="both", length=0, pad=4)
        heat.set_xticks(np.arange(-.5, 4, 1), minor=True)
        heat.set_yticks(np.arange(-.5, 2, 1), minor=True)
        heat.grid(which="minor", color="white", linewidth=1.1)
        heat.tick_params(which="minor", bottom=False, left=False)
        heat.spines[:].set_visible(False)

    color_axis = fig.add_axes([.360, .075, .350, .018])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=normalizer, cmap=cmap),
                       cax=color_axis, orientation="horizontal", ticks=[0, .25, .5, .75, 1])
    bar.ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    bar.ax.tick_params(length=2, width=.5, pad=2, labelsize=7)
    bar.outline.set_visible(False)
    bar.set_label("Overlap with Real-trained queue ↑", labelpad=3, fontsize=7.8)

    name = "fig_05_development_decisions"
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"figures/{name}.{suffix}", bbox_inches="tight", pad_inches=.03)
    plt.close(fig)
    caption = (
        "RQ3: pipeline-selection cost and learner-prioritisation agreement across S1--S4. "
        "(A--C) Selection regret is the real-holdout AUROC difference between the best of 12 "
        "candidate pipelines and the candidate selected by three-fold synthetic-only cross-validation. "
        "Points and whiskers show means and one sample standard deviation; the right-hand columns "
        "report the means to four decimal places. Zero denotes no observed "
        "performance loss, not necessarily identical candidate choice. "
        "(D--F) Overlap is $|A_{\\mathrm{syn}}\\cap A_{\\mathrm{Real}}|/k$ for equal top-capacity "
        "lists on the paired real holdout, where $k=\\lceil qn\\rceil$ and $n$ counts learner-course "
        "records. Its random-queue expectation is $k/n$ (approximately .10/.20); one denotes "
        "identical lists. Heatmap cells report means and sample SD. Queue-overlap values are averaged "
        "across LR, MLP and LightGBM within each seed. "
        "All summaries use three seeds with learner-disjoint training/holdout splits."
    )
    (output / f"figures/{name}.tex").write_text(
        "\\begin{figure}[!htbp]\n\\centering\n"
        + f"\\includegraphics[width=\\linewidth]{{figures/{name}.pdf}}\n"
        + "\\caption{" + caption + "}\n"
        + "\\label{fig:rq3-development-decisions}\n\\end{figure}\n", encoding="utf-8")
    (output / f"figures/{name}.txt").write_text(caption + "\n", encoding="utf-8")


def recall_summaries() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_MODELS, low_memory=False)
    mask = (raw.run.astype(str).str.contains("summary_grid", regex=False)
            & raw.dataset_family.isin(DATASETS) & raw.downstream_model.isin(MODELS)
            & raw.evaluation_status.eq("ok"))
    keys = ["dataset_family", "seed", "downstream_model"]
    synthetic = raw[mask & raw.method.eq("summit") & raw.summary_level.isin(LEVELS)].drop_duplicates([*keys, "summary_level"])
    real = raw[mask & raw.method.eq("real") & raw.summary_level.eq("RAW")].drop_duplicates(keys)
    if len(synthetic) != 108 or len(real) != 27:
        raise ValueError("Expected 108 synthetic and 27 Real model-level records")
    recall_metrics = ["top10_recall", "top20_recall"]
    paired = synthetic.merge(real[[*keys, *recall_metrics, "test_group_fingerprint"]],
                             on=keys, validate="many_to_one", suffixes=("_syn", "_real"))
    if not paired.test_group_fingerprint_syn.equals(paired.test_group_fingerprint_real):
        raise ValueError("Synthetic/Real recall uses different holdouts")
    syn_rows = paired[[*keys, "summary_level"]].copy()
    real_rows = real[keys].copy()
    real_rows["summary_level"] = "Real"
    for metric in recall_metrics:
        if not paired[f"{metric}_real"].gt(0).all():
            raise ValueError("Recall ratios require positive Real denominators")
        syn_rows[metric] = paired[f"{metric}_syn"]
        syn_rows[f"{metric}_ratio"] = paired[f"{metric}_syn"] / paired[f"{metric}_real"]
        real_rows[metric] = real[metric]
        real_rows[f"{metric}_ratio"] = 1.
    metrics = [*recall_metrics, *(f"{m}_ratio" for m in recall_metrics)]
    by_seed = (pd.concat([syn_rows, real_rows], ignore_index=True)
               .groupby(["dataset_family", "summary_level", "seed"], as_index=False)[metrics].mean()
               .rename(columns={"dataset_family": "dataset"}))
    if len(by_seed) != 45:
        raise ValueError("Expected 45 real/synthetic three-model replicate rows")
    summary = (by_seed.melt(id_vars=["dataset", "summary_level", "seed"], value_vars=metrics,
                           var_name="metric", value_name="value")
               .groupby(["dataset", "summary_level", "metric"], as_index=False)
               .agg(mean=("value", "mean"), sd=("value", "std"),
                    n_replicates=("value", "count"), minimum=("value", "min"), maximum=("value", "max")))
    existing = pd.read_csv(SOURCE / "supp_fig_05_capacity_prioritization.csv")
    check = summary.merge(existing, left_on=["dataset", "summary_level", "metric"],
                          right_on=["dataset_family", "summary_level", "metric"],
                          validate="one_to_one", suffixes=("_new", "_retained"))
    if len(check) != 24 or not np.allclose(check.mean_new, check.mean_retained, atol=1e-12, rtol=0):
        raise ValueError("Recomputed recall ratios differ from retained results")
    if not np.allclose(check.sd, check["std"], atol=1e-12, rtol=0):
        raise ValueError("Recomputed recall SD differs from retained results")
    return summary, by_seed


def build_table(output: Path) -> None:
    summary, by_seed = recall_summaries()
    summary.to_csv(output / "data/main_rq3_learner_prioritisation.csv", index=False)
    by_seed.to_csv(output / "data/main_rq3_learner_prioritisation_by_seed.csv", index=False)
    indexed = summary.set_index(["dataset", "summary_level", "metric"])

    def score(dataset: str, level: str, metric: str) -> str:
        row = indexed.loc[(dataset, level, metric)]
        if level == "Real" and metric.endswith("ratio"):
            return "$1.000$"

        sd = f"{row['sd']:.4f}" if 0 < row["sd"] < .0005 else f"{row['sd']:.3f}"
        return f"${row['mean']:.3f} \\pm {sd}$"

    caption = (
        "RQ3: positive-case capture at fixed review capacity. Recall is the fraction of positive "
        "learner-course records captured in the highest-scored 10\\% or 20\\% of the real holdout. "
        "The paired ratio divides synthetic-trained recall by Real-trained recall for the same "
        "model and holdout before averaging LR, MLP and LightGBM within each seed. "
        "Entries are means $\\pm$ sample standard deviations over three seeds; Real ratios equal "
        "one by definition. Similar capture does not imply identical prioritised records "
        "(Figure~\\ref{fig:rq3-development-decisions})."
    )
    lines = ["\\begin{table}[!htbp]", "\\caption{" + caption + "}",
             "\\label{tab:rq3-prioritisation}", "\\centering", "\\small",
             "\\setlength{\\tabcolsep}{4pt}", "\\renewcommand{\\arraystretch}{1.10}",
             "\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
             r" & & \multicolumn{2}{c}{10\% review capacity} & \multicolumn{2}{c}{20\% review capacity} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
             r"Dataset & Training & Recall & Ratio to Real & Recall & Ratio to Real \\", "\\midrule"]
    for ds_index, dataset in enumerate(DATASETS):
        if ds_index:
            lines.append("\\addlinespace[4pt]")
        for level_index, level in enumerate(["Real", *LEVELS]):
            fields = [score(dataset, level, metric) for metric in
                      ["top10_recall", "top10_recall_ratio", "top20_recall", "top20_recall_ratio"]]
            dataset_label = r"\textbf{" + DISPLAY[dataset] + "}" if level_index == 0 else ""
            lines.append(" & ".join([dataset_label, level, *fields]) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (output / "tables/table_04_learner_prioritisation.tex").write_text("\n".join(lines), encoding="utf-8")
    (output / "tables/table_04_learner_prioritisation.txt").write_text(caption + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/revised")
    output = parser.parse_args().output.resolve()
    for directory in ("figures", "tables", "data"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    configure_style()
    build_figure(output)
    build_table(output)
    sources = [SOURCE / "fig_02c_pipeline_selection_regret.csv",
               SOURCE / "supp_fig_03_alert_list_agreement.csv",
               SOURCE / "supp_fig_05_capacity_prioritization.csv", RAW_MODELS]
    provenance = {
        "builder": "scripts/render_main_rq3.py", "n_seeds": 3,
        "uncertainty": "sample standard deviation (ddof=1)",
        "regret_and_overlap": "retained aggregate means and SDs; no invented replicate observations",
        "recall": "paired within model and holdout, model macro within seed, seed mean and sample SD",
        "inputs": [{"path": path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sources],
    }
    (output / "data/main_rq3_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Validated and rendered RQ3 main figure and prioritisation table: {output}")


if __name__ == "__main__":
    main()
