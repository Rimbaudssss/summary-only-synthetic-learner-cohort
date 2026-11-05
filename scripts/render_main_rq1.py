"""Render the RQ1 main-paper assets from verified frozen experiment results."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_rq1_utility as original

OUT = ROOT / "results/revised"
DATASETS = ["UCI", "OULAD", "MOOC"]
LEVELS = ["S1", "S2", "S3", "S4"]


def profile_reconstruction():
    raw = pd.read_csv(OUT / "data/rq1_profile_fidelity_common_reference.csv")
    keys = ["dataset_family", "seed", "summary_level"]
    if len(raw) != 36 or raw.duplicated(keys).any():
        raise ValueError("The profile comparison requires all 36 frozen cohorts")
    if not raw[["numeric_coverage", "numeric_target_coverage", "categorical_coverage"]].eq(1).all().all():
        raise ValueError("Missing fidelity cells cannot be coloured as zero")
    metrics = [
        ("outcome_l1", "Feature–outcome counts", "Normalised count error"),
        ("target_mean_error", "Conditional means", "Error / reference SD"),
        ("target_std_error", "Conditional SDs", "Error / reference SD"),
        ("intersection_l1", "Selected joint counts", "Normalised count error"),
    ]
    original.style()
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.8))
    palette = ListedColormap(["#F0F5F7", "#DAE8ED", "#B7D2DD", "#88B4C4", "#528FA4", "#286579"])
    all_summaries = []
    for index, (ax, (metric, title, unit)) in enumerate(zip(axes.flat, metrics)):
        summary = raw.groupby(["dataset_family", "summary_level"])[metric].agg(
            mean="mean", sample_sd="std", n_replicates="count").reset_index()
        summary["metric"] = metric
        all_summaries.append(summary)
        values = summary.set_index(["dataset_family", "summary_level"])
        means = np.array([[values.loc[(dataset, level), "mean"] for level in LEVELS] for dataset in DATASETS])
        deviations = np.array([[values.loc[(dataset, level), "sample_sd"] for level in LEVELS] for dataset in DATASETS])
        if not np.isfinite(means).all() or (means < 0).any():
            raise ValueError("Non-finite or negative reconstruction errors")
        maximum = max(float(means.max()), .001)
        boundaries = np.linspace(0, maximum * 1.00001, 7)
        mesh = ax.imshow(means, aspect="auto", cmap=palette,
                         norm=BoundaryNorm(boundaries, palette.N))
        for (row, col), value in np.ndenumerate(means):
            dark = value >= boundaries[4]
            sd = deviations[row, col]
            sd_text = f"{sd:.4f}" if 0 < sd < .0005 else f"{sd:.3f}"
            ax.text(col, row - .14, f"{value:.3f}", ha="center", va="center", fontsize=8.1,
                    color="white" if dark else "#23333D", fontweight="normal")
            ax.text(col, row + .20, "± " + sd_text, ha="center", va="center", fontsize=6.4,
                    color="#EDF5F7" if dark else "#566E7B")
        ax.set_title(f"{'ABCD'[index]}   {title}", loc="left", fontweight="bold", pad=8)
        ax.set_xticks(range(4), LEVELS)
        ax.set_yticks(range(3), ["UCI", "OULAD", "HarvardX"])
        ax.tick_params(length=0, pad=4)
        for tick, color in zip(ax.get_xticklabels(), original.COLORS):
            tick.set_color(color)
            tick.set_fontweight("bold")
        ax.set_xticks(np.arange(5) - .5, minor=True)
        ax.set_yticks(np.arange(4) - .5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.4)
        ax.tick_params(which="minor", length=0)
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(mesh, ax=ax, orientation="horizontal", shrink=.82,
                           fraction=.065, pad=.20, aspect=42)
        bar.set_ticks([0, maximum / 2, maximum])
        bar.set_ticklabels(["0", f"{maximum / 2:.2g}", f"{maximum:.2g}"])
        bar.ax.tick_params(labelsize=6.3, length=2)
        bar.ax.minorticks_off()
        bar.set_label(unit + " ↓", fontsize=6.6, labelpad=2)
        bar.outline.set_visible(False)
    fig.subplots_adjust(left=.09, right=.99, top=.92, bottom=.09, hspace=.56, wspace=.30)
    pd.concat(all_summaries, ignore_index=True).to_csv(
        OUT / "data/main_rq1_profile_reconstruction.csv", index=False, lineterminator="\n")
    original.save_figure(fig, "fig_02_profile_reconstruction",
        "Relationship recovery across information profiles under a common evaluation reference. "
        "All 36 frozen SUMMIT cohorts are evaluated against the S4 Card for the same dataset and seed, "
        "including relationships not provided to S1--S3 during generation. Cells show means and sample SD "
        "over three seeds. Panels A/D average normalised absolute count errors over released "
        "feature--outcome and selected feature-intersection--outcome tables. Panels B/C average "
        "outcome-conditioned mean and SD errors divided by the corresponding reference SD "
        "(scale one if the reference SD is at most $10^{-9}$). All expected reference cells are evaluated; "
        "suppressed cells are excluded. Darker shading means larger error within a panel. Each panel "
        "has its own labelled colour scale; colours should not be compared across metrics.",
        "fig:rq1-profile-reconstruction")


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    save = original.save_figure
    def renamed(fig, stem, caption, label):
        if stem == "fig_02_fidelity_transfer":
            stem = "fig_03_generator_fidelity"
        for text in fig.findobj(Text):
            if text.get_text() == "MOOC":
                text.set_text("HarvardX")
        save(fig, stem, caption.replace("MOOC", "HarvardX"), label)
    original.save_figure = renamed
    try:
        original.style()
        raw, selected = original.source_models()
        original.predictive_profiles(selected)
        profile_reconstruction()
        original.fidelity_metrics()
        from scripts.render_generator_utility_table import main as render_utility_table
        render_utility_table()
    finally:
        original.save_figure = save
    print("Rendered RQ1 main assets: three figures and one generator table.")


if __name__ == "__main__":
    main()
