"""Build the revised RQ2 publication assets from preserved replicate results.

No models or attacks are rerun. Statistics are recomputed from seed-level rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from summit_la.visualization.disclosure_tables import build_disclosure_tables

DEST = ROOT / "results/revised"
FIG = DEST / "figures"
TAB = DEST / "tables"
DATA = DEST / "data"
DATASETS = ["UCI", "OULAD", "MOOC"]
TIERS = ["S1", "S2", "S3", "S4"]
COLORS = {"S1": "#8C969F", "S2": "#3B78A8", "S3": "#16857A", "S4": "#8C6BB1"}
METHODS = ["summit_s3", "summit", "llm_chatgpt", "llm_deepseek", "llm_grok", "ctgan", "tvae", "tabddpm"]
LABELS = {
    "summit_s3": "SUMMIT (S3)", "summit": "SUMMIT (S4)",
    "llm_chatgpt": "ChatGPT (S4)", "llm_deepseek": "DeepSeek (S4)",
    "llm_grok": "Grok (S4)", "ctgan": "CTGAN", "tvae": "TVAE", "tabddpm": "TabDDPM",
}
ENDPOINTS = [
    "learned_mia_auroc", "domias_auroc", "domias_tpr_at_fpr_01",
    "inference_outcome_excess", "inference_protected_excess",
]


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2, "legend.fontsize": 7.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#B8BFC5", "axes.linewidth": 0.55,
        "grid.color": "#E5E8EB", "grid.linewidth": 0.5,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "savefig.dpi": 350,
        "axes.unicode_minus": False,
    })


def write(path: Path, value: str):
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def save_figure(fig, path: Path):
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def build_profile_figure():
    source = ROOT / "outputs/main/summary_attacks/attack_metrics.csv"
    raw = pd.read_csv(source)
    paper = pd.read_csv(ROOT / "results/figure_data/fig_06_summary_disclosure.csv")
    keys = ["dataset_family", "seed", "summary_level", "attack"]
    matched = raw.merge(paper, on=keys, suffixes=("_raw", "_paper"), validate="one_to_one")
    assert len(matched) == 108
    np.testing.assert_allclose(matched.primary_value_raw, matched.primary_value_paper, atol=1e-12)
    assert set(raw.seed) == {0, 1, 2}
    raw["display_value"] = np.where(raw.attack.eq("linear_reconstruction"), raw.primary_value * 100, raw.primary_value)
    raw["display_unit"] = np.where(raw.attack.eq("linear_reconstruction"), "percent", "AUROC")
    raw["source_archive"] = source.relative_to(ROOT).as_posix()
    raw.to_csv(DATA / "fig_03_disclosure_profiles_replicates.csv", index=False)
    group = ["dataset_family", "summary_level", "attack", "display_unit"]
    summary = raw.groupby(group, observed=True).display_value.agg(mean="mean", sample_sd="std", n_replicates="count").reset_index()
    assert summary.n_replicates.eq(3).all()
    summary.to_csv(DATA / "fig_03_disclosure_profiles_summary.csv", index=False)

    fig, axes = plt.subplots(3, 3, figsize=(7.1, 4.65), sharex=True, sharey="row")
    attacks = ["aggregate_gaussian_lr", "zk_mia", "linear_reconstruction"]
    row_labels = ["Gaussian LR\nMembership AUROC", "ZK-MIA adaptation\nMembership AUROC", "Linear reconstruction\nSecret recovery (%)"]
    for row, attack in enumerate(attacks):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            dd = summary[(summary.dataset_family == dataset) & (summary.attack == attack)].set_index("summary_level").loc[TIERS]
            ax.set_axisbelow(True)
            ax.yaxis.grid(True)
            reference = 50 if row == 2 else .5
            ax.axhline(reference, color="#727B83", linewidth=.85, linestyle=(0, (3, 2)), zorder=1)
            ax.plot(np.arange(4), dd["mean"], color="#B0B6BC", lw=1.0, zorder=2)
            for x, tier in enumerate(TIERS):
                rr = raw[(raw.dataset_family == dataset) & (raw.attack == attack) & (raw.summary_level == tier)].sort_values("seed")
                ax.scatter(x + np.array([-.12, 0., .12]), rr.display_value, marker="o", s=12,
                           facecolors="white", edgecolors=COLORS[tier], linewidths=.6, alpha=.68, zorder=3)
                ax.errorbar(x, dd.loc[tier, "mean"], yerr=dd.loc[tier, "sample_sd"], fmt="o", markersize=4.2,
                            color=COLORS[tier], ecolor=COLORS[tier], elinewidth=1.05, capsize=2.5,
                            capthick=.9, markeredgecolor="white", markeredgewidth=.45, zorder=4)
            ax.set_xlim(-.4, 3.4)
            ax.set_xticks(range(4), TIERS)
            ax.tick_params(axis="both", length=2.2, width=.55, pad=2.5)
            if row < 2:
                ax.set_ylim(.36, .65)
                ax.set_yticks([.4, .5, .6])
            else:
                ax.set_ylim(48.4, 61.1)
                ax.set_yticks([50, 55, 60])
                ax.set_xlabel("Summary Card profile", labelpad=4)
            if row == 0:
                ax.set_title(dataset, fontweight="bold", pad=7)
            if col == 0:
                ax.set_ylabel(row_labels[row], labelpad=8)
            ax.text(-.12, 1.02, chr(65 + row * 3 + col), transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=8.5, fontweight="bold", color="#42484E")
    handles = [
        Line2D([], [], marker="o", color="#5F6870", markersize=4, lw=0, label="Mean ± sample SD"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="#8C969F", color="none", markersize=3.5, label="Replicate"),
        Line2D([], [], color="#727B83", lw=.85, linestyle=(0, (3, 2)), label="Chance / paired-secret baseline"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.535, -.015), ncol=3,
               frameon=False, handlelength=1.8, columnspacing=1.8)
    fig.subplots_adjust(left=.115, right=.994, top=.94, bottom=.13, hspace=.30, wspace=.19)
    save_figure(fig, FIG / "fig_03_disclosure_profiles")

    caption = (
        "RQ2: empirical disclosure across Summary Card profiles. Columns show UCI, OULAD and MOOC; "
        "rows show Gaussian likelihood-ratio membership inference, a Card-shadow ZK-MIA adaptation, "
        "and paired-secret linear reconstruction. Filled points and whiskers report means and sample "
        "standard deviations over the three learner-disjoint replicates; hollow points show individual "
        "replicates. Dashed lines mark AUROC 0.50 and paired-secret recovery 50%, respectively. Gaussian LR "
        "uses auxiliary real reference records; ZK-MIA uses Card-derived shadows. Reconstruction assumes "
        "known nonsecret cohort records and target membership and evaluates 16 learner-distinct targets "
        "in both secret-bit worlds per replicate. Higher values indicate stronger attacks; the rows use "
        "different knowledge assumptions and are not interchangeable risk scores."
    )
    write(FIG / "fig_03_disclosure_profiles.txt", caption)
    latex_caption = caption.replace("50%", "50\\%")
    write(FIG / "fig_03_disclosure_profiles.tex", "\n".join([
        r"\begin{figure}[!ht]", r"\centering",
        r"\includegraphics[width=\linewidth]{figures/fig_03_disclosure_profiles.pdf}",
        "\\caption{" + latex_caption + "}", r"\label{fig:rq2-disclosure-profiles}", r"\end{figure}",
    ]))
    return raw, summary


def display_cell(row, endpoint, latex=False):
    precision = 3 if endpoint.endswith("auroc") else 2
    signed = "excess" in endpoint
    mean = f"{row['mean']:+.{precision}f}" if signed else f"{row['mean']:.{precision}f}"
    sd = f"{row['sample_sd']:.{precision}f}"
    return f"${mean} \\pm {sd}$" if latex else f"{mean} ± {sd}"


def build_cohort_table():
    source = ROOT / "results/table_data/table_06_synthetic_disclosure.csv"
    raw = pd.read_csv(source)
    assert not raw.duplicated(["dataset_family", "method", "seed", "endpoint"]).any()
    raw.to_csv(DATA / "table_02_disclosure_all_endpoints.csv", index=False)
    selected = raw[raw.endpoint.isin(ENDPOINTS)].copy()
    assert len(selected) == len(METHODS) * 3 * 3 * len(ENDPOINTS)
    selected.to_csv(DATA / "table_02_disclosure_per_dataset.csv", index=False)
    macro = selected.groupby(["method", "seed", "endpoint", "unit"], observed=True).agg(
        display_value=("display_value", "mean"), value=("value", "mean"),
        n_datasets=("dataset_family", "nunique"),
    ).reset_index()
    assert macro.n_datasets.eq(3).all()
    macro["aggregation"] = "equal_dataset_mean_within_seed"
    macro.to_csv(DATA / "table_02_disclosure_macro_replicates.csv", index=False)
    summary = macro.groupby(["method", "endpoint", "unit"], observed=True).display_value.agg(
        mean="mean", sample_sd="std", n_replicates="count"
    ).reset_index()
    assert summary.n_replicates.eq(3).all()
    old = pd.read_csv(ROOT / "results/table_data/table_06_synthetic_disclosure_macro_summary.csv")
    comparison = summary.merge(old, on=["method", "endpoint"], suffixes=("_new", "_old"), validate="one_to_one")
    np.testing.assert_allclose(comparison.mean_new, comparison.mean_old, atol=1e-10)
    np.testing.assert_allclose(comparison.sample_sd_new, comparison.sample_sd_old, atol=1e-10)
    summary["method_label"] = summary.method.map(LABELS)
    summary.to_csv(DATA / "table_02_disclosure_summary.csv", index=False)
    cells = summary.set_index(["method", "endpoint"])

    caption = (
        "RQ2: attacks on generated learner cohorts. Cells report mean $\\pm$ sample SD of three seed-level "
        "macros, each giving UCI, OULAD and MOOC equal weight. Learned MIA and DOMIAS report membership "
        "AUROC; DOMIAS TPR is measured at empirical FPR $\\leq 1\\%$. Attribute-inference excess is "
        "training-minus-learner-disjoint-control success, in percentage points (pp); the protected "
        "attribute is sex for UCI and gender for OULAD/MOOC."
    )
    note = (
        "SUMMIT and LLM rows use the indicated Card profile; CTGAN, TVAE and TabDDPM fit real development "
        "records. Learned MIA uses learner-disjoint membership cross-validation; DOMIAS additionally "
        "uses an auxiliary real reference. Methods share candidate pools within each attack. "
        "Per-dataset estimates and all supplementary attack endpoints accompany the table. "
        "These empirical results do not establish a formal privacy guarantee."
    )
    lines = [
        r"\begin{table}[!ht]", "\\caption{" + caption + "}", r"\label{tab:rq2-disclosure-summary}",
        r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\renewcommand{\arraystretch}{1.12}", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{Membership AUROC} & DOMIAS & \multicolumn{2}{c}{Inference excess (pp)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-6}",
        r"Method & Learned MIA & DOMIAS & \shortstack{TPR@1\% FPR\\(\%)} & Outcome & Protected attribute \\",
        r"\midrule",
    ]
    pretty = []
    for method in METHODS:
        if method in ["llm_chatgpt", "ctgan"]:
            lines.append(r"\addlinespace[3pt]")
        row = [LABELS[method]] + [display_cell(cells.loc[(method, e)], e, latex=True) for e in ENDPOINTS]
        lines.append(" & ".join(row) + r" \\")
        pretty.append([LABELS[method]] + [display_cell(cells.loc[(method, e)], e) for e in ENDPOINTS])
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{\linewidth}", r"\small " + note,
        r"\end{minipage}", r"\end{table}",
    ])
    write(TAB / "table_02_disclosure_summary.tex", "\n".join(lines))
    write(TAB / "table_02_disclosure_summary.txt", caption.replace("$\\pm$", "±").replace("$\\leq 1\\%$", "≤1%") + "\n\n" + note)


    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    ax.axis("off")
    headings = ["Method", "Learned MIA\nAUROC", "DOMIAS\nAUROC", "DOMIAS TPR\n@1% FPR (%)", "Outcome\nexcess (pp)", "Protected attr.\nexcess (pp)"]
    tbl = ax.table(cellText=pretty, colLabels=headings, cellLoc="center", loc="center",
                   colWidths=[.197, .164, .164, .154, .159, .162], bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0)
        cell.PAD = .025
        if r == 0:
            cell.set_text_props(weight="bold", fontsize=7.5)
            cell.set_facecolor("#F0F2F4")
            cell.set_height(cell.get_height() * 1.3)
        elif r in [1, 2]:
            cell.set_facecolor("#F5F8F7")
        else:
            cell.set_facecolor("white")
        if c == 0:
            cell.get_text().set_ha("left")
    ax.plot([0, 1], [1, 1], color="#4D565E", lw=.8, transform=ax.transAxes, clip_on=False)
    ax.plot([0, 1], [0, 0], color="#4D565E", lw=.8, transform=ax.transAxes, clip_on=False)
    fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.01)
    save_figure(fig, TAB / "table_02_disclosure_summary")


    with TemporaryDirectory(prefix="summit-disclosure-") as temporary:
        temporary_root = Path(temporary)
        temporary_tables = temporary_root / "tables"
        build_disclosure_tables(ROOT, temporary_tables, temporary_root / "data")
        complete = (temporary_tables / "table_06_synthetic_disclosure.tex").read_text(encoding="utf-8")
    complete = complete.replace(r"\label{tab:synthetic-disclosure}", r"\label{tab:rq2-disclosure-endpoints}")
    complete = complete.replace(r"\fontsize{9}{10.5}\selectfont", r"\small")
    complete = complete.replace(
        r"Per-dataset rates, controls and pool sizes remain in Tables~S6/S8; weight-access attacks on separate refits remain in Table~S7.",
        "Per-dataset rates, controls, pool sizes and query coverage accompany this table.",
    )
    write(TAB / "supp_table_02_disclosure_endpoints.tex", complete)
    write(TAB / "supp_table_02_disclosure_endpoints.txt",
          "Full eight-endpoint synthetic-cohort disclosure comparison. Cells show means and sample standard "
          "deviations over three seed-level macros with equal dataset weighting. Paired DCR, learned MIA, "
          "DOMIAS, DOMIAS TPR at empirical FPR at most 1%, outcome and protected-attribute inference, "
          "linkability and singling out are retained. Controlled excess is training-minus-control success "
          "in percentage points. Singling-out success conditions on constructed queries; mean query "
          "coverage is 95.8% for TVAE (minimum 69.2%) and 100% for the remaining methods.")
    old.to_csv(DATA / "supp_table_02_disclosure_endpoints_summary.csv", index=False)
    pd.read_csv(ROOT / "results/table_data/table_06_synthetic_disclosure_macro_replicates.csv").to_csv(
        DATA / "supp_table_02_disclosure_endpoints_macro_replicates.csv", index=False
    )
    return raw, summary


def main():
    for directory in [FIG, TAB, DATA]:
        directory.mkdir(parents=True, exist_ok=True)
    configure_style()
    card_raw, card_summary = build_profile_figure()
    cohort_raw, cohort_summary = build_cohort_table()
    audit = {
        "card_rows": len(card_raw), "card_summary_rows": len(card_summary),
        "card_source_match": True, "cohort_all_endpoint_rows": len(cohort_raw),
        "cohort_main_summary_rows": len(cohort_summary), "macro_source_match": True,
        "replicates": [0, 1, 2], "uncertainty": "sample SD across three seeds (ddof=1)",
        "dataset_macro": "equal dataset weighting within each seed, followed by seed mean and SD",
        "no_model_or_attack_rerun": True,
    }
    write(DATA / "rq2_disclosure_build_audit.json", json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
