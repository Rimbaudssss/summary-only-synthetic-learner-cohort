"""Render the main RQ2 assets from frozen, audited attack measurements.

This is a presentation build: it neither fits generators nor reruns attacks.
Run from any directory with the repository virtual-environment Python.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/revised"
FIG = DEST / "figures"
TAB = DEST / "tables"
DATA = DEST / "data"
DATASETS = ["UCI", "OULAD", "MOOC"]
DATASET_LABELS = {"UCI": "UCI", "OULAD": "OULAD", "MOOC": "HarvardX"}
PROFILES = ["S1", "S2", "S3", "S4"]
METHODS = ["summit_s3", "summit", "llm_chatgpt", "llm_deepseek", "llm_grok", "ctgan", "tvae", "tabddpm"]
METHOD_LABELS = {
    "summit_s3": "SUMMIT (S3)", "summit": "SUMMIT (S4)",
    "llm_chatgpt": "ChatGPT (S4)", "llm_deepseek": "DeepSeek (S4)",
    "llm_grok": "Grok (S4)", "ctgan": r"CTGAN $\dagger$",
    "tvae": r"TVAE $\dagger$", "tabddpm": r"TabDDPM $\dagger$",
}
ENDPOINTS = ["learned_mia_auroc", "domias_auroc", "inference_outcome_excess", "inference_protected_excess"]
INK = "#23333D"
TEAL = "#218B82"
BLUE = "#4F79A7"
PURPLE = "#8A72A6"
RUST = "#C78357"
GRAY = "#93A0AA"


def write(path: Path, value: str) -> None:
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": GRAY,
        "axes.linewidth": .6, "grid.color": "#E5EBEF",
        "grid.linewidth": .55, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False, "savefig.dpi": 360,
    })


def build_profile_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = ROOT / "outputs/main/summary_attacks/attack_metrics.csv"
    raw = pd.read_csv(source)
    keys = ["dataset_family", "summary_level", "seed", "attack"]
    assert not raw.duplicated(keys).any()
    assert len(raw) == 108
    assert set(raw.seed) == {0, 1, 2}
    assert set(raw.summary_level) == set(PROFILES)
    assert set(raw.dataset_family) == set(DATASETS)
    raw["display_value"] = np.where(raw.attack.eq("linear_reconstruction"), raw.primary_value * 100, raw.primary_value)
    raw["display_unit"] = np.where(raw.attack.eq("linear_reconstruction"), "percent", "AUROC")
    raw["source_archive"] = source.relative_to(ROOT).as_posix()
    summary = raw.groupby(["dataset_family", "summary_level", "attack", "display_unit"], observed=True).display_value.agg(
        mean="mean", sample_sd="std", n_replicates="count",
    ).reset_index()
    assert summary.n_replicates.eq(3).all()
    previous = pd.read_csv(DATA / "fig_03_disclosure_profiles_summary.csv")
    chk = summary.merge(previous, on=["dataset_family", "summary_level", "attack", "display_unit"], suffixes=("_new", "_old"), validate="one_to_one")
    assert len(chk) == 36
    np.testing.assert_allclose(chk.mean_new, chk.mean_old, atol=1e-12)
    np.testing.assert_allclose(chk.sample_sd_new, chk.sample_sd_old, atol=1e-12)
    raw.to_csv(DATA / "main_rq2_card_replicates.csv", index=False)
    summary.to_csv(DATA / "main_rq2_card_summary.csv", index=False)

    caption = (
        "Disclosure from Summary Cards across S1--S4. Means are followed by smaller, grey "
        "$\\pm$ sample SD across three seeds. Membership inference reports AUROC (chance .50); "
        "paired-secret reconstruction reports recovery accuracy in percent (baseline 50\\%). "
        "The attacks have different knowledge assumptions; these empirical results do not provide "
        "a formal privacy guarantee."
    )
    note = (
        "Gaussian LR uses an auxiliary real reference; Card-shadow ZK-MIA uses Card-derived shadows. "
        "Linear reconstruction assumes known nonsecret cohort attributes and target membership, "
        "testing 16 learner-distinct targets in both secret-bit worlds per seed."
    )
    colors = {"S1": ("778690", "F5F7F8"), "S2": ("4F79A7", "F0F5FA"),
              "S3": ("218B82", "EEF7F5"), "S4": ("8A72A6", "F5F2F8")}
    cells = summary.set_index(["dataset_family", "summary_level", "attack"])
    lines = [
        "% Requires array and colortbl; xcolor is already loaded by JLA_article.",
        r"\begin{table}[!ht]", r"\caption{" + caption + "}", r"\label{tab:rq2-card-disclosure}",
        r"\begingroup", r"\centering\small",
        r"\definecolor{CardSD}{HTML}{596A78}", r"\definecolor{CardSection}{HTML}{E6EDF2}",
    ]
    for profile, (ink, bg) in colors.items():
        lines.extend([rf"\definecolor{{Card{profile}}}{{HTML}}{{{ink}}}",
                      rf"\definecolor{{Card{profile}Bg}}{{HTML}}{{{bg}}}"])
    lines.extend([
        r"\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular}{@{}p{\dimexpr.12\linewidth-\tabcolsep\relax}>{\centering\arraybackslash}p{\dimexpr.28\linewidth-2\tabcolsep\relax}>{\centering\arraybackslash}p{\dimexpr.34\linewidth-2\tabcolsep\relax}>{\centering\arraybackslash}p{\dimexpr.26\linewidth-\tabcolsep\relax}@{}}", r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Membership inference (AUROC)}} & \textbf{Reconstruction} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-4}",
        r"\textbf{Profile} & Gaussian LR & Card-shadow ZK-MIA & Recovery (\%) \\", r"\midrule",
    ])
    n_displayed = 0
    for dindex, dataset in enumerate(DATASETS):
        if dindex:
            lines.append(r"\addlinespace[3pt]")
        lines.extend([
            r"\rowcolor{CardSection}",
            r"\multicolumn{4}{@{}l}{\rule{0pt}{12pt}\hspace{4pt}\textbf{" + DATASET_LABELS[dataset] + r"}} \\",
        ])
        for profile in PROFILES:
            lines.append(rf"\rowcolor{{Card{profile}Bg}}")
            row = [rf"\textcolor{{Card{profile}}}{{\rule{{1.5pt}}{{6.5pt}}}}\hspace{{4pt}}\textbf{{{profile}}}"]
            for attack in ["aggregate_gaussian_lr", "zk_mia", "linear_reconstruction"]:
                cell = cells.loc[(dataset, profile, attack)]
                digits = 1 if attack == "linear_reconstruction" else 3
                row.append(f"${cell['mean']:.{digits}f}$" + r"\,{\scriptsize\color{CardSD}$\pm" + f"{cell['sample_sd']:.{digits}f}" + "$}")
                n_displayed += 1
            lines.append(" & ".join(row) + r" \\")
    assert n_displayed == len(summary) == 36
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
                  r"\begin{minipage}{\linewidth}", r"\small " + note, r"\end{minipage}",
                  r"\endgroup", r"\end{table}"])
    write(TAB / "table_03_card_disclosure.tex", "\n".join(lines))
    write(TAB / "table_03_card_disclosure.txt", (caption + "\n\n" + note).replace("$\\pm$", "±").replace("\\%", "%").replace("--", "–"))
    return raw, summary


def build_cohort_figure() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = ROOT / "results/table_data/table_06_synthetic_disclosure.csv"
    all_data = pd.read_csv(source)
    raw = all_data[all_data.method.isin(METHODS) & all_data.endpoint.isin(ENDPOINTS)].copy()
    assert len(raw) == 8 * 3 * 3 * 4
    assert not raw.duplicated(["dataset_family", "method", "seed", "endpoint"]).any()
    assert raw[raw.endpoint.str.endswith("excess")].unit.eq("percentage points").all()
    raw.to_csv(DATA / "main_rq2_cohort_replicates.csv", index=False)
    summary = raw.groupby(["dataset_family", "method", "endpoint", "unit"], observed=True).display_value.agg(
        mean="mean", sample_sd="std", n_replicates="count",
    ).reset_index()
    assert summary.n_replicates.eq(3).all()
    summary.to_csv(DATA / "main_rq2_cohort_summary.csv", index=False)



    macro = raw.groupby(["method", "seed", "endpoint", "unit"], observed=True).display_value.mean().reset_index()
    macro_summary = macro.groupby(["method", "endpoint", "unit"], observed=True).display_value.agg(mean="mean", sample_sd="std").reset_index()
    old = pd.read_csv(DATA / "table_02_disclosure_summary.csv")
    chk = macro_summary.merge(old, on=["method", "endpoint", "unit"], suffixes=("_new", "_old"), validate="one_to_one")
    assert len(chk) == 32
    np.testing.assert_allclose(chk.mean_new, chk.mean_old, atol=1e-12)
    np.testing.assert_allclose(chk.sample_sd_new, chk.sample_sd_old, atol=1e-12)
    macro.to_csv(DATA / "main_rq2_cohort_macro_replicates.csv", index=False)
    macro_summary.to_csv(DATA / "main_rq2_cohort_macro_summary.csv", index=False)
    cells = summary.set_index(["dataset_family", "method", "endpoint"])
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4), sharey=True)
    fig.subplots_adjust(left=.18, right=.985, top=.86, bottom=.11, wspace=.18, hspace=.51)
    y = np.array([0., 1., 2.35, 3.35, 4.35, 5.7, 6.7, 7.7])
    endpoint_rows = [
        [("learned_mia_auroc", "Learned MIA (AUROC)", BLUE, "o", -.13),
         ("domias_auroc", "DOMIAS (AUROC)", TEAL, "s", .13)],
        [("inference_outcome_excess", "Outcome", RUST, "o", -.13),
         ("inference_protected_excess", "Protected attribute", PURPLE, "D", .13)],
    ]
    plotted = 0
    for row in range(2):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.axhspan(-.55, 1.55, color="#EEF5F4", zorder=0)
            ax.axhspan(1.85, 4.85, color="#FAFAFC", zorder=0)
            ax.axhspan(5.2, 8.2, color="#F0F3F5", zorder=0)
            ax.xaxis.grid(True)
            reference = .5 if row == 0 else 0
            ax.axvline(reference, color="#79858E", lw=.85, ls=(0, (3, 2)), zorder=1)
            for endpoint, _, color, marker, offset in endpoint_rows[row]:
                dd = pd.DataFrame([cells.loc[(dataset, method, endpoint)] for method in METHODS])
                ax.errorbar(dd["mean"], y + offset, xerr=dd.sample_sd, fmt=marker,
                            linestyle="none", markersize=3.5, color=color, ecolor=color,
                            markeredgecolor="white", markeredgewidth=.4,
                            elinewidth=.85, capsize=1.5, capthick=.7, zorder=3)
                plotted += len(dd)
                lower, upper = dd["mean"] - dd.sample_sd, dd["mean"] + dd.sample_sd
                xlo, xhi = (.41, .795) if row == 0 else (-9., 25.5)
                assert lower.min() >= xlo and upper.max() <= xhi, (dataset, endpoint, lower.min(), upper.max())
            ax.set_ylim(8.32, -.70)
            ax.set_yticks(y, [METHOD_LABELS[m] for m in METHODS])
            ax.tick_params(axis="y", length=0, labelsize=7.7, pad=5, labelleft=col == 0)
            ax.tick_params(axis="x", length=2.2, width=.55, pad=2.5, labelsize=7.8)
            ax.spines["left"].set_visible(False)
            if row == 0:
                ax.set_xlim(.41, .795)
                ax.set_xticks([.45, .55, .65, .75])
                ax.set_title(f"{chr(65 + col)}  {DATASET_LABELS[dataset]}", loc="left", fontweight="bold", pad=7)
            else:
                ax.set_xlim(-9, 25.5)
                ax.set_xticks([-5, 0, 10, 20])
                ax.set_xlabel("Inference excess (pp)", labelpad=3)
                ax.set_title(f"{chr(68 + col)}  {DATASET_LABELS[dataset]}", loc="left", fontweight="bold", pad=7)
    assert plotted == len(summary) == 96
    for row, anchor in [(0, 1.005), (1, .505)]:
        handles = [Line2D([], [], color=color, marker=marker, lw=.85, markersize=4,
                          label=label) for _, label, color, marker, _ in endpoint_rows[row]]
        handles.append(Line2D([], [], color="#79858E", lw=.85, ls=(0, (3, 2)),
                              label="Chance (0.50)" if row == 0 else "No excess (0 pp)"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.58, anchor),
                   ncol=3, frameon=False, handlelength=1.7, columnspacing=1.3,
                   fontsize=7.8)
    fig.savefig(FIG / "fig_04_cohort_disclosure.pdf", bbox_inches="tight", pad_inches=.035)
    fig.savefig(FIG / "fig_04_cohort_disclosure.png", bbox_inches="tight", pad_inches=.035)
    plt.close(fig)
    caption = (
        "Disclosure from generated cohorts. Points and whiskers show means and sample SD across three "
        "seeds, separately for each dataset. (A--C) Learned MIA and DOMIAS membership AUROC; dashed lines "
        "mark chance (.50). (D--F) Controlled outcome and protected-attribute inference excess, defined "
        "as training-minus-learner-disjoint-control success in percentage points (pp); dashed lines mark "
        "zero excess. The protected attribute is sex for UCI and gender for OULAD/HarvardX. "
        "$\\dagger$ marks row-trained generators; SUMMIT uses the indicated profile and the LLMs use S4. "
        "Learned MIA uses learner-disjoint membership cross-validation; DOMIAS additionally uses a real "
        "auxiliary reference. Candidate pools are matched across generators within each attack. These "
        "empirical cohort attacks differ from paired-secret Card reconstruction in "
        "Table~\\ref{tab:rq2-card-disclosure} and provide no formal privacy guarantee."
    )
    write(FIG / "fig_04_cohort_disclosure.tex", "\n".join([
        r"\begin{figure}[!ht]", r"\centering",
        r"\includegraphics[width=\linewidth]{figures/fig_04_cohort_disclosure.pdf}",
        r"\caption{" + caption + "}", r"\label{fig:rq2-cohort-disclosure}", r"\end{figure}",
    ]))
    write(FIG / "fig_04_cohort_disclosure.txt", caption.replace("$\\dagger$", "†").replace("--", "–").replace(r"Table~\ref{tab:rq2-card-disclosure}", "the Card-disclosure table"))
    return raw, summary


def main() -> None:
    for destination in (FIG, TAB, DATA):
        destination.mkdir(parents=True, exist_ok=True)
    style()
    card_raw, card_summary = build_profile_table()
    cohort_raw, cohort_summary = build_cohort_figure()
    audit = {
        "source_card_rows": len(card_raw), "card_summary_rows": len(card_summary),
        "cohort_replicate_rows": len(cohort_raw), "cohort_dataset_summary_rows": len(cohort_summary),
        "validated_against_existing_audited_summaries": True,
        "uncertainty": "sample SD across seed 0, 1, 2 (ddof=1)",
        "cohort_main_figure_aggregation": "separate datasets; all 96 mean/SD endpoint cells shown",
        "active_outputs": ["table_03_card_disclosure", "fig_04_cohort_disclosure"],
        "reconstruction_metric": "paired-secret accuracy, percent; 16 targets in both bit worlds per seed",
        "no_models_or_attacks_rerun": True,
    }
    write(DATA / "main_rq2_build_audit.json", json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
