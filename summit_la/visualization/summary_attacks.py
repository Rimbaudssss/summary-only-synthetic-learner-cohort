"""Three aggregate-release attacks, with distinct membership/secret metrics."""

from __future__ import annotations

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summit_la.artifacts import resolve_artifact_path
from summit_la.visualization.captions import write_figure_caption

FIGURE_STEM = "fig_06_summary_disclosure"
TABLE_STEM = "supp_table_09_summary_attacks"
DATASETS = ["UCI", "OULAD", "MOOC"]
LEVELS = ["S1", "S2", "S3", "S4"]
STYLES = {
    "aggregate_gaussian_lr": "Gaussian LR",
    "zk_mia": "ZK-MIA",
    "linear_reconstruction": "Linear reconstruction",
}
METRICS = {
    name: (
        "paired_secret_accuracy"
        if name == "linear_reconstruction"
        else "membership_auroc"
    )
    for name in STYLES
}


def load_summary_attacks(root, *, verify_replay_inputs: bool = False) -> pd.DataFrame:
    """Verify public result artifacts, optionally checking replay data and sources."""
    folder = root / "outputs/main/summary_attacks"
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    if (
        audit["status"] != "passed"
        or audit["n_cards"] != 36
        or audit.get("n_comparisons") != 108
    ):
        raise ValueError("Direct Summary Card audit incomplete")
    if protocol["attacks"] != list(STYLES):
        raise ValueError("Recent-attack evaluation has not completed")
    hashes = {
        "outputs/main/summary_attacks/protocol.json": audit["protocol_sha256"],
        "outputs/main/summary_attacks/attack_metrics.csv": audit["metrics_sha256"],
        **audit["preserved_files"],
    }
    if verify_replay_inputs:
        hashes.update(audit["inputs_sha256"])
        hashes.update(protocol["implementation_sha256"])
    for name, expected in hashes.items():
        path = resolve_artifact_path(root, name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Summary attack audited input changed: {name}")
    rows = pd.read_csv(folder / "attack_metrics.csv")
    validate(rows)
    return rows


def validate(rows):
    if set(rows.attack) != set(STYLES):
        raise ValueError("Exactly three selected direct aggregate attacks required")
    keys = ["dataset_family", "summary_level", "seed", "attack"]
    expected = {
        (ds, tier, seed, attack)
        for ds in DATASETS
        for tier in LEVELS
        for seed in range(3)
        for attack in STYLES
    }
    if (
        len(rows) != 108
        or set(rows[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Exactly 3 attacks x 3 datasets x 4 tiers x 3 seeds required")
    if (
        not rows.query_totals_verified.all()
        or not rows.primary_value.between(0, 1).all()
    ):
        raise ValueError("Unverified or missing attack outcomes")
    for name, metric in METRICS.items():
        part = rows[rows.attack.eq(name)]
        if set(part.primary_metric) != {metric}:
            raise ValueError(
                "Membership AUROC and secret accuracy must not be conflated"
            )
    for _, group in rows.groupby(["dataset_family", "seed"]):
        for name in ("member_fingerprint", "nonmember_fingerprint"):
            if group[name].nunique() != 1:
                raise ValueError(
                    "Tier comparisons require identical learner splits/pools"
                )
    mia = rows[rows.attack.ne("linear_reconstruction")]
    if not mia.tpr_at_fpr_01.between(0, 1).all():
        raise ValueError("Membership low-FPR results incomplete")


def figure_summary_disclosure(rows, output, data):
    """Show all three Card attacks; separate metrics and retain seed variation."""
    validate(rows)
    exported = rows.copy()
    reconstruction = rows.attack.eq("linear_reconstruction")
    exported["display_value"] = rows.primary_value * np.where(reconstruction, 100, 1)
    exported["display_unit"] = np.where(reconstruction, "percent", "AUROC")
    exported["exploratory_protocol"] = rows.attack.eq("zk_mia")
    data.mkdir(parents=True, exist_ok=True)
    exported.to_csv(data / f"{FIGURE_STEM}.csv", index=False)
    with plt.rc_context({"font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 3, figsize=(7.4, 4.5), sharex=True)
        fig.subplots_adjust(left=0.16, right=0.99, top=0.91, bottom=0.07,
                            wspace=0.19, hspace=0.51)
        colors = {"UCI": "#275D82", "OULAD": "#D97706", "MOOC": "#16857A"}
        for row_index, attack in enumerate(STYLES):
            part = exported[exported.attack.eq(attack)]
            is_secret = attack == "linear_reconstruction"
            baseline = 50 if is_secret else 0.5

            scale = 100 if is_secret else 1
            grouped = part.groupby(["dataset_family", "summary_level"]).display_value
            means, sds = grouped.mean(), grouped.std(ddof=1)
            lower = min(float(part.display_value.min()), float((means - sds).min()))
            upper = max(float(part.display_value.max()), float((means + sds).max()))
            limits = (min(0.35 * scale, lower - 0.025 * scale),
                      max(0.65 * scale, upper + 0.025 * scale))
            for col_index, dataset in enumerate(DATASETS):
                ax = axes[row_index, col_index]
                block = part[part.dataset_family.eq(dataset)]
                points = block.pivot(index="seed", columns="summary_level",
                                     values="display_value").loc[range(3), LEVELS]
                x = np.arange(4)
                ax.axhline(baseline, color="#9AA3AA", linestyle="--",
                           linewidth=0.8, zorder=0)
                ax.errorbar(x, points.mean(axis=0), yerr=points.std(axis=0, ddof=1),
                            fmt="o-", color=colors[dataset], markersize=4.5,
                            linewidth=1.3, elinewidth=1.1, capsize=3, zorder=3)
                for seed, offset in enumerate((-0.09, 0, 0.09)):
                    ax.scatter(x + offset, points.loc[seed], s=11, marker="o",
                               facecolors="white", edgecolors=colors[dataset],
                               linewidths=0.6, alpha=0.65, zorder=2)
                ax.set_xlim(-0.3, 3.3)
                ax.set_ylim(*limits)
                ax.set_xticks(x, LEVELS)
                ax.tick_params(axis="x", labelbottom=True, length=0, pad=4)
                ax.set_yticks([40, 50, 60] if is_secret else [0.4, 0.5, 0.6])
                ax.tick_params(axis="y", length=2.5)
                if col_index:
                    ax.tick_params(axis="y", labelleft=False)
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
                for spine in ("left", "bottom"):
                    ax.spines[spine].set_color("#B5BDC4")
                    ax.spines[spine].set_linewidth(0.65)
                if row_index == 0:
                    ax.set_title(dataset, fontsize=11, fontweight="bold", pad=17)
                if col_index == 0:
                    label = ("ZK-MIA†" if attack == "zk_mia" else
                             "Linear\nreconstruction" if is_secret else "Gaussian LR")
                    ax.set_ylabel(label, rotation=0, ha="right", va="center",
                                  labelpad=15, fontweight="bold")
                    ax.text(0, 1.06, "Accuracy (%)" if is_secret else "Membership AUROC",
                            transform=ax.transAxes, fontsize=8, va="bottom")
        output.mkdir(parents=True, exist_ok=True)
        write_figure_caption(output, FIGURE_STEM)
        for suffix in ("pdf", "png"):
            fig.savefig(output / f"{FIGURE_STEM}.{suffix}", dpi=400,
                        bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def write_summary_attack_table(rows, tables, data):
    validate(rows)
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{Three statistical-release attacks across all datasets and S1--S4. Gaussian LR (ACSAC 2020) and ZK-MIA$^\dagger$ (PoPETs 2024) report membership AUROC (mean $\pm$ sample SD over three seeds) and mean TPR at empirical 1\% FPR. Linear reconstruction (USENIX Security 2024) instead reports paired-secret recovery accuracy in percent (mean $\pm$ sample SD), with a fixed .5 decision threshold. Each seed uses 16 learner-distinct, unique-X targets and both secret-bit worlds (32 trials); any population-only prediction unchanged across the pair achieves exactly 50\%. Reconstruction assumes knowledge of all nonsecret cohort rows; ZK uses no real auxiliary reference. These are mixed-table/direct-Card adaptations, not exact replicas of the original benchmark experiments. Different threat models and metrics must not be ranked as interchangeable leakage rates. $\dagger$ ZK-MIA pools targets on fixed releases rather than the source's per-target repeated-release evaluation; an OUT-only feature-screening edge case remains unresolved, so these results are exploratory. The bounded first-shadow diagnostic found no removed candidate effect in the current 36 Cards, which does not prove the screening rule correct or explain the current low AUROCs. The CSV retains every seed, query coverage, low-FPR operating points, and conditional uncertainty.}",
        r"\label{tab:summary-attacks}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Gaussian LR} & \multicolumn{2}{c}{ZK-MIA$^\dagger$} & Reconstruction \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
        r"Data & Tier & AUROC & TPR (\%) & AUROC & TPR (\%) & Secret acc. (\%) \\",
        r"\midrule",
    ]
    for ds in DATASETS:
        for i, tier in enumerate(LEVELS):
            values = [ds if i == 0 else "", tier]
            for attack in STYLES:
                cell = rows[
                    (rows.dataset_family == ds)
                    & (rows.attack == attack)
                    & (rows.summary_level == tier)
                ]
                if attack == "linear_reconstruction":
                    values.append(
                        f"${100 * cell.primary_value.mean():.2f} \\pm {100 * cell.primary_value.std():.2f}$"
                    )
                else:
                    values.extend(
                        [
                            f"${cell.primary_value.mean():.3f} \\pm {cell.primary_value.std():.3f}$",
                            f"{100 * cell.tpr_at_fpr_01.mean():.2f}",
                        ]
                    )
            lines.append(" & ".join(values) + r" \\")
        if ds != DATASETS[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tables.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    (tables / f"{TABLE_STEM}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows.to_csv(data / f"{TABLE_STEM}.csv", index=False)
