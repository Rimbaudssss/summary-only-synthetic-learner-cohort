"""Rebuild RQ1 figures/tables from retained evaluation results, without fitting."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from summit_la.visualization.fidelity import MAIN_METHODS, ROW_METHODS, _load_cards, _moment_key, prepare_main_fidelity_data

OUT = ROOT / "results/revised"
DATASETS = ["UCI", "OULAD", "MOOC"]
MODELS = ["logistic", "mlp", "lightgbm"]
LEVELS = ["S1", "S2", "S3", "S4"]
COLORS = ["#93A0AA", "#4F79A7", "#218B82", "#8A72A6"]
INK, GRID = "#23333D", "#E5EBEF"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8.7, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "legend.fontsize": 7.2, "axes.linewidth": .75, "lines.linewidth": 1,
        "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#B9C6CD")
    ax.tick_params(length=2.5, width=.65, pad=3)
    ax.grid(axis="y", color=GRID, linewidth=.55, zorder=0)
    ax.set_axisbelow(True)


def save_figure(fig, stem, caption, label):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{stem}.{suffix}", dpi=350, bbox_inches="tight", pad_inches=.055)
    (folder / f"{stem}.tex").write_text(
        "\\begin{figure}[!ht]\n\\centering\n"
        + f"\\includegraphics[width=\\linewidth]{{figures/{stem}.pdf}}\n"
        + "\\caption{" + caption + "}\n\\label{" + label + "}\n\\end{figure}\n",
        encoding="utf-8", newline="\n")
    (folder / f"{stem}.txt").write_text(caption.replace(r"\%", "%").replace("$", "") + "\n", encoding="utf-8", newline="\n")
    plt.close(fig)


def estimate(mean, sd, digits=3):
    return f"${mean:.{digits}f}\\pm{sd:.{digits}f}$"


def scientific(value):
    text = f"{value:.4g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return "$" + mantissa + r"\times10^{" + str(int(exponent)) + "}$"
    return "$" + text + "$"


def save_table(stem, caption, label, columns, header, rows):
    text = [r"\begin{table}[!ht]", "\\caption{" + caption + "}",
            "\\label{" + label + "}", r"\centering\small",
            r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.08}",
            "\\begin{tabular}{@{}" + columns + "@{}}", r"\toprule", header + r" \\", r"\midrule"]
    text += rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    folder = OUT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.tex").write_text("\n".join(text), encoding="utf-8", newline="\n")


def source_models():
    raw = pd.read_csv(ROOT / "outputs/main/reports/supp_tables/raw_model_metrics.csv", low_memory=False)
    raw = raw[raw.downstream_model.isin(MODELS)].copy()
    selected = raw[raw.run.eq(raw.dataset_family.str.lower() + "_summary_grid")
                   & (raw.method.eq("real") | (raw.method.eq("summit") & raw.summary_level.isin(LEVELS)))].copy()
    keys = ["dataset_family", "seed", "summary_level", "method", "downstream_model"]
    if selected.duplicated(keys).any() or len(selected) != 135:
        raise ValueError("Expected 108 SUMMIT and 27 Real model rows")
    if not selected.evaluation_status.eq("ok").all() or not selected.group_overlap_count.eq(0).all():
        raise ValueError("Invalid predictive evaluations")
    if selected.groupby(["dataset_family", "seed"])[["train_group_fingerprint", "test_group_fingerprint"]].nunique().ne(1).any().any():
        raise ValueError("Profiles must use paired learner splits")
    return raw, selected


def predictive_profiles(selected):
    metrics = ["auroc", "auprc", "brier", "ece", "test_target_positive_rate"]
    seeds = selected.groupby(["dataset_family", "seed", "summary_level", "method"], as_index=False)[metrics].mean()
    long = seeds.melt(id_vars=["dataset_family", "seed", "summary_level", "method"], var_name="metric", value_name="value")
    summary = long.groupby(["dataset_family", "summary_level", "method", "metric"]).value.agg(mean="mean", sample_sd="std", n="count").reset_index()
    seeds.to_csv(OUT / "data/rq1_predictive_replicates.csv", index=False, lineterminator="\n")
    summary.to_csv(OUT / "data/rq1_predictive_summary.csv", index=False, lineterminator="\n")
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.8))
    for row, metric in enumerate(["auroc", "auprc"]):
        for col, dataset in enumerate(DATASETS):
            ax = axes[row, col]
            part = summary[(summary.dataset_family == dataset) & (summary.metric == metric)]
            values = part[part.method.eq("summit")].set_index("summary_level").loc[LEVELS]
            baseline = part[part.method.eq("real")].iloc[0]
            ax.axhline(baseline["mean"], color=INK, linewidth=.85, linestyle=(0, (4, 2)))
            ax.axhspan(baseline["mean"] - baseline.sample_sd, baseline["mean"] + baseline.sample_sd, color=INK, alpha=.045, linewidth=0)
            ax.annotate(f"Real {baseline['mean']:.3f}", (3.24, baseline["mean"]), xytext=(-1, 4),
                        textcoords="offset points", ha="right", va="bottom", fontsize=6.1, color="#536670")
            reference = .5 if metric == "auroc" else seeds[seeds.dataset_family.eq(dataset)].test_target_positive_rate.mean()
            ax.axhline(reference, color="#87919A", linewidth=.8, linestyle=":")
            ax.plot(range(4), values["mean"], color="#9AA8B0", linewidth=1.1, zorder=2)
            for x, level in enumerate(LEVELS):
                v = values.loc[level]
                points = seeds[(seeds.dataset_family == dataset) & (seeds.summary_level == level)].sort_values("seed")[metric]
                ax.scatter(x + np.linspace(-.055, .055, 3), points, s=12, color=COLORS[x], alpha=.30, zorder=3)
                ax.errorbar(x, v["mean"], yerr=v.sample_sd, fmt="o", color=COLORS[x], markersize=4.7,
                            markeredgecolor="white", markeredgewidth=.45, capsize=2, elinewidth=.85, zorder=4)
            ax.set_xticks(range(4), LEVELS)
            for tick, color in zip(ax.get_xticklabels(), COLORS):
                tick.set_color(color)
                tick.set_fontweight("bold")
            ax.set_xlim(-.25, 3.25)
            if metric == "auroc":
                ax.set_ylim(.34, .88)
                ax.set_yticks([.4, .5, .6, .7, .8])
            else:
                ax.set_ylim(.1, .95)
                ax.set_yticks([.2, .4, .6, .8])
            if row == 0:
                ax.set_title(dataset, fontweight="bold", pad=9)
            if col == 0:
                ax.set_ylabel("AUROC" if metric == "auroc" else "Average precision")
            else:
                ax.tick_params(labelleft=False)
            ax.text(-.12, 1.02, chr(65 + row * 3 + col), transform=ax.transAxes, fontweight="bold", fontsize=8.5)
            clean(ax)
    fig.legend(handles=[Line2D([], [], color=INK, linestyle=(0, (4, 2)), label="Real training (band: sample SD)"),
                        Line2D([], [], color="#87919A", linestyle=":", label="Chance AUROC / positive prevalence")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.53, -.005), fontsize=7)
    fig.text(.535, .10, "Summary Card profile", ha="center", fontsize=7.7, color=INK)
    fig.subplots_adjust(left=.075, right=.99, bottom=.19, top=.91, hspace=.31, wspace=.17)
    save_figure(fig, "fig_01_predictive_utility",
                "Predictive utility across S1--S4. Columns show UCI, OULAD and MOOC; rows show AUROC and average precision. Each seed first averages LR, MLP and LightGBM. Small points show three seeds with learner-disjoint training/holdout splits; large points and whiskers are their mean and sample SD. Dashed lines and shaded bands show paired Real-trained means and sample SD. Dotted lines show AUROC .50 and each task's positive prevalence, respectively. Average precision is reported on its original scale, with prevalence shown to contextualise class imbalance.",
                "fig:rq1-predictive-utility")
    return seeds, summary


def canonical_rows(name):
    frame = pd.read_csv(ROOT / "outputs/main/reports/supp_tables" / name, low_memory=False)
    suffix = frame.method.map({m: "_s4_tabddpm_reference" if m == "tabddpm" else "_s4_raw_references" if m in ROW_METHODS else "_summary_grid" for m in MAIN_METHODS})
    return frame[frame.run.eq(frame.dataset_family.str.lower() + suffix) & frame.reference_summary_level.eq("S4")].copy()


def fidelity_metrics():
    main = prepare_main_fidelity_data(ROOT)
    counts = canonical_rows("raw_summary_fidelity.csv")
    numeric = canonical_rows("raw_numeric_fidelity.csv")
    cards = _load_cards(ROOT)
    records = []
    for row in main.itertuples(index=False):
        masks = lambda frame: (frame.dataset_family == row.dataset_family) & (frame.seed == row.seed) & (frame.method == row.method)
        cat, num = counts[masks(counts)], numeric[masks(numeric)].copy()
        card = cards[row.dataset_family, row.seed]["card"]
        if cat.table.duplicated().any() or set(cat.table) != set(card["tables"]):
            raise ValueError("Incomplete categorical reference tables")
        for cell in cat.itertuples():
            reference = card["tables"][cell.table]["counts"]
            if cell.released_cells != len(reference) or cell.released_reference_mass != sum(r["count"] for r in reference):
                raise ValueError("Categorical cells differ from the shared S4 reference")
        moments = {_moment_key(m["feature"], m.get("group_dims", ""), m.get("at_risk")): m for m in card["numeric_moments"] if m.get("group_dims", "") != "GLOBAL_CORRELATION"}
        scale = np.array([float(moments[_moment_key(n.feature, n.group_dims, n.at_risk)].get("std", 0) or 0) for n in num.itertuples()])
        scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.)
        num["std_scaled_error"] = num.std_abs_error.to_numpy() / scale
        record = row._asdict()
        for key, prefix in [("marginal_l1", "marginal::"), ("outcome_l1", "group_outcome::"), ("joint_l1", "intersection::")]:
            part = cat[cat.table.str.startswith(prefix)]
            if part.empty or not np.isfinite(part.released_cell_normalized_l1).all():
                raise ValueError("Required categorical relationship cells are missing")
            record[key] = part.released_cell_normalized_l1.mean()
        target = num[num.group_dims.eq("at_risk")]
        record["target_std_error"] = target.std_scaled_error.mean()
        record["target_missing_error"] = target.missing_rate_error.mean()
        record["categorical_coverage"] = len(cat) / len(card["tables"])
        records.append(record)
    detail = pd.DataFrame(records)
    detail.to_csv(OUT / "data/rq1_generator_fidelity_replicates.csv", index=False, lineterminator="\n")
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.4), sharey=True)
    family_colors = {"summit": "#218B82", "llm_chatgpt": "#3D5C86", "llm_deepseek": "#6087B2",
                     "llm_grok": "#91A9C6", "ctgan": "#D19970", "tvae": "#B77C57", "tabddpm": "#8D5D48"}
    styled_methods = {key: (label, family_colors[key], marker) for key, (label, _, marker) in MAIN_METHODS.items()}
    for r, (metric, xlabel) in enumerate([("target_mean_error", "Mean error / ref. SD"), ("joint_l1", "Selected joint-count error")]):
        for c, dataset in enumerate(DATASETS):
            ax = axes[r, c]
            part = detail[detail.dataset_family.eq(dataset)]
            ax.axhline(.5, color="#B0BDC5", lw=.65, ls=(0, (2, 3)), zorder=1)
            for method, (label, color, marker) in styled_methods.items():
                vals = part[part.method.eq(method)]
                hollow = method in ROW_METHODS
                ax.scatter(vals[metric], vals.auroc, s=11, marker=marker, facecolors="none" if hollow else color,
                           edgecolors=color if hollow else "none", linewidths=.6, alpha=.30, zorder=2)
                ax.scatter(vals[metric].mean(), vals.auroc.mean(), s=71 if method == "summit" else 30,
                           marker=marker, facecolors="white" if hollow else color, edgecolors=color if hollow else "white",
                           linewidths=1 if hollow else .4, zorder=5)
            ax.set_xscale("symlog", linthresh=.001, linscale=.7)
            xmax = max(.01, float(part[metric].max()) * 1.25)
            ax.set_xlim(-.00018, xmax)
            ax.set_xticks([x for x in [0, .001, .01, .1, 1, 5, 10] if x <= xmax])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.set_ylim(.42, .84)
            ax.set_yticks([.45, .55, .65, .75])
            ax.set_xlabel(xlabel + " ↓", labelpad=5, fontsize=7.3)
            if r == 0:
                ax.set_title(dataset, fontweight="bold", pad=8)
            if c == 0:
                ax.set_ylabel("Holdout AUROC ↑")
            ax.text(-.12, 1.02, chr(65 + r * 3 + c), transform=ax.transAxes, fontweight="bold", fontsize=8.5)
            clean(ax)
    short = {"summit": "SUMMIT (S4)", "llm_chatgpt": "ChatGPT", "llm_deepseek": "DeepSeek", "llm_grok": "Grok"}
    handles = {method: Line2D([], [], marker=marker, linestyle="", color=color, markersize=6 if method == "summit" else 4.3,
                             markerfacecolor="white" if method in ROW_METHODS else color, label=short.get(method, label))
               for method, (label, color, marker) in styled_methods.items()}
    for x, title, group in [(.07, "Reconstruction · S4 Card", ["summit"]),
                            (.38, "Prompted LLMs · S4 Card", ["llm_chatgpt", "llm_deepseek", "llm_grok"]),
                            (.72, "Neural generators · real rows", ["ctgan", "tvae", "tabddpm"])]:
        legend = fig.legend(handles=[handles[m] for m in group], loc="upper left", bbox_to_anchor=(x, .175),
                            frameon=False, title=title, title_fontsize=6.8, fontsize=6.9,
                            borderaxespad=0, labelspacing=.28, handletextpad=.55, handlelength=1.1)
        legend._legend_box.align = "left"
    fig.subplots_adjust(left=.075, right=.99, top=.92, bottom=.26, hspace=.39, wspace=.17)
    save_figure(fig, "fig_02_fidelity_transfer",
                "Reconstruction quality and predictive transfer across seven generators. SUMMIT and three LLMs use S4 Cards; CTGAN, TVAE and TabDDPM use learner training records. All methods share each replicate's S4 statistical reference and real holdout. Top panels report outcome-conditioned numerical-mean error divided by released SD (scale one for SD at most $10^{-9}$). Bottom panels report absolute count errors summed over released selected categorical-intersection--outcome cells, divided by cohort size, then averaged equally over intersection tables; suppressed cells are excluded. Small markers show three seeds; large markers show their means. AUROC is the within-seed LR/MLP/LightGBM mean; dotted lines mark .50. Filled markers denote Card access and hollow markers learner-row access. Both horizontal axes preserve zero with a symmetric-log scale linear through .001. These selected errors do not measure complete joint-distribution recovery. Full LLM versions are listed in Table~\\ref{tab:rq1-generator-utility}.",
                "fig:rq1-fidelity-transfer")
    return detail


def utility_table(raw):
    canonical = canonical_rows("raw_model_metrics.csv")
    canonical = canonical[canonical.downstream_model.isin(MODELS)].copy()
    real = raw[raw.method.eq("real") & raw.run.eq(raw.dataset_family.str.lower() + "_summary_grid")].copy()
    all_rows = pd.concat([canonical, real], ignore_index=True)
    metrics = ["auroc", "auprc", "brier", "ece"]
    keys = ["dataset_family", "seed", "method"]
    if all_rows.duplicated(keys + ["downstream_model"]).any() or len(all_rows) != 216:
        raise ValueError("Generator benchmark must have eight methods and three models per replicate")
    seeds = all_rows.groupby(keys, as_index=False)[metrics].mean()
    long = seeds.melt(id_vars=keys, var_name="metric", value_name="value")
    summary = long.groupby(["dataset_family", "method", "metric"]).value.agg(mean="mean", sample_sd="std", n="count").reset_index()
    summary.to_csv(OUT / "data/rq1_generator_utility_summary.csv", index=False, lineterminator="\n")
    seeds.to_csv(OUT / "data/rq1_generator_utility_replicates.csv", index=False, lineterminator="\n")
    index = summary.set_index(["dataset_family", "method", "metric"])
    order = ["real"] + list(MAIN_METHODS)
    labels = {method: item[0] for method, item in MAIN_METHODS.items()} | {"real": "Real training"}
    rows = []
    for dataset in DATASETS:
        for i, method in enumerate(order):
            cell = dataset if i == 0 else ""
            label = labels[method] + (r" $\dagger$" if method in ROW_METHODS else "")
            values = [estimate(index.loc[(dataset, method, metric), "mean"], index.loc[(dataset, method, metric), "sample_sd"]) for metric in ["auroc", "auprc", "brier"]]
            rows.append(" & ".join([cell, label] + values) + r" \\")
        if dataset != DATASETS[-1]:
            rows.append(r"\addlinespace[3pt]")
    save_table("table_01_generator_utility",
               "Predictive utility of S4 Card-based generators and learner-row references. Cells report the mean $\\pm$ sample SD across three replicates, after averaging LR, MLP and LightGBM within each seed. Average precision (AP) measures precision--recall performance; Brier score measures squared probability error. Higher AUROC/AP and lower Brier are better. $\\dagger$ denotes generators fitted to learner training records; SUMMIT and the LLMs use S4 Cards. Real training is the paired contextual reference.",
               "tab:rq1-generator-utility", "llccc", r"Data & Training source & AUROC $\uparrow$ & AP $\uparrow$ & Brier $\downarrow$", rows)


def supplementary_calibration(seeds, summary):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.05))
    for r, metric in enumerate(["brier", "ece"]):
        for c, dataset in enumerate(DATASETS):
            ax = axes[r, c]
            data = summary[(summary.dataset_family == dataset) & (summary.metric == metric)]
            values = data[data.method.eq("summit")].set_index("summary_level").loc[LEVELS]
            baseline = data[data.method.eq("real")].iloc[0]
            ax.axhline(baseline["mean"], color=INK, linestyle=(0, (4, 2)), linewidth=.9)
            ax.plot(range(4), values["mean"], color="#87919A", linewidth=.8)
            for x, level in enumerate(LEVELS):
                row = values.loc[level]
                ax.errorbar(x, row["mean"], yerr=row.sample_sd, fmt="o", color=COLORS[x], markersize=4, capsize=2, elinewidth=.8)
            ax.set_xticks(range(4), LEVELS)
            ax.set_xlim(-.25, 3.25)
            ax.set_ylim(0, .32 if metric == "brier" else .35)
            if c == 0:
                ax.set_ylabel("Brier score" if r == 0 else "ECE")
            else:
                ax.tick_params(labelleft=False)
            if r == 0:
                ax.set_title(dataset, fontweight="bold")
            else:
                ax.set_xlabel("Summary Card profile")
            ax.text(-.12, 1.02, chr(65 + r * 3 + c), transform=ax.transAxes, fontweight="bold", fontsize=8.5)
            clean(ax)
    fig.subplots_adjust(left=.08, right=.99, bottom=.14, top=.93, hspace=.27, wspace=.17)
    save_figure(fig, "supp_fig_03_probability_quality",
                "Probability quality across S1--S4. Brier score is mean squared probability error; ECE is the frequency-weighted absolute difference between mean predicted risk and outcome frequency in ten equal-width bins. Lower is better. Points and whiskers report mean and sample SD across three replicates after averaging the three downstream models within each seed. Dashed lines show paired Real-trained means. These diagnostics evaluate the saved predictions without post-hoc recalibration.",
                "fig:supp-probability-quality")


def supplementary_fidelity_table(detail):
    metrics = ["marginal_l1", "outcome_l1", "joint_l1", "target_mean_error", "target_std_error"]
    summary = detail.groupby(["dataset_family", "method"])[metrics].mean()
    rows = []
    short = {"llm_chatgpt": "ChatGPT", "llm_deepseek": "DeepSeek", "llm_grok": "Grok"}
    for dataset in DATASETS:
        for i, method in enumerate(MAIN_METHODS):
            vals = summary.loc[(dataset, method)]
            rows.append(" & ".join([dataset if i == 0 else "", short.get(method, MAIN_METHODS[method][0])] + [scientific(vals[m]) for m in metrics]) + r" \\")
        if dataset != DATASETS[-1]:
            rows.append(r"\addlinespace[3pt]")
    save_table("supp_table_01_fidelity_components",
               "Fidelity components for the seven main generators, evaluated against each replicate's S4 Card. Entries are three-seed means. Cat. marginal, Cat. outcome and Joint are normalised L1 errors averaged over the corresponding released count tables. Num. mean and Num. SD are outcome-conditioned errors divided by released SD (scale one when SD is at most $10^{-9}$). All cells are evaluated; categorical and numerical reference coverage is 1 for all included cohorts. Lower is better. Full precision, per-seed coverage and missingness errors are included in the companion CSV.",
               "tab:supp-fidelity-components", "llccccc",
               r"Data & Generator & Cat. marginal & Cat. outcome & Joint & Num. mean & Num. SD", rows)


def numeric_control():
    from scripts.build_result_figures import plot_numeric_evidence_with_profiles

    import scripts.build_result_figures as legacy
    rows = pd.read_csv(ROOT / "results/figure_data/fig_04_numeric_evidence_attribution.csv")
    original = legacy.save_figure
    def redirected(fig, output_dir, stem):
        fig.set_size_inches(7.1, 3.5)
        for legend in fig.legends:
            for text in legend.get_texts():
                text.set_fontsize(7.2)
        for index, ax in enumerate(fig.axes):
            for text in ax.texts:
                text.set_fontsize(7.2)
                text.set_position((.99, .985))
                text.set_verticalalignment("top")
            ax.set_title("", loc="left")
            ax.set_title(["OULAD", "MOOC"][index], fontweight="bold", pad=8)
            ax.text(-.12, 1.02, chr(65 + index), transform=ax.transAxes, fontweight="bold", fontsize=8.5)
            clean(ax)
        save_figure(fig, "supp_fig_01_numeric_evidence",
                    "Information-profile context and the S3 numerical-evidence control. SUMMIT S1, SUMMIT S2, S3 with numerical evidence disabled and full S3 use the same learner splits. Panels show the three downstream models and their within-seed macro average. Small points show three replicates; emphasized points and whiskers show mean and sample SD. Only the two S3 conditions retain the same Card, joint compiler and sampling procedure, and only those conditions are linked. S1/S2 provide information-profile comparisons. The controlled experiment applies to OULAD and MOOC, where the joint compiler is active.",
                    "fig:supp-numeric-evidence")
    legacy.save_figure = redirected
    try:
        plot_numeric_evidence_with_profiles(rows, OUT / "figures")
    finally:
        legacy.save_figure = original
    rows.to_csv(OUT / "data/supp_numeric_evidence.csv", index=False, lineterminator="\n")


def common_reference_profiles():
    rows = pd.read_csv(OUT / "data/rq1_profile_fidelity_common_reference.csv")
    if len(rows) != 36 or rows.duplicated(["dataset_family", "seed", "summary_level"]).any():
        raise ValueError("The fixed-reference fidelity view requires all 36 cohorts")
    measures = [
        ("outcome_l1", "Feature-outcome\ncount error"),
        ("target_mean_error", "Conditional mean\nerror / reference SD"),
        ("target_std_error", "Conditional SD\nerror / reference SD"),
        ("intersection_l1", "Selected joint\ncount error"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(7.1, 6.7))
    summaries = []
    for r, (metric, title) in enumerate(measures):
        grouped = rows.groupby(["dataset_family", "summary_level"])[metric].agg(mean="mean", sample_sd="std", n="count").reset_index()
        grouped["metric"] = metric
        summaries.append(grouped)
        largest = (grouped["mean"] + grouped.sample_sd).max()
        for c, dataset in enumerate(DATASETS):
            ax = axes[r, c]
            values = grouped[grouped.dataset_family.eq(dataset)].set_index("summary_level").loc[LEVELS]
            ax.plot(range(4), values["mean"], color="#87919A", linewidth=.85)
            for x, level in enumerate(LEVELS):
                row = values.loc[level]
                seed = rows[(rows.dataset_family == dataset) & (rows.summary_level == level)].sort_values("seed")
                ax.scatter(x + np.linspace(-.05, .05, 3), seed[metric], s=9, color=COLORS[x], alpha=.3, zorder=3)
                ax.errorbar(x, row["mean"], yerr=row.sample_sd, fmt="o", color=COLORS[x], markersize=3.7, capsize=2, elinewidth=.8, zorder=4)
            if r in [1, 2]:
                ax.set_yscale("symlog", linthresh=.005, linscale=.7)
                ax.set_ylim(0, largest * 1.25)
                ax.set_yticks([v for v in [0, .01, .1, 1, 3] if v < largest * 1.25])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            else:
                ax.set_ylim(0, largest * 1.15)
            ax.set_xticks(range(4), LEVELS)
            ax.set_xlim(-.25, 3.25)
            if c == 0:
                ax.set_ylabel(title)
            else:
                ax.tick_params(labelleft=False)
            if r == 0:
                ax.set_title(dataset, fontweight="bold", pad=7)
            if r == 3:
                ax.set_xlabel("Generation profile")
            ax.text(-.12, 1.02, chr(65 + r * 3 + c), transform=ax.transAxes, fontweight="bold", fontsize=8.5)
            clean(ax)
    pd.concat(summaries, ignore_index=True).to_csv(OUT / "data/rq1_common_reference_fidelity_summary.csv", index=False, lineterminator="\n")
    fig.subplots_adjust(left=.11, right=.99, bottom=.08, top=.95, hspace=.32, wspace=.17)
    save_figure(fig, "supp_fig_02_profile_reconstruction",
                "Relationship recovery across S1--S4 under a fixed evaluation reference. Every frozen SUMMIT cohort is evaluated against its dataset/seed's S4 Card, including relationships not supplied to S1--S3 during generation. The four rows measure feature--outcome count error, outcome-conditioned numerical mean and SD errors, and selected feature-intersection--outcome count error. Count errors are normalised L1 over released cells, averaged equally across tables. Numerical errors use the corresponding S4 reference SD (scale one when SD is at most $10^{-9}$). The numerical rows use a symmetric-log scale linear through .005. Points and whiskers show mean and sample SD over three seeds; small points show individual seeds. All reference cells are evaluated. This measures recovery of the selected released relationships; suppressed and unreleased cells are not assigned zero.",
                "fig:supp-profile-reconstruction")


def supplementary_profile_table(summary):
    index = summary.set_index(["dataset_family", "summary_level", "method", "metric"])
    rows = []
    for dataset in DATASETS:
        for i, level in enumerate(["RAW"] + LEVELS):
            method = "real" if level == "RAW" else "summit"
            values = []
            for metric in ["auroc", "auprc", "brier", "ece"]:
                value = index.loc[(dataset, level, method, metric)]
                values.append(estimate(value["mean"], value.sample_sd))
            rows.append(" & ".join([dataset if i == 0 else "", "Real" if level == "RAW" else level] + values) + r" \\")
        if dataset != DATASETS[-1]:
            rows.append(r"\addlinespace[3pt]")
    save_table("supp_table_04_profile_utility",
               "Complete predictive and probability-quality results for SUMMIT S1--S4 and paired Real training. AUROC and average precision (AP) are higher-is-better; Brier score and ten-bin ECE are lower-is-better. Cells are mean $\\pm$ sample SD across three seeds, after averaging LR, MLP and LightGBM within each seed. The table retains exact numerical anchors for the profile and calibration figures.",
               "tab:supp-profile-utility", "llcccc",
               r"Data & Training & AUROC $\uparrow$ & AP $\uparrow$ & Brier $\downarrow$ & ECE $\downarrow$", rows)


def supplementary_runtime():
    runtime = pd.read_csv(ROOT / "results/table_data/table_05_runtime.csv")
    rows = []
    for method, (label, _, _) in MAIN_METHODS.items():
        part = runtime[runtime.method.eq(method)].set_index("dataset")
        if len(part) != 3:
            raise ValueError("Runtime reference needs all three datasets")
        stage = "Fit + synthesize" if method in ROW_METHODS else "Compile + synthesize" if method == "summit" else "Provider generation"
        values = [f"{part.loc[d, 'mean_seconds']:.2f}" if pd.notna(part.loc[d, "mean_seconds"]) else "N.R." for d in DATASETS]
        rows.append(" & ".join([label, stage] + values) + r" \\")
    save_table("supp_table_03_runtime",
               "Recorded cohort-construction wall times in seconds (three-replicate means). SUMMIT timing starts after Card creation; learner-row methods report fitting plus synthesis. N.R. denotes provider generation latency that was not recorded. These timings describe their stated stages and access conditions; they are not hardware-normalised algorithmic speed measurements.",
               "tab:supp-runtime", "llrrr", "Generator & Measured stage & UCI & OULAD & MOOC", rows)
    runtime.to_csv(OUT / "data/supp_runtime.csv", index=False, lineterminator="\n")


def main():
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    style()
    raw, selected = source_models()
    seeds, summary = predictive_profiles(selected)
    detail = fidelity_metrics()
    utility_table(raw)
    supplementary_calibration(seeds, summary)
    supplementary_fidelity_table(detail)
    numeric_control()
    supplementary_profile_table(summary)
    supplementary_runtime()
    if (OUT / "data/rq1_profile_fidelity_common_reference.csv").exists():
        common_reference_profiles()
    print("Rebuilt RQ1 main and supplementary publication assets.")


if __name__ == "__main__":
    main()
