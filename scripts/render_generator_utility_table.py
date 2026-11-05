"""Render the main generator benchmark with model-family cues and capacity recall.

Uses only the retained, paired evaluations. Run after render_main_rq1.py,
which also writes the legacy version of this table.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_rq1_utility import DATASETS, MAIN_METHODS, MODELS, canonical_rows, source_models

OUT = ROOT / "results/revised"
METRICS = ["auroc", "auprc", "brier", "top10_recall", "top20_recall"]
ORDER = ["real"] + list(MAIN_METHODS)
NAMES = {
    "real": "Real training", "summit": "SUMMIT", "llm_chatgpt": "ChatGPT",
    "llm_deepseek": "DeepSeek", "llm_grok": "Grok", "ctgan": "CTGAN",
    "tvae": "TVAE", "tabddpm": "TabDDPM",
}
FAMILY = {
    "real": ("Real", "R", "real_reference"),
    "summit": ("Summit", "S", "summary_card_summit"),
    "llm_chatgpt": ("LLM", "L", "summary_card_llm"),
    "llm_deepseek": ("LLM", "L", "summary_card_llm"),
    "llm_grok": ("LLM", "L", "summary_card_llm"),
    "ctgan": ("Neural", "N", "learner_row_neural"),
    "tvae": ("Neural", "N", "learner_row_neural"),
    "tabddpm": ("Neural", "N", "learner_row_neural"),
}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_data():
    raw, _ = source_models()
    generators = canonical_rows("raw_model_metrics.csv")
    generators = generators[generators.downstream_model.isin(MODELS)].copy()
    real = raw[raw.method.eq("real") & raw.run.eq(raw.dataset_family.str.lower() + "_summary_grid")].copy()
    rows = pd.concat([generators, real], ignore_index=True)
    keys = ["dataset_family", "seed", "method"]
    if len(rows) != 216 or rows.duplicated(keys + ["downstream_model"]).any():
        raise ValueError("Expected exactly 216 paired benchmark model evaluations")
    if set(rows.method) != set(ORDER) or not rows.groupby(keys).size().eq(3).all():
        raise ValueError("Every method/dataset/seed must contain the three downstream models")
    if not rows.groupby(keys).downstream_model.apply(lambda s: set(s) == set(MODELS)).all():
        raise ValueError("A downstream model is missing")
    if not rows.evaluation_status.eq("ok").all() or not rows.group_overlap_count.eq(0).all():
        raise ValueError("All evaluations must be valid and learner disjoint")
    if rows.groupby(["dataset_family", "seed"])[["train_group_fingerprint", "test_group_fingerprint"]].nunique().ne(1).any().any():
        raise ValueError("Methods must share the paired real learner splits")
    values = rows[METRICS].to_numpy(float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("The table requires complete, finite probability-scale metrics")

    seeds = rows.groupby(keys, as_index=False)[METRICS].mean()
    summary = seeds.melt(id_vars=keys, var_name="metric", value_name="value").groupby(
        ["dataset_family", "method", "metric"]
    ).value.agg(mean="mean", sample_sd="std", n="count").reset_index()
    if not summary.n.eq(3).all() or len(summary) != 120:
        raise ValueError("Expected three seed-level observations for each table cell")
    summary["family"] = summary.method.map(lambda m: FAMILY[m][2])
    summary["mean_display"] = summary["mean"].map(lambda x: f"{x:.3f}")
    summary["sample_sd_display"] = summary.sample_sd.map(format_sd)
    summary["best_synthetic_at_displayed_precision"] = False
    for dataset in DATASETS:
        for metric in METRICS:
            index = summary.index[(summary.dataset_family == dataset) & (summary.metric == metric) & summary.method.ne("real")]
            displayed = summary.loc[index, "mean_display"].astype(float)
            best = displayed.min() if metric == "brier" else displayed.max()
            summary.loc[index, "best_synthetic_at_displayed_precision"] = displayed.eq(best)


    previous = pd.read_csv(OUT / "data/rq1_generator_utility_summary.csv")
    old = previous[previous.metric.isin(METRICS)].set_index(["dataset_family", "method", "metric"])
    new = summary.set_index(["dataset_family", "method", "metric"])
    np.testing.assert_allclose(new.loc[old.index, ["mean", "sample_sd"]], old[["mean", "sample_sd"]], rtol=1e-12, atol=1e-14)

    audit_cols = keys + ["downstream_model", "run", "access", "summary_level", "reference_summary_level", "train_group_fingerprint", "test_group_fingerprint"] + METRICS
    rows[audit_cols].sort_values(keys + ["downstream_model"]).to_csv(OUT / "data/main_rq1_generator_table_source_rows.csv", index=False, lineterminator="\n")
    seeds.to_csv(OUT / "data/main_rq1_generator_table_replicates.csv", index=False, lineterminator="\n")
    summary.to_csv(OUT / "data/main_rq1_generator_table_summary.csv", index=False, lineterminator="\n")
    return summary


def format_sd(sd: float) -> str:

    return f"{sd:.4f}" if 0 < sd < .0005 else f"{sd:.3f}"


def value_cell(row: pd.Series) -> str:
    mean = row.mean_display
    if row.best_synthetic_at_displayed_precision:
        mean = r"\mathbf{" + mean + "}"
    return "$" + mean + r"$\,{\scriptsize\color{UtilitySD}$\pm" + row.sample_sd_display + "$}"


def render_table(summary: pd.DataFrame) -> None:
    caption = (
        "Predictive utility of S4 Card-based generators and learner-row references. "
        "Means are followed by smaller, grey $\\pm$ sample SD across three seeds, after averaging "
        "LR, MLP and LightGBM within each seed. AP is average precision; Brier measures squared "
        "probability error. R@10\\% and R@20\\% are the fractions of positive-outcome learner-course "
        "records recovered when prioritising the highest-risk 10\\% and 20\\% of the real holdout. "
        "Bold means mark the best synthetic values at displayed precision, without a significance claim. "
        "Real training provides the paired contextual reference."
    )
    lines = [
        "% Requires colortbl; xcolor is already loaded by JLA_article.",
        r"\begin{table}[!ht]", r"\caption{" + caption + "}",
        r"\label{tab:rq1-generator-utility}", r"\begingroup", r"\centering\small",
        r"\definecolor{UtilityInk}{HTML}{263746}",
        r"\definecolor{UtilitySD}{HTML}{596A78}",
        r"\definecolor{UtilitySection}{HTML}{E6EDF2}",
        r"\definecolor{UtilityReal}{HTML}{52616C}",
        r"\definecolor{UtilityRealBg}{HTML}{F6F7F8}",
        r"\definecolor{UtilitySummit}{HTML}{17796F}",
        r"\definecolor{UtilitySummitBg}{HTML}{E8F4F1}",
        r"\definecolor{UtilityLLM}{HTML}{426D9A}",
        r"\definecolor{UtilityLLMBg}{HTML}{EDF3F9}",
        r"\definecolor{UtilityNeural}{HTML}{AA683F}",
        r"\definecolor{UtilityNeuralBg}{HTML}{FBF1EA}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.14}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{\textbf{Discrimination}} & \textbf{Probability} & \multicolumn{2}{c}{\textbf{Prioritisation}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(l){5-6}",
        r"\textbf{Training source} & AUROC $\uparrow$ & AP $\uparrow$ & Brier $\downarrow$ & R@10\% $\uparrow$ & R@20\% $\uparrow$ \\",
        r"\midrule",
    ]
    index = summary.set_index(["dataset_family", "method", "metric"])
    dataset_labels = {"UCI": "UCI Student Performance", "OULAD": "OULAD", "MOOC": "HarvardX"}
    for d, dataset in enumerate(DATASETS):
        if d:
            lines.append(r"\addlinespace[4pt]")
        lines += [r"\rowcolor{UtilitySection}", r"\multicolumn{6}{@{}l}{\rule{0pt}{13pt}\hspace{4pt}\textbf{" + dataset_labels[dataset] + r"}} \\"]
        for method in ORDER:
            family, tag, _ = FAMILY[method]
            name = r"\textbf{SUMMIT}" if method == "summit" else NAMES[method]
            label = r"\textcolor{Utility" + family + r"}{\rule{1.5pt}{6.5pt}}\hspace{4pt}" + name + r"\hspace{3pt}\textcolor{Utility" + family + r"}{\scriptsize[" + tag + "]}"
            values = [value_cell(index.loc[(dataset, method, metric)]) for metric in METRICS]
            lines += [r"\rowcolor{Utility" + family + "Bg}", " & ".join([label] + values) + r" \\"]
    lines += [
        r"\bottomrule", r"\end{tabular*}", r"\par\vspace{4pt}",
        r"\begin{minipage}{\linewidth}\footnotesize\raggedright",
        r"\textcolor{UtilitySummit}{\textbf{[S] SUMMIT, S4 Card}}\quad",
        r"\textcolor{UtilityLLM}{\textbf{[L] LLM, S4 Card}}\quad",
        r"\textcolor{UtilityNeural}{\textbf{[N] Neural generator, learner rows}}\quad",
        r"\textcolor{UtilityReal}{\textbf{[R] Real rows}}.",
        r"LLMs: ChatGPT (GPT-5.6 xhigh), DeepSeek (v4 pro), and Grok (4.6 expert).",
        r"\end{minipage}", r"\endgroup", r"\end{table}", "",
    ]
    write(OUT / "tables/table_01_generator_utility.tex", "\n".join(lines))


def main() -> None:
    summary = build_data()
    render_table(summary)
    source = ROOT / "outputs/main/reports/supp_tables/raw_model_metrics.csv"
    write(OUT / "data/main_rq1_generator_table_audit.json", json.dumps({
        "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_model_rows": 216, "seed_level_rows": 72, "table_rows": 24,
        "table_numeric_cells": 120, "datasets": DATASETS, "methods": ORDER,
        "downstream_models": MODELS, "seeds": [0, 1, 2], "metrics": METRICS,
        "aggregation": "Equal mean over three downstream models within each dataset/method/seed, then mean and sample SD (ddof=1) over seeds.",
        "pairing": "One training fingerprint and one holdout fingerprint per dataset/seed across all eight methods; zero learner-group overlap.",
        "metric_definition": {
            "auroc": "Area under the receiver operating characteristic curve.",
            "auprc": "Average precision, using retained average-precision evaluation values.",
            "brier": "Mean squared probability error.",
            "top10_recall": "Positive outcomes captured by the highest-risk 10% of real-holdout learner-course records, divided by all holdout positive outcomes.",
            "top20_recall": "Positive outcomes captured by the highest-risk 20% of real-holdout learner-course records, divided by all holdout positive outcomes.",
        },
        "mean_precision": 3,
        "sd_precision": "3 decimals, or 4 when a nonzero SD would otherwise round to zero",
        "bold_rule": "Best synthetic mean at displayed (3-decimal) precision within each dataset/metric; ties all bold; Real excluded. Descriptive only.",
        "family_visuals": "Text tags, accent bars and light row tints distinguish Real, SUMMIT, Card-LLMs and learner-row neural generators.",
        "retained_metric_consistency": "Previous AUROC/AP/Brier mean and SD exports agree within 1e-12 relative tolerance.",
        "new_metrics_require_fitting": False,
    }, indent=2) + "\n")
    print("Rebuilt Table 1: 24 rows, 5 metrics, 216 validated paired model evaluations.")


if __name__ == "__main__":
    main()
