from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SUMMARY_LEVELS = ["S1", "S2", "S3", "S4"]
METHOD_ORDER = [
    "outcome_only",
    "independent",
    "outcome_conditioned",
    "group_outcome",
    "ipf",
    "ipf_moments",
    "summit",
]
MAIN_METHODS = ["independent", "outcome_conditioned", "ipf", "summit"]
ORACLE_METHODS = ["real", "summit", "gaussiancopula", "ctgan", "tvae"]
METHOD_LABELS = {
    "outcome_only": "Outcome only",
    "independent": "Independent",
    "outcome_conditioned": "Y-conditioned",
    "group_outcome": "Group x Y",
    "ipf": "IPF",
    "ipf_moments": "IPF + moments",
    "summit": "SUMMIT-LA",
    "gaussiancopula": "GaussianCopula",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "real": "Raw upper bound",
}
DATASET_COLORS = {
    "UCI": "#4C78A8",
    "OULAD": "#F58518",
    "MOOC": "#54A24B",
}
LEVEL_COLORS = {
    "S1": "#4C78A8",
    "S2": "#F58518",
    "S3": "#54A24B",
    "S4": "#B279A2",
}
METHOD_MARKERS = {
    "independent": "o",
    "outcome_conditioned": "s",
    "ipf": "^",
    "summit": "D",
    "real": "*",
    "gaussiancopula": "P",
    "ctgan": "X",
    "tvae": "v",
}


@dataclass
class PaperBundle:
    root: Path
    tables: Dict[str, pd.DataFrame]


def _dataset_family(run_name: str) -> str:
    if run_name.startswith("oulad"):
        return "OULAD"
    if run_name.startswith("uci"):
        return "UCI"
    if run_name.startswith("mooc"):
        return "MOOC"
    if run_name.startswith("toy"):
        return "Toy"
    return run_name


def _read_table(root: Path, table_name: str) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    direct_path = root / "tables" / table_name
    if direct_path.exists():
        df = pd.read_csv(direct_path)
        df.insert(0, "run", root.name)
        df.insert(1, "dataset_family", _dataset_family(root.name))
        frames.append(df)
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        path = run_dir / "tables" / table_name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df.insert(0, "run", run_dir.name)
        df.insert(1, "dataset_family", _dataset_family(run_dir.name))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_paper_bundle(root: str | Path) -> PaperBundle:
    root = Path(root)
    names = [
        "model_metrics.csv",
        "summary_fidelity.csv",
        "numeric_fidelity.csv",
        "dashboard_metrics.csv",
        "fairness_metrics.csv",
        "disclosure_metrics.csv",
        "privacy_metrics.csv",
        "results_long.csv",
    ]
    tables = {name: _read_table(root, name) for name in names}
    return PaperBundle(root=root, tables=tables)


def _mean_ci(values: pd.Series) -> pd.Series:
    x = pd.to_numeric(values, errors="coerce").dropna()
    if len(x) == 0:
        return pd.Series({"mean": np.nan, "ci95": np.nan, "n": 0})
    ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return pd.Series({"mean": float(x.mean()), "ci95": float(ci), "n": int(len(x))})


def _collapse_metric(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=group_cols)
    keep = [c for c in group_cols if c in df.columns]
    out = df[keep].drop_duplicates().copy()
    for metric in metrics:
        if metric not in df.columns:
            continue
        agg = df.groupby(keep, dropna=False)[metric].mean(numeric_only=True).reset_index()
        out = out.merge(agg, on=keep, how="left")
    return out


def make_analysis_frame(bundle: PaperBundle) -> pd.DataFrame:
    keys = ["run", "dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"]

    model = bundle.tables["model_metrics.csv"].copy()
    if not model.empty:
        model = model[(model["method"] != "real") & (model["summary_level"].isin(SUMMARY_LEVELS))]
        model = _collapse_metric(
            model,
            keys,
            ["auroc", "auprc", "top10_recall", "auroc_utility_ratio", "top10_recall_ratio", "ece"],
        )

    dash = _collapse_metric(
        bundle.tables["dashboard_metrics.csv"],
        keys,
        ["risk_mae", "risk_spearman", "risk_kendall", "top_group_overlap"],
    )
    fair = _collapse_metric(
        bundle.tables["fairness_metrics.csv"],
        keys,
        ["fnr_gap_error", "tpr_gap_error", "worst_group_recall_error", "fnr_rank_spearman", "high_fnr_overlap"],
    )
    disc = _collapse_metric(
        bundle.tables["disclosure_metrics.csv"],
        keys,
        ["released_min_cell", "mean_suppression_rate", "rare_combination_exposure_rate", "unsupported_combination_rate"],
    )
    priv = _collapse_metric(
        bundle.tables["privacy_metrics.csv"],
        keys,
        [
            "exact_train_match_rate",
            "train_record_reproduction_rate",
            "full_profile_rare_rate",
            "full_profile_unsupported_rate",
            "dcr_train_p01",
            "dcr_train_p05",
            "dcr_train_median",
            "dcr_privacy_gap_mean",
            "train_closer_rate",
            "nndr_train_median",
            "mia_dcr_auc",
            "mia_dcr_advantage",
            "whitebox_mia_auc",
            "whitebox_mia_advantage",
            "whitebox_mia_best_feature_auc",
            "whitebox_mia_best_feature_advantage",
        ],
    )
    summ = _collapse_metric(bundle.tables["summary_fidelity.csv"], keys, ["normalized_l1", "cell_mae"])
    num = _collapse_metric(bundle.tables["numeric_fidelity.csv"], keys, ["mean_scaled_error", "missing_rate_error"])

    frames = [x for x in [model, dash, fair, disc, priv, summ, num] if not x.empty]
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on=[c for c in keys if c in out.columns and c in frame.columns], how="outer")
    out["method_label"] = out["method"].map(METHOD_LABELS).fillna(out["method"])
    return out


def _paper_main(df: pd.DataFrame) -> pd.DataFrame:
    main = df[df["dataset_family"] != "Toy"].copy()
    return main if not main.empty else df.copy()


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_table(df: pd.DataFrame, path: Path, max_rows: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    view = df.head(max_rows).copy()
    lines = []
    cols = list(view.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in view.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.3f}" if np.isfinite(v) else "")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary_stats(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    rows = []
    for group_vals, g in df.groupby(group_cols, dropna=False):
        if not isinstance(group_vals, tuple):
            group_vals = (group_vals,)
        base = dict(zip(group_cols, group_vals))
        for metric in metrics:
            if metric not in g.columns:
                continue
            stat = _mean_ci(g[metric])
            row = dict(base)
            row.update({"metric": metric, **stat.to_dict()})
            rows.append(row)
    return pd.DataFrame(rows)


def _oracle_model_frame(model: pd.DataFrame) -> pd.DataFrame:
    if model.empty:
        return pd.DataFrame()
    data = _paper_main(model.copy())
    if data.empty or "method" not in data:
        return pd.DataFrame()
    data = data[data["method"].isin(ORACLE_METHODS)].copy()
    if data.empty:
        return data

    real = data[(data["method"] == "real") & (data["summary_level"] == "RAW")].copy()
    real["auroc_utility_ratio"] = 1.0
    real["top10_recall_ratio"] = 1.0

    non_real = data[(data["method"] != "real") & (data["summary_level"] == "S4")].copy()
    if non_real.empty:
        non_real = data[(data["method"] != "real") & (data["summary_level"] != "RAW")].copy()

    out = pd.concat([real, non_real], ignore_index=True)
    if out.empty:
        return out
    default_access = pd.Series(np.where(out["method"].eq("summit"), "summary_only", "raw_rows"), index=out.index)
    if "access" not in out:
        out["access"] = default_access
    else:
        out["access"] = out["access"].fillna(default_access)
    out["method_label"] = out["method"].map(METHOD_LABELS).fillna(out["method"])
    return out


def fig_raw_oracle_tstr(model: pd.DataFrame, out_dir: Path) -> None:
    data = _oracle_model_frame(model)
    if data.empty or not data["method"].isin(["ctgan", "tvae", "gaussiancopula"]).any():
        return
    metrics = [
        ("auroc_utility_ratio", "AUROC utility ratio", "higher better", 1.0),
        ("top10_recall_ratio", "Top-10 recall ratio", "higher better", 1.0),
        ("ece", "Expected calibration error", "lower better", None),
    ]
    methods = [m for m in ORACLE_METHODS if m in set(data["method"])]
    datasets = sorted(data["dataset_family"].dropna().unique().tolist())
    if not methods or not datasets:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(14.5, 4.8), sharex=True)
    x = np.arange(len(methods))
    offsets = np.linspace(-0.22, 0.22, num=max(len(datasets), 1))
    for ax, (metric, ylabel, note, ref) in zip(axes, metrics):
        if metric not in data:
            ax.axis("off")
            continue
        for offset, dataset in zip(offsets, datasets):
            means = []
            cis = []
            for method in methods:
                stat = _mean_ci(data.loc[(data["dataset_family"] == dataset) & (data["method"] == method), metric])
                means.append(stat["mean"])
                cis.append(stat["ci95"])
            ax.errorbar(
                x + offset,
                means,
                yerr=cis,
                fmt="o",
                color=DATASET_COLORS.get(dataset, "#666666"),
                ecolor=DATASET_COLORS.get(dataset, "#666666"),
                elinewidth=1.2,
                capsize=3,
                markersize=6,
                label=dataset,
                alpha=0.9,
            )
        if ref is not None:
            ax.axhline(ref, color="#333333", ls="--", lw=1.0, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m).replace(" ", "\n") for m in methods], fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Raw-access oracle references for prototype-to-real transfer", fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.91,
        "SUMMIT-LA S4 uses only the released Summary Card; GaussianCopula, CTGAN, and TVAE train on raw rows.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.22, top=0.78, wspace=0.28)
    _save(fig, out_dir / "fig_07_raw_oracle_tstr.png")


def fig_exact_privacy(df: pd.DataFrame, out_dir: Path) -> None:
    data = _paper_main(df)
    needed = {"exact_train_match_rate", "dcr_train_p01", "mia_dcr_auc", "full_profile_rare_rate"}
    if data.empty or not needed.intersection(data.columns):
        return
    if "summary_level" in data.columns and (data["summary_level"] == "S4").any():
        data = data[(data["summary_level"] == "S4") | data["summary_level"].isna()].copy()
    method_order = METHOD_ORDER + ["gaussiancopula", "ctgan", "tvae"]
    methods = [m for m in method_order if m in set(data["method"])]
    datasets = sorted(data["dataset_family"].dropna().unique().tolist())
    if not methods or not datasets:
        return

    metrics = [
        ("exact_train_match_rate", "Exact train-row match rate", "lower better", None),
        ("dcr_train_p01", "1st percentile DCR to train", "higher better", None),
        ("mia_dcr_auc", "DCR membership AUC", "closer to 0.5 better", 0.5),
        ("full_profile_rare_rate", "Rare full-profile exposure", "lower better", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharex=True)
    x = np.arange(len(methods))
    offsets = np.linspace(-0.22, 0.22, num=max(len(datasets), 1))
    for ax, (metric, ylabel, note, ref) in zip(axes.ravel(), metrics):
        if metric not in data:
            ax.axis("off")
            continue
        for offset, dataset in zip(offsets, datasets):
            means = []
            cis = []
            for method in methods:
                stat = _mean_ci(data.loc[(data["dataset_family"] == dataset) & (data["method"] == method), metric])
                means.append(stat["mean"])
                cis.append(stat["ci95"])
            ax.errorbar(
                x + offset,
                means,
                yerr=cis,
                fmt="o",
                color=DATASET_COLORS.get(dataset, "#666666"),
                ecolor=DATASET_COLORS.get(dataset, "#666666"),
                elinewidth=1.1,
                capsize=3,
                markersize=5,
                label=dataset,
                alpha=0.9,
            )
        if ref is not None:
            ax.axhline(ref, color="#333333", ls="--", lw=1.0, alpha=0.7)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS.get(m, m).replace(" ", "\n") for m in methods], fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Exact empirical privacy diagnostics", fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.93,
        "All nearest-neighbor and membership-attack distances are exact full-data Gower distances; no sampling or approximate nearest neighbors.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.18, top=0.84, hspace=0.34, wspace=0.28)
    _save(fig, out_dir / "fig_08_exact_empirical_privacy.png")


def fig_problem_and_card(out_dir: Path) -> None:
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1], wspace=0.18, hspace=0.35)
    ax = fig.add_subplot(gs[:, 0])
    ax.axis("off")
    x = [0.06, 0.32, 0.59, 0.84]
    labels = [
        "Institutional\nlearner records\ninternal only",
        "Disclosure-aware\nSummary Card",
        "Summary-only\ncohort generator",
        "Synthetic learner\ncohort for LA",
    ]
    colors = ["#E8EEF7", "#FFF3D9", "#E8F3EA", "#F1E8F4"]
    for i, (xx, lab, col) in enumerate(zip(x, labels, colors)):
        ax.text(xx, 0.62, lab, ha="center", va="center", fontsize=11, bbox=dict(boxstyle="round,pad=0.45", fc=col, ec="#333333", lw=1.2))
        if i < len(x) - 1:
            ax.annotate("", xy=(x[i + 1] - 0.10, 0.62), xytext=(xx + 0.10, 0.62), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.text(0.32, 0.84, "released aggregate statistics", ha="center", fontsize=10)
    ax.text(0.59, 0.39, "no row-level training records\navailable to the generator", ha="center", fontsize=10, color="#6B3F00")
    ax.text(0.84, 0.33, "early-warning prototypes\nfairness audits\ndashboard simulation", ha="center", fontsize=10)
    ax.set_title("Aggregate-only release setting", loc="left", fontsize=15, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    levels = ["S1", "S2", "S3", "S4"]
    parts = ["one-way\nmarginals", "+ group x\noutcome", "+ selected\nintersections", "+ conditional\nmoments"]
    ax2.axis("off")
    for i, (lvl, part) in enumerate(zip(levels, parts)):
        y = 0.82 - i * 0.22
        ax2.text(0.08, y, lvl, ha="center", va="center", color="white", fontsize=11, fontweight="bold", bbox=dict(boxstyle="circle,pad=0.45", fc=LEVEL_COLORS[lvl], ec="none"))
        ax2.text(0.22, y, part, ha="left", va="center", fontsize=11)
    ax2.set_title("Summary Card granularity", loc="left", fontsize=13, fontweight="bold")

    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    ax3.text(0.0, 0.78, "Paper-level evaluation asks:", fontsize=12, fontweight="bold")
    qs = [
        "Which summaries preserve LA insights?",
        "Which generator components matter?",
        "Where does utility create disclosure burden?",
    ]
    for i, q in enumerate(qs):
        ax3.text(0.04, 0.58 - i * 0.20, q, fontsize=11)
    _save(fig, out_dir / "fig_01_problem_summary_card.png")


def fig_summary_richness(df: pd.DataFrame, out_dir: Path) -> None:
    data = _paper_main(df)
    if data.empty:
        return
    data = data[data["method"] == "summit"].copy()
    if data.empty:
        return
    metrics = [
        ("top10_recall_ratio", "Prototype utility\nTop-10 recall ratio", True),
        ("risk_spearman", "Dashboard fidelity\nrisk-rank Spearman", True),
        ("fnr_gap_error", "Fairness fidelity\nFNR-gap error", False),
        ("rare_combination_exposure_rate", "Disclosure exposure\nrare-combination rate", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    xs = np.arange(len(SUMMARY_LEVELS))
    for ax, (metric, title, higher_better) in zip(axes.ravel(), metrics):
        if metric not in data:
            ax.axis("off")
            continue
        for dataset, g in data.groupby("dataset_family"):
            rows = []
            for lvl in SUMMARY_LEVELS:
                stat = _mean_ci(g.loc[g["summary_level"] == lvl, metric])
                rows.append(stat)
            means = np.array([r["mean"] for r in rows], dtype=float)
            cis = np.array([r["ci95"] for r in rows], dtype=float)
            ax.plot(xs, means, marker="o", lw=2, label=dataset)
            ax.fill_between(xs, means - cis, means + cis, alpha=0.12)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(SUMMARY_LEVELS)
        ax.grid(axis="y", alpha=0.25)
        if metric == "top10_recall_ratio":
            ax.axhline(1.0, color="#555555", ls="--", lw=1, alpha=0.7)
        note = "higher better" if higher_better else "lower better"
        ax.text(0.98, 0.04, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#555555")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Summary richness changes utility, insight fidelity, and disclosure burden", fontsize=12, fontweight="bold", y=0.99)
    _save(fig, out_dir / "fig_02_summary_richness_tradeoff.png")


def fig_evidence_matrix(df: pd.DataFrame, out_dir: Path, table_dir: Path) -> None:
    data = _paper_main(df)
    data = data[data["method"].isin(MAIN_METHODS)].copy()
    if data.empty:
        return
    metrics = {
        "summary_match": ("normalized_l1", False),
        "dashboard_rank": ("risk_spearman", True),
        "prototype_utility": ("top10_recall_ratio", True),
        "fairness_signal": ("fnr_gap_error", False),
        "disclosure_safety": ("rare_combination_exposure_rate", False),
    }
    agg = data.groupby(["method", "summary_level"], dropna=False).mean(numeric_only=True).reset_index()
    rows = []
    for method in MAIN_METHODS:
        for lvl in SUMMARY_LEVELS:
            sub = agg[(agg["method"] == method) & (agg["summary_level"] == lvl)]
            if sub.empty:
                continue
            row = {"method": method, "summary_level": lvl, "label": f"{METHOD_LABELS[method]}\n{lvl}"}
            for name, (metric, higher) in metrics.items():
                row[name] = float(sub.iloc[0].get(metric, np.nan))
            rows.append(row)
    mat = pd.DataFrame(rows)
    if mat.empty:
        return
    score_cols = list(metrics.keys())
    scored = mat.copy()
    for name, (metric, higher) in metrics.items():
        vals = pd.to_numeric(mat[name], errors="coerce")
        lo, hi = vals.quantile(0.05), vals.quantile(0.95)
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) < 1e-12:
            scored[name] = 0.5
            continue
        scaled = (vals - lo) / (hi - lo)
        scaled = scaled.clip(0, 1)
        scored[name] = scaled if higher else 1 - scaled
    table_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(table_dir / "fig_03_evidence_matrix_scaled_scores.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, max(5, 0.38 * len(scored))))
    arr = scored[score_cols].to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(scored)))
    ax.set_yticklabels(scored["label"])
    ax.set_xticks(np.arange(len(score_cols)))
    ax.set_xticklabels(["Summary\nmatch", "Dashboard\nrank", "Prototype\nutility", "Fairness\nsignal", "Disclosure\nsafety"])
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, f"{arr[i, j]:.2f}", ha="center", va="center", color="white" if arr[i, j] < 0.55 else "black", fontsize=8)
    ax.set_title("Method evidence matrix across released summary levels\nscaled within current experiment; higher is better", loc="left", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.03, label="scaled evidence score")
    _save(fig, out_dir / "fig_03_method_evidence_matrix.png")


def fig_utility_risk_frontier(df: pd.DataFrame, out_dir: Path) -> None:
    data = _paper_main(df)
    data = data[data["method"].isin(MAIN_METHODS)].copy()
    if data.empty or "rare_combination_exposure_rate" not in data or "top10_recall_ratio" not in data:
        return
    agg = (
        data.groupby(["dataset_family", "method", "summary_level"], dropna=False)
        [["rare_combination_exposure_rate", "top10_recall_ratio", "risk_spearman", "fnr_gap_error"]]
        .mean(numeric_only=True)
        .reset_index()
    )
    datasets = sorted(agg["dataset_family"].dropna().unique().tolist())
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.8 * len(datasets) + 1.4, 5.1), squeeze=False, sharey=True)
    for ax, dataset in zip(axes.ravel(), datasets):
        sub = agg[agg["dataset_family"] == dataset]
        for method in MAIN_METHODS:
            g = sub[sub["method"] == method]
            for _, row in g.iterrows():
                lvl = row["summary_level"]
                ax.scatter(
                    row["rare_combination_exposure_rate"],
                    row["top10_recall_ratio"],
                    s=70 + 80 * max(row.get("risk_spearman", 0), 0),
                    color=LEVEL_COLORS.get(lvl, "#777777"),
                    marker=METHOD_MARKERS.get(method, "o"),
                    edgecolor="#333333",
                    linewidth=0.8,
                    alpha=0.9,
                )
                if method == "summit":
                    ax.annotate(lvl, (row["rare_combination_exposure_rate"], row["top10_recall_ratio"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.axhline(1.0, color="#555555", ls="--", lw=1, alpha=0.7)
        ax.set_title(dataset, fontsize=12, fontweight="bold")
        ax.set_xlabel("Rare-combination exposure rate")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("Top-10 recall utility ratio")
    handles = []
    labels = []
    for lvl in SUMMARY_LEVELS:
        handles.append(plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=LEVEL_COLORS[lvl], markeredgecolor="#333333", markersize=8))
        labels.append(lvl)
    for method in MAIN_METHODS:
        handles.append(plt.Line2D([0], [0], marker=METHOD_MARKERS[method], color="#333333", lw=0, markersize=8))
        labels.append(METHOD_LABELS[method])
    fig.legend(handles, labels, frameon=False, loc="center right", ncol=1, bbox_to_anchor=(0.99, 0.5), fontsize=8)
    fig.subplots_adjust(right=0.80 if len(datasets) == 1 else 0.88, bottom=0.14, top=0.84)
    fig.suptitle("Utility-risk frontier", fontsize=12, fontweight="bold", y=0.96)
    fig.text(0.5, 0.91, "Useful synthetic cohorts are not automatically safer; points move with both release design and generator.", ha="center", fontsize=9)
    _save(fig, out_dir / "fig_04_utility_risk_frontier.png")


def fig_fairness_dashboard(df: pd.DataFrame, out_dir: Path) -> None:
    data = _paper_main(df)
    data = data[data["method"].isin(MAIN_METHODS)].copy()
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        ("risk_spearman", "Dashboard insight fidelity", "Risk-rank Spearman", True),
        ("fnr_gap_error", "Fairness audit fidelity", "FNR-gap error vs raw model", False),
    ]
    rng = np.random.default_rng(0)
    for ax, (metric, title, ylabel, higher) in zip(axes, panels):
        if metric not in data:
            ax.axis("off")
            continue
        for i, lvl in enumerate(SUMMARY_LEVELS):
            sub = data[data["summary_level"] == lvl]
            vals = []
            xpos = []
            colors = []
            for j, method in enumerate(MAIN_METHODS):
                v = pd.to_numeric(sub.loc[sub["method"] == method, metric], errors="coerce").dropna().to_numpy()
                vals.extend(v)
                xpos.extend(np.full(len(v), i + (j - 1.5) * 0.055) + rng.normal(0, 0.015, len(v)))
                colors.extend([LEVEL_COLORS[lvl]] * len(v))
            if vals:
                ax.scatter(xpos, vals, s=18, color=colors, edgecolor="none", alpha=0.35)
        means = data.groupby(["summary_level", "method"], dropna=False)[metric].mean(numeric_only=True).reset_index()
        for method in MAIN_METHODS:
            y = [means[(means["summary_level"] == lvl) & (means["method"] == method)][metric].mean() for lvl in SUMMARY_LEVELS]
            ax.plot(np.arange(len(SUMMARY_LEVELS)), y, lw=1.8, marker=METHOD_MARKERS.get(method, "o"), label=METHOD_LABELS[method])
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(SUMMARY_LEVELS)))
        ax.set_xticklabels(SUMMARY_LEVELS)
        ax.grid(axis="y", alpha=0.25)
        ax.text(0.98, 0.04, "higher better" if higher else "lower better", transform=ax.transAxes, ha="right", fontsize=8, color="#555555")
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Dashboard and fairness conclusions across summary release levels", fontsize=12, fontweight="bold")
    _save(fig, out_dir / "fig_05_dashboard_fairness_fidelity.png")


def fig_oulad_weeks(df: pd.DataFrame, out_dir: Path) -> None:
    data = df[(df["dataset_family"] == "OULAD") & (df["method"].isin(["summit", "ipf", "independent"]))].copy()
    if data.empty or "week" not in data or "top10_recall_ratio" not in data:
        return
    data["week_num"] = pd.to_numeric(data["week"], errors="coerce")
    data = data[data["week_num"].notna()]
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, metric, ylabel in [
        (axes[0], "top10_recall_ratio", "Top-10 recall utility ratio"),
        (axes[1], "auroc_utility_ratio", "AUROC utility ratio"),
    ]:
        for method in ["independent", "ipf", "summit"]:
            for lvl in SUMMARY_LEVELS:
                sub = data[(data["method"] == method) & (data["summary_level"] == lvl)]
                if sub.empty or metric not in sub:
                    continue
                g = sub.groupby("week_num", dropna=False)[metric].mean(numeric_only=True).reset_index().sort_values("week_num")
                if method == "summit":
                    ax.plot(g["week_num"], g[metric], marker="o", lw=2.2, color=LEVEL_COLORS[lvl], label=f"SUMMIT-LA {lvl}")
                elif lvl == "S4":
                    ax.plot(g["week_num"], g[metric], marker=METHOD_MARKERS.get(method, "o"), lw=1.2, color="#777777", alpha=0.7, label=f"{METHOD_LABELS[method]} S4")
        ax.axhline(1.0, color="#555555", ls="--", lw=1, alpha=0.7)
        ax.set_xlabel("Prediction week")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("OULAD early-warning prototype transfer across prediction weeks", fontsize=12, fontweight="bold")
    _save(fig, out_dir / "fig_06_oulad_early_warning_weeks.png")


def supp_figures(df: pd.DataFrame, out_dir: Path) -> None:
    data = df.copy()
    if data.empty:
        return
    if {"normalized_l1", "mean_scaled_error", "top10_recall_ratio"}.issubset(data.columns):
        fig, ax = plt.subplots(figsize=(7, 5))
        sub = data[data["method"].isin(MAIN_METHODS)]
        for lvl in SUMMARY_LEVELS:
            g = sub[sub["summary_level"] == lvl]
            ax.scatter(g["normalized_l1"], g["mean_scaled_error"], s=35, color=LEVEL_COLORS[lvl], alpha=0.55, label=lvl)
        ax.set_xlabel("Released-summary normalized L1 error")
        ax.set_ylabel("Numeric moment scaled error")
        ax.set_title("Summary and numeric fidelity diagnostics", loc="left", fontsize=12, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        _save(fig, out_dir / "supp_fig_01_fidelity_diagnostics.png")

    if {"mean_suppression_rate", "rare_combination_exposure_rate"}.issubset(data.columns):
        fig, ax = plt.subplots(figsize=(7, 5))
        for dataset, g in data.groupby("dataset_family"):
            ax.scatter(g["mean_suppression_rate"], g["rare_combination_exposure_rate"], alpha=0.45, s=28, label=dataset)
        ax.set_xlabel("Mean suppression rate")
        ax.set_ylabel("Rare-combination exposure rate")
        ax.set_title("Disclosure diagnostics across all runs", loc="left", fontsize=12, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        _save(fig, out_dir / "supp_fig_02_disclosure_diagnostics.png")


def write_tables(bundle: PaperBundle, df: pd.DataFrame, out_dir: Path) -> None:
    main_dir = out_dir / "main_tables"
    supp_dir = out_dir / "supp_tables"
    main_dir.mkdir(parents=True, exist_ok=True)
    supp_dir.mkdir(parents=True, exist_ok=True)

    model = bundle.tables["model_metrics.csv"]
    if not model.empty:
        real = model[(model["method"] == "real") & (model["summary_level"] == "RAW")].copy()
        table1 = (
            real.groupby(["dataset_family", "dataset_instance", "week"], dropna=False)
            .agg(n_train=("n_train", "mean"), n_test=("n_test", "mean"), auroc_raw=("auroc", "mean"), top10_recall_raw=("top10_recall", "mean"))
            .reset_index()
        )
        table1.to_csv(main_dir / "table_01_dataset_task_summary.csv", index=False)
        _write_markdown_table(table1, main_dir / "table_01_dataset_task_summary.md")

    metrics = [
        "auroc_utility_ratio",
        "top10_recall_ratio",
        "risk_spearman",
        "risk_mae",
        "fnr_gap_error",
        "high_fnr_overlap",
        "normalized_l1",
        "mean_scaled_error",
        "rare_combination_exposure_rate",
        "mean_suppression_rate",
        "exact_train_match_rate",
        "train_record_reproduction_rate",
        "full_profile_rare_rate",
        "full_profile_unsupported_rate",
        "dcr_train_p01",
        "dcr_train_p05",
        "dcr_train_median",
        "dcr_privacy_gap_mean",
        "train_closer_rate",
        "nndr_train_median",
        "mia_dcr_auc",
        "mia_dcr_advantage",
        "whitebox_mia_auc",
        "whitebox_mia_advantage",
        "whitebox_mia_best_feature_auc",
        "whitebox_mia_best_feature_advantage",
    ]
    table2 = _summary_stats(_paper_main(df), ["dataset_family", "method", "summary_level"], metrics)
    table2.to_csv(main_dir / "table_02_main_results_by_method_level.csv", index=False)
    _write_markdown_table(table2, main_dir / "table_02_main_results_by_method_level.md")

    summit = _paper_main(df)
    summit = summit[summit["method"] == "summit"]
    table3 = _summary_stats(
        summit,
        ["dataset_family", "summary_level"],
        ["top10_recall_ratio", "risk_spearman", "fnr_gap_error", "rare_combination_exposure_rate"],
    )
    table3.to_csv(main_dir / "table_03_summit_release_frontier.csv", index=False)
    _write_markdown_table(table3, main_dir / "table_03_summit_release_frontier.md")

    oracle = _oracle_model_frame(model)
    if not oracle.empty and oracle["method"].isin(["ctgan", "tvae", "gaussiancopula"]).any():
        table4 = _summary_stats(
            oracle,
            ["dataset_family", "method", "method_label", "access", "summary_level"],
            ["auroc", "auprc", "top10_recall", "auroc_utility_ratio", "top10_recall_ratio", "ece"],
        )
        table4.to_csv(main_dir / "table_04_raw_oracle_tstr.csv", index=False)
        _write_markdown_table(table4, main_dir / "table_04_raw_oracle_tstr.md")

    privacy_metrics = [
        "exact_train_match_rate",
        "train_record_reproduction_rate",
        "full_profile_rare_rate",
        "full_profile_unsupported_rate",
        "dcr_train_p01",
        "dcr_train_p05",
        "dcr_train_median",
        "dcr_privacy_gap_mean",
        "train_closer_rate",
        "nndr_train_median",
        "mia_dcr_auc",
        "mia_dcr_advantage",
        "whitebox_mia_auc",
        "whitebox_mia_advantage",
        "whitebox_mia_best_feature_auc",
        "whitebox_mia_best_feature_advantage",
    ]
    if any(metric in df.columns for metric in privacy_metrics):
        table5 = _summary_stats(_paper_main(df), ["dataset_family", "method", "summary_level"], privacy_metrics)
        table5.to_csv(main_dir / "table_05_exact_privacy_metrics.csv", index=False)
        _write_markdown_table(table5, main_dir / "table_05_exact_privacy_metrics.md")

    df.to_csv(supp_dir / "supp_table_01_all_analysis_rows.csv", index=False)
    _summary_stats(df, ["dataset_family", "method", "summary_level"], metrics).to_csv(
        supp_dir / "supp_table_02_all_method_level_metrics.csv", index=False
    )
    if not oracle.empty:
        oracle.to_csv(supp_dir / "supp_table_03_raw_oracle_model_rows.csv", index=False)
    for name, table in bundle.tables.items():
        if not table.empty:
            table.to_csv(supp_dir / f"raw_{name}", index=False)


def build_paper_outputs(root: str | Path, output_dir: str | Path | None = None) -> Path:
    bundle = load_paper_bundle(root)
    out_dir = Path(output_dir) if output_dir is not None else Path(root) / "paper"
    main_fig_dir = out_dir / "main_figures"
    supp_fig_dir = out_dir / "supp_figures"
    main_fig_dir.mkdir(parents=True, exist_ok=True)
    supp_fig_dir.mkdir(parents=True, exist_ok=True)

    df = make_analysis_frame(bundle)
    write_tables(bundle, df, out_dir)
    fig_problem_and_card(main_fig_dir)
    fig_summary_richness(df, main_fig_dir)
    fig_evidence_matrix(df, main_fig_dir, out_dir / "supp_tables")
    fig_utility_risk_frontier(df, main_fig_dir)
    fig_fairness_dashboard(df, main_fig_dir)
    fig_oulad_weeks(df, main_fig_dir)
    fig_raw_oracle_tstr(bundle.tables["model_metrics.csv"], main_fig_dir)
    fig_exact_privacy(df, main_fig_dir)
    supp_figures(df, supp_fig_dir)
    return out_dir
