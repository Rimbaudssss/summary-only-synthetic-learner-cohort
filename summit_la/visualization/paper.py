from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from summit_la.methods import (
    CONTROLLED_ABLATION_METHODS as CANONICAL_CONTROLLED_ABLATION_METHODS,
    EXTERNAL_SUMMARY_ONLY_METHODS as CANONICAL_EXTERNAL_SUMMARY_ONLY_METHODS,
    METHOD_LABELS,
    RAW_GENERATOR_METHODS as CANONICAL_RAW_GENERATOR_METHODS,
    SUMMARY_LEVELS as CANONICAL_SUMMARY_LEVELS,
    SUMMARY_ONLY_METHODS as CANONICAL_SUMMARY_ONLY_METHODS,
)


SUMMARY_LEVELS = list(CANONICAL_SUMMARY_LEVELS)
CONTROLLED_ABLATION_METHODS = list(CANONICAL_CONTROLLED_ABLATION_METHODS)
MAIN_METHODS = [
    method
    for method in CANONICAL_SUMMARY_ONLY_METHODS
    if method not in CONTROLLED_ABLATION_METHODS
]
ANALYSIS_METHODS = MAIN_METHODS + CONTROLLED_ABLATION_METHODS
METHOD_ORDER = list(MAIN_METHODS)
RAW_GENERATOR_METHODS = list(CANONICAL_RAW_GENERATOR_METHODS)
EXTERNAL_SUMMARY_ONLY_METHODS = list(CANONICAL_EXTERNAL_SUMMARY_ONLY_METHODS)
SYNTHETIC_METHODS = ANALYSIS_METHODS + RAW_GENERATOR_METHODS
ORACLE_METHODS = ["real", "summit"] + EXTERNAL_SUMMARY_ONLY_METHODS + RAW_GENERATOR_METHODS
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
    "conditional_moments": "<",
    "censored_entropy": ">",
    "summit": "D",
    "summit_numeric_ablation": "d",
    "llm_chatgpt": "h",
    "llm_deepseek": "H",
    "llm_grok": "p",
    "real": "*",
    "ctgan": "X",
    "tvae": "v",
    "tabddpm": "P",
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
    if not frames:
        return pd.DataFrame()
    return _deduplicate_collected_real_rows(pd.concat(frames, ignore_index=True), table_name)


def _deduplicate_collected_real_rows(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Keep one natural-key real reference when phases are run independently.

    A TabDDPM-only reference phase intentionally repeats the deterministic real
    evaluation produced by the summary grid/raw-reference phase.  Synthetic rows
    remain phase-specific; only duplicated ``real/RAW`` rows are collapsed.
    """
    required = {"run", "dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"}
    if df.empty or not required.issubset(df.columns):
        return df

    real_mask = df["method"].astype(str).str.lower().eq("real") & df["summary_level"].astype(str).eq("RAW")
    if not real_mask.any():
        return df

    keys = ["dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"]
    if "downstream_model" in df.columns:
        keys.append("downstream_model")
    if table_name in {"dashboard_metrics.csv", "fairness_metrics.csv"} and "grouping" in df.columns:
        keys.append("grouping")
    if table_name == "summary_fidelity.csv" and "table" in df.columns:
        keys.append("table")
    if table_name == "numeric_fidelity.csv":
        keys.extend(
            column
            for column in ("feature", "group_dims", "comparison_scope")
            if column in df.columns
        )

    real = df.loc[real_mask].copy()
    real["__run_priority"] = np.select(
        [
            real["run"].astype(str).str.contains("summary_grid", regex=False),
            real["run"].astype(str).str.contains("s4_raw", regex=False),
        ],
        [0, 1],
        default=2,
    )
    keep_real = set(
        real.sort_values(["__run_priority"], kind="stable")
        .drop_duplicates(keys, keep="first")
        .index
    )
    keep = ~real_mask | df.index.to_series().isin(keep_real)
    return df.loc[keep].reset_index(drop=True)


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
        "runtime_metrics.csv",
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
        values = pd.to_numeric(df[metric], errors="coerce")
        agg = (
            df[keep]
            .assign(**{metric: values})
            .groupby(keep, dropna=False)[metric]
            .mean()
            .reset_index()
        )
        out = out.merge(agg, on=keep, how="left")
    return out


def _collapse_numeric_fidelity(
    df: pd.DataFrame,
    group_cols: List[str],
    error_metrics: List[str],
) -> pd.DataFrame:
    """Aggregate errors over observed rows and retain released-moment coverage."""
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["numeric_coverage_rate"])
    keep = [c for c in group_cols if c in df.columns]
    out = df[keep].drop_duplicates().copy()
    work = df.copy()

    if "evaluation_status" in work.columns:
        evaluated = work["evaluation_status"].astype(str).eq("evaluated")
    else:
        evaluated = pd.Series(True, index=work.index)
    if "synthetic_observed_n" in work.columns:
        observed = pd.to_numeric(work["synthetic_observed_n"], errors="coerce").gt(0)
    else:
        observed = pd.Series(False, index=work.index)

    required_errors_present = all(metric in work.columns for metric in error_metrics)
    if required_errors_present and "synthetic_observed_n" in work.columns:
        covered = evaluated & observed
        for metric in error_metrics:
            covered &= np.isfinite(pd.to_numeric(work[metric], errors="coerce"))
        coverage = (
            work.assign(_numeric_covered=covered.astype(float))
            .groupby(keep, dropna=False)["_numeric_covered"]
            .mean()
            .rename("numeric_coverage_rate")
            .reset_index()
        )
        out = out.merge(coverage, on=keep, how="left")
    else:
        # Missing diagnostics must remain visible rather than being treated as
        # uncovered released moments.
        out["numeric_coverage_rate"] = np.nan

    for metric in error_metrics:
        if metric not in work.columns:
            continue
        values = pd.to_numeric(work[metric], errors="coerce")
        valid = evaluated & np.isfinite(values)
        agg = (
            work.loc[valid, keep]
            .assign(**{metric: values.loc[valid].astype(float)})
            .groupby(keep, dropna=False)[metric]
            .mean()
            .reset_index()
        )
        out = out.merge(agg, on=keep, how="left")
    return out


def _collapse_dashboard_fidelity(
    df: pd.DataFrame,
    group_cols: List[str],
    metrics: List[str],
) -> pd.DataFrame:
    """Aggregate finite dashboard metrics and retain rank-correlation coverage."""
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["dashboard_rank_coverage_rate"])
    keep = [c for c in group_cols if c in df.columns]
    out = df[keep].drop_duplicates().copy()
    work = df.copy()

    rank_metrics = ("risk_spearman", "risk_kendall")
    if all(metric in work.columns for metric in rank_metrics):
        covered = np.ones(len(work), dtype=bool)
        for metric in rank_metrics:
            covered &= np.isfinite(pd.to_numeric(work[metric], errors="coerce"))
        coverage = (
            work.assign(_dashboard_rank_covered=covered.astype(float))
            .groupby(keep, dropna=False)["_dashboard_rank_covered"]
            .mean()
            .rename("dashboard_rank_coverage_rate")
            .reset_index()
        )
        out = out.merge(coverage, on=keep, how="left")
    else:
        out["dashboard_rank_coverage_rate"] = np.nan

    for metric in metrics:
        if metric not in work.columns:
            continue
        values = pd.to_numeric(work[metric], errors="coerce")
        valid = np.isfinite(values)
        agg = (
            work.loc[valid, keep]
            .assign(**{metric: values.loc[valid].astype(float)})
            .groupby(keep, dropna=False)[metric]
            .mean()
            .reset_index()
        )
        out = out.merge(agg, on=keep, how="left")
    return out


def _collapse_fairness_fidelity(
    df: pd.DataFrame,
    group_cols: List[str],
    metrics: List[str],
) -> pd.DataFrame:
    """Aggregate finite fairness metrics and retain FNR-rank coverage.

    FNR rank correlation is mathematically undefined when either grouping has
    constant FNR values. Such rows remain uncovered rather than being imputed.
    All finite fairness values are still aggregated over the available groups.
    """
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["fairness_rank_coverage_rate"])
    keep = [c for c in group_cols if c in df.columns]
    out = df[keep].drop_duplicates().copy()
    work = df.copy()

    rank_metric = "fnr_rank_spearman"
    if rank_metric in work.columns:
        rank_values = pd.to_numeric(work[rank_metric], errors="coerce")
        covered = np.isfinite(rank_values)
        coverage = (
            work.assign(_fairness_rank_covered=covered.astype(float))
            .groupby(keep, dropna=False)["_fairness_rank_covered"]
            .mean()
            .rename("fairness_rank_coverage_rate")
            .reset_index()
        )
        out = out.merge(coverage, on=keep, how="left")
    else:
        out["fairness_rank_coverage_rate"] = np.nan

    for metric in metrics:
        if metric not in work.columns:
            continue
        values = pd.to_numeric(work[metric], errors="coerce")
        valid = np.isfinite(values)
        agg = (
            work.loc[valid, keep]
            .assign(**{metric: values.loc[valid].astype(float)})
            .groupby(keep, dropna=False)[metric]
            .mean()
            .reset_index()
        )
        out = out.merge(agg, on=keep, how="left")
    return out


def _prefer_summary_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Keep repeated S4 utility/fidelity rows from the primary grid, not the privacy rerun."""
    if df.empty or not {"run", "dataset_family", "method", "summary_level"}.issubset(df.columns):
        return df.copy()
    is_grid = df["run"].astype(str).str.contains("summary_grid", regex=False)
    grid_families = set(df.loc[is_grid, "dataset_family"].dropna())
    duplicate = (
        ~is_grid
        & df["dataset_family"].isin(grid_families)
        & df["method"].isin(ANALYSIS_METHODS)
        & df["summary_level"].isin(SUMMARY_LEVELS)
    )
    return df.loc[~duplicate].copy()


def _analysis_source(df: pd.DataFrame) -> pd.DataFrame:
    """Select one clean synthetic source row set before base-level aggregation."""
    out = _prefer_summary_grid(df)
    if out.empty or not {"method", "summary_level"}.issubset(out.columns):
        return out
    method = out["method"].astype(str)
    level = out["summary_level"].astype(str)
    summary_rows = method.isin(ANALYSIS_METHODS) & level.isin(SUMMARY_LEVELS)
    raw_rows = method.isin(RAW_GENERATOR_METHODS) & level.eq("RAW")
    if "reference_summary_level" in out.columns:
        raw_rows &= out["reference_summary_level"].astype(str).eq("S4")
    keep = summary_rows | raw_rows
    return out.loc[keep].copy()


def make_analysis_frame(bundle: PaperBundle) -> pd.DataFrame:
    keys = ["dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"]

    model = _analysis_source(bundle.tables["model_metrics.csv"])
    if not model.empty:
        if "downstream_model" in model.columns:
            macro = model["downstream_model"].astype(str).eq("macro_average")
            if macro.any():
                model = model.loc[macro].copy()
        model = _collapse_metric(
            model,
            keys,
            ["auroc", "auprc", "top10_recall", "auroc_utility_ratio", "top10_recall_ratio", "ece"],
        )

    dash = _collapse_dashboard_fidelity(
        _analysis_source(bundle.tables["dashboard_metrics.csv"]),
        keys,
        ["risk_mae", "risk_spearman", "risk_kendall", "top_group_overlap"],
    )
    fair = _collapse_fairness_fidelity(
        _analysis_source(bundle.tables["fairness_metrics.csv"]),
        keys,
        ["fnr_gap_error", "tpr_gap_error", "worst_group_recall_error", "fnr_rank_spearman", "high_fnr_overlap"],
    )
    disc = _collapse_metric(
        _analysis_source(bundle.tables["disclosure_metrics.csv"]),
        keys,
        ["released_min_cell", "mean_suppression_rate", "rare_combination_exposure_rate", "unsupported_combination_rate"],
    )
    priv = _collapse_metric(
        _analysis_source(bundle.tables["privacy_metrics.csv"]),
        keys,
        [
            "exact_train_match_rate",
            "train_record_reproduction_rate",
            "categorical_train_match_rate",
            "categorical_train_reproduction_rate",
            "full_profile_low_support_rate",
            "full_profile_unsupported_rate",
            "dcr_train_p01",
            "dcr_train_p05",
            "dcr_train_median",
            "dcr_privacy_gap_mean",
            "train_closer_rate",
            "raw_train_closer_rate",
            "nndr_train_median",
            "mia_dcr_auc",
            "mia_dcr_advantage",
            "learned_neighbor_mia_auc",
            "learned_neighbor_mia_advantage",
            "learned_neighbor_mia_best_feature_auc",
            "learned_neighbor_mia_best_feature_advantage",
        ],
    )
    summ = _collapse_metric(
        _analysis_source(bundle.tables["summary_fidelity.csv"]), keys, ["normalized_l1", "cell_mae"]
    )
    num = _collapse_numeric_fidelity(
        _analysis_source(bundle.tables["numeric_fidelity.csv"]),
        keys,
        ["mean_scaled_error", "missing_rate_error"],
    )

    frames = [x for x in [model, dash, fair, disc, priv, summ, num] if not x.empty]
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for frame in frames[1:]:
        merge_keys = [c for c in keys if c in out.columns and c in frame.columns]
        out = out.merge(frame, on=merge_keys, how="outer", validate="one_to_one")
    if out.duplicated(keys).any():
        raise ValueError("Analysis frame contains duplicate synthetic base natural keys")
    out["method_label"] = out["method"].map(METHOD_LABELS).fillna(out["method"])
    sort_keys = ["dataset_family", "dataset_instance", "seed", "summary_level", "method"]
    return out.sort_values(sort_keys).reset_index(drop=True)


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


def _paired_seed_metric_values(df: pd.DataFrame, metric: str) -> pd.Series:
    """Collapse repeated dataset instances within seed using complete cases."""
    if metric not in df.columns:
        return pd.Series(dtype=float)
    numeric = pd.to_numeric(df[metric], errors="coerce")
    if "seed" not in df.columns:
        return numeric

    paired = df.assign(_metric=numeric)
    unit_col = next(
        (
            col
            for col in ("dataset_instance", "week")
            if col in paired.columns and paired[col].notna().any()
        ),
        None,
    )
    if unit_col is None:
        return paired.groupby("seed", dropna=False)["_metric"].mean()

    per_unit = paired.groupby(["seed", unit_col], dropna=False)["_metric"].mean()
    expected_units = int(paired[unit_col].nunique(dropna=False))

    def complete_seed_mean(seed_values: pd.Series) -> float:
        finite = seed_values.dropna()
        if len(finite) != expected_units:
            return np.nan
        return float(finite.mean())

    return per_unit.groupby(level="seed").apply(complete_seed_mean)


def _summary_stats(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    rows = []
    for group_vals, g in df.groupby(group_cols, dropna=False):
        if not isinstance(group_vals, tuple):
            group_vals = (group_vals,)
        base = dict(zip(group_cols, group_vals))
        for metric in metrics:
            if metric not in g.columns:
                continue
            # For any family with multiple task instances, average instances
            # within each split seed before estimating uncertainty. OULAD now
            # has one fixed week-8 instance, so this reduces to three seed values.
            if "seed" in g.columns and not {"dataset_instance", "week"}.intersection(group_cols):
                values = _paired_seed_metric_values(g, metric)
            else:
                values = g[metric]
            stat = _mean_ci(values)
            row = dict(base)
            row.update({"metric": metric, **stat.to_dict()})
            rows.append(row)
    return pd.DataFrame(rows)


def _oracle_model_frame(model: pd.DataFrame) -> pd.DataFrame:
    if model.empty:
        return pd.DataFrame()
    data = _paper_main(_prefer_summary_grid(model))
    if data.empty or "method" not in data:
        return pd.DataFrame()
    data = data[data["method"].isin(ORACLE_METHODS)].copy()
    if data.empty:
        return data
    if "downstream_model" in data.columns:
        macro = data["downstream_model"].astype(str).eq("macro_average")
        if macro.any():
            data = data.loc[macro].copy()

    real = data[(data["method"] == "real") & (data["summary_level"] == "RAW")].copy()
    real_keys = [
        c
        for c in ["dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"]
        if c in real.columns
    ]
    if real_keys:
        real = real.drop_duplicates(subset=real_keys, keep="first")
    real["auroc_utility_ratio"] = 1.0
    real["top10_recall_ratio"] = 1.0

    summary_s4 = data["method"].isin(
        ["summit", *EXTERNAL_SUMMARY_ONLY_METHODS]
    ) & data["summary_level"].eq("S4")
    raw_generators = data["method"].isin(RAW_GENERATOR_METHODS) & data[
        "summary_level"
    ].eq("RAW")
    if "reference_summary_level" in data.columns:
        raw_generators &= data["reference_summary_level"].astype(str).eq("S4")
    non_real = data[summary_s4 | raw_generators].copy()
    if non_real.empty:
        non_real = data[(data["method"] != "real") & (data["summary_level"] != "RAW")].copy()

    out = pd.concat([real, non_real], ignore_index=True)
    if out.empty:
        return out
    default_access = pd.Series(
        np.where(
            out["method"].isin(["summit", *EXTERNAL_SUMMARY_ONLY_METHODS]),
            "summary_only",
            "raw_rows",
        ),
        index=out.index,
    )
    if "access" not in out:
        out["access"] = default_access
    else:
        out["access"] = out["access"].fillna(default_access)
    out["method_label"] = out["method"].map(METHOD_LABELS).fillna(out["method"])
    return out


def fig_raw_oracle_tstr(model: pd.DataFrame, out_dir: Path) -> None:
    data = _oracle_model_frame(model)
    if data.empty or not data["method"].isin(RAW_GENERATOR_METHODS).any():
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
                subset = data.loc[
                    (data["dataset_family"] == dataset) & (data["method"] == method)
                ]
                stat = _mean_ci(_paired_seed_metric_values(subset, metric))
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
        "SUMMIT-LA S4 uses only the released Summary Card; CTGAN, TVAE, and TabDDPM train on raw rows.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.22, top=0.78, wspace=0.28)
    _save(fig, out_dir / "fig_07_raw_oracle_tstr.png")


def fig_exact_privacy(df: pd.DataFrame, out_dir: Path) -> None:
    from summit_la.visualization.labels import PAPER_METHOD_LABELS, PRIVACY_VARIANTS
    from summit_la.visualization.privacy import load_full_privacy_results

    root = Path(__file__).resolve().parents[2]
    data = load_full_privacy_results(root) if (root / "outputs/main/privacy_s3").exists() else _paper_main(df)
    needed = {"exact_train_match_rate", "dcr_train_p01", "mia_dcr_auc", "full_profile_low_support_rate"}
    if data.empty or not needed.intersection(data.columns):
        return
    if "summary_level" in data.columns:
        level = data["summary_level"].astype(str)
        method = data["method"].astype(str)
        keep = method.isin(MAIN_METHODS) & level.eq("S4")
        keep |= method.eq("summit_s3") & level.eq("S3")
        keep |= method.isin(RAW_GENERATOR_METHODS) & level.eq("RAW")
        data = data.loc[keep].copy()
    method_order = PRIVACY_VARIANTS
    methods = [m for m in method_order if m in set(data["method"])]
    datasets = sorted(data["dataset_family"].dropna().unique().tolist())
    if not methods or not datasets:
        return

    metrics = [
        ("exact_train_match_rate", "Exact train-profile match rate", "support diagnostic", None),
        ("dcr_train_p01", "1st percentile DCR to train", "higher better", None),
        ("mia_dcr_auc", "DCR membership AUC", "closer to 0.5 better", 0.5),
        ("full_profile_low_support_rate", "Low-support profile share", "support diagnostic", None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.4), sharex=True)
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
                subset = data.loc[
                    (data["dataset_family"] == dataset) & (data["method"] == method)
                ]
                stat = _mean_ci(_paired_seed_metric_values(subset, metric))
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
        ax.set_xticklabels([PAPER_METHOD_LABELS[m].replace(" (", "\n(") for m in methods], fontsize=8, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Exact empirical privacy diagnostics", fontsize=12, fontweight="bold")
    fig.subplots_adjust(bottom=0.25, top=0.87, hspace=0.34, wspace=0.28)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fig_08_exact_empirical_privacy.txt").write_text(
        "Full-cohort empirical privacy diagnostics for SUMMIT-LA S3/S4 and six comparators. "
        "Panels report exact train-profile collision, the first percentile of synthetic-to-train "
        "Gower distance, DCR membership AUROC, and low-support categorical-profile share. "
        "Points are three-replicate means; whiskers are descriptive mean ± 1.96 SE intervals. "
        "Distances use all original rows, with train-only numeric ranges. Collision and "
        "profile support are not identity disclosure rates; no metric certifies privacy.\n",
        encoding="utf-8",
    )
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
    parts = [
        "one-way\nmarginals",
        "+ group x\noutcome",
        "+ conditional\nnumeric moments",
        "+ selected\nintersections",
    ]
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
                subset = g.loc[g["summary_level"] == lvl]
                stat = _mean_ci(_paired_seed_metric_values(subset, metric))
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


def fig_oulad_week8(df: pd.DataFrame, out_dir: Path) -> None:
    data = df[
        (df["dataset_instance"] == "oulad_week8")
        & (df["method"].isin(["independent", "outcome_conditioned", "ipf", "summit"]))
        & (df["summary_level"].isin(SUMMARY_LEVELS))
    ].copy()
    if data.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, metric, ylabel in [
        (axes[0], "top10_recall_ratio", "Top-10 recall utility ratio"),
        (axes[1], "auroc_utility_ratio", "AUROC utility ratio"),
    ]:
        if metric not in data:
            continue
        means = (
            data.groupby(["summary_level", "method"], dropna=False)[metric]
            .mean(numeric_only=True)
            .reset_index()
        )
        for method in ["independent", "outcome_conditioned", "ipf", "summit"]:
            values = [
                means.loc[
                    (means["summary_level"] == level) & (means["method"] == method),
                    metric,
                ].mean()
                for level in SUMMARY_LEVELS
            ]
            ax.plot(
                np.arange(len(SUMMARY_LEVELS)),
                values,
                marker=METHOD_MARKERS.get(method, "o"),
                lw=2.2 if method == "summit" else 1.4,
                label=METHOD_LABELS[method],
            )
        ax.axhline(1.0, color="#555555", ls="--", lw=1, alpha=0.7)
        ax.set_xlabel("Summary release level")
        ax.set_ylabel(ylabel)
        ax.set_xticks(np.arange(len(SUMMARY_LEVELS)))
        ax.set_xticklabels(SUMMARY_LEVELS)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "OULAD week-8 early-warning utility across summary levels",
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, out_dir / "fig_06_oulad_week8_utility.png")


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
        "dashboard_rank_coverage_rate",
        "risk_mae",
        "fnr_gap_error",
        "fairness_rank_coverage_rate",
        "high_fnr_overlap",
        "normalized_l1",
        "mean_scaled_error",
        "numeric_coverage_rate",
        "rare_combination_exposure_rate",
        "mean_suppression_rate",
        "exact_train_match_rate",
        "train_record_reproduction_rate",
        "categorical_train_match_rate",
        "categorical_train_reproduction_rate",
        "full_profile_low_support_rate",
        "full_profile_unsupported_rate",
        "dcr_train_p01",
        "dcr_train_p05",
        "dcr_train_median",
        "dcr_privacy_gap_mean",
        "train_closer_rate",
        "raw_train_closer_rate",
        "nndr_train_median",
        "mia_dcr_auc",
        "mia_dcr_advantage",
        "learned_neighbor_mia_auc",
        "learned_neighbor_mia_advantage",
        "learned_neighbor_mia_best_feature_auc",
        "learned_neighbor_mia_best_feature_advantage",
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
    if not oracle.empty and oracle["method"].isin(RAW_GENERATOR_METHODS).any():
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
        "categorical_train_match_rate",
        "categorical_train_reproduction_rate",
        "full_profile_low_support_rate",
        "full_profile_unsupported_rate",
        "dcr_train_p01",
        "dcr_train_p05",
        "dcr_train_median",
        "dcr_privacy_gap_mean",
        "train_closer_rate",
        "raw_train_closer_rate",
        "nndr_train_median",
        "mia_dcr_auc",
        "mia_dcr_advantage",
        "learned_neighbor_mia_auc",
        "learned_neighbor_mia_advantage",
        "learned_neighbor_mia_best_feature_auc",
        "learned_neighbor_mia_best_feature_advantage",
    ]
    if any(metric in df.columns for metric in privacy_metrics):
        privacy_data = _paper_main(df)
        present_metrics = [metric for metric in privacy_metrics if metric in privacy_data.columns]
        has_privacy = pd.Series(False, index=privacy_data.index)
        for metric in present_metrics:
            has_privacy |= np.isfinite(pd.to_numeric(privacy_data[metric], errors="coerce"))
        table5 = _summary_stats(
            privacy_data.loc[has_privacy],
            ["dataset_family", "method", "summary_level"],
            privacy_metrics,
        )
        table5.to_csv(main_dir / "table_05_exact_privacy_metrics.csv", index=False)
        _write_markdown_table(table5, main_dir / "table_05_exact_privacy_metrics.md")

    if not model.empty and "downstream_model" in model.columns:
        per_model = _paper_main(_prefer_summary_grid(model))
        per_model = per_model[
            ~per_model["downstream_model"].astype(str).eq("macro_average")
        ].copy()
        if "evaluation_status" in per_model.columns:
            per_model = per_model[
                per_model["evaluation_status"].astype(str).eq("ok")
            ]
        if not per_model.empty:
            table6 = _summary_stats(
                per_model,
                [
                    "dataset_family",
                    "method",
                    "summary_level",
                    "downstream_model",
                ],
                [
                    "auroc",
                    "auprc",
                    "top10_recall",
                    "auroc_utility_ratio",
                    "top10_recall_ratio",
                    "ece",
                ],
            )
            table6.to_csv(
                main_dir / "table_06_downstream_model_robustness.csv",
                index=False,
            )
            _write_markdown_table(
                table6,
                main_dir / "table_06_downstream_model_robustness.md",
            )

    runtime = bundle.tables["runtime_metrics.csv"]
    if not runtime.empty:
        runtime = runtime.copy()
        if "dataset_family" not in runtime.columns:
            runtime["dataset_family"] = runtime["dataset_instance"].map(_dataset_family)
        runtime_metrics = [
            "synthetic_acquisition_seconds",
            "synthetic_serialization_seconds",
            "fidelity_seconds",
            "privacy_seconds",
            "downstream_seconds",
            "total_seconds",
        ]
        table7 = _summary_stats(
            runtime,
            ["dataset_family", "run", "method", "summary_level", "runtime_scope"],
            runtime_metrics,
        )
        table7.to_csv(main_dir / "table_07_runtime_metrics.csv", index=False)
        _write_markdown_table(table7, main_dir / "table_07_runtime_metrics.md")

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
    fig_oulad_week8(df, main_fig_dir)
    fig_raw_oracle_tstr(bundle.tables["model_metrics.csv"], main_fig_dir)
    fig_exact_privacy(df, main_fig_dir)
    supp_figures(df, supp_fig_dir)
    return out_dir
