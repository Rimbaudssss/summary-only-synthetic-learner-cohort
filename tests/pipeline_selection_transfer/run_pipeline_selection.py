"""Evaluate whether synthetic-only validation supports pipeline selection.

The script consumes frozen canonical SUMMIT-LA cohorts and never writes into
``outputs/main``.  A developer ranks a fixed candidate grid using only
stratified cross-validation within a synthetic cohort.  The institution then
fits each candidate on the full synthetic cohort and evaluates it on the
matching protected learner-disjoint real holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.data.loaders import load_processed, maybe_prepare_dataset
from summit_la.evaluation.modeling import make_pipeline
from summit_la.randomness import STREAM_DERIVATION, named_stream_seed

DATASETS = {
    "uci": {
        "label": "UCI",
        "instance": "uci_both_early",
        "run": "uci_summary_grid",
    },
    "oulad": {
        "label": "OULAD",
        "instance": "oulad_week8",
        "run": "oulad_summary_grid",
    },
    "mooc": {
        "label": "MOOC",
        "instance": "mooc_harvardx_day28_50k",
        "run": "mooc_summary_grid",
    },
}
LEVELS = ("S1", "S2", "S3", "S4")
SEEDS = (0, 1, 2)
FAMILY_LABELS = {
    "logistic": "Logistic regression",
    "mlp": "MLP",
    "lightgbm": "LightGBM",
}
COLORS = {"UCI": "#0072B2", "OULAD": "#D55E00", "MOOC": "#009E73"}


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    family: str
    description: str
    parameters: dict[str, Any]
    order: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(path: Path) -> tuple[dict[str, Any], list[Candidate]]:
    with path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    candidates = []
    for order, raw in enumerate(protocol["candidates"]):
        parameters = dict(raw["parameters"])
        if "model__hidden_layer_sizes" in parameters:
            parameters["model__hidden_layer_sizes"] = tuple(
                parameters["model__hidden_layer_sizes"]
            )
        candidates.append(
            Candidate(
                candidate_id=str(raw["candidate_id"]),
                family=str(raw["family"]),
                description=str(raw["description"]),
                parameters=parameters,
                order=order,
            )
        )
    ids = [candidate.candidate_id for candidate in candidates]
    if len(candidates) != 12 or len(ids) != len(set(ids)):
        raise ValueError("the frozen protocol must contain 12 unique candidates")
    if {candidate.family for candidate in candidates} != set(FAMILY_LABELS):
        raise ValueError("the frozen protocol must cover all three model families")
    return protocol, candidates


def load_dataset(dataset: str):
    paths = maybe_prepare_dataset(
        dataset=dataset,
        raw_dir=REPOSITORY_ROOT / "data" / "raw",
        processed_dir=REPOSITORY_ROOT / "data" / "processed",
        uci_subject="both",
        uci_task="early",
        oulad_weeks=(8,),
        mooc_sample_n=50_000,
        mooc_seed=42,
    )
    if len(paths) != 1:
        raise RuntimeError(f"expected one maintained task for {dataset}")
    return load_processed(*paths[0])


def synthetic_path(root: Path, dataset: str, seed: int, level: str) -> Path:
    layout = DATASETS[dataset]
    return (
        root
        / layout["run"]
        / "synthetic_samples"
        / f"{layout['instance']}_seed{seed}_{level}_summit.csv.gz"
    )


def make_candidate_pipeline(spec, candidate: Candidate, random_state: int):
    pipeline = make_pipeline(spec, model_name=candidate.family, random_state=random_state)
    pipeline.set_params(**candidate.parameters)
    pipeline.set_params(model__random_state=int(random_state))
    return pipeline


def fit_pipeline(pipeline, family: str, features: pd.DataFrame, target: np.ndarray):
    if family == "mlp":
        weights = compute_sample_weight(class_weight="balanced", y=target)
        pipeline.fit(features, target, model__sample_weight=weights)
    else:
        pipeline.fit(features, target)
    return pipeline


def positive_scores(pipeline, features: pd.DataFrame) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return np.asarray(pipeline.predict_proba(features)[:, 1], dtype=float)


def metric_pair(target: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    return (
        float(roc_auc_score(target, scores)),
        float(average_precision_score(target, scores)),
    )


def evaluate_candidate(
    synthetic: pd.DataFrame,
    real_test: pd.DataFrame,
    spec,
    candidate: Candidate,
    *,
    dataset: str,
    level: str,
    seed: int,
    folds: int,
) -> dict[str, Any]:
    features = [*spec.categorical_cols, *spec.numeric_cols]
    synthetic_x = synthetic[features].copy()
    synthetic_y = synthetic[spec.target_col].astype(int).to_numpy()
    real_x = real_test[features].copy()
    real_y = real_test[spec.target_col].astype(int).to_numpy()
    cv_seed = named_stream_seed(seed, f"pipeline-selection-cv|{dataset}|{level}")
    predictor_groups = pd.util.hash_pandas_object(synthetic_x, index=False).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=folds,
        shuffle=True,
        random_state=cv_seed,
    )
    cv_aurocs: list[float] = []
    cv_auprcs: list[float] = []
    started = time.perf_counter()
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(synthetic_x, synthetic_y, groups=predictor_groups)
    ):
        model_seed = named_stream_seed(
            seed,
            f"pipeline-selection-model|{dataset}|{level}|{candidate.candidate_id}|fold{fold}",
        )
        pipeline = make_candidate_pipeline(spec, candidate, model_seed)
        fit_pipeline(
            pipeline,
            candidate.family,
            synthetic_x.iloc[train_index],
            synthetic_y[train_index],
        )
        scores = positive_scores(pipeline, synthetic_x.iloc[validation_index])
        auroc, auprc = metric_pair(synthetic_y[validation_index], scores)
        cv_aurocs.append(auroc)
        cv_auprcs.append(auprc)

    full_seed = named_stream_seed(
        seed,
        f"pipeline-selection-model|{dataset}|{level}|{candidate.candidate_id}|full",
    )
    pipeline = make_candidate_pipeline(spec, candidate, full_seed)
    fit_pipeline(pipeline, candidate.family, synthetic_x, synthetic_y)
    real_scores = positive_scores(pipeline, real_x)
    real_auroc, real_auprc = metric_pair(real_y, real_scores)
    return {
        "dataset": DATASETS[dataset]["label"],
        "dataset_key": dataset,
        "dataset_instance": DATASETS[dataset]["instance"],
        "seed": int(seed),
        "summary_level": level,
        "candidate_id": candidate.candidate_id,
        "candidate_order": candidate.order,
        "model_family": candidate.family,
        "description": candidate.description,
        "synthetic_cv_auroc": float(np.mean(cv_aurocs)),
        "synthetic_cv_auroc_sd": float(np.std(cv_aurocs, ddof=1)),
        "synthetic_cv_auprc": float(np.mean(cv_auprcs)),
        "real_holdout_auroc": real_auroc,
        "real_holdout_auprc": real_auprc,
        "cv_folds": folds,
        "fit_eval_seconds": time.perf_counter() - started,
    }


def summarize_selection(candidate_scores: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["dataset", "dataset_key", "dataset_instance", "seed", "summary_level"]
    for key, group in candidate_scores.groupby(keys, sort=False):
        group = group.sort_values("candidate_order").copy()
        expected = set(range(len(group)))
        if len(group) != 12 or set(group["candidate_order"].astype(int)) != expected:
            raise RuntimeError(f"incomplete candidate grid for {key}")
        rho = spearmanr(
            group["synthetic_cv_auroc"],
            group["real_holdout_auroc"],
        ).statistic
        synthetic_ranked = group.sort_values(
            ["synthetic_cv_auroc", "candidate_order"],
            ascending=[False, True],
        )
        real_ranked = group.sort_values(
            ["real_holdout_auroc", "candidate_order"],
            ascending=[False, True],
        )
        selected = synthetic_ranked.iloc[0]
        oracle = real_ranked.iloc[0]
        synthetic_top = set(synthetic_ranked.head(top_k)["candidate_id"])
        real_top = set(real_ranked.head(top_k)["candidate_id"])
        real_rank_lookup = {
            candidate_id: rank
            for rank, candidate_id in enumerate(real_ranked["candidate_id"], start=1)
        }
        second_cv = float(synthetic_ranked.iloc[1]["synthetic_cv_auroc"])
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n_candidates": len(group),
                "spearman_rank_correlation": float(rho),
                "selection_regret": float(
                    oracle["real_holdout_auroc"] - selected["real_holdout_auroc"]
                ),
                "top3_pipeline_agreement": len(synthetic_top & real_top) / top_k,
                "top3_overlap_count": len(synthetic_top & real_top),
                "selected_pipeline": selected["candidate_id"],
                "selected_family": selected["model_family"],
                "selected_real_auroc": float(selected["real_holdout_auroc"]),
                "oracle_pipeline": oracle["candidate_id"],
                "oracle_family": oracle["model_family"],
                "oracle_real_auroc": float(oracle["real_holdout_auroc"]),
                "selected_real_auprc": float(selected["real_holdout_auprc"]),
                "real_rank_of_selected": int(real_rank_lookup[selected["candidate_id"]]),
                "synthetic_selection_margin": float(
                    selected["synthetic_cv_auroc"] - second_cv
                ),
                "selected_family_matches_oracle": int(
                    selected["model_family"] == oracle["model_family"]
                ),
                "selected_within_001_of_oracle": int(
                    oracle["real_holdout_auroc"] - selected["real_holdout_auroc"]
                    <= 0.01 + 1e-12
                ),
                "candidate_real_auroc_spread": float(
                    group["real_holdout_auroc"].max()
                    - group["real_holdout_auroc"].min()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["dataset", "seed", "summary_level"]
    ).reset_index(drop=True)


def summarize_across_replicates(selection: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "spearman_rank_correlation",
        "selection_regret",
        "top3_pipeline_agreement",
        "real_rank_of_selected",
        "selected_family_matches_oracle",
        "selected_within_001_of_oracle",
        "candidate_real_auroc_spread",
    ]
    rows: list[dict[str, Any]] = []
    for key, group in selection.groupby(["dataset", "summary_level"], sort=False):
        for metric in metrics:
            values = group[metric].astype(float)
            rows.append(
                {
                    "dataset": key[0],
                    "summary_level": key[1],
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "n_replicates": len(values),
                }
            )
    return pd.DataFrame(rows)


def write_latex_summary(summary: pd.DataFrame, output: Path) -> None:
    labels = {
        "spearman_rank_correlation": r"Spearman $\rho$ $\uparrow$",
        "selection_regret": r"Selection regret $\downarrow$",
        "top3_pipeline_agreement": r"Top-3 agreement $\uparrow$",
    }
    datasets = ("UCI", "OULAD", "MOOC")
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        "Dataset & Metric & S1 & S2 & S3 & S4 \\\\",
        r"\midrule",
    ]
    for dataset_index, dataset in enumerate(datasets):
        for metric, metric_label in labels.items():
            cells = []
            for level in LEVELS:
                row = summary.loc[
                    summary["dataset"].eq(dataset)
                    & summary["summary_level"].eq(level)
                    & summary["metric"].eq(metric)
                ].iloc[0]
                if metric == "selection_regret":
                    cells.append(f"{row['mean']:.3f}")
                else:
                    cells.append(f"{row['mean']:.2f}")
            prefix = dataset if metric == "spearman_rank_correlation" else ""
            lines.append(
                f"{prefix} & {metric_label} & " + " & ".join(cells) + " \\\\"
            )
        if dataset_index < len(datasets) - 1:
            lines.append(r"\addlinespace")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_selection(selection: pd.DataFrame, output_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    metrics = [
        (
            "spearman_rank_correlation",
            "A  Pipeline ranking transfer",
            "Spearman rank correlation",
            (-1.05, 1.05),
        ),
        (
            "selection_regret",
            "B  Cost of synthetic-only selection",
            "AUROC selection regret (lower is better)",
            None,
        ),
        (
            "top3_pipeline_agreement",
            "C  Shortlist transfer",
            "Top-3 pipeline agreement",
            (-0.05, 1.05),
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.35), constrained_layout=False)
    x = np.arange(len(LEVELS), dtype=float)
    offsets = {"UCI": -0.16, "OULAD": 0.0, "MOOC": 0.16}
    for axis, (metric, title, ylabel, ylim) in zip(axes, metrics, strict=True):
        for dataset in ("UCI", "OULAD", "MOOC"):
            subset = selection[selection["dataset"].eq(dataset)]
            means = []
            for level_index, level in enumerate(LEVELS):
                values = subset.loc[
                    subset["summary_level"].eq(level), metric
                ].astype(float)
                means.append(values.mean())
                jitter = np.linspace(-0.035, 0.035, len(values))
                axis.scatter(
                    np.full(len(values), x[level_index] + offsets[dataset]) + jitter,
                    values,
                    s=14,
                    color=COLORS[dataset],
                    alpha=0.28,
                    linewidths=0,
                    zorder=2,
                )
            axis.plot(
                x + offsets[dataset],
                means,
                marker="o",
                markersize=4.5,
                linewidth=1.8,
                color=COLORS[dataset],
                label=dataset,
                zorder=3,
            )
        axis.axvline(1.5, color="#999999", linewidth=0.8, linestyle="--", zorder=0)
        axis.set_xticks(x, LEVELS)
        axis.set_xlabel("Released Summary Card tier")
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontsize=9.2)
        axis.grid(axis="y", color="#E3E6E8", linewidth=0.65)
        if ylim is not None:
            axis.set_ylim(*ylim)
        elif metric == "selection_regret":
            upper = max(0.02, float(selection[metric].max()) * 1.15)
            axis.set_ylim(-upper * 0.03, upper)
    axes[0].legend(frameon=False, ncol=3, loc="lower left", fontsize=7.6)
    fig.suptitle(
        "Can a developer choose a pipeline using only the synthetic cohort?",
        x=0.06,
        y=0.985,
        ha="left",
        fontsize=11.2,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.925,
        "12 fixed candidates; 3-fold synthetic CV for selection; protected real learner holdout for transfer",
        ha="left",
        va="top",
        fontsize=7.8,
        color="#4D4D4D",
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.18, top=0.80, wspace=0.34)
    for suffix in ("pdf", "png"):
        fig.savefig(
            output_dir / f"fig_01_pipeline_selection_transfer.{suffix}",
            dpi=320,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_s3_rank_scatter(candidate_scores: pd.DataFrame, output_dir: Path) -> None:
    frame = candidate_scores[candidate_scores["summary_level"].eq("S3")].copy()
    family_colors = {
        "logistic": "#0072B2",
        "mlp": "#009E73",
        "lightgbm": "#D55E00",
    }
    seed_markers = {0: "o", 1: "s", 2: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.15))
    for axis, dataset in zip(axes, ("UCI", "OULAD", "MOOC"), strict=True):
        subset = frame[frame["dataset"].eq(dataset)]
        for family in FAMILY_LABELS:
            for seed in SEEDS:
                points = subset[
                    subset["model_family"].eq(family) & subset["seed"].eq(seed)
                ]
                axis.scatter(
                    points["synthetic_cv_auroc"],
                    points["real_holdout_auroc"],
                    color=family_colors[family],
                    marker=seed_markers[seed],
                    s=26,
                    alpha=0.72,
                    edgecolor="white",
                    linewidth=0.35,
                )
        axis.set_title(dataset, fontsize=9.4, fontweight="bold")
        axis.set_xlabel("Synthetic 3-fold CV AUROC")
        axis.set_ylabel("Real-holdout TSTR AUROC")
        axis.grid(color="#E3E6E8", linewidth=0.6)
    family_handles = [
        plt.Line2D(
            [], [], marker="o", linestyle="", color=family_colors[family],
            label=label, markersize=5,
        )
        for family, label in FAMILY_LABELS.items()
    ]
    seed_handles = [
        plt.Line2D(
            [], [], marker=marker, linestyle="", color="#555555",
            label=f"seed {seed}", markersize=5,
        )
        for seed, marker in seed_markers.items()
    ]
    fig.legend(
        handles=[*family_handles, *seed_handles],
        frameon=False,
        ncol=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        fontsize=7.4,
    )
    fig.suptitle("S3 candidate-level validation-to-transfer relationship", y=1.12, fontsize=10.5, fontweight="bold")
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.18, top=0.86, wspace=0.29)
    for suffix in ("pdf", "png"):
        fig.savefig(
            output_dir / f"fig_02_s3_candidate_transfer.{suffix}",
            dpi=320,
            bbox_inches="tight",
        )
    plt.close(fig)


def audit(
    candidate_scores: pd.DataFrame,
    selection: pd.DataFrame,
    datasets: tuple[str, ...],
    seeds: tuple[int, ...],
    levels: tuple[str, ...],
    n_candidates: int,
) -> None:
    expected_scores = len(datasets) * len(seeds) * len(levels) * n_candidates
    expected_selection = len(datasets) * len(seeds) * len(levels)
    if len(candidate_scores) != expected_scores:
        raise RuntimeError(
            f"candidate-score audit failed: {len(candidate_scores)} != {expected_scores}"
        )
    if len(selection) != expected_selection:
        raise RuntimeError(
            f"selection audit failed: {len(selection)} != {expected_selection}"
        )
    numeric = candidate_scores[
        [
            "synthetic_cv_auroc",
            "synthetic_cv_auroc_sd",
            "synthetic_cv_auprc",
            "real_holdout_auroc",
            "real_holdout_auprc",
        ]
    ]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise RuntimeError("candidate-score audit found missing/non-finite metrics")
    for column in (
        "spearman_rank_correlation",
        "selection_regret",
        "top3_pipeline_agreement",
    ):
        if not np.isfinite(selection[column].to_numpy(dtype=float)).all():
            raise RuntimeError(f"selection audit found missing/non-finite {column}")
    if (selection["selection_regret"] < -1e-12).any():
        raise RuntimeError("selection regret must be non-negative")
    if not selection["top3_overlap_count"].isin((0, 1, 2, 3)).all():
        raise RuntimeError("top-3 overlap count outside its support")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="outputs/main")
    parser.add_argument(
        "--protocol",
        default="tests/pipeline_selection_transfer/protocol.json",
    )
    parser.add_argument(
        "--output-dir",
        default="tests/pipeline_selection_transfer/results",
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--cv-folds", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = (REPOSITORY_ROOT / args.root).resolve()
    protocol_path = (REPOSITORY_ROOT / args.protocol).resolve()
    output_dir = (REPOSITORY_ROOT / args.output_dir).resolve()
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    protocol, candidates = load_protocol(protocol_path)
    datasets = tuple(args.datasets)
    seeds = tuple(int(seed) for seed in args.seeds)
    levels = tuple(args.levels)
    if args.cv_folds != int(protocol["synthetic_validation"]["folds"]):
        raise ValueError("cv-folds must match the frozen protocol")

    rows: list[dict[str, Any]] = []
    input_files: list[dict[str, Any]] = []
    total = len(datasets) * len(seeds) * len(levels) * len(candidates)
    completed = 0
    for dataset in datasets:
        frame, spec = load_dataset(dataset)
        for seed in seeds:
            _, real_test, split = _split(frame, spec, seed=seed, test_size=0.30)
            real_test = _coerce_to_spec_columns(real_test, spec)
            for level in levels:
                path = synthetic_path(root, dataset, seed, level)
                if not path.is_file():
                    raise FileNotFoundError(path)
                synthetic = _coerce_to_spec_columns(pd.read_csv(path), spec)
                input_files.append(
                    {
                        "path": str(path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
                print(
                    f"[GROUP] dataset={dataset} seed={seed} level={level} "
                    f"rows={len(synthetic)}",
                    flush=True,
                )
                for candidate in candidates:
                    row = evaluate_candidate(
                        synthetic,
                        real_test,
                        spec,
                        candidate,
                        dataset=dataset,
                        level=level,
                        seed=seed,
                        folds=args.cv_folds,
                    )
                    row.update(
                        {
                            "split_strategy": split["split_strategy"],
                            "test_group_fingerprint": split["test_group_fingerprint"],
                            "protocol_sha256": sha256(protocol_path),
                        }
                    )
                    rows.append(row)
                    completed += 1
                    print(
                        f"[DONE {completed:03d}/{total:03d}] "
                        f"{candidate.candidate_id} cv={row['synthetic_cv_auroc']:.3f} "
                        f"real={row['real_holdout_auroc']:.3f}",
                        flush=True,
                    )

    candidate_scores = pd.DataFrame(rows).sort_values(
        ["dataset", "seed", "summary_level", "candidate_order"]
    ).reset_index(drop=True)
    selection = summarize_selection(candidate_scores)
    summary = summarize_across_replicates(selection)
    audit(candidate_scores, selection, datasets, seeds, levels, len(candidates))

    candidate_scores.to_csv(output_dir / "candidate_scores.csv", index=False)
    selection.to_csv(output_dir / "selection_metrics.csv", index=False)
    summary.to_csv(output_dir / "selection_summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "candidate_id": candidate.candidate_id,
                "model_family": candidate.family,
                "description": candidate.description,
                "candidate_order": candidate.order,
            }
            for candidate in candidates
        ]
    ).to_csv(output_dir / "candidate_grid.csv", index=False)
    write_latex_summary(summary, output_dir / "table_pipeline_selection_summary.tex")
    plot_selection(selection, figure_dir)
    plot_s3_rank_scatter(candidate_scores, figure_dir)
    manifest = {
        "protocol_version": protocol["protocol_version"],
        "protocol_sha256": sha256(protocol_path),
        "random_stream_derivation": STREAM_DERIVATION,
        "datasets": list(datasets),
        "seeds": list(seeds),
        "summary_levels": list(levels),
        "n_candidates": len(candidates),
        "cv_folds": args.cv_folds,
        "candidate_score_rows": len(candidate_scores),
        "selection_rows": len(selection),
        "inputs": input_files,
        "outputs": {
            name: sha256(output_dir / name)
            for name in (
                "candidate_grid.csv",
                "candidate_scores.csv",
                "selection_metrics.csv",
                "selection_summary.csv",
                "table_pipeline_selection_summary.tex",
            )
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("\n[SELECTION SUMMARY]", flush=True)
    print(
        summary[
            summary["metric"].isin(
                (
                    "spearman_rank_correlation",
                    "selection_regret",
                    "top3_pipeline_agreement",
                )
            )
        ].to_string(index=False),
        flush=True,
    )
    print(f"[AUDIT PASSED] wrote complete results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
