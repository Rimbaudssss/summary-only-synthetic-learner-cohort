"""Fidelity/utility comparisons from existing evaluation rows.

No learner records enter a generator here. Numeric standard-deviation errors
are merely rescaled using the already released Card, not newly evaluated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from summit_la.visualization.captions import write_figure_caption
from summit_la.visualization.labels import PAPER_METHOD_LABELS
from summit_la.visualization.privacy import configure

DATASETS = ("UCI", "OULAD", "MOOC")
MODELS = ("logistic", "mlp", "lightgbm")
KEYS = ["dataset_family", "seed", "method"]
MAIN_STEM = "fig_03_fidelity_utility"
SUPP_STEM = "supp_fig_06_fidelity_breakdown"
METHODS = {
    "independent": ("Independent marginals", "#8293A1", "o"),
    "outcome_conditioned": ("Outcome-conditioned independent", "#BD9264", "s"),
    "ipf": ("IPF / global moments", "#4F82B0", "^"),
    "conditional_moments": ("IPF / target moments", "#8573B0", "D"),
    "censored_entropy": ("Censored projection / global", "#C76750", "v"),
    "summit": ("SUMMIT", "#008577", "*"),
    "llm_chatgpt": (PAPER_METHOD_LABELS["llm_chatgpt"], "#474D5A", "P"),
    "llm_deepseek": (PAPER_METHOD_LABELS["llm_deepseek"], "#BA699A", "X"),
    "llm_grok": (PAPER_METHOD_LABELS["llm_grok"], "#AD8718", "h"),
}
MAIN_METHODS = {
    "summit": ("SUMMIT (S4)", "#008577", "*"),
    "llm_chatgpt": METHODS["llm_chatgpt"],
    "llm_deepseek": METHODS["llm_deepseek"],
    "llm_grok": METHODS["llm_grok"],
    "ctgan": ("CTGAN", "#0072B2", "o"),
    "tvae": ("TVAE", "#D55E00", "s"),
    "tabddpm": ("TabDDPM", "#7A61A8", "D"),
}
ROW_METHODS = {"ctgan", "tvae", "tabddpm"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _moment_key(feature, dims, target) -> tuple:
    dims = "" if pd.isna(dims) else str(dims)
    return str(feature), dims, None if dims == "" else int(target)


def _source_rows(root: Path, name: str) -> pd.DataFrame:
    rows = pd.read_csv(root / "outputs/main/reports/supp_tables" / name, low_memory=False)


    expected_run = rows.dataset_family.str.lower() + "_summary_grid"
    rows = rows[
        rows.run.eq(expected_run)
        & rows.summary_level.eq("S4")
        & rows.method.isin(METHODS)
    ].copy()
    if not rows.access.eq("summary_only").all():
        raise ValueError("The fidelity comparison must be S4 summary-only")
    if not rows.reference_summary_level.eq("S4").all():
        raise ValueError("Fidelity references must be identical S4 Cards")
    return rows


def validate_groups(rows: pd.DataFrame, methods=None) -> None:
    methods = METHODS if methods is None else methods
    expected = {
        (dataset, seed, method)
        for dataset in DATASETS
        for seed in range(3)
        for method in methods
    }
    if set(rows[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Exactly {len(methods)} methods x three datasets x three seeds required")


def prepare_main_fidelity_data(root: Path) -> pd.DataFrame:
    """Compare seven generators against the same released S4 statistics.

    Reuse evaluated numerical errors and model scores, with one canonical run
    per method. Raw-row access is retained as metadata, not labeled Card-only.
    """
    def source(name):
        frame = pd.read_csv(root / "outputs/main/reports/supp_tables" / name, low_memory=False)
        suffix = frame.method.map({
            method: ("_s4_tabddpm_reference" if method == "tabddpm" else
                     "_s4_raw_references" if method in ROW_METHODS else "_summary_grid")
            for method in MAIN_METHODS
        })
        expected_run = frame.dataset_family.str.lower() + suffix
        frame = frame[frame.run.eq(expected_run) & frame.reference_summary_level.eq("S4")].copy()
        row_access = frame.method.isin(ROW_METHODS)
        if not frame.access.eq(np.where(row_access, "raw_rows", "summary_only")).all():
            raise ValueError("Generator access metadata differs from the comparison design")
        if not frame.summary_level.eq(np.where(row_access, "RAW", "S4")).all():
            raise ValueError("Unexpected generation profile in the main comparison")
        return frame

    models = source("raw_model_metrics.csv")
    models = models[models.downstream_model.isin(MODELS)].copy()
    numeric = source("raw_numeric_fidelity.csv")
    cards = _load_cards(root)
    validate_groups(models, MAIN_METHODS)
    validate_groups(numeric, MAIN_METHODS)
    if models.duplicated(KEYS + ["downstream_model"]).any():
        raise ValueError("Duplicate main-comparison model rows")
    if not models.evaluation_status.eq("ok").all() or not models.auroc.between(0, 1).all():
        raise ValueError("Missing main-comparison predictive scores")
    for frame in (models, numeric):
        if not frame.group_overlap_count.eq(0).all() or not frame.seed.eq(frame.split_seed).all():
            raise ValueError("Main comparison must use learner-disjoint paired splits")
    split_columns = ["train_group_fingerprint", "test_group_fingerprint"]
    combined = pd.concat([models, numeric], ignore_index=True)
    if combined[split_columns].isna().any().any() or combined.groupby(
        ["dataset_family", "seed"]
    )[split_columns].nunique().ne(1).any().any():
        raise ValueError("Fidelity and utility must share training and holdout learners")

    manifest = json.loads((root / "LLM/validation_manifest.json").read_text(encoding="utf-8"))
    results = []
    for key, group in models.groupby(KEYS):
        dataset, seed, method = key
        entry = cards[dataset, seed]
        card = entry["card"]
        if len(group) != 3 or set(group.downstream_model) != set(MODELS):
            raise ValueError("Each cohort requires exactly three downstream models")
        if not group.n_train.eq(card["n"]).all():
            raise ValueError("Generator cohort size differs from the S4 reference")
        if method.startswith("llm_"):
            records = [r for r in manifest["records"] if
                       r["dataset_instance"] == group.dataset_instance.iloc[0]
                       and r["replicate_seed"] == seed and r["provider"] == method[4:]]
            if len(records) != 1:
                raise ValueError("Missing evaluated LLM artifact binding")
            record = records[0]
            if (record["status"] != "accepted" or record["rows"] != card["n"]
                    or record["card_sha256"] != entry["reference"]["card_sha256"]
                    or not group.external_sha256.eq(record["sha256"]).all()):
                raise ValueError("Saved LLM scores are not bound to the S4 Card")
        part = numeric[(numeric.dataset_family == dataset) & (numeric.seed == seed)
                       & (numeric.method == method)].copy()
        moments = {_moment_key(m["feature"], m.get("group_dims", ""), m.get("at_risk")): m
                   for m in card["numeric_moments"] if m.get("group_dims", "") != "GLOBAL_CORRELATION"}
        keys = [_moment_key(r.feature, r.group_dims, r.at_risk) for r in part.itertuples()]
        if len(keys) != len(set(keys)) or set(keys) != set(moments):
            raise ValueError("Incomplete or duplicated S4 numerical reference cells")
        if not part.evaluation_status.eq("evaluated").all():
            raise ValueError("A main-comparison numeric cell was not evaluated")
        scales = []
        for row, moment_key in zip(part.itertuples(), keys):
            moment = moments[moment_key]
            if row.reference_group_n != moment["n"] or row.reference_observed_n != moment["n_observed"]:
                raise ValueError("Numerical support differs from the S4 reference")
            if moment_key[1] == "" and row.synthetic_group_n != card["n"]:
                raise ValueError("Numeric evaluation uses a different cohort size")
            scale = float(moment.get("std", 0) or 0)
            scales.append(scale if np.isfinite(scale) and scale > 1e-9 else 1.0)
        if (not np.isfinite(part.mean_scaled_error).all() or part.mean_scaled_error.lt(0).any()
                or not np.allclose(part.mean_abs_error / scales, part.mean_scaled_error, atol=1e-12, rtol=1e-9)):
            raise ValueError("Invalid numerical error scaling")
        target = part[part.group_dims.eq("at_risk")]
        if target.empty:
            raise ValueError("Outcome-conditioned numerical cells are required")
        results.append(dict(zip(KEYS, key)) | {
            "method_label": MAIN_METHODS[method][0],
            "access": group.access.iloc[0],
            "summary_level": group.summary_level.iloc[0],
            "reference_summary_level": "S4",
            "target_mean_error": target.mean_scaled_error.mean(),
            "auroc": group.auroc.mean(),
            "numeric_coverage": len(part) / len(moments),
            "numeric_target_cells": len(target),
            "n_models": len(group),
            "card_sha256": entry["reference"]["card_sha256"],
            "card_n": card["n"],
            "source_run": group.run.iloc[0],
            "train_group_fingerprint": group.train_group_fingerprint.iloc[0],
            "test_group_fingerprint": group.test_group_fingerprint.iloc[0],
        })
    return pd.DataFrame(results)


def _load_cards(root: Path) -> dict:
    cards = {}
    for dataset in DATASETS:
        run = root / "outputs/main" / f"{dataset.lower()}_summary_grid"
        references = json.loads(
            (run / "card_references.json").read_text(encoding="utf-8")
        )
        for ref in references:
            if ref["summary_level"] != "S4":
                continue
            path = run / ref["card_path"]
            if _sha(path) != ref["card_sha256"]:
                raise ValueError(f"Card hash mismatch: {path}")
            card = json.loads(path.read_text(encoding="utf-8"))
            if card["level"] != "S4" or card["target_col"] != "at_risk":
                raise ValueError("Unexpected Card contract")
            key = dataset, ref["split_seed"]
            if key in cards:
                raise ValueError("Duplicate replicate Card")
            cards[key] = {"card": card, "reference": ref}
    if set(cards) != {(ds, seed) for ds in DATASETS for seed in range(3)}:
        raise ValueError("Nine S4 Card references are required")
    return cards


def _validate_models(models: pd.DataFrame, cards: dict, root: Path) -> None:
    validate_groups(models)
    if models.duplicated(KEYS + ["downstream_model"]).any():
        raise ValueError("Duplicate model evaluations must not count as replicates")
    for key, group in models.groupby(KEYS):
        if set(group.downstream_model) != set(MODELS) or len(group) != 3:
            raise ValueError("Each replicate needs LR, MLP and LightGBM exactly once")
        card = cards[key[:2]]["card"]
        if not group.n_train.eq(card["n"]).all():
            raise ValueError("Synthetic cohort size differs from Card size")
    if (
        not models.evaluation_status.eq("ok").all()
        or not models.auroc.between(0, 1).all()
    ):
        raise ValueError("Missing or unsuccessful downstream evaluation")
    if not models.group_overlap_count.eq(0).all():
        raise ValueError("Learner split is not disjoint")
    if not models.seed.eq(models.split_seed).all():
        raise ValueError("Mismatched replicate/split seed")
    for _, group in models.groupby(["dataset_family", "seed"]):
        for col in (
            "dataset_instance",
            "train_group_fingerprint",
            "test_group_fingerprint",
            "n_test",
        ):
            if group[col].nunique(dropna=False) != 1 or group[col].isna().any():
                raise ValueError(f"Same-Card comparison has different splits: {col}")
    manifest = json.loads(
        (root / "LLM/validation_manifest.json").read_text(encoding="utf-8")
    )
    records = manifest["records"]
    for (dataset, seed, method), group in models[
        models.method.str.startswith("llm_")
    ].groupby(KEYS):
        matches = [
            r
            for r in records
            if r["dataset_instance"] == group.dataset_instance.iloc[0]
            and r["replicate_seed"] == seed
            and r["provider"] == method[4:]
        ]
        if len(matches) != 1:
            raise ValueError("Missing or duplicate LLM manifest record")
        record = matches[0]
        entry = cards[dataset, seed]
        if (
            record["status"] != "accepted"
            or record["card_sha256"] != entry["reference"]["card_sha256"]
        ):
            raise ValueError("LLM artifact is not bound to the exact S4 Card")
        if record["rows"] != entry["card"]["n"]:
            raise ValueError("LLM artifact has a different cohort size")
        if not group.external_sha256.eq(record["sha256"]).all():
            raise ValueError("LLM evaluation and manifest artifacts differ")
        if _sha(root / record["file"].replace("\\", "/")) != record["sha256"]:
            raise ValueError("LLM artifact changed since evaluation")


def prepare_fidelity_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate release/artifact provenance and return per-seed plot data."""
    models = _source_rows(root, "raw_model_metrics.csv")
    models = models[models.downstream_model.isin(MODELS)].copy()
    numeric = _source_rows(root, "raw_numeric_fidelity.csv")
    counts = _source_rows(root, "raw_summary_fidelity.csv")
    cards = _load_cards(root)
    _validate_models(models, cards, root)
    for rows in (numeric, counts):
        validate_groups(rows)
        if not rows.group_overlap_count.eq(0).all():
            raise ValueError("Fidelity evaluation split is not disjoint")
        if (
            rows.groupby(KEYS)[["train_group_fingerprint", "test_group_fingerprint"]]
            .nunique(dropna=False)
            .ne(1)
            .any()
            .any()
        ):
            raise ValueError("Inconsistent splits within fidelity evaluation")
        left = rows.groupby(KEYS)[
            ["train_group_fingerprint", "test_group_fingerprint"]
        ].first()
        right = models.groupby(KEYS)[left.columns].first()
        if not left.sort_index().equals(right.sort_index()):
            raise ValueError("Fidelity and utility evaluation splits differ")
    details = []
    for key, model_rows in models.groupby(KEYS):
        dataset, seed, method = key
        entry = cards[dataset, seed]
        card = entry["card"]
        num = numeric[
            (numeric.dataset_family == dataset)
            & (numeric.seed == seed)
            & (numeric.method == method)
        ].copy()
        cat = counts[
            (counts.dataset_family == dataset)
            & (counts.seed == seed)
            & (counts.method == method)
        ].copy()
        moment_map = {
            _moment_key(m["feature"], m.get("group_dims", ""), m.get("at_risk")): m
            for m in card["numeric_moments"]
            if m.get("group_dims", "") != "GLOBAL_CORRELATION"
        }
        num_keys = [
            _moment_key(r.feature, r.group_dims, r.at_risk) for r in num.itertuples()
        ]
        if len(num_keys) != len(set(num_keys)) or set(num_keys) != set(moment_map):
            raise ValueError(
                "Missing or duplicate released numeric feature/group cells"
            )
        if not num.evaluation_status.eq("evaluated").all():
            raise ValueError(
                "Numeric moment coverage is incomplete; do not silently omit failures"
            )
        for col in ("mean_scaled_error", "std_abs_error", "missing_rate_error"):
            if not np.isfinite(num[col]).all() or (num[col] < 0).any():
                raise ValueError(f"Invalid numeric fidelity values: {col}")
        scales = []
        for row, moment_key in zip(num.itertuples(), num_keys):
            reference = moment_map[moment_key]
            if (
                row.reference_group_n != reference["n"]
                or row.reference_observed_n != reference["n_observed"]
            ):
                raise ValueError(
                    "Numeric metrics do not match the released Card support"
                )
            if moment_key[1] == "" and row.synthetic_group_n != card["n"]:
                raise ValueError(
                    "Fidelity cohort size differs from utility cohort size"
                )
            scale = float(reference.get("std", 0) or 0)
            scales.append(scale if np.isfinite(scale) and scale > 1e-9 else 1.0)
        if not np.allclose(
            num.mean_abs_error / scales, num.mean_scaled_error, atol=1e-12, rtol=1e-9
        ):
            raise ValueError(
                "Mean-error normalisation disagrees with Card standard deviations"
            )
        num["std_scaled_error"] = num.std_abs_error.to_numpy() / np.asarray(scales)
        if cat.table.duplicated().any() or set(cat.table) != set(card["tables"]):
            raise ValueError("Missing or duplicate released categorical tables")
        for row in cat.itertuples():
            table = card["tables"][row.table]
            if row.released_cells != len(
                table["counts"]
            ) or row.released_reference_mass != sum(
                r["count"] for r in table["counts"]
            ):
                raise ValueError(
                    "Categorical evaluation does not match the released Card"
                )
        if (
            not np.isfinite(cat.released_cell_normalized_l1).all()
            or (cat.released_cell_normalized_l1 < 0).any()
        ):
            raise ValueError("Missing categorical fidelity values")
        for col in (
            "released_reference_mass_rate",
            "synthetic_mass_on_released_keys_rate",
        ):
            if not cat[col].between(0, 1 + 1e-12).all():
                raise ValueError("Invalid released mass coverage")
        metrics = {
            "target_l1": cat.loc[
                cat.table.eq("target"), "released_cell_normalized_l1"
            ].mean(),
            "marginal_l1": cat.loc[
                cat.table.str.startswith("marginal::"), "released_cell_normalized_l1"
            ].mean(),
            "outcome_l1": cat.loc[
                cat.table.str.startswith("group_outcome::"),
                "released_cell_normalized_l1",
            ].mean(),
            "intersection_l1": cat.loc[
                cat.table.str.startswith("intersection::"),
                "released_cell_normalized_l1",
            ].mean(),
            "numeric_coverage": len(num) / len(moment_map),
            "reference_mass": cat.released_reference_mass_rate.mean(),
            "synthetic_mass": cat.synthetic_mass_on_released_keys_rate.mean(),
            "auroc": model_rows.auroc.mean(),
        }
        for scope, mask in (
            ("global", num.group_dims.isna() | num.group_dims.eq("")),
            ("target", num.group_dims.eq("at_risk")),
        ):
            part = num[mask]
            if part.empty:
                raise ValueError(f"Missing {scope} numeric evaluation rows")
            metrics.update(
                {
                    f"{scope}_mean_error": part.mean_scaled_error.mean(),
                    f"{scope}_std_error": part.std_scaled_error.mean(),
                    f"{scope}_missing_error": part.missing_rate_error.mean(),
                }
            )
        if not all(np.isfinite(v) for v in metrics.values()):
            raise ValueError("A required fidelity dimension is missing")
        details.append(
            dict(zip(KEYS, key))
            | metrics
            | {
                "method_label": METHODS[method][0],
                "summary_level": "S4",
                "card_sha256": entry["reference"]["card_sha256"],
                "card_n": card["n"],
                "numeric_cells": len(num),
                "numeric_target_cells": int(num.group_dims.eq("at_risk").sum()),
                "categorical_tables": len(cat),
                "n_models": len(model_rows),
                "train_group_fingerprint": model_rows.train_group_fingerprint.iloc[0],
                "test_group_fingerprint": model_rows.test_group_fingerprint.iloc[0],
                "source_run": model_rows.run.iloc[0],
            }
        )
    detail = pd.DataFrame(details)
    main = detail[
        KEYS
        + [
            "method_label",
            "summary_level",
            "target_mean_error",
            "auroc",
            "numeric_coverage",
            "numeric_target_cells",
            "n_models",
            "card_sha256",
            "card_n",
            "source_run",
            "train_group_fingerprint",
            "test_group_fingerprint",
        ]
    ].copy()
    return main, detail


def _save(fig, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            output / f"{stem}.{ext}", dpi=350, bbox_inches="tight", pad_inches=0.08
        )
    write_figure_caption(output, stem)
    plt.close(fig)


def fidelity_utility_figure(rows: pd.DataFrame, output: Path, data: Path) -> None:
    validate_groups(rows, MAIN_METHODS)
    if rows.duplicated(KEYS).any() or not rows.numeric_coverage.eq(1).all():
        raise ValueError(
            "Exactly one fully covered observation per replicate is required"
        )
    configure()
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 4.65), sharey=True)
    for index, (dataset, ax) in enumerate(zip(DATASETS, axes)):
        part = rows[rows.dataset_family.eq(dataset)]
        for method, (label, color, marker) in MAIN_METHODS.items():
            values = part[part.method.eq(method)]
            size = 150 if method == "summit" else 65
            ax.scatter(
                values.target_mean_error,
                values.auroc,
                s=22,
                facecolors="none" if method in ROW_METHODS else color,
                marker=marker,
                alpha=0.32,
                edgecolors=color if method in ROW_METHODS else "none",
                zorder=2,
            )
            ax.scatter(
                values.target_mean_error.mean(),
                values.auroc.mean(),
                s=size,
                facecolors="white" if method in ROW_METHODS else color,
                marker=marker,
                edgecolors=color if method in ROW_METHODS else "white",
                linewidths=1.35 if method in ROW_METHODS else 0.65,
                zorder=5,
            )
        ax.set_xscale("symlog", linthresh=0.001, linscale=0.7)
        ax.set_xlim(-0.00018, max(0.1, part.target_mean_error.max() * 1.2))
        ticks = [0, 0.001, 0.01, 0.1, 1, 5, 10]
        ax.set_xticks([tick for tick in ticks if tick <= ax.get_xlim()[1]])
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}")
        )
        ax.set_ylim(0.42, 0.84)
        ax.set_yticks([0.45, 0.55, 0.65, 0.75, 0.80])
        ax.grid(color="#DCE2E7", linewidth=0.65, alpha=0.85, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{'ABC'[index]}  {dataset}", loc="left", fontweight="bold")
        ax.set_xlabel("Outcome-conditioned mean error\n(lower is better)", labelpad=9)
    axes[0].set_ylabel("Real-holdout AUROC\n(higher is better)", labelpad=10)
    def legend_handles(methods):
        return [
        Line2D(
            [],
            [],
            marker=marker,
            color=color,
            markerfacecolor="white" if key in ROW_METHODS else color,
            linestyle="",
            markersize=10 if key == "summit" else 7,
            label=label,
        )
        for key, (label, color, marker) in MAIN_METHODS.items() if key in methods
        ]
    fig.legend(
        handles=legend_handles(set(MAIN_METHODS) - ROW_METHODS),
        title="Summary Card access (S4)",
        loc="lower center",
        bbox_to_anchor=(0.52, 0.085),
        ncol=2,
        frameon=False,
        fontsize=10,
        title_fontsize=10,
        columnspacing=1.6,
        handletextpad=0.5,
        labelspacing=0.55,
    )
    fig.legend(handles=legend_handles(ROW_METHODS), title="Learner-row access",
               loc="lower center", bbox_to_anchor=(0.52, -0.025), ncol=3,
               frameon=False, fontsize=10, title_fontsize=10, columnspacing=2.0)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.42, top=0.94, wspace=0.18)
    data.mkdir(parents=True, exist_ok=True)
    rows.to_csv(data / f"{MAIN_STEM}.csv", index=False)
    _save(fig, output, MAIN_STEM)


BLOCKS = (
    (
        "Count error",
        ["target_l1", "marginal_l1", "outcome_l1", "intersection_l1"],
        ["Target", "1-way", "Cat. × Y", "Inter. × Y"],
        "Normalized L1",
    ),
    (
        "Numeric moment error",
        [
            "global_mean_error",
            "target_mean_error",
            "global_std_error",
            "target_std_error",
        ],
        ["Mean G", "Mean Y", "SD G", "SD Y"],
        "Error / reference SD",
    ),
    (
        "Missingness error",
        ["global_missing_error", "target_missing_error"],
        ["G", "Y"],
        "Absolute rate error",
    ),
    (
        "Coverage / mass",
        ["numeric_coverage", "reference_mass", "synthetic_mass"],
        ["Numeric", "Ref. mass", "Syn. mass"],
        "Fraction",
    ),
)


def _cell_label(value: float) -> str:
    return "0" if value == 0 else f"{value:.2g}"


def fidelity_breakdown_figure(rows: pd.DataFrame, output: Path, data: Path) -> None:
    validate_groups(rows)
    configure()
    fig, axes = plt.subplots(
        3, 4, figsize=(13.2, 8.0), gridspec_kw={"width_ratios": [4, 4, 2, 3]}
    )
    colors = ("#326B93", "#2B8579", "#98712E", "#596CAB")
    means = rows.groupby(["dataset_family", "method"]).mean(numeric_only=True)
    for column, (title, metrics, labels, scale_label) in enumerate(BLOCKS):
        values = means[metrics].to_numpy()
        cmap = LinearSegmentedColormap.from_list(
            f"fidelity_{column}", ["#F7F9FB", colors[column]]
        )
        maximum = max(float(values.max()), 1e-4)
        norm = (
            Normalize(vmin=0, vmax=1)
            if column == 3
            else PowerNorm(gamma=0.5, vmin=0, vmax=maximum)
        )
        for r, dataset in enumerate(DATASETS):
            ax = axes[r, column]
            matrix = means.loc[dataset].reindex(METHODS)[metrics].to_numpy()
            mesh = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
            ax.set_xticks(range(len(metrics)), labels, fontsize=10)
            ax.xaxis.tick_top()
            ax.set_yticks(
                range(len(METHODS)),
                [item[0] for item in METHODS.values()] if column == 0 else [],
            )
            ax.tick_params(axis="both", length=0, pad=6, labelsize=10)
            ax.spines[:].set_visible(False)
            ax.set_xticks(np.arange(len(metrics) + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(len(METHODS) + 1) - 0.5, minor=True)
            ax.grid(which="minor", color="white", linewidth=1)
            ax.tick_params(which="minor", length=0)
            if column == 0:
                ax.get_yticklabels()[5].set_fontweight("bold")
            ax.axhline(5.5, color="#BBC5CD", linewidth=1.2)
            ax.set_title(
                f"{dataset} · {title}" if column == 0 else title,
                loc="left",
                pad=28,
                fontsize=11.3,
                fontweight="bold",
            )
            for (y, x), value in np.ndenumerate(matrix):
                label = (
                    ("1" if value == 1 else f"{value:.4f}")
                    if column == 3
                    else _cell_label(value)
                )
                ax.text(
                    x,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if norm(value) > 0.68 else "#1E3543",
                )

        axes[2, column]._fidelity_mesh = mesh
    fig.subplots_adjust(
        left=0.225, right=0.99, top=0.93, bottom=0.085, hspace=0.45, wspace=0.16
    )
    for column, block in enumerate(BLOCKS):
        position = axes[2, column].get_position()
        cax = fig.add_axes([position.x0, 0.034, position.width, 0.012])
        bar = fig.colorbar(
            axes[2, column]._fidelity_mesh, cax=cax, orientation="horizontal"
        )
        vmax = axes[2, column]._fidelity_mesh.norm.vmax
        bar.set_ticks([0, vmax / 2, vmax])
        bar.ax.tick_params(labelsize=8, length=2)
        bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _cell_label(v)))
        bar.set_label(block[3], fontsize=9, labelpad=3)
        bar.outline.set_visible(False)
    data.mkdir(parents=True, exist_ok=True)
    rows.to_csv(data / f"{SUPP_STEM}.csv", index=False)
    _save(fig, output, SUPP_STEM)


def build_fidelity_figures(output_dir: Path, data_dir: Path, root: Path) -> None:
    main = prepare_main_fidelity_data(root)
    fidelity_utility_figure(main, output_dir, data_dir)
    _, details = prepare_fidelity_data(root)
    fidelity_breakdown_figure(details, output_dir, data_dir)
