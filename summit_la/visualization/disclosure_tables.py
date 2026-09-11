"""Readable synthetic-cohort disclosure table from frozen attack archives.

The main table prioritizes density-ratio membership, its low-FPR operating
point, protected-attribute inference, and linkage, rather than selecting large
scores. Direct-Card display preparation retains all three attacks for Figure 6;
their complete numerical table remains supplementary Table S9.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from summit_la.visualization.labels import PAPER_METHOD_LABELS, PRIVACY_VARIANTS
from summit_la.visualization.privacy import (
    load_controlled_results,
    load_domias_results,
    validate_domias,
    validate_raw,
)
from summit_la.visualization.summary_attacks import (
    DATASETS,
    METRICS,
)
from summit_la.visualization.summary_attacks import (
    validate as validate_summary,
)

SYNTHETIC_STEM = "table_06_synthetic_disclosure"
STEMS = (SYNTHETIC_STEM,)
METHODS = tuple(PRIVACY_VARIANTS)
CONTROLLED_ENDPOINTS = (
    "inference_outcome",
    "inference_protected",
    "linkability",
    "singling_out",
)
SYNTHETIC_ENDPOINTS = (
    "paired_dcr_auroc",
    "learned_mia_auroc",
    "domias_auroc",
    "domias_tpr_at_fpr_01",
    "inference_outcome_excess",
    "inference_protected_excess",
    "linkability_excess",
    "singling_out_excess",
)

SYNTHETIC_CAPTION = (
    r"Cross-dataset empirical disclosure attacks. UCI, OULAD and MOOC receive "
    r"equal weight within each seed; cells show the mean and, below, $\pm$ sample "
    r"SD of the three seed macros. AUROC is not computed from pooled learners. "
    r"DOMIAS TPR uses empirical FPR $\leq1\%$; controlled excess is train-minus-"
    r"disjoint-control success in percentage points (pp)."
)
SYNTHETIC_NOTE = (
    r"\textit{Attack conditions.} Paired DCR and DOMIAS share targets and real-"
    r"reference-derived preprocessing; DOMIAS also fits reference density. "
    r"Learned MIA uses neighbour and released-Card features with supervised, "
    r"learner-disjoint membership CV. Pools match across methods within each "
    r"attack, not across DOMIAS and controlled attacks. Singling out conditions "
    r"on constructed queries: TVAE coverage is 95.8\% overall (minimum 69.2\%; "
    r"others 100\%); missing queries are not failures. Per-dataset rates, "
    r"controls and pool sizes remain in Tables~S6/S8; weight-access attacks on "
    r"separate refits remain in Table~S7. AUROC .50 and excess 0 are not "
    r"privacy guarantees."
)


def _finite(frame: pd.DataFrame, columns: list[str]) -> None:
    if not np.isfinite(frame[columns].to_numpy(float)).all():
        raise ValueError(
            "Disclosure endpoints must be finite; missing values are not zero"
        )


def prepare_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Preserve all 108 source seed blocks, plus explicit display metadata."""
    validate_summary(summary)
    rows = summary.copy()
    _finite(rows, ["primary_value"])
    reconstruction = rows.attack.eq("linear_reconstruction")
    if not (
        rows.loc[reconstruction, "n_targets"].eq(16).all()
        and rows.loc[reconstruction, "n_trials"].eq(32).all()
    ):
        raise ValueError("Reconstruction target budget changed; update the table notes")
    rows["observable_object"] = "Summary Card"
    rows["metric"] = rows.attack.map(METRICS)
    rows["display_value"] = rows.primary_value * np.where(reconstruction, 100, 1)
    rows["unit"] = np.where(reconstruction, "percent", "AUROC")
    rows["exploratory_protocol"] = rows.attack.eq("zk_mia")
    rows["source_archive"] = "outputs/main/summary_attacks/attack_metrics.csv"
    return rows


def _same_pools(rows: pd.DataFrame, columns: list[str]) -> None:
    for _, group in rows.groupby(["dataset_family", "seed"]):
        for column in columns:
            if group[column].isna().any() or group[column].nunique() != 1:
                raise ValueError(f"Unmatched candidate pools or split: {column}")


def prepare_synthetic_table(
    controlled: pd.DataFrame, domias: pd.DataFrame
) -> pd.DataFrame:
    """Eight endpoints x 72 cohorts, preserving source rates and provenance."""
    validate_domias(domias)
    density = domias[domias.attack.eq("domias_kde")].copy()
    _finite(density, ["auroc", "tpr_at_fpr_01", "achieved_fpr_01"])
    if not density.achieved_fpr_01.between(0, 0.01 + 1e-12).all():
        raise ValueError("DOMIAS operating point exceeds empirical 1% FPR")
    if not density.tpr_at_fpr_01.between(0, 1).all():
        raise ValueError("DOMIAS TPR outside [0, 1]")
    _same_pools(
        density,
        [
            "train_group_fingerprint",
            "test_group_fingerprint",
            "n_members",
            "n_nonmembers",
            "n_reference",
        ],
    )
    # The S3 archive records pool equivalence in audit.json, not per-row hashes.
    # Do not silently invent fingerprints for its rows from the S4 archive.
    _same_pools(
        density[~density.method.eq("summit_s3")],
        [
            "members_group_fingerprint",
            "controls_group_fingerprint",
            "reference_group_fingerprint",
        ],
    )
    density["candidate_pool_verification"] = np.where(
        density.method.eq("summit_s3"),
        "privacy_s3/domias/audit.json:identical",
        "per-row member/control/reference fingerprints",
    )
    if not density.n_members.eq(density.n_nonmembers).all():
        raise ValueError("DOMIAS requires balanced membership candidates")
    cohort = controlled[
        controlled.method.isin(METHODS) & controlled.attack.isin(CONTROLLED_ENDPOINTS)
    ].copy()
    for attack in CONTROLLED_ENDPOINTS:
        validate_raw(cohort[cohort.attack.eq(attack)])
    learned = controlled[
        controlled.method.isin(METHODS) & controlled.attack.eq("mia_learned_neighbor")
    ].copy()
    validate_raw(learned)
    _finite(learned, ["auroc"])
    if not learned.auroc.between(0, 1).all():
        raise ValueError("Learned MIA AUROC outside [0, 1]")
    _finite(cohort, ["train_rate", "control_rate", "excess"])
    if not np.allclose(
        cohort.excess, cohort.train_rate - cohort.control_rate, rtol=0, atol=1e-12
    ):
        raise ValueError("Controlled excess must be train minus control")
    _same_pools(cohort, ["train_group_fingerprint", "test_group_fingerprint"])
    _same_pools(
        learned,
        [
            "train_group_fingerprint",
            "test_group_fingerprint",
            "n_members",
            "n_nonmembers",
        ],
    )
    singling = cohort.attack.eq("singling_out")
    if not cohort.loc[singling, "query_coverage"].between(0, 1).all():
        raise ValueError("Singling-out query coverage must remain measured")
    cohort["limited_query_coverage"] = singling & cohort.query_coverage.lt(1)
    expected_coverage = {("UCI", "tvae", 0): 0.932, ("UCI", "tvae", 1): 0.692}
    for row in cohort.loc[singling].itertuples(index=False):
        expected = expected_coverage.get(
            (row.dataset_family, row.method, row.seed), 1.0
        )
        if not np.isclose(row.query_coverage, expected, rtol=0, atol=1e-12):
            raise ValueError("Singling-out coverage changed; update the table note")
    # Both attack families must score the same saved synthetic artifact and split.
    keys = ["dataset_family", "method", "seed"]
    provenance = [
        "synthetic_sha256",
        "train_group_fingerprint",
        "test_group_fingerprint",
    ]
    joined = pd.concat([cohort, learned]).merge(
        density[keys + provenance],
        on=keys,
        validate="many_to_one",
        suffixes=("", "_domias"),
    )
    if any(not joined[col].eq(joined[f"{col}_domias"]).all() for col in provenance):
        raise ValueError("Attack families use different artifacts or learner splits")
    cohort["endpoint"] = cohort.attack + "_excess"
    cohort["value"] = cohort.excess
    cohort["display_value"] = 100 * cohort.excess
    cohort["unit"] = "percentage points"
    cohort["source_archive"] = np.where(
        cohort.method.eq("summit_s3"),
        "outputs/main/privacy_s3/controlled/metrics.csv",
        "outputs/main/privacy_attacks/attack_metrics.csv",
    )
    learned["endpoint"] = "learned_mia_auroc"
    learned["value"], learned["display_value"], learned["unit"] = (
        learned.auroc,
        learned.auroc,
        "AUROC",
    )
    learned["source_archive"] = np.where(
        learned.method.eq("summit_s3"),
        "outputs/main/privacy_s3/controlled/metrics.csv",
        "outputs/main/privacy_attacks/attack_metrics.csv",
    )
    density["source_archive"] = np.where(
        density.method.eq("summit_s3"),
        "outputs/main/privacy_s3/domias/metrics.csv",
        "outputs/main/domias_attacks/attack_metrics.csv",
    )
    paired = domias[domias.attack.eq("domias_paired_dcr")].copy()
    paired_required = provenance + ["n_members", "n_nonmembers", "n_reference"]
    paired_hashes = [
        "members_group_fingerprint",
        "controls_group_fingerprint",
        "reference_group_fingerprint",
    ]
    pairing = paired.merge(
        density[keys + paired_required + paired_hashes],
        on=keys,
        validate="one_to_one",
        suffixes=("", "_domias"),
    )
    if any(
        not pairing[col].eq(pairing[f"{col}_domias"]).all() for col in paired_required
    ):
        raise ValueError("Paired DCR and DOMIAS require identical artifacts and splits")
    for col in paired_hashes:
        same = pairing[col].eq(pairing[f"{col}_domias"])
        both_unrecorded = pairing[col].isna() & pairing[f"{col}_domias"].isna()
        if not (same | both_unrecorded).all():
            raise ValueError("Paired DCR and DOMIAS require identical candidate pools")
    paired["source_archive"] = np.where(
        paired.method.eq("summit_s3"),
        "outputs/main/privacy_s3/domias/metrics.csv",
        "outputs/main/domias_attacks/attack_metrics.csv",
    )
    paired["endpoint"], paired["value"], paired["display_value"], paired["unit"] = (
        "paired_dcr_auroc",
        paired.auroc,
        paired.auroc,
        "AUROC",
    )
    paired["candidate_pool_verification"] = np.where(
        paired.method.eq("summit_s3"),
        "privacy_s3/domias/audit.json:identical",
        "per-row member/control/reference fingerprints",
    )
    auc, tail = density.copy(), density.copy()
    auc["endpoint"], auc["value"], auc["display_value"], auc["unit"] = (
        "domias_auroc",
        auc.auroc,
        auc.auroc,
        "AUROC",
    )
    tail["endpoint"], tail["value"], tail["display_value"], tail["unit"] = (
        "domias_tpr_at_fpr_01",
        tail.tpr_at_fpr_01,
        100 * tail.tpr_at_fpr_01,
        "percent",
    )
    rows = pd.concat([paired, learned, auc, tail, cohort], ignore_index=True)
    rows["observable_object"] = "Synthetic cohort"
    rows["method_label"] = rows.method.map(PAPER_METHOD_LABELS)
    expected_tier = rows.method.map(
        {
            method: "S3"
            if method == "summit_s3"
            else "RAW"
            if method in {"ctgan", "tvae", "tabddpm"}
            else "S4"
            for method in METHODS
        }
    )
    if not rows.summary_level.eq(expected_tier).all():
        raise ValueError("Invalid method/tier provenance")
    if rows.duplicated(keys + ["endpoint"]).any() or len(rows) != 72 * len(
        SYNTHETIC_ENDPOINTS
    ):
        raise ValueError("Exactly eight endpoints for all 72 main cohorts are required")
    return rows


def aggregate_synthetic_table(
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average datasets within each replicate, then summarize three replicates.

    This is a macro-average of already evaluated dataset-specific endpoints,
    never an AUROC computed from pooled learners or an average of input SDs.
    """
    keys = ["dataset_family", "method", "seed", "endpoint"]
    expected = {
        (dataset, method, seed, endpoint)
        for dataset in DATASETS
        for method in METHODS
        for seed in (0, 1, 2)
        for endpoint in SYNTHETIC_ENDPOINTS
    }
    if (
        rows.duplicated(keys).any()
        or len(rows) != len(expected)
        or set(rows[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError(
            "Macro table requires every dataset, method, seed and endpoint"
        )
    _finite(rows, ["value", "display_value"])
    if not rows.groupby(["method", "endpoint"]).unit.nunique().eq(1).all():
        raise ValueError("Different units cannot be averaged in a macro table")
    by_seed = rows.groupby(["method", "seed", "endpoint"], sort=False)
    replicates = by_seed.agg(
        value=("value", "mean"),
        display_value=("display_value", "mean"),
        unit=("unit", "first"),
        n_datasets=("dataset_family", "nunique"),
        query_coverage_mean=("query_coverage", "mean"),
        query_coverage_min=("query_coverage", "min"),
    ).reset_index()
    replicates["method_label"] = replicates.method.map(PAPER_METHOD_LABELS)
    replicates["datasets"] = "|".join(DATASETS)
    replicates["weight_per_dataset"] = 1 / len(DATASETS)
    replicates["aggregation"] = "equal_dataset_mean_within_replicate"
    summary = (
        replicates.groupby(["method", "endpoint"], sort=False)
        .agg(
            mean=("display_value", "mean"),
            sample_sd=("display_value", "std"),
            mean_value=("value", "mean"),
            sample_sd_value=("value", "std"),
            unit=("unit", "first"),
            n_replicates=("seed", "nunique"),
            query_coverage_mean=("query_coverage_mean", "mean"),
            query_coverage_min=("query_coverage_min", "min"),
        )
        .reset_index()
    )
    summary["method_label"] = summary.method.map(PAPER_METHOD_LABELS)
    summary["n_datasets"] = len(DATASETS)
    summary["datasets"] = "|".join(DATASETS)
    summary["aggregation"] = "mean_and_sample_sd_of_three_dataset_macro_replicates"
    return replicates, summary


def _cell(values: pd.Series, digits: int, *, signed: bool = False) -> str:
    if len(values) != 3 or not np.isfinite(values).all():
        raise ValueError("Every printed cell requires three finite replicate values")
    mean, sd = values.mean(), values.std(ddof=1)
    if abs(mean) < 0.5 * 10 ** (-digits):
        mean = 0.0  # Avoid a rounded negative zero, without altering source values.
    sign = "+" if signed else ""
    return f"${mean:{sign}.{digits}f} \\pm {sd:.{digits}f}$"


def _start(caption: str, label: str, columns: str) -> list[str]:
    return [
        r"\begin{table}[!ht]",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\centering",
        r"\fontsize{9}{10.5}\selectfont",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        f"\\begin{{tabular}}{{{columns}}}",
        r"\toprule",
    ]


def _finish(lines: list[str], note: str) -> str:
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip",
            r"\begin{minipage}{0.98\textwidth}",
            r"\fontsize{9}{10.5}\selectfont " + note,
            r"\end{minipage}",
            r"\end{table}",
        ]
    )
    return "\n".join(lines) + "\n"


def render_synthetic_table(rows: pd.DataFrame) -> str:
    """One method block, with dataset-macro replicate mean and SD on two lines."""
    replicates, _ = aggregate_synthetic_table(rows)
    lines = _start(SYNTHETIC_CAPTION, "tab:synthetic-disclosure", "@{}lcccccccc@{}")
    lines.extend(
        [
            r" & \multicolumn{3}{c}{Membership AUROC} & DOMIAS & \multicolumn{4}{c}{Controlled excess (pp)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-9}",
        r"Method & \shortstack{Paired\\DCR} & \shortstack{Learned\\MIA} & DOMIAS & \shortstack{TPR@1\%\\FPR (\%)} & \shortstack{Outcome\\inference} & \shortstack{Protected\\inference} & Linkage & \shortstack{Singling\\out} \\",
            r"\midrule",
        ]
    )
    for index, method in enumerate(METHODS):
        cells = [PAPER_METHOD_LABELS[method]]
        for endpoint in SYNTHETIC_ENDPOINTS:
            values = replicates.loc[
                replicates.method.eq(method) & replicates.endpoint.eq(endpoint),
                "display_value",
            ]
            digits = 3 if endpoint.endswith("auroc") else 2
            cell = _cell(values, digits, signed=endpoint.endswith("excess"))
            mean, sd = cell.strip("$").split(r" \pm ")
            cells.append(
                r"\shortstack{$"
                + mean
                + r"$\\{\fontsize{8}{9.3}\selectfont$\pm "
                + sd
                + r"$}}"
            )
        lines.append(" & ".join(cells) + r" \\")
        if index in (1, 4):
            lines.append(r"\addlinespace")
    return _finish(lines, SYNTHETIC_NOTE)


def build_disclosure_tables(
    root: Path, table_dir: Path, data_dir: Path, *, summary_only: bool = False
) -> dict[str, pd.DataFrame]:
    """Create main Table 6 and its sidecars; S9 is built by the calling script.

    ``summary_only`` performs no main-table work: direct-Card results appear in
    Figure 6 and supplementary Table S9, not a duplicate main summary table.
    """
    if summary_only:
        return {}
    for stage in ("controlled", "domias"):
        audit = json.loads(
            (root / f"outputs/main/privacy_s3/{stage}/audit.json").read_text(
                encoding="utf-8"
            )
        )
        if audit.get("S3_S4_attack_pools") != "identical":
            raise ValueError(f"S3 {stage} candidate-pool equivalence is not audited")
    rows = prepare_synthetic_table(
        load_controlled_results(root), load_domias_results(root)
    )
    macro_replicates, macro_summary = aggregate_synthetic_table(rows)
    table_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    (table_dir / f"{SYNTHETIC_STEM}.tex").write_text(
        render_synthetic_table(rows), encoding="utf-8"
    )
    caption = SYNTHETIC_CAPTION + "\n\n" + SYNTHETIC_NOTE
    for command, replacement in (
        (r"\textit{", ""),
        (r"\%", "%"),
        (r"\pm", "+/-"),
        (r"\leq", "<="),
    ):
        caption = caption.replace(command, replacement)
    caption = caption.replace("}", "").replace("$", "")
    caption = caption.replace("~", " ")
    if "\\" in caption:
        raise ValueError("Unsupported LaTeX in table caption sidecar")
    (table_dir / f"{SYNTHETIC_STEM}.txt").write_text(caption + "\n", encoding="utf-8")
    rows.to_csv(data_dir / f"{SYNTHETIC_STEM}.csv", index=False)
    macro_replicates.to_csv(
        data_dir / f"{SYNTHETIC_STEM}_macro_replicates.csv", index=False
    )
    macro_summary.to_csv(data_dir / f"{SYNTHETIC_STEM}_macro_summary.csv", index=False)
    return {SYNTHETIC_STEM: rows}
