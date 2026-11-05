"""Validated publication data and tables for empirical privacy diagnostics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

from summit_la.artifacts import resolve_artifact_path
from summit_la.visualization.labels import (
    PAPER_METHOD_LABELS,
    PRIVACY_METHODS,
    PRIVACY_VARIANTS,
)

METHODS = PRIVACY_VARIANTS
LABELS = [PAPER_METHOD_LABELS[method] for method in METHODS]
DATASETS = ["UCI", "OULAD", "MOOC"]
ATTACKS = ["inference_outcome", "inference_protected", "linkability", "singling_out"]


def configure() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 12,
            "axes.labelsize": 11,
            "axes.titlesize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": "#303942",
        }
    )


def validate_raw(raw: pd.DataFrame, methods=METHODS) -> None:
    expected = {
        (dataset, seed, method)
        for dataset in DATASETS
        for seed in (0, 1, 2)
        for method in methods
    }
    keys = ["dataset_family", "seed", "method"]
    if len(raw) != len(expected) or raw.duplicated(keys).any():
        raise ValueError(
            f"Privacy table requires {len(expected)} main-comparison cohorts; no ablations"
        )
    if set(raw[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("Unexpected method/replicate coverage")
    if "summary_level" in raw:
        if not raw.loc[raw.method.eq("summit_s3"), "summary_level"].eq("S3").all():
            raise ValueError("S3 publication rows must come from actual S3 cohorts")
        if not raw.loc[raw.method.eq("summit"), "summary_level"].eq("S4").all():
            raise ValueError("S4 publication rows must come from actual S4 cohorts")


def load_s3_results(root: Path, stage: str) -> pd.DataFrame:
    folder = root / "outputs/main/privacy_s3" / stage
    manifest = json.loads((folder / "manifest.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    path = folder / "metrics.csv"
    if (
        manifest["status"] != "complete"
        or audit["status"] != "passed"
        or manifest["n_cohorts"] != 9
        or manifest["protocol_sha256"] != audit["protocol_sha256"]
        or protocol["protocol_sha256"] != audit["protocol_sha256"]
        or manifest["metrics_sha256"] != audit["metrics_sha256"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != audit["metrics_sha256"]
    ):
        raise ValueError(f"S3 {stage} publication requires complete audited results")
    for name, expected in protocol["preserved_files"].items():
        artifact_path = resolve_artifact_path(root, name)
        if hashlib.sha256(artifact_path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"S3 comparison archive changed: {name}")
    rows = pd.read_csv(path, float_precision="round_trip")
    if not rows.protocol_sha256.eq(audit["protocol_sha256"]).all():
        raise ValueError("Mixed S3 protocols")
    return rows


def load_full_privacy_results(
    root: Path, raw: pd.DataFrame | None = None
) -> pd.DataFrame:
    if raw is None:
        raw = pd.read_csv(
            root / "outputs/main/reports/supp_tables/raw_privacy_metrics.csv",
            float_precision="round_trip",
        )
    baseline = raw[raw.method.isin(PRIVACY_METHODS)].copy()
    validate_raw(baseline, PRIVACY_METHODS)
    rows = pd.concat([load_s3_results(root, "full"), baseline], ignore_index=True)
    validate_raw(rows)
    return rows


def load_controlled_results(root: Path) -> pd.DataFrame:
    folder = root / "outputs/main/privacy_attacks"
    manifest = json.loads((folder / "manifest.json").read_text())
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = pd.read_csv(folder / "attack_metrics.csv", float_precision="round_trip")
    if (
        manifest["status"] != "complete"
        or manifest["n_cohorts"] != 108
        or len(rows) != 648
        or rows.duplicated(["dataset_family", "seed", "method", "attack"]).any()
        or manifest["protocol_sha256"] != protocol["protocol_sha256"]
        or not rows.protocol_sha256.eq(protocol["protocol_sha256"]).all()
    ):
        raise ValueError("Incomplete frozen controlled-attack archive")
    rows = pd.concat(
        [load_s3_results(root, "controlled"), rows[rows.method.isin(PRIVACY_METHODS)]],
        ignore_index=True,
    )
    for attack in [*ATTACKS, "mia_dcr", "mia_learned_neighbor"]:
        validate_raw(rows[rows.attack.eq(attack)])
    return rows


def load_whitebox_results(root: Path) -> pd.DataFrame | None:
    folder = root / "outputs/main/whitebox_attacks"
    manifest_path = folder / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete":
        return None
    audit = json.loads((folder / "audit.json").read_text())
    metrics_path = folder / "attack_metrics.csv"
    if (
        audit["status"] != "passed"
        or audit["metric_csv_sha256"]
        != hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "White-box publication requires an audit of the exact metric CSV"
        )
    metrics = pd.read_csv(metrics_path)
    if (
        len(metrics) != 81
        or metrics.duplicated(["dataset_family", "method", "seed", "attack"]).any()
    ):
        raise ValueError("Incomplete white-box coverage")
    if not metrics.protocol_sha256.eq(audit["protocol_sha256"]).all():
        raise ValueError("Mixed white-box protocols")
    return metrics


def validate_domias(rows: pd.DataFrame, methods=METHODS) -> None:
    if (
        len(rows) != len(methods) * 9 * 2
        or rows.duplicated(["dataset_family", "method", "seed", "attack"]).any()
    ):
        raise ValueError("DOMIAS publication requires every paired method/tier cohort")
    for attack in ("domias_kde", "domias_paired_dcr"):
        part = rows[rows.attack.eq(attack)]
        validate_raw(part, methods)
        if not np.isfinite(part.auroc).all():
            raise ValueError(
                "Missing DOMIAS scores cannot be filled with zeros or another attack"
            )


def load_domias_results(root: Path) -> pd.DataFrame:
    folder = root / "outputs/main/domias_attacks"
    manifest = json.loads((folder / "manifest.json").read_text())
    audit = json.loads((folder / "audit.json").read_text())
    metrics_path = folder / "attack_metrics.csv"
    if (
        manifest["status"] != "complete"
        or audit["status"] != "passed"
        or audit["metric_csv_sha256"]
        != hashlib.sha256(metrics_path.read_bytes()).hexdigest()
        or manifest["protocol_sha256"] != audit["protocol_sha256"]
    ):
        raise ValueError("DOMIAS publication requires complete audited results")
    rows = pd.read_csv(metrics_path, float_precision="round_trip")
    validate_domias(rows, PRIVACY_METHODS)
    if not rows.protocol_sha256.eq(audit["protocol_sha256"]).all():
        raise ValueError("Mixed DOMIAS protocols")

    rows["summary_level"] = np.where(
        rows.method.isin(["ctgan", "tvae", "tabddpm"]), "RAW", "S4"
    )
    rows = pd.concat([load_s3_results(root, "domias"), rows], ignore_index=True)
    validate_domias(rows)
    return rows


def _pct(value: float, digits: int = 2) -> str:
    return "N.A." if not np.isfinite(value) else f"{100 * value:.{digits}f}"


def write_tables(raw: pd.DataFrame, attacks: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    validate_raw(raw[raw.method.isin(METHODS)])
    required = [
        "exact_train_match_rate", "exact_test_match_rate",
        "train_record_reproduction_rate", "test_record_reproduction_rate",
        "mia_dcr_auc", "learned_neighbor_mia_auc",
    ]
    if not np.isfinite(raw.loc[raw.method.isin(METHODS), required]).all().all():
        raise ValueError("Missing privacy endpoints cannot be omitted from seed means")
    for attack in ATTACKS:
        values = attacks[attacks.method.isin(METHODS) & attacks.attack.eq(attack)]
        validate_raw(values)
        if not np.isfinite(values[["train_rate", "control_rate"]]).all().all():
            raise ValueError("Controlled attack rates must retain every replicate")
        if attack == "singling_out" and not values.query_coverage.between(0, 1).all():
            raise ValueError("Singling-out query coverage must be reported")

    def start(columns, caption, label, header):
        return [
            r"\begingroup\scriptsize",
            f"\\begin{{longtable}}{{{columns}}}",
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\",
            r"\toprule",
            header + r" \\",
            r"\midrule\endfirsthead",
            r"\toprule",
            header + r" \\",
            r"\midrule\endhead",
            r"\bottomrule\endfoot",
        ]

    record = start(
        "llrrrr",
        "Full-cohort record overlap and membership diagnostics for SUMMIT-LA S3/S4 and six comparator methods (eight displayed configurations); ablations are excluded. Each slash-separated pair is train/test. Collision divides by synthetic size; reproduction divides by the corresponding real-cohort size. These full-pool overlap values are schema- and pool-size-dependent, not identity disclosure rates. Percentages and AUROCs are means over three seeds. The source CSV also retains categorical matching, DCR/NNDR distributions, proximity comparisons, support diagnostics and per-seed membership scores. SUMMIT-LA uses the indicated tier; LLM artifacts use S4 and raw-row methods use RAW. Neither membership attack uses generator weights.",
        "tab:privacy",
        r"Data & Method & Collision (\%) & Reproduction (\%) & DCR AUC & Learned AUC",
    )
    extra = start(
        "llrrrrr",
        r"Controlled artifact-only attacks for every retained method. Cells show train/control success percentages; inference secrets are the outcome and the first protected attribute in the existing task contract (sex for UCI, gender for OULAD/MOOC). Linkage uses two disjoint predictor views. Singling-out rates condition on constructed queries; Q is the mean fraction of the 500-query budget achieved. Low Q is limited attack coverage, not evidence of safety. Random and majority baselines, per-seed counts, Wilson marginal intervals, and 1\%/5\% membership operating points are supplied in the accompanying CSV files.",
        "tab:controlled-privacy",
        r"Data & Method & Outcome & Protected & Linkage & Singling & Q (\%)",
    )
    for dataset in DATASETS:
        for j, (method, label) in enumerate(zip(METHODS, LABELS)):
            label = (
                r"\summit{} (S4)"
                if method == "summit"
                else r"\summit{} (S3)"
                if method == "summit_s3"
                else label
            )
            r = (
                raw[(raw.dataset_family == dataset) & (raw.method == method)]
                .select_dtypes(include="number")
                .mean()
            )
            collision = f"{_pct(r.exact_train_match_rate, 4)}/{_pct(r.exact_test_match_rate, 4)}"
            reproduction = f"{_pct(r.train_record_reproduction_rate, 4)}/{_pct(r.test_record_reproduction_rate, 4)}"
            prefix = dataset if j == 0 else ""
            record.append(
                f"{prefix} & {label} & {collision} & {reproduction} & {r.mia_dcr_auc:.3f} & {r.learned_neighbor_mia_auc:.3f}"
                + r" \\"
            )
            cells = []
            for attack in ATTACKS:
                values = attacks[
                    (attacks.dataset_family == dataset)
                    & (attacks.method == method)
                    & (attacks.attack == attack)
                ]
                cells.append(
                    f"{_pct(values.train_rate.mean())}/{_pct(values.control_rate.mean())}"
                )
            coverage = attacks[
                (attacks.dataset_family == dataset)
                & (attacks.method == method)
                & (attacks.attack == "singling_out")
            ].query_coverage.mean()
            extra.append(
                f"{prefix} & {label} & "
                + " & ".join(cells)
                + f" & {_pct(coverage, 1)}"
                + r" \\"
            )
        record.append(r"\midrule")
        extra.append(r"\midrule")
    for rows, name in (
        (record, "supp_table_03_privacy_diagnostics.tex"),
        (extra, "supp_table_06_controlled_privacy_attacks.tex"),
    ):
        rows.extend([r"\end{longtable}", r"\endgroup", ""])
        (output / name).write_text("\n".join(rows), encoding="utf-8")
    operational = output / "supp_table_04_operational_boundary.tex"
    if operational.exists():
        lines = operational.read_text(encoding="utf-8").splitlines()
        in_panel_b = False
        for index, line in enumerate(lines):
            if "Panel B:" in line and "multicolumn" in line:
                in_panel_b = True
            if not in_panel_b or not any(
                line.startswith(f"{dataset} & ") for dataset in DATASETS
            ):
                continue
            cells = line.split(" & ")
            dataset = cells[0]
            means = (
                raw[raw.dataset_family.eq(dataset)]
                .groupby("method")
                .mean(numeric_only=True)
            )
            s3, s4 = means.loc["summit_s3"], means.loc["summit"]
            cells[2] = (
                f"{100 * s3.exact_train_match_rate:.4f}"
                + r"$\rightarrow$"
                + f"{100 * s4.exact_train_match_rate:.4f}"
                + r"\%"
            )
            cells[3] = (
                f"{s3.mia_dcr_auc:.3f}/{s3.learned_neighbor_mia_auc:.3f}"
                + r"$\rightarrow$"
                + f"{s4.mia_dcr_auc:.3f}/{s4.learned_neighbor_mia_auc:.3f}"
            )
            lines[index] = " & ".join(cells)
        operational.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_whitebox_table(whitebox: pd.DataFrame, output: Path, data: Path) -> None:
    whitebox.to_csv(data / "supp_table_07_whitebox_attacks.csv", index=False)
    lines = [
        r"\begin{table}[p]",
        r"\centering\small",
        r"\caption{Actual model-white-box membership attacks on separately refitted deep generators. Each target uses the original learner-disjoint split, seed, and training configuration. Direct scores are CTGAN critic scores, TVAE negative ELBO, and TabDDPM negative diffusion loss. Internal CV uses five-fold learner-disjoint classification of model-internal features. DCR is evaluated on the same refit's synthetic artifact and the same valid candidate learners. All numbers are means over three seeds; membership AUROC and empirical CV TPR at 1\% FPR are not privacy guarantees. Coverage is the valid member/control percentage. Original main benchmark cohorts are unchanged.}",
        r"\label{tab:whitebox}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Data & Model & Refit DCR & Direct WB & Internal CV & TPR@1\% (\%) & Coverage (\%) \\",
        r"\midrule",
    ]
    for dataset in DATASETS:
        for i, method in enumerate(["ctgan", "tvae", "tabddpm"]):
            part = whitebox[
                (whitebox.dataset_family == dataset) & (whitebox.method == method)
            ]
            values = part.groupby("attack").mean(numeric_only=True)
            cv = values.loc["whitebox_internal_cv"]
            lines.append(
                f"{dataset if i == 0 else ''} & {PAPER_METHOD_LABELS[method]} & "
                f"{values.loc['refit_artifact_dcr', 'auroc']:.3f} & {values.loc['whitebox_model_score', 'auroc']:.3f} & "
                f"{cv.auroc:.3f} & {100 * cv.tpr_at_fpr_01:.2f} & "
                f"{100 * cv.valid_member_fraction:.1f}/{100 * cv.valid_control_fraction:.1f}"
                + r" \\"
            )
        lines.append(r"\midrule")
    lines.extend([r"\end{tabular}", r"\end{table}", ""])
    (output / "supp_table_07_whitebox_attacks.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_domias_table(domias: pd.DataFrame, output: Path, data: Path) -> None:
    validate_domias(domias)
    density = domias[domias.attack.eq("domias_kde")]
    for column in ("tpr_at_fpr_01", "tpr_at_fpr_05"):
        if not density[column].between(0, 1).all():
            raise ValueError("Every DOMIAS replicate needs finite low-FPR endpoints")
    output.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    domias.to_csv(data / "supp_table_08_domias.csv", index=False)
    lines = [
        r"\begingroup\fontsize{9}{10.5}\selectfont",
        r"\setlength{\tabcolsep}{5pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{longtable}{@{}lrrrr@{}}",
        r"\caption{DOMIAS-KDE and paired distance-based membership attacks on SUMMIT S3/S4 and six comparators. Both AUROCs and the DOMIAS TPR percentages are mean $\pm$ sample SD over three seeds; TPR uses empirical FPR no greater than 1\%/5\%. Paired DCR uses exactly the same candidates and synthetic artifact as DOMIAS. All methods, including S3/S4, share reference, member and nonmember learner pools within each dataset/seed. Reference learners are reserved from half the original holdout and excluded from attack targets. Reference/class counts below the table denote auxiliary-reference/per-membership-class target counts; classes are balanced. A range, when present, is the minimum--maximum count across seeds, not a confidence interval. Gaussian KDE uses Scott bandwidths and a fixed covariance ridge for mixed tables, without generator weights or membership-label fitting. The source CSV retains per-seed conditional bootstrap confidence intervals for AUROC and achieved empirical FPR; these intervals condition on fixed synthetic and reference data, not generator refits. SD is replicate variation, not a confidence interval. UCI has only 100 nonmembers per seed, so 1\% FPR permits at most one false positive; even zero TPR SD does not establish zero uncertainty.}\label{tab:domias}\\",
        r"\toprule",
        r"Method & \shortstack{DOMIAS\\AUROC} & \shortstack{TPR@1\%\\(\%)} & \shortstack{TPR@5\%\\(\%)} & \shortstack{Paired DCR\\AUROC} \\",
        r"\midrule\endfirsthead",
        r"\toprule",
        r"Method & \shortstack{DOMIAS\\AUROC} & \shortstack{TPR@1\%\\(\%)} & \shortstack{TPR@5\%\\(\%)} & \shortstack{Paired DCR\\AUROC} \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]

    def count_label(series):
        a, b = int(series.min()), int(series.max())
        return str(a) if a == b else f"{a}--{b}"

    def mean_sd(series, scale=1, digits=3):
        values = series * scale
        return f"${values.mean():.{digits}f} \\pm {values.std(ddof=1):.{digits}f}$"

    for dataset in DATASETS:
        lines.append(r"\multicolumn{5}{@{}l}{\textbf{" + dataset + r"}} \\")
        for method in METHODS:
            rows = domias[
                (domias.dataset_family == dataset) & (domias.method == method)
            ]
            score = rows[rows.attack.eq("domias_kde")]
            paired = rows[rows.attack.eq("domias_paired_dcr")].auroc
            label = (
                r"\summit{} (S4)" if method == "summit" else PAPER_METHOD_LABELS[method]
            )
            lines.append(
                f"{label} & {mean_sd(score.auroc)} & "
                f"{mean_sd(score.tpr_at_fpr_01, 100, 2)} & {mean_sd(score.tpr_at_fpr_05, 100, 2)} & "
                f"{mean_sd(paired)}"
                + r" \\"
            )
        if dataset != DATASETS[-1]:
            lines.append(r"\midrule")
    counts = []
    for dataset in DATASETS:
        score = density[density.dataset_family.eq(dataset)]
        counts.append(
            f"{dataset}: {count_label(score.n_reference)}/{count_label(score.n_members)}"
        )
    lines.extend([
        r"\end{longtable}",
        r"\noindent\textit{Reference/class counts:} " + "; ".join(counts) + ".",
        r"\endgroup",
        "",
    ])
    (output / "supp_table_08_domias.tex").write_text("\n".join(lines), encoding="utf-8")
