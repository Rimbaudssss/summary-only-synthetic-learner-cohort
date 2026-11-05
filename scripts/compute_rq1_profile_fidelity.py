"""Evaluate frozen SUMMIT S1--S4 cohorts against one S4 reference per split.

The richer reference is used only by the evaluator. No cohort is regenerated,
and no development or holdout records are used by this script. Run from the
repository root with ``.venv/Scripts/python.exe scripts/compute_rq1_profile_fidelity.py``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from summit_la.evaluation.metrics import numeric_moment_fidelity, summary_fidelity
from summit_la.summary.card import SummaryCard

OUT = ROOT / "results/revised/data"
DATASETS = ("UCI", "OULAD", "MOOC")
PROFILES = ("S1", "S2", "S3", "S4")
MODELS = ("logistic", "mlp", "lightgbm")
SPLIT_COLS = ("train_group_fingerprint", "test_group_fingerprint")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def moment_key(row: dict, target: str) -> tuple:
    dims = row.get("group_dims", "")
    dims = "" if pd.isna(dims) else str(dims)
    return row["feature"], dims, None if not dims else int(row[target])


def check_saved_evaluation(recomputed, saved, keys, values):
    """Round-trip replay check on statistics already evaluated for this profile."""
    keys, values = list(keys), list(values)
    a = recomputed[keys + values].copy()
    b = saved[keys + values].copy()
    for frame in (a, b):
        for col in keys:
            if col == "at_risk":
                frame[col] = frame[col].map(lambda x: "" if pd.isna(x) else str(int(x)))
            else:
                frame[col] = frame[col].fillna("").astype(str)
    if a.duplicated(keys).any() or b.duplicated(keys).any():
        raise ValueError("Duplicate fidelity reference keys")
    joined = b.merge(a, on=keys, how="left", suffixes=("_saved", "_new"), validate="one_to_one")
    for col in values:
        if not np.allclose(joined[f"{col}_saved"], joined[f"{col}_new"], rtol=1e-8, atol=1e-10, equal_nan=True):
            difference = abs(joined[f"{col}_saved"] - joined[f"{col}_new"])
            raise ValueError(f"Saved fidelity replay differs for {col}: {difference.max()}")
    return len(joined)


def main():
    results, categorical_cells, numerical_cells, audit = [], [], [], []
    for dataset in DATASETS:
        run = ROOT / "outputs/main" / f"{dataset.lower()}_summary_grid"
        refs = json.loads((run / "card_references.json").read_text(encoding="utf-8"))
        refs = {(int(r["split_seed"]), r["summary_level"]): r for r in refs}
        model_rows = pd.read_csv(run / "tables/model_metrics.csv", low_memory=False)
        model_rows = model_rows[model_rows.method.eq("summit") & model_rows.downstream_model.isin(MODELS)].copy()
        numeric_saved = pd.read_csv(run / "tables/numeric_fidelity.csv", low_memory=False)
        counts_saved = pd.read_csv(run / "tables/summary_fidelity.csv", low_memory=False)
        diagnostic_saved = pd.read_csv(run / "tables/disclosure_metrics.csv", low_memory=False)
        for seed in range(3):
            ref = refs[seed, "S4"]
            card_path = run / ref["card_path"]
            if sha(card_path) != ref["card_sha256"]:
                raise ValueError(f"Reference Card hash mismatch: {card_path}")
            card = SummaryCard.load(card_path)
            moments = {moment_key(m, card.target_col): m for m in card.numeric_moments
                       if m.get("group_dims", "") != "GLOBAL_CORRELATION"}
            all_models = model_rows[model_rows.seed.eq(seed)]
            if len(all_models) != 12 or all_models.duplicated(["summary_level", "downstream_model"]).any():
                raise ValueError("Exactly four profiles by three downstream models are required")
            if (not all_models.group_overlap_count.eq(0).all()
                    or not all_models.split_seed.eq(seed).all()
                    or all_models[list(SPLIT_COLS)].isna().any().any()
                    or all_models[list(SPLIT_COLS)].nunique().ne(1).any()):
                raise ValueError("Profiles do not share the same learner-disjoint development/holdout split")
            for profile in PROFILES:
                generation_ref = refs[seed, profile]
                generation_card_path = run / generation_ref["card_path"]
                if sha(generation_card_path) != generation_ref["card_sha256"]:
                    raise ValueError("Generation Card hash mismatch")
                generation_card = SummaryCard.load(generation_card_path)
                if (generation_card.n != card.n or generation_card.dataset_name != card.dataset_name
                        or generation_card.target_col != card.target_col
                        or generation_card.get_table("target").to_dict("records") != card.get_table("target").to_dict("records")):
                    raise ValueError("Profiles have inconsistent cohort, task, or outcome-count contracts")
                source = run / "synthetic_samples" / f"{card.dataset_name}_seed{seed}_{profile}_summit.csv.gz"
                syn = pd.read_csv(source, dtype={c: str for c in card.categorical_cols}, keep_default_na=False)
                if len(syn) != card.n:
                    raise ValueError("Frozen cohort size does not match the reference Card")
                if not set(card.categorical_cols + card.numeric_cols + [card.target_col]).issubset(syn.columns):
                    raise ValueError("Frozen cohort schema is incomplete")
                counts = pd.DataFrame(summary_fidelity(syn, card))
                numeric = pd.DataFrame(numeric_moment_fidelity(syn, card))
                scales = []
                for row in numeric.to_dict("records"):
                    moment = moments[moment_key(row, card.target_col)]
                    scale = float(moment.get("std", 0) or 0)
                    scales.append(scale if np.isfinite(scale) and scale > 1e-9 else 1.0)
                numeric["std_scaled_error"] = numeric.std_abs_error / scales
                target = numeric[numeric.group_dims.eq(card.target_col)]
                global_rows = numeric[numeric.group_dims.eq("")]
                subset = all_models[all_models.summary_level.eq(profile)]
                if not subset.n_train.eq(card.n).all() or not subset.evaluation_status.eq("ok").all():
                    raise ValueError("Saved predictive scores do not match the cohort contract")
                metadata = {
                    "dataset_family": dataset, "dataset_instance": card.dataset_name,
                    "seed": seed, "method": "summit", "summary_level": profile,
                    "reference_summary_level": "S4", "card_n": card.n,
                    "generation_card_sha256": generation_ref["card_sha256"],
                    "reference_card_sha256": ref["card_sha256"],
                    "synthetic_sha256": sha(source),
                    "synthetic_source": source.relative_to(ROOT).as_posix(),
                    "source_run": run.name,
                    **{col: subset[col].iloc[0] for col in SPLIT_COLS},
                }
                row = metadata | {
                    "auroc": float(subset.auroc.mean()), "auprc": float(subset.auprc.mean()),
                    "n_models": len(subset),
                    "target_mean_error": float(target.mean_scaled_error.mean()),
                    "target_std_error": float(target.std_scaled_error.mean()),
                    "target_missing_error": float(target.missing_rate_error.mean()),
                    "global_mean_error": float(global_rows.mean_scaled_error.mean()),
                    "global_std_error": float(global_rows.std_scaled_error.mean()),
                    "global_missing_error": float(global_rows.missing_rate_error.mean()),
                    "numeric_coverage": float(numeric.evaluation_status.eq("evaluated").sum() / len(moments)),
                    "numeric_target_coverage": float(target.evaluation_status.eq("evaluated").sum()
                                                     / sum(key[1] == card.target_col for key in moments)),
                    "numeric_target_cells": len(target), "numeric_cells": len(numeric),
                    "categorical_coverage": len(counts) / len(card.tables),
                }
                for category, mask in {
                    "target": counts.table.eq("target"),
                    "marginal": counts.table.str.startswith("marginal::"),
                    "outcome": counts.table.str.startswith("group_outcome::"),
                    "intersection": counts.table.str.startswith("intersection::"),
                }.items():
                    cells = counts[mask]
                    if cells.empty:
                        raise ValueError(f"S4 evaluation reference lacks {category} tables")
                    row[f"{category}_l1"] = float(cells.released_cell_normalized_l1.mean())
                    row[f"{category}_tables"] = len(cells)
                    row[f"{category}_reference_mass"] = float(cells.released_reference_mass_rate.mean())
                    row[f"{category}_synthetic_mass"] = float(cells.synthetic_mass_on_released_keys_rate.mean())


                diagnostic = diagnostic_saved[
                    diagnostic_saved.method.eq("summit") & diagnostic_saved.seed.eq(seed)
                    & diagnostic_saved.summary_level.eq(profile)]
                if len(diagnostic) != 1:
                    raise ValueError("Expected one saved support diagnostic per cohort")
                for col in ("unsupported_combination_rate", "rare_combination_exposure_rate"):
                    row[col] = float(diagnostic.iloc[0][col])
                for col in SPLIT_COLS:
                    if diagnostic.iloc[0][col] != row[col]:
                        raise ValueError("Saved support diagnostic split differs")
                results.append(row)
                categorical_cells.extend(metadata | r for r in counts.to_dict("records"))
                numerical_cells.extend(metadata | r for r in numeric.to_dict("records"))

                own_counts = pd.DataFrame(summary_fidelity(syn, generation_card))
                own_numeric = pd.DataFrame(numeric_moment_fidelity(syn, generation_card))
                own_numeric[card.target_col] = own_numeric.get(card.target_col, np.nan)
                ns = numeric_saved[numeric_saved.method.eq("summit") & numeric_saved.seed.eq(seed)
                                   & numeric_saved.summary_level.eq(profile)]
                cs = counts_saved[counts_saved.method.eq("summit") & counts_saved.seed.eq(seed)
                                  & counts_saved.summary_level.eq(profile)]
                n_count = check_saved_evaluation(own_counts, cs, ("table",),
                                                 ("released_cell_normalized_l1", "released_reference_mass_rate",
                                                  "synthetic_mass_on_released_keys_rate"))
                n_numeric = check_saved_evaluation(own_numeric, ns, ("feature", "group_dims", card.target_col),
                                                   ("mean_scaled_error", "std_abs_error", "missing_rate_error"))
                audit.append(metadata | {"replayed_count_tables": n_count, "replayed_numeric_cells": n_numeric,
                                         "saved_evaluation_replay": "passed"})
        print(f"Evaluated {dataset}: 12 frozen cohorts against three split-specific S4 references", flush=True)
    frame = pd.DataFrame(results)
    if (len(frame) != 36 or frame.duplicated(["dataset_family", "seed", "summary_level"]).any()
            or not frame[["numeric_coverage", "numeric_target_coverage", "categorical_coverage"]].eq(1).all().all()):
        raise ValueError("The common-reference grid is incomplete")
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "rq1_profile_fidelity_common_reference.csv", index=False)
    pd.DataFrame(categorical_cells).to_csv(OUT / "rq1_profile_fidelity_categorical_cells.csv", index=False)
    pd.DataFrame(numerical_cells).to_csv(OUT / "rq1_profile_fidelity_numeric_cells.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "rq1_profile_fidelity_validation.csv", index=False)
    definitions = {
        "design": "Frozen SUMMIT S1--S4 cohorts are all evaluated against the same seed-specific S4 Card. The richer Card is evaluator-only and was not supplied to lower-profile generation.",
        "unit": "One dataset x learner-disjoint split seed x generation profile; 36 cohorts, with no retraining or resynthesis.",
        "numeric_errors": "Mean absolute difference in means or sample standard deviations divided by the corresponding S4-released standard deviation; scale=1 if reference SD is nonfinite or <=1e-9. Average equally across feature/outcome cells. Global and outcome-conditioned cells remain separate.",
        "missing_error": "Mean absolute difference in numeric missingness proportions across the corresponding reference cells.",
        "categorical_l1": "For each table, sum absolute synthetic-minus-reference count differences over S4-released cells, divided by Card N; then average tables equally within target, marginal, feature-outcome, or selected feature-feature-outcome families. It is not total variation over a complete distribution.",
        "suppression": "Unreleased/suppressed S4 cells are excluded, never interpreted as zero. Reference and synthetic mass on evaluated keys are retained per family.",
        "coverage": "Fraction of expected S4 numeric cells with evaluated status, and fraction of nonempty expected count tables evaluated. All 36 cohorts have complete coverage.",
        "support_diagnostics": "unsupported_combination_rate and rare_combination_exposure_rate are reused from frozen disclosure_metrics.csv for the identical split/profile. They count synthetic mass on combinations of up to the first four protected attributes plus target that are absent, or have training count below k=10 respectively; absent combinations enter both. These are support diagnostics, not empirical attack success.",
        "validation": "Generation and reference Card file hashes checked; cohort size/schema and target quotas matched; same model-metric split fingerprints across profiles confirmed; all profile-native count and numeric fidelity scores numerically replayed against frozen evaluated values.",
        "aggregation": "Plot means and sample SD across three seeds separately per dataset. AUROC/AUPRC first average logistic, MLP and LightGBM within cohort; no nine-model pseudo-replication.",
    }
    (OUT / "rq1_profile_fidelity_metric_definitions.json").write_text(json.dumps(definitions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(frame.groupby(["dataset_family", "summary_level"])[
        ["auroc", "outcome_l1", "intersection_l1", "target_mean_error", "target_std_error"]].mean().round(6).to_string())


if __name__ == "__main__":
    main()
