"""Evaluate XGBoost on the frozen canonical synthetic cohorts.

This is a downstream-model substitution check. It never regenerates synthetic
data and never writes into ``outputs/main``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.data.loaders import load_processed, maybe_prepare_dataset
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.methods import PUBLIC_GENERATION_METHODS


DATASETS = {
    "uci": {
        "instance": "uci_both_early",
        "summary_run": "uci_summary_grid",
        "raw_run": "uci_s4_raw_references",
        "tabddpm_run": "uci_s4_tabddpm_reference",
    },
    "oulad": {
        "instance": "oulad_week8",
        "summary_run": "oulad_summary_grid",
        "raw_run": "oulad_s4_raw_references",
        "tabddpm_run": "oulad_s4_tabddpm_reference",
    },
    "mooc": {
        "instance": "mooc_harvardx_day28_50k",
        "summary_run": "mooc_summary_grid",
        "raw_run": "mooc_s4_raw_references",
        "tabddpm_run": "mooc_s4_tabddpm_reference",
    },
}

SEEDS = (0, 1, 2)


def _processed(dataset: str):
    paths = maybe_prepare_dataset(
        dataset=dataset,
        raw_dir="data/raw",
        processed_dir="data/processed",
        uci_subject="both",
        uci_task="early",
        oulad_weeks=(8,),
        mooc_sample_n=50_000,
        mooc_seed=42,
    )
    if len(paths) != 1:
        raise RuntimeError(f"expected one maintained task for {dataset}, found {len(paths)}")
    return load_processed(*paths[0])


def _cohort_path(root: Path, layout: dict[str, str], method: str, seed: int) -> Path:
    instance = layout["instance"]
    if method == "tabddpm":
        run = layout["tabddpm_run"]
    elif method in {"ctgan", "tvae"}:
        run = layout["raw_run"]
    else:
        run = layout["summary_run"]
    return root / run / "synthetic_samples" / f"{instance}_seed{seed}_S4_{method}.csv.gz"


def run(root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for dataset, layout in DATASETS.items():
        frame, spec = _processed(dataset)
        for seed in SEEDS:
            train, test, split = _split(frame, spec, seed=seed, test_size=0.30)
            train = _coerce_to_spec_columns(train, spec)
            test = _coerce_to_spec_columns(test, spec)
            start = time.perf_counter()
            _, real_metrics, _ = train_and_evaluate(
                train,
                test,
                spec,
                model_name="xgboost",
                random_state=seed,
            )
            rows.append(
                {
                    "dataset_family": dataset.upper(),
                    "dataset_instance": layout["instance"],
                    "seed": seed,
                    "method": "real",
                    "summary_level": "RAW",
                    "auroc": real_metrics["auroc"],
                    "auprc": real_metrics["auprc"],
                    "top10_recall": real_metrics["top10_recall"],
                    "auroc_utility_ratio": 1.0,
                    "top10_recall_ratio": 1.0,
                    "fit_eval_seconds": time.perf_counter() - start,
                    **split,
                }
            )
            for method in PUBLIC_GENERATION_METHODS:
                path = _cohort_path(root, layout, method, seed)
                if not path.is_file():
                    raise FileNotFoundError(path)
                synthetic = _coerce_to_spec_columns(pd.read_csv(path), spec)
                start = time.perf_counter()
                _, metrics, _ = train_and_evaluate(
                    synthetic,
                    test,
                    spec,
                    model_name="xgboost",
                    random_state=seed,
                )
                real_auc = float(real_metrics["auroc"])
                real_top10 = float(real_metrics["top10_recall"])
                rows.append(
                    {
                        "dataset_family": dataset.upper(),
                        "dataset_instance": layout["instance"],
                        "seed": seed,
                        "method": method,
                        "summary_level": "RAW" if method in {"ctgan", "tvae", "tabddpm"} else "S4",
                        "auroc": metrics["auroc"],
                        "auprc": metrics["auprc"],
                        "top10_recall": metrics["top10_recall"],
                        "auroc_utility_ratio": (
                            (float(metrics["auroc"]) - 0.5) / (real_auc - 0.5)
                            if real_auc > 0.5
                            else float("nan")
                        ),
                        "top10_recall_ratio": (
                            float(metrics["top10_recall"]) / real_top10
                            if real_top10 > 0
                            else float("nan")
                        ),
                        "fit_eval_seconds": time.perf_counter() - start,
                        **split,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs/main")
    parser.add_argument("--output", default="tests/xgboost_downstream_results.csv")
    args = parser.parse_args()
    result = run(Path(args.root))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    summary = (
        result.groupby(["dataset_family", "method", "summary_level"], dropna=False)[
            ["auroc", "auprc", "top10_recall", "auroc_utility_ratio", "top10_recall_ratio", "fit_eval_seconds"]
        ]
        .mean()
        .reset_index()
    )
    print(summary.to_string(index=False))
    print(f"Wrote {len(result)} rows to {output}")


if __name__ == "__main__":
    main()
