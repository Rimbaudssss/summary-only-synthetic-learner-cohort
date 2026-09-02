from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.config import DisclosurePolicy
from summit_la.data.loaders import load_processed
from summit_la.evaluation.metrics import numeric_moment_fidelity, summary_fidelity
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.generation.baselines import CensoredEntropyGenerator, SummitLAGenerator
from summit_la.randomness import named_stream_seed, synthesis_stream_seed
from summit_la.summary.card import SummaryCard, build_summary_card
from tests.joint_outcome_optimization.compiler import (
    AdditiveRiskOutcomeCompiler,
    OutcomeCompilerConfig,
)


DATASETS = {
    "uci": ("uci_both_early", "uci_summary_grid"),
    "oulad": ("oulad_week8", "oulad_summary_grid"),
    "mooc": ("mooc_harvardx_day28_50k", "mooc_summary_grid"),
}
PAPER_REPLICATE_SEEDS = frozenset({0, 1, 2})


CONFIGS = {
    "add025_sqrt": OutcomeCompilerConfig(numeric_weight=0.25),
    "add050_sqrt": OutcomeCompilerConfig(numeric_weight=0.50),
    "add075_sqrt": OutcomeCompilerConfig(numeric_weight=0.75),
    "add100_sqrt": OutcomeCompilerConfig(numeric_weight=1.00),
    "add150_sqrt": OutcomeCompilerConfig(numeric_weight=1.50),
    "add025_none": OutcomeCompilerConfig(numeric_weight=0.25, evidence_normalization="none"),
    "add050_none": OutcomeCompilerConfig(numeric_weight=0.50, evidence_normalization="none"),
    "add075_none": OutcomeCompilerConfig(numeric_weight=0.75, evidence_normalization="none"),
    "add050_cat005": OutcomeCompilerConfig(numeric_weight=0.50, category_c=0.05),
    "add050_cat100": OutcomeCompilerConfig(numeric_weight=0.50, category_c=1.00),
    "add050_temp075": OutcomeCompilerConfig(numeric_weight=0.50, sampling_temperature=0.75),
    "add050_temp125": OutcomeCompilerConfig(numeric_weight=0.50, sampling_temperature=1.25),
    "rel1500_w200_a000": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=1_500),
    "rel2000_w200_a000": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000),
    "rel2000_w250_a000": OutcomeCompilerConfig(numeric_weight=2.50, sample_size_prior=2_000),
    "rel3000_w300_a000": OutcomeCompilerConfig(numeric_weight=3.00, sample_size_prior=3_000),
    "rel2000_w200_a050": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=0.50),
    "rel2000_w200_a100": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=1.00),
    "rel2000_w200_a200": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=2.00),
    "rel2000_w250_a100": OutcomeCompilerConfig(numeric_weight=2.50, sample_size_prior=2_000, latent_anchor=1.00),
    "rel3000_w300_a100": OutcomeCompilerConfig(numeric_weight=3.00, sample_size_prior=3_000, latent_anchor=1.00),
    "inv1500_w200_a075": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=1_500, latent_anchor=0.75, anchor_inverse_reliability=True),
    "inv1500_w200_a100": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=1_500, latent_anchor=1.00, anchor_inverse_reliability=True),
    "inv2000_w200_a075": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=0.75, anchor_inverse_reliability=True),
    "inv2000_w200_a100": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=1.00, anchor_inverse_reliability=True),
    "inv2000_w250_a100": OutcomeCompilerConfig(numeric_weight=2.50, sample_size_prior=2_000, latent_anchor=1.00, anchor_inverse_reliability=True),
    "inv2000_w250_a125": OutcomeCompilerConfig(numeric_weight=2.50, sample_size_prior=2_000, latent_anchor=1.25, anchor_inverse_reliability=True),
    "inv3000_w300_a100": OutcomeCompilerConfig(numeric_weight=3.00, sample_size_prior=3_000, latent_anchor=1.00, anchor_inverse_reliability=True),
    "inv3000_w300_a125": OutcomeCompilerConfig(numeric_weight=3.00, sample_size_prior=3_000, latent_anchor=1.25, anchor_inverse_reliability=True),
    "gated_inv2000": OutcomeCompilerConfig(numeric_weight=2.00, sample_size_prior=2_000, latent_anchor=1.00, anchor_inverse_reliability=True, minimum_class_support=1_000),
    "gated_inv3000": OutcomeCompilerConfig(numeric_weight=3.00, sample_size_prior=3_000, latent_anchor=1.00, anchor_inverse_reliability=True, minimum_class_support=1_000),
}


def _paths(dataset_name: str) -> tuple[Path, Path]:
    base = ROOT / "data" / "processed" / dataset_name
    return base.with_suffix(".csv"), base.with_suffix(".meta.json")


def _load_paper_card(dataset_name: str, output_name: str, split_seed: int) -> SummaryCard:
    return SummaryCard.load(
        ROOT
        / "outputs"
        / "main"
        / output_name
        / "cards"
        / f"{dataset_name}_seed{split_seed}_S4.json"
    )


def _fidelity(cohort: pd.DataFrame, card: SummaryCard) -> dict[str, float]:
    numeric = pd.DataFrame(numeric_moment_fidelity(cohort, card))
    categorical = pd.DataFrame(summary_fidelity(cohort, card))
    return {
        "numeric_mean_scaled_error": float(
            pd.to_numeric(numeric.get("mean_scaled_error"), errors="coerce").mean()
        ),
        "numeric_std_abs_error": float(
            pd.to_numeric(numeric.get("std_abs_error"), errors="coerce").mean()
        ),
        "categorical_released_l1": float(
            pd.to_numeric(categorical.get("released_cell_normalized_l1"), errors="coerce").mean()
        ),
    }


def run(args: argparse.Namespace) -> None:
    unknown = sorted(set(args.variants) - set(CONFIGS))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    metric_rows: list[dict] = []
    fidelity_rows: list[dict] = []

    for dataset_key in args.datasets:
        dataset_name, output_name = DATASETS[dataset_key]
        frame, spec = load_processed(*_paths(dataset_name))
        for split_seed in args.seeds:
            train, test, _ = _split(frame, spec, split_seed, 0.30)
            train = _coerce_to_spec_columns(train, spec)
            test = _coerce_to_spec_columns(test, spec)
            synthesis_seed = synthesis_stream_seed(split_seed)
            if args.phase == "paper":
                if split_seed not in PAPER_REPLICATE_SEEDS:
                    raise ValueError("paper phase accepts seeds 0, 1, and 2")
                card = _load_paper_card(dataset_name, output_name, split_seed)
                current_path = (
                    ROOT
                    / "outputs"
                    / "main"
                    / output_name
                    / "synthetic_samples"
                    / f"{dataset_name}_seed{split_seed}_S4_summit.csv.gz"
                )
                current = _coerce_to_spec_columns(pd.read_csv(current_path), spec)
            else:
                card, _ = build_summary_card(
                    train,
                    spec,
                    level="S4",
                    policy=DisclosurePolicy(min_cell=10),
                )
                current = _coerce_to_spec_columns(
                    SummitLAGenerator(card, seed=synthesis_seed).generate(n=len(train)),
                    spec,
                )

            base_with_id = CensoredEntropyGenerator(
                card,
                seed=named_stream_seed(
                    synthesis_seed,
                    "joint-outcome-optimization:categorical-base",
                ),
            ).generate(n=len(train))
            base = _coerce_to_spec_columns(base_with_id, spec)
            cohorts = {"current": current, "categorical_only": base}
            diagnostics: dict[str, dict] = {}
            for variant in args.variants:
                compiled = AdditiveRiskOutcomeCompiler(
                    card,
                    seed=synthesis_seed,
                    config=CONFIGS[variant],
                ).generate(n=len(train), base=base_with_id, current=current)
                diagnostics[variant] = dict(compiled.attrs.get("joint_outcome_diagnostics", {}))
                cohorts[variant] = _coerce_to_spec_columns(compiled, spec)

            for variant, cohort in cohorts.items():
                fidelity_rows.append(
                    {
                        "phase": args.phase,
                        "dataset": dataset_key.upper(),
                        "split_seed": split_seed,
                        "synthesis_seed": synthesis_seed,
                        "variant": variant,
                        **_fidelity(cohort, card),
                        **diagnostics.get(variant, {}),
                    }
                )
                for model in args.models:
                    _, metrics, _ = train_and_evaluate(
                        cohort,
                        test,
                        spec,
                        model_name=model,
                        random_state=split_seed,
                    )
                    metric_rows.append(
                        {
                            "phase": args.phase,
                            "dataset": dataset_key.upper(),
                            "split_seed": split_seed,
                            "synthesis_seed": synthesis_seed,
                            "variant": variant,
                            "downstream_model": model,
                            **metrics,
                        }
                    )
                print(
                    f"[DONE] {args.phase} {dataset_key} seed={split_seed} {variant}",
                    flush=True,
                )

    output_dir = ROOT / "tests" / "joint_outcome_optimization" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(metric_rows)
    fidelity = pd.DataFrame(fidelity_rows)
    summary = (
        detail.groupby(["phase", "dataset", "variant", "downstream_model"], as_index=False)
        .agg(
            auroc=("auroc", "mean"),
            auprc=("auprc", "mean"),
            top10_recall=("top10_recall", "mean"),
            n=("split_seed", "nunique"),
        )
    )
    macro = (
        summary.groupby(["phase", "dataset", "variant"], as_index=False)
        .agg(
            auroc=("auroc", "mean"),
            auprc=("auprc", "mean"),
            top10_recall=("top10_recall", "mean"),
        )
        .assign(downstream_model="macro_average", n=len(args.seeds))
    )
    summary = pd.concat([summary, macro], ignore_index=True)
    prefix = args.output_prefix or f"{args.phase}_screen"
    detail.to_csv(output_dir / f"{prefix}_metrics.csv", index=False)
    fidelity.to_csv(output_dir / f"{prefix}_fidelity.csv", index=False)
    summary.to_csv(output_dir / f"{prefix}_summary.csv", index=False)
    print(summary.sort_values(["dataset", "variant", "downstream_model"]).to_string(index=False))
    print("\nFIDELITY")
    print(
        fidelity.groupby(["dataset", "variant"])[
            ["numeric_mean_scaled_error", "categorical_released_l1"]
        ].mean().round(4).to_string()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["development", "paper"], required=True)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--models", nargs="+", default=["logistic", "mlp", "lightgbm"])
    parser.add_argument("--variants", nargs="+", choices=sorted(CONFIGS), default=sorted(CONFIGS))
    parser.add_argument("--output-prefix", default="")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
