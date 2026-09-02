from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.data.loaders import load_processed
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.generation.baselines import CensoredEntropyGenerator
from summit_la.randomness import named_stream_seed, synthesis_stream_seed
from summit_la.summary.card import SummaryCard
from tests.joint_outcome_optimization.compiler import (
    AdditiveRiskOutcomeCompiler,
    OutcomeCompilerConfig,
)
from tests.tree_model_diagnostic import _dependency_row


DATASETS = {
    "uci": ("uci_both_early", "uci_summary_grid"),
    "oulad": ("oulad_week8", "oulad_summary_grid"),
    "mooc": ("mooc_harvardx_day28_50k", "mooc_summary_grid"),
}
PAPER_REPLICATE_SEEDS = (0, 1, 2)
LOCKED = OutcomeCompilerConfig(
    numeric_weight=3.0,
    sample_size_prior=3_000,
    latent_anchor=1.0,
    anchor_inverse_reliability=True,
    minimum_class_support=1_000,
)


def main() -> None:
    dependency_rows: list[dict] = []
    transfer_rows: list[dict] = []
    for dataset, (instance, output_name) in DATASETS.items():
        processed = ROOT / "data" / "processed" / instance
        frame, spec = load_processed(processed.with_suffix(".csv"), processed.with_suffix(".meta.json"))
        for split_seed in PAPER_REPLICATE_SEEDS:
            synthesis_seed = synthesis_stream_seed(split_seed)
            real_train, real_test, _ = _split(frame, spec, split_seed, 0.30)
            real_train = _coerce_to_spec_columns(real_train, spec)
            real_test = _coerce_to_spec_columns(real_test, spec)
            root = ROOT / "outputs" / "main" / output_name
            card = SummaryCard.load(root / "cards" / f"{instance}_seed{split_seed}_S4.json")
            current = _coerce_to_spec_columns(
                pd.read_csv(root / "synthetic_samples" / f"{instance}_seed{split_seed}_S4_summit.csv.gz"),
                spec,
            )
            base_with_id = CensoredEntropyGenerator(
                card,
                seed=named_stream_seed(
                    synthesis_seed,
                    "joint-outcome-optimization:categorical-base",
                ),
            ).generate(n=len(real_train))
            candidate = AdditiveRiskOutcomeCompiler(card, synthesis_seed, LOCKED).generate(
                n=len(real_train),
                base=base_with_id,
                current=current,
            )
            candidate = _coerce_to_spec_columns(candidate, spec)
            for variant, cohort in (("current", current), ("gated_inv3000", candidate)):
                row = _dependency_row(real_train, cohort, spec, dataset, split_seed)
                row["variant"] = variant
                dependency_rows.append(row)
                synthetic_train, synthetic_test = train_test_split(
                    cohort,
                    test_size=0.30,
                    random_state=split_seed,
                    stratify=cohort[spec.target_col].astype(int),
                )
                for model in ("logistic", "mlp", "lightgbm"):
                    _, in_domain, _ = train_and_evaluate(
                        synthetic_train,
                        synthetic_test,
                        spec,
                        model_name=model,
                        random_state=split_seed,
                    )
                    _, transfer, _ = train_and_evaluate(
                        cohort,
                        real_test,
                        spec,
                        model_name=model,
                        random_state=split_seed,
                    )
                    transfer_rows.append(
                        {
                            "dataset": dataset.upper(),
                            "seed": split_seed,
                            "variant": variant,
                            "model": model,
                            "synthetic_holdout_auroc": in_domain["auroc"],
                            "real_test_auroc": transfer["auroc"],
                            "transfer_gap": in_domain["auroc"] - transfer["auroc"],
                        }
                    )
            print(f"[DONE] {dataset} seed={split_seed}", flush=True)

    output = ROOT / "tests" / "joint_outcome_optimization" / "results"
    output.mkdir(parents=True, exist_ok=True)
    dependencies = pd.DataFrame(dependency_rows)
    transfer = pd.DataFrame(transfer_rows)
    dependencies.to_csv(output / "locked_paper_dependency.csv", index=False)
    transfer.to_csv(output / "locked_paper_transfer.csv", index=False)
    print("\nDEPENDENCY")
    print(dependencies.groupby(["dataset", "variant"]).mean(numeric_only=True).round(4).to_string())
    print("\nTRANSFER")
    print(
        transfer.groupby(["dataset", "variant", "model"])[
            ["synthetic_holdout_auroc", "real_test_auroc", "transfer_gap"]
        ].mean().round(4).to_string()
    )


if __name__ == "__main__":
    main()
