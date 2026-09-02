from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_experiment import _coerce_to_spec_columns, _split
from summit_la.config import DisclosurePolicy
from summit_la.data.loaders import load_processed
from summit_la.evaluation.metrics import numeric_moment_fidelity
from summit_la.evaluation.modeling import train_and_evaluate
from summit_la.evaluation.modeling import _proba
from summit_la.generation.baselines import SummitLAGenerator
from summit_la.randomness import named_stream_seed, synthesis_stream_seed
from summit_la.summary.card import SummaryCard, build_summary_card
from tests.summit_numeric_optimization.experimental_numeric import (
    ExperimentalNumericSampler,
    PROTOTYPES,
)
from tests.summit_numeric_optimization.moment_coupling import (
    COUPLING_VARIANTS,
    MomentInvariantCoupler,
)


DATASETS = {
    "uci": ("uci_both_early", "uci_summary_grid"),
    "oulad": ("oulad_week8", "oulad_summary_grid"),
    "mooc": ("mooc_harvardx_day28_50k", "mooc_summary_grid"),
}
PAPER_REPLICATE_SEEDS = frozenset({0, 1, 2})
SPECIAL_VARIANTS = frozenset({"fidelity_constrained", "minimax_selected"})
FIDELITY_GRID = ("shrink_090", "shrink_095", "shrink_0975", "shrink_099")


def _paths(dataset_name: str) -> tuple[Path, Path]:
    base = ROOT / "data" / "processed" / dataset_name
    return base.with_suffix(".csv"), base.with_suffix(".meta.json")


def _load_paper_assets(
    dataset_key: str,
    dataset_name: str,
    output_name: str,
    split_seed: int,
    spec,
) -> tuple[SummaryCard, pd.DataFrame]:
    phase = ROOT / "outputs" / "main" / output_name
    card = SummaryCard.load(
        phase / "cards" / f"{dataset_name}_seed{split_seed}_S4.json"
    )
    synthetic = pd.read_csv(
        phase
        / "synthetic_samples"
        / f"{dataset_name}_seed{split_seed}_S4_summit.csv.gz"
    )
    return card, _coerce_to_spec_columns(synthetic, spec)


def _build_development_assets(train: pd.DataFrame, spec, synthesis_seed: int):
    card, _ = build_summary_card(
        train,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=10),
    )
    synthetic = SummitLAGenerator(card, seed=synthesis_seed).generate(n=len(train))
    return card, _coerce_to_spec_columns(synthetic, spec)


def _numeric_fidelity_mean(synthetic: pd.DataFrame, card: SummaryCard) -> float:
    frame = pd.DataFrame(numeric_moment_fidelity(synthetic, card))
    if frame.empty:
        return float("nan")
    return float(pd.to_numeric(frame["mean_scaled_error"], errors="coerce").mean())


def _prototype_cohort(
    current: pd.DataFrame,
    card: SummaryCard,
    spec,
    synthesis_seed: int,
    variant: str,
) -> pd.DataFrame:
    if variant in PROTOTYPES:
        generated = ExperimentalNumericSampler(
            card,
            seed=named_stream_seed(
                synthesis_seed,
                "summit-numeric-optimization:experimental-numeric",
            ),
            prototype=PROTOTYPES[variant],
        ).generate(current)
    elif variant in COUPLING_VARIANTS:
        generated = MomentInvariantCoupler(
            card,
            seed=named_stream_seed(
                synthesis_seed,
                "summit-numeric-optimization:moment-coupling",
            ),
            mode=variant,
        ).generate(current)
    else:
        raise ValueError(f"unknown direct prototype: {variant}")
    return _coerce_to_spec_columns(generated, spec)


def _fidelity_constrained_cohort(
    current: pd.DataFrame,
    card: SummaryCard,
    spec,
    synthesis_seed: int,
) -> pd.DataFrame:
    baseline_error = _numeric_fidelity_mean(current, card)
    candidates: list[tuple[float, str, float, pd.DataFrame]] = []
    for variant in FIDELITY_GRID:
        cohort = _prototype_cohort(
            current,
            card,
            spec,
            synthesis_seed,
            variant,
        )
        error = _numeric_fidelity_mean(cohort, card)
        strength = float(PROTOTYPES[variant].conditional_strength or 0.0)
        candidates.append((strength, variant, error, cohort))
    feasible = [item for item in candidates if item[2] <= baseline_error + 0.005]
    if feasible:
        strength, selected, error, cohort = min(feasible, key=lambda item: item[0])
    else:
        selected, error, cohort = "current", baseline_error, current.copy()
        strength = 1.0
    cohort.attrs["numeric_prototype"] = {
        "name": "fidelity_constrained",
        "selected_variant": selected,
        "base_strength": strength,
        "mean_scaled_error": error,
        "fidelity_limit": baseline_error + 0.005,
    }
    return cohort


def _minimax_selected_cohort(
    current: pd.DataFrame,
    card: SummaryCard,
    spec,
    synthesis_seed: int,
    models: list[str],
) -> pd.DataFrame:
    candidate_names = ["current", "balanced_orthogonal", "coupling_mixture", "rank_025"]
    training = {"current": current}
    for name in candidate_names[1:]:
        training[name] = _prototype_cohort(
            current,
            card,
            spec,
            synthesis_seed,
            name,
        )

    validation_seed = named_stream_seed(
        synthesis_seed,
        "summit-numeric-optimization:minimax-validation",
    )
    validation_current = SummitLAGenerator(card, seed=validation_seed).generate(n=len(current))
    validation_current = _coerce_to_spec_columns(validation_current, spec)
    validation = {"current": validation_current}
    for name in candidate_names[1:]:
        validation[name] = _prototype_cohort(
            validation_current,
            card,
            spec,
            validation_seed,
            name,
        )

    scores: dict[str, float] = {}
    detail: dict[str, dict[str, float]] = {}
    features = spec.categorical_cols + spec.numeric_cols
    for candidate_name, train_cohort in training.items():
        model_means: list[float] = []
        model_stds: list[float] = []
        for model in models:
            fitted, _, _ = train_and_evaluate(
                train_cohort,
                validation_current,
                spec,
                model_name=model,
                random_state=named_stream_seed(
                    synthesis_seed,
                    "summit-numeric-optimization:minimax-model-fit",
                ),
            )
            view_aurocs: list[float] = []
            for validation_cohort in validation.values():
                y_true = validation_cohort[spec.target_col].astype(int).to_numpy()
                score = _proba(fitted, validation_cohort[features])
                from sklearn.metrics import roc_auc_score

                view_aurocs.append(float(roc_auc_score(y_true, score)))
            model_means.append(float(np.mean(view_aurocs)))
            model_stds.append(float(np.std(view_aurocs, ddof=0)))
        robust_score = float(min(model_means) - 0.25 * max(model_stds))
        scores[candidate_name] = robust_score
        detail[candidate_name] = {
            "min_model_mean": float(min(model_means)),
            "max_view_std": float(max(model_stds)),
        }
    selected = max(scores, key=lambda name: (scores[name], name))
    cohort = training[selected].copy()
    cohort.attrs["numeric_prototype"] = {
        "name": "minimax_selected",
        "selected_variant": selected,
        "selector_score": scores[selected],
        "selector_detail": detail,
    }
    return cohort


def run(args: argparse.Namespace) -> None:
    variants = ["current", *args.variants]
    known = set(PROTOTYPES) | set(COUPLING_VARIANTS) | set(SPECIAL_VARIANTS)
    unknown = sorted(set(args.variants) - known)
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    seeds = args.seeds
    rows: list[dict] = []
    fidelity_rows: list[dict] = []

    for dataset_key in args.datasets:
        dataset_name, output_name = DATASETS[dataset_key]
        csv_path, meta_path = _paths(dataset_name)
        frame, spec = load_processed(csv_path, meta_path)
        for split_seed in seeds:
            train, test, _ = _split(frame, spec, split_seed, 0.3)
            train = _coerce_to_spec_columns(train, spec)
            test = _coerce_to_spec_columns(test, spec)
            synthesis_seed = synthesis_stream_seed(split_seed)
            if args.phase == "paper":
                if split_seed not in PAPER_REPLICATE_SEEDS:
                    raise ValueError("paper phase accepts split seeds 0, 1, and 2")
                card, current = _load_paper_assets(
                    dataset_key,
                    dataset_name,
                    output_name,
                    split_seed,
                    spec,
                )
            else:
                card, current = _build_development_assets(
                    train,
                    spec,
                    synthesis_seed,
                )

            cohorts = {"current": current}
            for variant in args.variants:
                if variant == "fidelity_constrained":
                    cohorts[variant] = _fidelity_constrained_cohort(
                        current,
                        card,
                        spec,
                        synthesis_seed,
                    )
                elif variant == "minimax_selected":
                    cohorts[variant] = _minimax_selected_cohort(
                        current,
                        card,
                        spec,
                        synthesis_seed,
                        args.models,
                    )
                else:
                    cohorts[variant] = _prototype_cohort(
                        current,
                        card,
                        spec,
                        synthesis_seed,
                        variant,
                    )

            for variant in variants:
                synthetic = cohorts[variant]
                fidelity_rows.append(
                    {
                        "phase": args.phase,
                        "dataset": dataset_key.upper(),
                        "split_seed": split_seed,
                        "variant": variant,
                        "mean_scaled_error": _numeric_fidelity_mean(synthetic, card),
                        "released_effect_l2": (
                            np.nan
                            if variant == "current"
                            else synthetic.attrs.get("numeric_prototype", {}).get(
                                "released_effect_l2", np.nan
                            )
                        ),
                        "base_strength": (
                            np.nan
                            if variant == "current"
                            else synthetic.attrs.get("numeric_prototype", {}).get(
                                "base_strength", np.nan
                            )
                        ),
                        "selected_variant": (
                            ""
                            if variant == "current"
                            else synthetic.attrs.get("numeric_prototype", {}).get(
                                "selected_variant", ""
                            )
                        ),
                    }
                )
                for model in args.models:
                    _, metrics, _ = train_and_evaluate(
                        synthetic,
                        test,
                        spec,
                        model_name=model,
                        random_state=split_seed,
                    )
                    rows.append(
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

    output_dir = ROOT / "tests" / "summit_numeric_optimization" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(rows)
    fidelity = pd.DataFrame(fidelity_rows)
    output_stem = args.output_prefix or args.phase
    detail.to_csv(output_dir / f"{output_stem}_metrics.csv", index=False)
    fidelity.to_csv(output_dir / f"{output_stem}_numeric_fidelity.csv", index=False)
    summary = (
        detail.groupby(["phase", "dataset", "variant", "downstream_model"], as_index=False)
        .agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"), top10_recall=("top10_recall", "mean"), n=("split_seed", "nunique"))
    )
    macro = (
        summary.groupby(["phase", "dataset", "variant"], as_index=False)
        .agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"), top10_recall=("top10_recall", "mean"))
        .assign(downstream_model="macro_average", n=len(seeds))
    )
    summary = pd.concat([summary, macro], ignore_index=True)
    summary.to_csv(output_dir / f"{output_stem}_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["development", "paper"], required=True)
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=sorted(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--models", nargs="+", default=["logistic", "mlp", "lightgbm"])
    parser.add_argument("--variants", nargs="+", default=list(PROTOTYPES))
    parser.add_argument(
        "--output-prefix",
        default="",
        help="optional result filename prefix; keeps existing screens intact",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
