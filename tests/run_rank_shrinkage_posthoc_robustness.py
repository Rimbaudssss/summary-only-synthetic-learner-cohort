"""Post-hoc synthesis-seed robustness for the tests-only S4+R prototype.

This check was requested after inspecting the main shrinkage sweep.  It is
therefore explicitly exploratory/non-preregistered and must not be presented as
confirmatory evidence.  It writes only separate artifacts under ``tests/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_rank_shrinkage import (  # noqa: E402
    inject_rank_sidecar,
    invariant_diagnostics,
    numeric_stratum_signature,
    rank_fidelity,
    release_rank_sidecar,
)
from run_rank_shrinkage_experiment import _coerce  # noqa: E402
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


POSTHOC_LABEL = "POST_HOC_ROBUSTNESS_NOT_PREREGISTERED"
METRICS = ("auroc", "auprc", "top10_recall", "ece")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--new-offsets", nargs="+", type=int, default=[0, 20_000])
    parser.add_argument("--existing-offset", type=int, default=10_000)
    parser.add_argument("--min-pair-count", type=int, default=30)
    parser.add_argument("--quantization-decimals", type=int, default=3)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=TESTS / "experimental_results" / "rank_shrinkage_oulad",
    )
    return parser.parse_args()


def _canonical_json_bytes(payload: dict[str, Any]) -> int:
    return len(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    )


def _existing_rows(
    result_dir: Path,
    *,
    weeks: list[int],
    split_seeds: list[int],
    existing_offset: int,
) -> list[dict[str, Any]]:
    sweep = pd.read_csv(result_dir / "sweep_metrics.csv")
    filtered = sweep.loc[
        sweep["week"].isin(weeks)
        & sweep["split_seed"].isin(split_seeds)
        & sweep["pair_scope"].eq("semantic_blocks")
        & sweep["release_mode"].eq("global")
    ].copy()
    baseline = filtered.loc[filtered["shrinkage_lambda"].eq(0.0)].set_index(
        ["week", "split_seed"]
    )
    candidate = filtered.loc[filtered["shrinkage_lambda"].eq(1.0)].copy()
    expected = len(weeks) * len(split_seeds)
    if len(candidate) != expected or len(baseline) != expected:
        raise RuntimeError("existing sweep does not contain the expected robustness cells")
    rows: list[dict[str, Any]] = []
    for row in candidate.itertuples(index=False):
        base = baseline.loc[(row.week, row.split_seed)]
        expected_seed = existing_offset + int(row.split_seed)
        if int(row.synthesis_seed) != expected_seed:
            raise RuntimeError("existing synthesis seed does not match declared offset")
        record: dict[str, Any] = {
            "analysis_status": POSTHOC_LABEL,
            "source": "existing_main_tests_only_sweep",
            "week": int(row.week),
            "split_seed": int(row.split_seed),
            "synthesis_seed_offset": int(existing_offset),
            "synthesis_seed": int(row.synthesis_seed),
            "pair_scope": "semantic_blocks",
            "release_mode": "global",
            "shrinkage_lambda": 1.0,
            "base_rank_mae": float(base["rank_mae_to_full_release"]),
            "s4r_rank_mae": float(row.rank_mae_to_full_release),
            "rank_mae_delta": float(
                row.rank_mae_to_full_release - base["rank_mae_to_full_release"]
            ),
            "rank_error_reduction": float(
                1.0
                - row.rank_mae_to_full_release
                / base["rank_mae_to_full_release"]
            ),
            "categorical_target_exact": bool(row.categorical_target_exact),
            "numeric_missing_mask_exact": bool(row.numeric_missing_mask_exact),
            "s4_stratum_numeric_multisets_exact": bool(
                row.s4_stratum_numeric_multisets_exact
            ),
            "heldout_used_for_configuration_selection": False,
        }
        for metric in METRICS:
            record[f"base_{metric}"] = float(getattr(row, f"base_{metric}"))
            record[f"s4r_{metric}"] = float(getattr(row, metric))
            record[f"delta_{metric}"] = float(
                getattr(row, f"delta_{metric}_vs_base")
            )
        rows.append(record)
    return rows


def _aggregate_robustness(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    groupings = [
        (["synthesis_seed_offset"], "all_weeks"),
        (["synthesis_seed_offset", "week"], "by_week"),
    ]
    for group_cols, scope in groupings:
        grouper: str | list[str] = group_cols[0] if len(group_cols) == 1 else group_cols
        for keys, group in frame.groupby(grouper, sort=True):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = {
                "analysis_status": POSTHOC_LABEL,
                "aggregation_scope": scope,
                **dict(zip(group_cols, keys)),
                "run_count": len(group),
            }
            for metric in ("rank_error_reduction", *[f"delta_{name}" for name in METRICS]):
                values = pd.to_numeric(group[metric], errors="coerce")
                row[f"{metric}_mean"] = float(values.mean())
                row[f"{metric}_std"] = float(values.std(ddof=1))
            row["positive_auroc_run_count"] = int((group["delta_auroc"] > 0).sum())
            row["positive_auprc_run_count"] = int((group["delta_auprc"] > 0).sum())
            row["positive_top10_run_count"] = int((group["delta_top10_recall"] > 0).sum())
            row["improved_ece_run_count"] = int((group["delta_ece"] < 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_burden(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "s4_card_canonical_json_bytes",
        "sidecar_canonical_json_bytes",
        "combined_canonical_json_bytes",
        "sidecar_to_card_byte_ratio",
        "combined_overhead_rate",
        "unique_released_pair_coefficients",
        "pair_coverage_of_all_numeric",
    ]
    result = frame.groupby("pair_scope")[metrics].agg(["mean", "std", "min", "max"])
    result.columns = [f"{metric}_{stat}" for metric, stat in result.columns]
    return result.reset_index()


def run(args: argparse.Namespace) -> None:
    result_dir = args.result_dir.resolve()
    result_dir.mkdir(parents=True, exist_ok=True)
    rows = _existing_rows(
        result_dir,
        weeks=list(args.weeks),
        split_seeds=list(args.split_seeds),
        existing_offset=args.existing_offset,
    )
    burden_rows: list[dict[str, Any]] = []

    for week in args.weeks:
        full, spec = load_processed(
            ROOT / "data" / "processed" / f"oulad_week{week}.csv",
            ROOT / "data" / "processed" / f"oulad_week{week}.meta.json",
        )
        for split_seed in args.split_seeds:
            print(
                f"[posthoc-rank] week={week} split_seed={split_seed}: card/releases",
                flush=True,
            )
            train, test = binary_group_train_test_split(
                full,
                target_col=spec.target_col,
                group_col=spec.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=spec.positive_label,
            )
            train = _coerce(train, spec)
            test = _coerce(test, spec)
            card, released_train = build_summary_card(
                train,
                spec,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=10,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            semantic = release_rank_sidecar(
                released_train,
                spec,
                release_mode="global",
                pair_scope="semantic_blocks",
                min_pair_count=args.min_pair_count,
                quantization_decimals=args.quantization_decimals,
            )
            all_pairs = release_rank_sidecar(
                released_train,
                spec,
                release_mode="global",
                pair_scope="all_supported",
                min_pair_count=args.min_pair_count,
                quantization_decimals=args.quantization_decimals,
            )
            card_bytes = _canonical_json_bytes(card.to_dict())
            total_pairs = len(spec.numeric_cols) * (len(spec.numeric_cols) - 1) // 2
            for sidecar in (semantic, all_pairs):
                sidecar_bytes = _canonical_json_bytes(sidecar.public_payload())
                released_pairs = sum(
                    block.selected_pair_count
                    for block in sidecar.blocks["__GLOBAL__"]
                )
                burden_rows.append(
                    {
                        "analysis_status": POSTHOC_LABEL,
                        "week": week,
                        "split_seed": split_seed,
                        "pair_scope": sidecar.pair_scope,
                        "s4_card_canonical_json_bytes": card_bytes,
                        "sidecar_canonical_json_bytes": sidecar_bytes,
                        "combined_canonical_json_bytes": card_bytes + sidecar_bytes,
                        "sidecar_to_card_byte_ratio": sidecar_bytes / card_bytes,
                        "combined_overhead_rate": sidecar_bytes / card_bytes,
                        "unique_released_pair_coefficients": released_pairs,
                        "all_numeric_pair_coefficients": total_pairs,
                        "pair_coverage_of_all_numeric": released_pairs / total_pairs,
                    }
                )

            for offset in args.new_offsets:
                synthesis_seed = int(offset) + int(split_seed)
                print(
                    f"[posthoc-rank] week={week} split_seed={split_seed} offset={offset}",
                    flush=True,
                )
                base = _coerce(
                    SummitLAGenerator(card, seed=synthesis_seed).generate(n=len(train)),
                    spec,
                )
                candidate = inject_rank_sidecar(
                    base,
                    semantic,
                    shrinkage_lambda=1.0,
                    seed=synthesis_seed + 50_000,
                )
                base_rank = rank_fidelity(
                    base, semantic, shrinkage_lambda=0.0
                )["rank_mae_to_full_release"]
                candidate_rank = rank_fidelity(
                    candidate, semantic, shrinkage_lambda=1.0
                )["rank_mae_to_full_release"]
                signature = numeric_stratum_signature(
                    base,
                    preservation_cols=semantic.preservation_cols,
                    numeric_cols=spec.numeric_cols,
                )
                invariants = invariant_diagnostics(
                    base,
                    candidate,
                    spec,
                    semantic,
                    base_stratum_signature=signature,
                )
                _, base_metrics, _ = train_and_evaluate(
                    base, test, spec, "logistic", random_state=split_seed
                )
                _, candidate_metrics, _ = train_and_evaluate(
                    candidate, test, spec, "logistic", random_state=split_seed
                )
                record: dict[str, Any] = {
                    "analysis_status": POSTHOC_LABEL,
                    "source": "new_posthoc_run",
                    "week": int(week),
                    "split_seed": int(split_seed),
                    "synthesis_seed_offset": int(offset),
                    "synthesis_seed": synthesis_seed,
                    "pair_scope": "semantic_blocks",
                    "release_mode": "global",
                    "shrinkage_lambda": 1.0,
                    "base_rank_mae": float(base_rank),
                    "s4r_rank_mae": float(candidate_rank),
                    "rank_mae_delta": float(candidate_rank - base_rank),
                    "rank_error_reduction": float(1.0 - candidate_rank / base_rank),
                    **invariants,
                    "heldout_used_for_configuration_selection": False,
                }
                for metric in METRICS:
                    record[f"base_{metric}"] = float(base_metrics[metric])
                    record[f"s4r_{metric}"] = float(candidate_metrics[metric])
                    record[f"delta_{metric}"] = float(
                        candidate_metrics[metric] - base_metrics[metric]
                    )
                rows.append(record)

    robustness = pd.DataFrame(rows).sort_values(
        ["synthesis_seed_offset", "week", "split_seed"], kind="mergesort"
    )
    natural_key = ["synthesis_seed_offset", "week", "split_seed"]
    if robustness.duplicated(natural_key).any():
        raise RuntimeError("post-hoc robustness natural key is not unique")
    expected = (
        len(set(args.new_offsets).union({args.existing_offset}))
        * len(args.weeks)
        * len(args.split_seeds)
    )
    if len(robustness) != expected:
        raise RuntimeError(f"expected {expected} robustness rows, observed {len(robustness)}")
    invariants = [
        "categorical_target_exact",
        "numeric_missing_mask_exact",
        "s4_stratum_numeric_multisets_exact",
    ]
    if not robustness[invariants].all().all():
        raise RuntimeError("post-hoc robustness violated an S4 invariant")

    aggregate = _aggregate_robustness(robustness)
    burden = pd.DataFrame(burden_rows)
    burden_aggregate = _aggregate_burden(burden)
    robustness.to_csv(result_dir / "posthoc_robustness_metrics.csv", index=False)
    aggregate.to_csv(result_dir / "posthoc_robustness_aggregate.csv", index=False)
    burden_aggregate.to_csv(result_dir / "release_burden_aggregate.csv", index=False)

    manifest = {
        "analysis_status": POSTHOC_LABEL,
        "confirmatory_use_allowed": False,
        "reason": "requested after inspecting the primary tests-only shrinkage sweep",
        "configuration": {
            "pair_scope": "semantic_blocks",
            "release_mode": "global",
            "shrinkage_lambda": 1.0,
        },
        "weeks": list(args.weeks),
        "split_seeds": list(args.split_seeds),
        "synthesis_seed_offsets": sorted(
            set(args.new_offsets).union({args.existing_offset})
        ),
        "heldout_used_for_configuration_selection": False,
        "row_count": len(robustness),
        "natural_key": natural_key,
        "release_burden": {
            "serialization": "UTF-8 canonical JSON (sort_keys, compact separators)",
            "comparison": "public sidecar bytes relative to current S4 Summary Card bytes",
            "raw_per_card_burden_written": False,
        },
    }
    (result_dir / "posthoc_robustness_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[posthoc-rank] complete: {result_dir}", flush=True)


if __name__ == "__main__":
    run(parse_args())
