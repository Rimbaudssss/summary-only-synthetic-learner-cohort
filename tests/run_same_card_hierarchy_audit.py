"""Aggregate audit of current first-match numeric hierarchy shadowing."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_numeric import (  # noqa: E402
    CurrentSummitCardOnlyGenerator,
    hierarchy_shadowing_diagnostics,
    json_roundtrip_card,
    json_roundtrip_schema,
)
from run_rank_shrinkage_experiment import _coerce  # noqa: E402
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--synthesis-seed-offsets", nargs="+", type=int, default=[0, 10_000, 20_000]
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "same_card_numeric_oulad",
    )
    return parser.parse_args()


def _weighted_summary(group: pd.DataFrame) -> pd.Series:
    assigned = float(group["assigned_row_count"].sum())
    shadowed_weight = float(group["higher_support_ratio_weight"].sum())
    return pd.Series(
        {
            "feature_run_count": len(group),
            "assigned_row_feature_count": int(assigned),
            "first_intersection_assignment_rate": (
                group["first_intersection_assignment_count"].sum() / assigned
                if assigned
                else np.nan
            ),
            "multiple_applicable_view_rate": (
                group["multiple_applicable_view_count"].sum() / assigned
                if assigned
                else np.nan
            ),
            "same_level_alternative_rate": (
                group["same_level_alternative_count"].sum() / assigned
                if assigned
                else np.nan
            ),
            "same_level_higher_support_rate": (
                group["same_level_higher_support_count"].sum() / assigned
                if assigned
                else np.nan
            ),
            "higher_support_ratio_mean_when_shadowed": (
                group["higher_support_ratio_weighted_sum"].sum() / shadowed_weight
                if shadowed_weight
                else np.nan
            ),
        }
    )


def run(args: argparse.Namespace) -> None:
    rows = []
    expected_rows = 0
    for week in args.weeks:
        full, schema = load_processed(
            ROOT / "data" / "processed" / f"oulad_week{week}.csv",
            ROOT / "data" / "processed" / f"oulad_week{week}.meta.json",
        )
        expected_rows += (
            len(schema.numeric_cols)
            * len(args.split_seeds)
            * len(args.synthesis_seed_offsets)
        )
        for split_seed in args.split_seeds:
            train, _ = binary_group_train_test_split(
                full,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=schema.positive_label,
            )
            train = _coerce(train, schema)
            card, _ = build_summary_card(
                train,
                schema,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=10,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            card = json_roundtrip_card(card)
            schema_public = json_roundtrip_schema(schema)
            for offset in args.synthesis_seed_offsets:
                seed = int(offset) + int(split_seed)
                print(
                    f"[hierarchy-audit] week={week} split={split_seed} offset={offset}",
                    flush=True,
                )
                synthetic = CurrentSummitCardOnlyGenerator(
                    card, schema_public, seed
                ).generate(n=len(train))
                audit = hierarchy_shadowing_diagnostics(
                    synthetic, card, schema_public
                )
                audit.insert(0, "synthesis_seed_offset", int(offset))
                audit.insert(0, "split_seed", int(split_seed))
                audit.insert(0, "week", int(week))
                rows.append(audit)
    detail = pd.concat(rows, ignore_index=True).sort_values(
        ["synthesis_seed_offset", "week", "split_seed", "feature"],
        kind="mergesort",
    )
    if len(detail) != expected_rows or detail.duplicated(
        ["week", "split_seed", "synthesis_seed_offset", "feature"]
    ).any():
        raise RuntimeError("hierarchy audit natural-key completeness failed")
    aggregate_rows = []
    for (offset, week), group in detail.groupby(
        ["synthesis_seed_offset", "week"], sort=True
    ):
        row = _weighted_summary(group).to_dict()
        row.update({"synthesis_seed_offset": int(offset), "week": int(week)})
        aggregate_rows.append(row)
    by_offset_week = pd.DataFrame(aggregate_rows).sort_values(
        ["synthesis_seed_offset", "week"], kind="mergesort"
    )
    overall = _weighted_summary(detail).to_frame().T
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output_dir / "hierarchy_shadowing_per_feature.csv", index=False)
    by_offset_week.to_csv(
        output_dir / "hierarchy_shadowing_by_offset_week.csv", index=False
    )
    overall.to_csv(output_dir / "hierarchy_shadowing_overall.csv", index=False)


if __name__ == "__main__":
    run(parse_args())
