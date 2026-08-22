"""One-cell aggregate audit of isolation and Card-order invariance."""

from __future__ import annotations

import argparse
import json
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
    ClassificationFixCardOnlyGenerator,
    CurrentSummitCardOnlyGenerator,
    ShrunkStratifiedCardOnlyGenerator,
    canonical_sha256,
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "same_card_numeric_oulad",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    full, schema = load_processed(
        ROOT / "data" / "processed" / "oulad_week4.csv",
        ROOT / "data" / "processed" / "oulad_week4.meta.json",
    )
    train, _ = binary_group_train_test_split(
        full,
        target_col=schema.target_col,
        group_col=schema.split_group_col,
        test_size=0.30,
        seed=0,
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
    schema = json_roundtrip_schema(schema)
    generators = [
        CurrentSummitCardOnlyGenerator(card, schema, 0),
        ClassificationFixCardOnlyGenerator(card, schema, 0),
        ShrunkStratifiedCardOnlyGenerator(card, schema, 0),
    ]
    generated = [generator.generate(n=len(train)) for generator in generators]
    current, type_fixed, projected = generated
    unchanged_columns = [
        column
        for column in current.columns
        if column != "date_registration"
    ]
    type_fix_other_columns_exact = current[unchanged_columns].equals(
        type_fixed[unchanged_columns]
    )
    date_current = pd.to_numeric(current["date_registration"], errors="coerce")
    date_fixed = pd.to_numeric(type_fixed["date_registration"], errors="coerce")

    reversed_card = json_roundtrip_card(card)
    reversed_card.numeric_moments = list(reversed(reversed_card.numeric_moments))
    reversed_generator = ShrunkStratifiedCardOnlyGenerator(
        reversed_card, schema, 0
    )
    projected_reversed = reversed_generator.generate(n=len(train))
    categorical_target = schema.categorical_cols + [schema.target_col]
    numeric_left = projected[schema.numeric_cols].to_numpy(dtype=float)
    numeric_right = projected_reversed[schema.numeric_cols].to_numpy(dtype=float)
    finite_pair = np.isfinite(numeric_left) & np.isfinite(numeric_right)
    max_numeric_difference = (
        float(np.max(np.abs(numeric_left[finite_pair] - numeric_right[finite_pair])))
        if finite_pair.any()
        else 0.0
    )
    result = {
        "analysis_status": "TESTS_ONLY_AGGREGATE_AUDIT",
        "week": 4,
        "split_seed": 0,
        "synthesis_seed_offset": 0,
        "n_synthetic": len(current),
        "normal_card_sha256": canonical_sha256(card.to_dict()),
        "method_input_hash_count": len({generator.card_hash for generator in generators}),
        "type_fix_corrected_column": "date_registration",
        "type_fix_other_columns_exact": bool(type_fix_other_columns_exact),
        "type_fix_date_changed_row_rate": float(
            (~np.isclose(date_current, date_fixed, equal_nan=True)).mean()
        ),
        "D_reversed_moment_record_order_hash_differs": bool(
            canonical_sha256(reversed_card.to_dict()) != canonical_sha256(card.to_dict())
        ),
        "D_categorical_target_exact_under_record_reversal": bool(
            projected[categorical_target].equals(projected_reversed[categorical_target])
        ),
        "D_numeric_missing_mask_exact_under_record_reversal": bool(
            np.array_equal(np.isnan(numeric_left), np.isnan(numeric_right))
        ),
        "D_numeric_max_abs_difference_under_record_reversal": max_numeric_difference,
        "D_projection_diagnostics_exact_under_record_reversal": bool(
            generators[2].projection_diagnostics
            == reversed_generator.projection_diagnostics
        ),
    }
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "information_isolation_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    run(parse_args())
