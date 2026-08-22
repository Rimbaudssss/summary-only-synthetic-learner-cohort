"""Run the isolated rank/IPF protocol demo without writing experiment outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experimental_extensions import (  # noqa: E402
    demo_frame,
    demo_spec,
    generate_ipf_rank_synthetic,
    release_rank_structure,
    released_rank_mae,
    run_bounded_ipf_protocol,
)
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.generation.baselines import SummitLAGenerator  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows", type=int, default=2_000)
    parser.add_argument("--synthetic_rows", type=int, default=4_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training = demo_frame(args.rows, seed=args.seed)
    spec = demo_spec()
    card, _ = build_summary_card(
        training,
        spec,
        level="S4",
        policy=DisclosurePolicy(
            min_cell=10,
            coarsen_low_frequency_categories=False,
        ),
    )
    release = release_rank_structure(
        training,
        spec.numeric_cols,
        group_col=spec.target_col,
        min_pair_count=10,
    )
    base = SummitLAGenerator(card, seed=args.seed).generate(n=args.synthetic_rows)
    structured = generate_ipf_rank_synthetic(
        card, release, n=args.synthetic_rows, seed=args.seed
    )
    bounded = run_bounded_ipf_protocol(card, max_cells=100)
    print(
        json.dumps(
            {
                "scope": "tests_only",
                "production_modified": False,
                "seed": args.seed,
                "training_rows": len(training),
                "synthetic_rows": len(structured),
                "released_blocks": sorted(release.correlations),
                "bounded_ipf_selected_cols": list(bounded.selection.selected_cols),
                "bounded_ipf_grid_cells": bounded.selection.actual_grid_cells,
                "bounded_ipf_max_cells": bounded.selection.max_cells,
                "rank_mae_before": released_rank_mae(base, release),
                "rank_mae_after": released_rank_mae(structured, release),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
