"""Rebuild disclosure tables from frozen attacks; never rerun or rewrite experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from summit_la.visualization.disclosure_tables import build_disclosure_tables
from summit_la.visualization.privacy import (
    load_controlled_results,
    load_domias_results,
    load_full_privacy_results,
    load_whitebox_results,
    write_domias_table,
    write_tables,
    write_whitebox_table,
)
from summit_la.visualization.summary_attacks import (
    load_summary_attacks,
    write_summary_attack_table,
)


def build_privacy_tables(
    root: Path = ROOT,
    table_dir: Path | None = None,
    data_dir: Path | None = None,
    table_data_dir: Path | None = None,
    raw_privacy_path: Path | None = None,
    *,
    summary_only: bool = False,
) -> None:
    """Export main and supplementary tables, leaving source archives untouched."""
    table_dir = table_dir or root / "paper/lak2027/draft/tables"
    data_dir = data_dir or root / "paper/lak2027/figure_data"
    table_data_dir = table_data_dir or root / "paper/lak2027/table_data"
    for directory in (table_dir, data_dir, table_data_dir):
        directory.mkdir(parents=True, exist_ok=True)
    build_disclosure_tables(root, table_dir, table_data_dir, summary_only=summary_only)
    summaries = load_summary_attacks(root)
    write_summary_attack_table(summaries, table_dir, data_dir)
    if summary_only:
        return

    original = pd.read_csv(raw_privacy_path) if raw_privacy_path else None
    raw = load_full_privacy_results(root, original)
    attacks = load_controlled_results(root)
    domias = load_domias_results(root)
    whitebox = load_whitebox_results(root)
    write_tables(raw, attacks, table_dir)
    raw.to_csv(data_dir / "supp_table_03_privacy_diagnostics.csv", index=False)
    attacks.to_csv(data_dir / "supp_table_06_controlled_privacy_attacks.csv", index=False)
    write_domias_table(domias, table_dir, data_dir)
    if whitebox is not None:
        write_whitebox_table(whitebox, table_dir, data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-only", action="store_true", help="Build only Table S9"
    )
    args = parser.parse_args()
    build_privacy_tables(summary_only=args.summary_only)
    print(
        "Updated Table S9: all three Summary Card attacks, 108 seed blocks."
        if args.summary_only else
        "Updated Tables 6 and S3/S6/S7/S8/S9: 108 Card blocks and 72 synthetic cohorts."
    )


if __name__ == "__main__":
    main()
