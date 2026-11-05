from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from summit_la.visualization.reports import build_paper_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aggregate SUMMIT-LA figures and tables from experiment outputs.")
    parser.add_argument("--root", required=True, help="Experiment root, e.g. outputs/main")
    parser.add_argument("--output_dir", default=None, help="Optional output directory. Defaults to <root>/reports.")
    args = parser.parse_args()
    out = build_paper_outputs(args.root, args.output_dir)
    print(f"Wrote result reports to {out}")


if __name__ == "__main__":
    main()
