from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from summit_la.generation.cache_provenance import stage_oracle_cache

RAW_ORACLE_METHODS = ("ctgan", "tvae", "tabddpm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stage saved raw-oracle cohorts together with their verified "
            "training-provenance sidecars."
        )
    )
    parser.add_argument("--source-phase", type=Path, required=True)
    parser.add_argument("--destination-dir", type=Path, required=True)
    parser.add_argument("--dataset-instance", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=RAW_ORACLE_METHODS,
        required=True,
    )
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument(
        "--reference-summary-level",
        choices=("S1", "S2", "S3", "S4"),
        default="S4",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    methods = tuple(args.methods)
    seeds = tuple(args.seeds)
    if len(set(methods)) != len(methods):
        raise ValueError("--methods must not contain duplicates")
    if len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must not contain duplicates")

    source_phase = args.source_phase.resolve()
    destination_dir = args.destination_dir.resolve()
    staged = 0
    for method in methods:
        for seed in seeds:
            stage_oracle_cache(
                source_phase=source_phase,
                destination_dir=destination_dir,
                dataset_instance=args.dataset_instance,
                method=method,
                seed=seed,
                reference_summary_level=args.reference_summary_level,
            )
            staged += 1
            print(
                "[STAGED] "
                f"dataset={args.dataset_instance} method={method} seed={seed} "
                f"reference={args.reference_summary_level}",
                flush=True,
            )

    print(
        f"[INFO] staged_raw_oracle_cohorts={staged} destination={destination_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
