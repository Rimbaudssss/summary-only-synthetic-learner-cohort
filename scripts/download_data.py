from __future__ import annotations

import argparse
from pathlib import Path

from summit_la.data.download import download_oulad, download_uci_student


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["uci", "oulad", "all"], default="all")
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.dataset in {"uci", "all"}:
        print("Downloading UCI Student Performance...")
        print(download_uci_student(args.raw_data_dir, overwrite=args.overwrite))
    if args.dataset in {"oulad", "all"}:
        print("Downloading OULAD...")
        print(download_oulad(args.raw_data_dir, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
