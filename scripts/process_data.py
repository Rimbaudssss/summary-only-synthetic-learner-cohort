from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from summit_la.data.process_uci import process_uci_student
from summit_la.data.process_oulad import process_oulad
from summit_la.data.process_mooc import process_mooc_harvardx
from summit_la.data.toy import save_toy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["toy", "uci", "oulad", "mooc"], required=True)
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--processed_data_dir", default="data/processed")
    p.add_argument("--uci_subject", choices=["mat", "por", "both"], default="both")
    p.add_argument("--uci_task", choices=["early", "gradeinformed"], default="early")
    p.add_argument(
        "--oulad_weeks",
        nargs="+",
        type=int,
        choices=[8],
        default=[8],
        help="Fixed prospective OULAD landmark; only week 8 is maintained.",
    )
    p.add_argument("--sample_max_rows", type=int, default=None)
    p.add_argument("--mooc_sample_n", type=int, default=50_000)
    p.add_argument("--mooc_seed", type=int, default=42)
    args = p.parse_args()
    if args.dataset == "toy":
        print(save_toy(args.processed_data_dir))
    elif args.dataset == "uci":
        extracted = Path(args.raw_data_dir) / "uci_student" / "extracted"
        print(process_uci_student(extracted, args.processed_data_dir, args.uci_subject, args.uci_task))
    elif args.dataset == "oulad":
        extracted = Path(args.raw_data_dir) / "oulad" / "extracted"
        print(process_oulad(extracted, args.processed_data_dir, args.oulad_weeks, args.sample_max_rows))
    else:
        raw_file = (
            Path(args.raw_data_dir)
            / "mooc_harvardx"
            / "HXPC13_DI_v3_11-13-2019.csv"
        )
        print(
            process_mooc_harvardx(
                raw_file,
                args.processed_data_dir,
                sample_n=args.mooc_sample_n,
                seed=args.mooc_seed,
            )
        )


if __name__ == "__main__":
    main()
