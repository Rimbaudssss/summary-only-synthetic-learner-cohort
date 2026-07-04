from __future__ import annotations

import argparse
from pathlib import Path

from summit_la.data.process_uci import process_uci_student
from summit_la.data.process_oulad import process_oulad
from summit_la.data.toy import save_toy


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["toy", "uci", "oulad"], required=True)
    p.add_argument("--raw_data_dir", default="data/raw")
    p.add_argument("--processed_data_dir", default="data/processed")
    p.add_argument("--uci_subject", choices=["mat", "por", "both"], default="both")
    p.add_argument("--uci_task", choices=["early", "gradeinformed"], default="early")
    p.add_argument("--oulad_weeks", nargs="+", type=int, default=[4, 8, 12])
    p.add_argument("--sample_max_rows", type=int, default=None)
    args = p.parse_args()
    if args.dataset == "toy":
        print(save_toy(args.processed_data_dir))
    elif args.dataset == "uci":
        extracted = Path(args.raw_data_dir) / "uci_student" / "extracted"
        print(process_uci_student(extracted, args.processed_data_dir, args.uci_subject, args.uci_task))
    else:
        extracted = Path(args.raw_data_dir) / "oulad" / "extracted"
        print(process_oulad(extracted, args.processed_data_dir, args.oulad_weeks, args.sample_max_rows))


if __name__ == "__main__":
    main()
