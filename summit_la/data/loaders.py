from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.data.download import download_oulad, download_uci_student
from summit_la.data.process_oulad import process_oulad
from summit_la.data.process_uci import process_uci_student
from summit_la.data.toy import save_toy


def maybe_prepare_dataset(
    dataset: str,
    raw_dir: str | Path,
    processed_dir: str | Path,
    download: bool = False,
    process: bool = False,
    uci_subject: str = "both",
    uci_task: str = "early",
    oulad_weeks: Iterable[int] = (4, 8, 12),
    sample_max_rows: int | None = None,
) -> List[Tuple[Path, Path]]:
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if dataset == "toy":
        path = processed_dir / "toy.csv"
        meta = processed_dir / "toy.meta.json"
        if process or not path.exists() or not meta.exists():
            save_toy(processed_dir)
        return [(path, meta)]

    if dataset == "uci":
        name = f"uci_{uci_subject}_{uci_task}" if uci_subject != "both" else f"uci_both_{uci_task}"
        csv_path = processed_dir / f"{name}.csv"
        meta_path = processed_dir / f"{name}.meta.json"
        if process or not csv_path.exists() or not meta_path.exists():
            extracted = download_uci_student(raw_dir) if download else raw_dir / "uci_student" / "extracted"
            process_uci_student(extracted, processed_dir, subjects=uci_subject, task=uci_task)
        return [(csv_path, meta_path)]

    if dataset == "oulad":
        outputs: List[Tuple[Path, Path]] = []
        missing = False
        for w in oulad_weeks:
            csv_path = processed_dir / f"oulad_week{w}.csv"
            meta_path = processed_dir / f"oulad_week{w}.meta.json"
            outputs.append((csv_path, meta_path))
            missing = missing or not csv_path.exists() or not meta_path.exists()
        if process or missing:
            extracted = download_oulad(raw_dir) if download else raw_dir / "oulad" / "extracted"
            outputs = process_oulad(extracted, processed_dir, weeks=oulad_weeks, sample_max_rows=sample_max_rows)
        return outputs

    raise ValueError("dataset must be one of: toy, uci, oulad")


def load_processed(csv_path: str | Path, meta_path: str | Path) -> tuple[pd.DataFrame, DatasetSpec]:
    df = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)
    for col in spec.categorical_cols:
        if col in df:
            df[col] = df[col].astype(str).fillna("__MISSING__")
    for col in spec.numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df[spec.target_col] = df[spec.target_col].astype(int)
    return df, spec
