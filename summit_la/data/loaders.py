from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.data.download import download_mooc_harvardx, download_oulad, download_uci_student
from summit_la.data.process_mooc import FOLLOWUP_DAYS, process_mooc_harvardx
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
    oulad_weeks: Iterable[int] = (8,),
    sample_max_rows: int | None = None,
    mooc_sample_n: int = 50_000,
    mooc_seed: int = 42,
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
        oulad_weeks = tuple(int(week) for week in oulad_weeks)
        if oulad_weeks != (8,):
            raise ValueError(
                "The maintained OULAD task uses one fixed prospective landmark: week 8."
            )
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

    if dataset == "mooc":
        name = f"mooc_harvardx_day{FOLLOWUP_DAYS}_{mooc_sample_n // 1000}k"
        csv_path = processed_dir / f"{name}.csv"
        meta_path = processed_dir / f"{name}.meta.json"
        if process or not csv_path.exists() or not meta_path.exists():
            raw_file = download_mooc_harvardx(raw_dir) if download else raw_dir / "mooc_harvardx" / "HXPC13_DI_v3_11-13-2019.csv"
            csv_path, meta_path = process_mooc_harvardx(raw_file, processed_dir, sample_n=mooc_sample_n, seed=mooc_seed)
        return [(csv_path, meta_path)]

    raise ValueError("dataset must be one of: toy, uci, oulad, mooc")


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


def read_synthetic_cohort(csv_path: str | Path) -> pd.DataFrame:
    """Load a saved synthetic cohort without changing serialized float values."""

    return pd.read_csv(csv_path, float_precision="round_trip")
