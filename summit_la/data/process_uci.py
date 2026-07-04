from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.data.download import find_file


OBJECT_COLS = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]


def _bin_age(age: int) -> str:
    if age <= 16:
        return "15-16"
    if age <= 18:
        return "17-18"
    return "19+"


def _bin_parent_edu(x: int) -> str:
    if x <= 1:
        return "low"
    if x <= 3:
        return "medium"
    return "high"


def _read_subject(extracted_dir: Path, subject: str) -> pd.DataFrame:
    if subject not in {"mat", "por"}:
        raise ValueError("subject must be 'mat' or 'por'")
    path = find_file(extracted_dir, f"student-{subject}.csv")
    df = pd.read_csv(path, sep=";")
    df["subject"] = subject
    return df


def process_uci_student(
    extracted_dir: str | Path,
    processed_dir: str | Path = "data/processed",
    subjects: str = "both",
    task: str = "early",
) -> Tuple[Path, Path]:
    """Process UCI Student Performance into a standardized learner table.

    Parameters
    ----------
    subjects:
        'mat', 'por', or 'both'.
    task:
        'early' excludes G1/G2; 'gradeinformed' includes G1/G2.
    """
    extracted_dir = Path(extracted_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if subjects == "both":
        df = pd.concat([_read_subject(extracted_dir, "mat"), _read_subject(extracted_dir, "por")], ignore_index=True)
        name = f"uci_both_{task}"
    else:
        df = _read_subject(extracted_dir, subjects)
        name = f"uci_{subjects}_{task}"

    df = df.copy()
    df["learner_id"] = [f"UCI_{i:05d}" for i in range(len(df))]
    df["course_id"] = df["subject"].map({"mat": "Mathematics", "por": "Portuguese"}).fillna(df["subject"])
    df["at_risk"] = (df["G3"] < 10).astype(int)
    df["age_band"] = df["age"].map(_bin_age)
    df["Medu_band"] = df["Medu"].map(_bin_parent_edu)
    df["Fedu_band"] = df["Fedu"].map(_bin_parent_edu)
    df["absences_bin"] = pd.cut(
        df["absences"], bins=[-1, 0, 5, 15, np.inf], labels=["0", "1-5", "6-15", "16+"]
    ).astype(str)

    categorical_cols = [
        "course_id",
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
        "age_band",
        "Medu_band",
        "Fedu_band",
        "absences_bin",
    ]

    numeric_cols = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
    ]
    if task == "gradeinformed":
        numeric_cols += ["G1", "G2"]
    elif task != "early":
        raise ValueError("task must be 'early' or 'gradeinformed'")

    keep_cols = ["learner_id", "at_risk"] + categorical_cols + numeric_cols
    out = df[keep_cols].copy()
    for col in categorical_cols:
        out[col] = out[col].astype(str).fillna("__MISSING__")
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    spec = DatasetSpec(
        name=name,
        target_col="at_risk",
        id_col="learner_id",
        course_col="course_id",
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        protected_cols=["sex", "school", "address", "Medu_band", "Fedu_band"],
        intersectional_pairs=[("sex", "school"), ("sex", "Medu_band"), ("address", "Medu_band")],
        positive_label=1,
    )

    csv_path = processed_dir / f"{name}.csv"
    meta_path = processed_dir / f"{name}.meta.json"
    out.to_csv(csv_path, index=False)
    spec.save(meta_path)
    return csv_path, meta_path
