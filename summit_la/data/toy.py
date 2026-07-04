from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec


def make_toy_dataset(n: int = 2500, seed: int = 0) -> Tuple[pd.DataFrame, DatasetSpec]:
    rng = np.random.default_rng(seed)
    gender = rng.choice(["F", "M"], size=n, p=[0.56, 0.44])
    disability = rng.choice(["N", "Y"], size=n, p=[0.88, 0.12])
    education = rng.choice(["low", "medium", "high"], size=n, p=[0.25, 0.5, 0.25])
    age_band = rng.choice(["young", "mid", "older"], size=n, p=[0.55, 0.35, 0.10])
    imd_band = rng.choice(["low", "middle", "high"], size=n, p=[0.33, 0.34, 0.33])
    course_id = rng.choice(["AAA_2013J", "BBB_2014B", "CCC_2014J"], size=n, p=[0.3, 0.4, 0.3])

    logit = -1.0
    logit += 0.75 * (disability == "Y")
    logit += 0.55 * (education == "low")
    logit += 0.35 * (imd_band == "low")
    logit += 0.25 * (age_band == "older")
    logit += 0.25 * ((disability == "Y") & (education == "low"))
    p = 1.0 / (1.0 + np.exp(-logit))
    at_risk = rng.binomial(1, p)

    base_clicks = rng.lognormal(mean=3.2, sigma=0.9, size=n)
    base_clicks *= np.where(at_risk == 1, 0.55, 1.25)
    base_clicks *= np.where(education == "high", 1.2, 1.0)
    clicks_week4 = np.round(base_clicks).astype(int)
    clicks_week8 = clicks_week4 + rng.poisson(np.maximum(1, clicks_week4 * 0.55))
    clicks_week12 = clicks_week8 + rng.poisson(np.maximum(1, clicks_week4 * 0.35))

    score_week4 = np.clip(rng.normal(70 - 22 * at_risk + 5 * (education == "high"), 12), 0, 100)
    score_week8 = np.clip(score_week4 + rng.normal(3 - 5 * at_risk, 8, size=n), 0, 100)
    missing_week4 = rng.binomial(1, np.clip(0.1 + 0.25 * at_risk + 0.10 * (disability == "Y"), 0, 0.85))
    missing_week8 = rng.binomial(1, np.clip(0.08 + 0.18 * at_risk + 0.08 * (disability == "Y"), 0, 0.85))

    df = pd.DataFrame(
        {
            "learner_id": [f"T{i:05d}" for i in range(n)],
            "course_id": course_id,
            "gender": gender,
            "disability": disability,
            "highest_education": education,
            "age_band": age_band,
            "imd_band": imd_band,
            "clicks_week4": clicks_week4,
            "clicks_week8": clicks_week8,
            "clicks_week12": clicks_week12,
            "score_week4": score_week4,
            "score_week8": score_week8,
            "missing_week4": missing_week4,
            "missing_week8": missing_week8,
            "at_risk": at_risk,
        }
    )
    spec = DatasetSpec(
        name="toy",
        target_col="at_risk",
        id_col="learner_id",
        course_col="course_id",
        categorical_cols=["course_id", "gender", "disability", "highest_education", "age_band", "imd_band"],
        numeric_cols=[
            "clicks_week4",
            "clicks_week8",
            "clicks_week12",
            "score_week4",
            "score_week8",
            "missing_week4",
            "missing_week8",
        ],
        protected_cols=["gender", "disability", "highest_education", "imd_band"],
        intersectional_pairs=[("disability", "highest_education"), ("gender", "age_band"), ("imd_band", "highest_education")],
        positive_label=1,
    )
    return df, spec


def save_toy(processed_dir: str | Path, n: int = 2500, seed: int = 0) -> Path:
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    df, spec = make_toy_dataset(n=n, seed=seed)
    path = processed_dir / "toy.csv"
    df.to_csv(path, index=False)
    spec.save(processed_dir / "toy.meta.json")
    return path
