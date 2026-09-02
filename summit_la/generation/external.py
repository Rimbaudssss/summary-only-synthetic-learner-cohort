from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from summit_la.summary.card import SummaryCard


LLM_PROVIDERS = ("chatgpt", "deepseek", "grok")
LLM_PROVIDER_DIRS = {
    "chatgpt": "ChatGPT",
    "deepseek": "DeepSeek",
    "grok": "Grok",
}
LLM_METHODS = tuple(f"llm_{provider}" for provider in LLM_PROVIDERS)

# These values describe the API artifacts that were already collected before
# the experiment adopted a single public replicate-seed vocabulary.  They are
# retained only as provenance in validation manifests; no local experiment RNG
# is initialized from them.
LEGACY_API_ARTIFACT_SEEDS = {
    0: 101,
    1: 202,
    2: 303,
}


def _target_counts(card: SummaryCard) -> dict[int, int]:
    target = card.get_table("target")
    return {
        int(row[card.target_col]): int(row["count"])
        for row in target.to_dict(orient="records")
    }


def _global_numeric_bounds(card: SummaryCard) -> dict[str, tuple[float, float]]:
    bounds: dict[str, tuple[float, float]] = {}
    for record in card.numeric_moments:
        if str(record.get("group_dims", "")):
            continue
        feature = str(record.get("feature", ""))
        if feature not in card.numeric_cols:
            continue
        bounds[feature] = (float(record["min"]), float(record["max"]))
    return bounds


def validate_external_synthetic(
    frame: pd.DataFrame,
    card: SummaryCard,
    *,
    expected_rows: int | None = None,
) -> pd.DataFrame:
    """Validate and normalize one external Summary-Card synthetic cohort."""

    expected_columns = [card.target_col, *card.categorical_cols, *card.numeric_cols]
    observed_columns = frame.columns.astype(str).tolist()
    if observed_columns != expected_columns:
        raise ValueError(
            "external synthetic schema mismatch: "
            f"observed={observed_columns}, expected={expected_columns}"
        )

    required_rows = int(card.n if expected_rows is None else expected_rows)
    if len(frame) != required_rows:
        raise ValueError(
            f"external synthetic row count={len(frame)}, expected={required_rows}"
        )

    out = frame.copy()
    target = pd.to_numeric(out[card.target_col], errors="coerce")
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError("external synthetic target must contain only integer 0/1")
    out[card.target_col] = target.astype(int)
    observed_target = {
        int(key): int(value)
        for key, value in out[card.target_col].value_counts().to_dict().items()
    }
    expected_target = _target_counts(card)
    if observed_target != expected_target:
        raise ValueError(
            "external synthetic target quota mismatch: "
            f"observed={observed_target}, expected={expected_target}"
        )

    for column in card.categorical_cols:
        values = out[column].astype(str)
        allowed = {str(value) for value in card.categorical_levels[column]}
        invalid = sorted(set(values.unique()) - allowed)
        if invalid:
            raise ValueError(
                f"external synthetic column {column!r} has invalid categories: "
                f"{invalid[:8]}"
            )
        out[column] = values

    bounds = _global_numeric_bounds(card)
    for column in card.numeric_cols:
        raw = out[column].replace("", np.nan)
        values = pd.to_numeric(raw, errors="coerce")
        invalid_nonmissing = raw.notna() & values.isna()
        if invalid_nonmissing.any():
            raise ValueError(
                f"external synthetic column {column!r} contains non-numeric values"
            )
        finite = values.dropna().to_numpy(dtype=float)
        if not np.isfinite(finite).all():
            raise ValueError(
                f"external synthetic column {column!r} contains non-finite values"
            )
        if column in bounds and len(finite):
            low, high = bounds[column]
            tolerance = 1e-9 * max(1.0, abs(low), abs(high))
            if finite.min() < low - tolerance or finite.max() > high + tolerance:
                raise ValueError(
                    f"external synthetic column {column!r} exceeds Card bounds "
                    f"[{low}, {high}]"
                )
        out[column] = values
    return out


def llm_file_path(
    root: str | Path,
    dataset_instance: str,
    provider: str,
    replicate_seed: int,
) -> Path:
    provider_key = provider.strip().lower()
    if provider_key not in LLM_PROVIDER_DIRS:
        raise ValueError(f"unknown LLM provider: {provider!r}")
    filename = f"{dataset_instance}_replicate{int(replicate_seed)}_S4.csv"
    return (
        Path(root)
        / dataset_instance
        / LLM_PROVIDER_DIRS[provider_key]
        / filename
    )


def load_llm_synthetic(
    root: str | Path,
    dataset_instance: str,
    provider: str,
    replicate_seed: int,
    card: SummaryCard,
) -> pd.DataFrame:
    path = llm_file_path(
        root,
        dataset_instance,
        provider,
        replicate_seed,
    )
    if not path.is_file():
        raise FileNotFoundError(f"missing LLM synthetic cohort: {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    out = validate_external_synthetic(frame, card)
    out.attrs["external_diagnostics"] = {
        "external_provider": provider.strip().lower(),
        "external_replicate_seed": int(replicate_seed),
        "external_api_artifact_seed": LEGACY_API_ARTIFACT_SEEDS.get(
            int(replicate_seed)
        ),
        "external_api_artifact_seed_role": "legacy_provenance_only",
        "external_file": path.name,
        "external_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return out


def validation_record(
    path: Path,
    card: SummaryCard,
    provider: str,
    replicate_seed: int,
    *,
    api_artifact_seed: int | None = None,
) -> dict[str, Any]:
    frame = pd.read_csv(path, keep_default_na=False)
    validated = validate_external_synthetic(frame, card)
    counts = validated[card.target_col].value_counts().to_dict()
    return {
        "dataset_instance": card.dataset_name,
        "provider": provider,
        "replicate_seed": int(replicate_seed),
        "card_sha256": card.canonical_sha256(),
        "api_artifact_seed": (
            int(api_artifact_seed) if api_artifact_seed is not None else None
        ),
        "api_artifact_seed_role": "legacy_external_generation_provenance_only",
        "file": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": int(len(validated)),
        "columns": int(len(validated.columns)),
        "at_risk_0": int(counts.get(0, 0)),
        "at_risk_1": int(counts.get(1, 0)),
        "status": "accepted",
    }
