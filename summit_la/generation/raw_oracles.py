from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from summit_la.config import DatasetSpec


class OracleUnavailable(RuntimeError):
    pass


def _sdv_metadata(train: pd.DataFrame, spec: DatasetSpec):
    try:
        from sdv.metadata import SingleTableMetadata
    except Exception as exc:
        raise OracleUnavailable("SDV is not installed. Run: pip install -r requirements-oracles.txt") from exc
    metadata = SingleTableMetadata()
    cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    metadata.detect_from_dataframe(train[cols])
    for col in spec.categorical_cols + [spec.target_col]:
        metadata.update_column(col, sdtype="categorical")
    for col in spec.numeric_cols:
        metadata.update_column(col, sdtype="numerical")
    return metadata


def _fit_sample_sdv(kind: str, train: pd.DataFrame, spec: DatasetSpec, n: int, seed: int = 0, epochs: int = 100) -> pd.DataFrame:
    cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    data = train[cols].copy()
    metadata = _sdv_metadata(data, spec)
    try:
        if kind == "ctgan":
            from sdv.single_table import CTGANSynthesizer
            synth = CTGANSynthesizer(metadata, epochs=epochs, verbose=False, enable_gpu=True)
        elif kind == "tvae":
            from sdv.single_table import TVAESynthesizer
            synth = TVAESynthesizer(metadata, epochs=epochs, verbose=False, enable_gpu=True)
        elif kind == "gaussiancopula":
            from sdv.single_table import GaussianCopulaSynthesizer
            synth = GaussianCopulaSynthesizer(metadata)
        else:
            raise ValueError(kind)
    except Exception as exc:
        raise OracleUnavailable(f"Could not import SDV synthesizer for {kind}") from exc
    synth.fit(data)
    out = synth.sample(num_rows=n)
    out.insert(0, "synthetic_id", [f"SYN_{kind}_{seed}_{i:07d}" for i in range(len(out))])
    out[spec.target_col] = pd.to_numeric(out[spec.target_col], errors="coerce").round().fillna(0).astype(int)
    for c in spec.categorical_cols:
        out[c] = out[c].astype(str).fillna("__MISSING__")
    for c in spec.numeric_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def generate_raw_oracle(
    method: str,
    train: pd.DataFrame,
    spec: DatasetSpec,
    n: Optional[int] = None,
    seed: int = 0,
    epochs: int = 100,
) -> pd.DataFrame:
    method = method.lower()
    n = int(n or len(train))
    if method == "real":
        out = train[[spec.target_col] + spec.categorical_cols + spec.numeric_cols].copy().reset_index(drop=True)
        out.insert(0, "synthetic_id", [f"REAL_{seed}_{i:07d}" for i in range(len(out))])
        return out
    if method in {"ctgan", "tvae", "gaussiancopula"}:
        return _fit_sample_sdv(method, train, spec, n=n, seed=seed, epochs=epochs)
    raise ValueError(f"Unknown oracle method: {method}")
