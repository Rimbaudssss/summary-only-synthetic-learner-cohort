from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.audit_multimodel_run import (
    DEFAULT_TABDDPM_BATCH_SIZE,
    DEFAULT_TABDDPM_NUM_TIMESTEPS,
    DEFAULT_TABDDPM_TRAINING_STEPS,
    Audit,
    Phase,
    _audit_oracle_metadata,
)
from summit_la.randomness import synthesis_stream_seed


PHASE = Phase(
    "uci",
    "uci_both_early",
    "uci_s4_tabddpm_reference",
    "tabddpm",
    ("tabddpm",),
)


def _audit(model: pd.DataFrame) -> Audit:
    audit = Audit()
    _audit_oracle_metadata(
        model,
        PHASE,
        audit,
        oracle_epochs=300,
        tabddpm_training_steps=DEFAULT_TABDDPM_TRAINING_STEPS,
        tabddpm_batch_size=DEFAULT_TABDDPM_BATCH_SIZE,
        tabddpm_num_timesteps=DEFAULT_TABDDPM_NUM_TIMESTEPS,
    )
    return audit


def _model_rows() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for seed in (0, 1, 2):
        for downstream_model in ("logistic", "mlp", "lightgbm", "macro_average"):
            records.append(
                {
                    "seed": seed,
                    "method": "tabddpm",
                    "downstream_model": downstream_model,
                    "oracle_training_steps": DEFAULT_TABDDPM_TRAINING_STEPS,
                    "oracle_batch_size": DEFAULT_TABDDPM_BATCH_SIZE,
                    "oracle_num_timesteps": DEFAULT_TABDDPM_NUM_TIMESTEPS,
                    "oracle_device": "cuda:0",
                    "oracle_gpu_used": True,
                    "oracle_missing_imputation": "median",
                    "oracle_conditional_generation": True,
                    "oracle_training_row_order": "seeded_permutation_before_fit",
                    "oracle_training_row_shuffle_seed": synthesis_stream_seed(seed),
                }
            )
            records.append(
                {
                    "seed": seed,
                    "method": "real",
                    "downstream_model": downstream_model,
                    "oracle_training_steps": np.nan,
                    "oracle_batch_size": np.nan,
                    "oracle_num_timesteps": np.nan,
                    "oracle_device": np.nan,
                    "oracle_gpu_used": np.nan,
                    "oracle_missing_imputation": np.nan,
                    "oracle_conditional_generation": np.nan,
                    "oracle_training_row_order": np.nan,
                    "oracle_training_row_shuffle_seed": np.nan,
                }
            )
    return pd.DataFrame.from_records(records)


def test_tabddpm_metadata_audit_ignores_real_reference_rows() -> None:
    audit = _audit(_model_rows())

    assert audit.errors == []


def test_tabddpm_metadata_audit_still_rejects_invalid_generated_row() -> None:
    model = _model_rows()
    tabddpm_row = model["method"].eq("tabddpm").idxmax()
    model.loc[tabddpm_row, "oracle_training_steps"] = np.nan

    audit = _audit(model)

    assert audit.errors == [
        "uci_s4_tabddpm_reference: oracle_training_steps mismatch"
    ]
