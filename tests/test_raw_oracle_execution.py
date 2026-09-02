from __future__ import annotations

import os
from types import SimpleNamespace

import pandas as pd
import pytest
from joblib import Parallel, delayed, parallel_backend

from run_experiment import _raise_required_oracle_failure
from summit_la.config import DatasetSpec
from summit_la.generation import raw_oracles


def test_joblib_sequential_backend_overrides_ctgan_explicit_all_cpus() -> None:
    """CTGAN's hard-coded n_jobs=-1 must remain in the current process."""

    parent_pid = os.getpid()
    with parallel_backend("sequential"):
        worker_pids = Parallel(n_jobs=-1)(delayed(os.getpid)() for _ in range(8))

    assert set(worker_pids) == {parent_pid}


def test_required_raw_oracle_failure_is_fail_fast() -> None:
    cause = MemoryError("synthetic failure")
    with pytest.raises(
        RuntimeError,
        match="Required raw oracle 'ctgan' failed",
    ) as caught:
        _raise_required_oracle_failure("ctgan", True, cause)

    assert caught.value.__cause__ is cause


def test_optional_or_non_oracle_failure_retains_exploratory_behavior() -> None:
    cause = RuntimeError("synthetic failure")
    _raise_required_oracle_failure("ctgan", False, cause)
    _raise_required_oracle_failure("summit", True, cause)


def test_sdv_fit_runs_nested_joblib_work_in_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeSynthesizer:
        def __init__(self, _metadata, **_kwargs) -> None:
            self._model = SimpleNamespace(
                _device="cuda:0",
                set_random_state=lambda _seed: None,
            )

        def fit(self, _data: pd.DataFrame) -> None:
            captured["fit_pids"] = Parallel(n_jobs=-1)(
                delayed(os.getpid)() for _ in range(8)
            )

        def sample(self, num_rows: int) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "target": [0, 1] * (num_rows // 2),
                    "category": ["a", "b"] * (num_rows // 2),
                    "value": list(range(num_rows)),
                }
            )

    import sdv.single_table

    monkeypatch.setattr(sdv.single_table, "CTGANSynthesizer", FakeSynthesizer)
    monkeypatch.setattr(raw_oracles, "_sdv_metadata", lambda _data, _spec: object())
    monkeypatch.setattr(raw_oracles, "_seed_everything", lambda _seed: None)

    spec = DatasetSpec(
        name="test",
        target_col="target",
        id_col="id",
        categorical_cols=["category"],
        numeric_cols=["value"],
        protected_cols=[],
    )
    train = pd.DataFrame(
        {
            "target": [0, 1] * 300,
            "category": ["a", "b"] * 300,
            "value": list(range(600)),
        }
    )
    generated = raw_oracles._fit_sample_sdv(
        "ctgan",
        train,
        spec,
        n=8,
        seed=7,
        epochs=1,
        batch_size=20,
    )

    assert set(captured["fit_pids"]) == {os.getpid()}
    assert generated.attrs["oracle_diagnostics"]["oracle_transform_execution"] == (
        raw_oracles.SDV_TRANSFORM_EXECUTION
    )
