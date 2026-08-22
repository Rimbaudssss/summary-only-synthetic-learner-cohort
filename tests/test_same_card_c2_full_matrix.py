from __future__ import annotations

from argparse import Namespace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experimental_same_card_c2 import (
    AssignedMomentCalibrator,
    CalibratedStratifiedCardOnlyGenerator,
)
from experimental_same_card_numeric import (
    StratifiedQuantileCardOnlyGenerator,
    json_roundtrip_card,
    json_roundtrip_schema,
)
from experiments.run_same_card_controlled_ipf import _coerce
from run_same_card_c2_full_matrix import (
    FULL_INSTANCES,
    FULL_LEVELS,
    FULL_SPLIT_SEEDS,
    FULL_SYNTHESIS_OFFSETS,
    _actual_assigned_group_dims,
    _canonical_bytes,
    _missing_mask_signature,
    _nonfinite_nonmissing_numeric_count,
    _persist_canonical_public_artifact,
    validate_args,
)
from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.summary.card import build_summary_card


ROOT = Path(__file__).resolve().parents[1]


def _args(tmp_path: Path, **changes) -> Namespace:
    values = {
        "execution_mode": "full",
        "instances": list(FULL_INSTANCES),
        "levels": list(FULL_LEVELS),
        "split_seeds": list(FULL_SPLIT_SEEDS),
        "synthesis_seed_offsets": list(FULL_SYNTHESIS_OFFSETS),
        "test_size": 0.30,
        "min_cell": 10,
        "output_dir": ROOT / "tests" / "experimental_results" / tmp_path.name,
    }
    values.update(changes)
    return Namespace(**values)


def test_full_axes_are_frozen_and_output_must_remain_tests_only(tmp_path):
    validate_args(_args(tmp_path))
    with pytest.raises(ValueError, match="full axes are frozen"):
        validate_args(_args(tmp_path, levels=["S4"]))
    with pytest.raises(ValueError, match="below"):
        validate_args(_args(tmp_path, output_dir=tmp_path / "outside"))


def test_canonical_public_artifact_is_write_once_and_hashable(tmp_path):
    path = tmp_path / "card.json"
    payload = {"level": "S1", "numeric_moments": [{"feature": "x", "mean": 1.0}]}
    _persist_canonical_public_artifact(path, payload)
    assert path.read_bytes() == _canonical_bytes(payload)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashlib.sha256(
        _canonical_bytes(payload)
    ).hexdigest()
    _persist_canonical_public_artifact(path, dict(payload))
    with pytest.raises(RuntimeError, match="artifact mismatch"):
        _persist_canonical_public_artifact(path, {"level": "S2"})


def test_commitments_bind_ordered_missing_mask_and_nonfinite_values():
    schema = DatasetSpec(
        name="commitment",
        target_col="y",
        positive_label=1,
        id_col="id",
        categorical_cols=["g"],
        numeric_cols=["x", "z"],
        protected_cols=["g"],
        intersectional_pairs=[],
        split_group_col="id",
    )
    frame = pd.DataFrame(
        {"g": ["a", "b"], "y": [0, 1], "x": [1.0, np.nan], "z": [2.0, 3.0]}
    )
    first = _missing_mask_signature(frame, schema)
    assert first == _missing_mask_signature(frame.copy(), schema)
    changed = frame.copy()
    changed.loc[0, "x"] = np.nan
    assert first != _missing_mask_signature(changed, schema)
    assert _nonfinite_nonmissing_numeric_count(frame, schema) == 0
    infinite = frame.copy()
    infinite.loc[0, "x"] = np.inf
    assert _nonfinite_nonmissing_numeric_count(infinite, schema) == 1


def test_direct_C_then_calibrator_is_exact_frozen_C2_pipeline_and_S1_global_only():
    frame, schema = load_processed(
        ROOT / "data" / "processed" / "uci_both_early.csv",
        ROOT / "data" / "processed" / "uci_both_early.meta.json",
    )
    train, _ = binary_group_train_test_split(
        frame,
        target_col=schema.target_col,
        group_col=schema.split_group_col,
        test_size=0.30,
        seed=0,
        positive_label=schema.positive_label,
    )
    train = _coerce(train, schema)
    card, _ = build_summary_card(
        train,
        schema,
        level="S1",
        policy=DisclosurePolicy(
            min_cell=10,
            suppress_small_cells=True,
            coarsen_low_frequency_categories=True,
        ),
    )
    card = json_roundtrip_card(card)
    public_schema = json_roundtrip_schema(schema)
    c = StratifiedQuantileCardOnlyGenerator(
        json_roundtrip_card(card), json_roundtrip_schema(public_schema), 0
    ).generate(len(train))
    calibrator = AssignedMomentCalibrator(
        json_roundtrip_card(card), json_roundtrip_schema(public_schema), 101
    )
    direct = calibrator.calibrate(c.copy())
    frozen = CalibratedStratifiedCardOnlyGenerator(
        json_roundtrip_card(card), json_roundtrip_schema(public_schema), 0
    ).generate(len(train))
    pd.testing.assert_frame_equal(direct, frozen, check_exact=True)
    assert _actual_assigned_group_dims(
        calibrator.sampler, direct, public_schema
    ) == [""]
    assert calibrator.diagnostics is not None
    assert calibrator.diagnostics.missing_mask_preserved
    assert calibrator.diagnostics.rank_violation_count == 0
    assert calibrator.diagnostics.bound_violation_count == 0
    assert calibrator.diagnostics.noninteger_count == 0
