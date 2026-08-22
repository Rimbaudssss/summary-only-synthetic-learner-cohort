from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experimental_same_card_c2 import (
    AssignedMomentCalibrator,
    CalibratedStratifiedCardOnlyGenerator,
    calibrate_observed_values,
)
from experimental_same_card_numeric import generator_constructor_has_only_parity_inputs
from summit_la.config import DatasetSpec
from summit_la.summary.card import SummaryCard


ROOT = Path(__file__).resolve().parents[1]


def _moment(
    feature: str,
    *,
    dims: str = "",
    n: int = 100,
    n_observed: int = 90,
    mean: float = 10.0,
    std: float = 3.0,
    q25: float | None = None,
    q50: float | None = None,
    q75: float | None = None,
    minimum: float = 0.0,
    maximum: float = 20.0,
    **keys,
) -> dict:
    return {
        "feature": feature,
        "group_dims": dims,
        "n": n,
        "n_observed": n_observed,
        "missing_rate": 1.0 - n_observed / n,
        "mean": mean,
        "std": std,
        "q25": mean - 1.0 if q25 is None else q25,
        "q50": mean if q50 is None else q50,
        "q75": mean + 1.0 if q75 is None else q75,
        "min": minimum,
        "max": maximum,
        **keys,
    }


def _fixture() -> tuple[SummaryCard, DatasetSpec, pd.DataFrame]:
    schema = DatasetSpec(
        name="c2_fixture",
        target_col="at_risk",
        positive_label=1,
        id_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=["activity", "click_count"],
        protected_cols=["group"],
        intersectional_pairs=[],
        split_group_col="learner_id",
    )
    moments = [
        _moment("activity", mean=5.0, std=2.0, minimum=0.0, maximum=10.0),
        _moment("click_count", mean=4.0, std=2.0, minimum=0.0, maximum=12.0),
    ]
    for target in (0, 1):
        moments.extend(
            [
                _moment(
                    "activity",
                    dims="at_risk",
                    mean=4.0 + 2.0 * target,
                    std=1.5,
                    minimum=0.0,
                    maximum=10.0,
                    at_risk=target,
                ),
                _moment(
                    "click_count",
                    dims="at_risk",
                    mean=3.0 + 2.0 * target,
                    std=2.0,
                    minimum=0.0,
                    maximum=12.0,
                    at_risk=target,
                ),
            ]
        )
    card = SummaryCard(
        dataset_name="c2_fixture",
        level="S4",
        n=20,
        target_col="at_risk",
        positive_label=1,
        categorical_cols=["group"],
        numeric_cols=list(schema.numeric_cols),
        protected_cols=["group"],
        intersectional_pairs=[],
        policy={"min_cell": 10},
        categorical_levels={"group": ["a", "b"]},
        numeric_moments=moments,
    )
    frame = pd.DataFrame(
        {
            "group": ["a", "b"] * 10,
            "at_risk": [0] * 10 + [1] * 10,
            "activity": [np.nan, 0.0, 1.0, 1.5, 2.0, 2.2, 3.0, 4.0, 7.0, 9.0]
            + [1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 5.0, 6.0, 9.0, np.nan],
            "click_count": [np.nan, 0, 0, 1, 1, 2, 2, 3, 7, 10]
            + [0, 1, 1, 2, 3, 4, 5, 7, 11, np.nan],
        }
    )
    return card, schema, frame


def test_continuous_affine_calibration_improves_mean_and_std_and_preserves_rank():
    values = np.asarray([0.0, 0.2, 0.5, 1.0, 4.0, 12.0])
    moment = _moment(
        "activity", mean=6.0, std=3.0, minimum=0.0, maximum=12.0
    )
    calibrated, diagnostics = calibrate_observed_values(
        values, feature="activity", moment=moment
    )
    assert diagnostics["post_mean_scaled_error"] < diagnostics["pre_mean_scaled_error"]
    assert diagnostics["post_std_scaled_error"] < diagnostics["pre_std_scaled_error"]
    assert diagnostics["rank_violation_count"] == 0
    assert diagnostics["bound_violation_count"] == 0
    assert np.all(np.diff(calibrated[np.argsort(values, kind="mergesort")]) >= 0)


def test_count_semantics_are_integer_bounded_deterministic_and_mean_repaired():
    values = np.asarray([0.0, 0.0, 1.0, 1.0, 2.0, 9.0])
    moment = _moment(
        "click_count",
        mean=3.4,
        std=2.2,
        minimum=0.0,
        maximum=10.0,
    )
    first, diagnostics = calibrate_observed_values(
        values, feature="click_count", moment=moment
    )
    second, repeated = calibrate_observed_values(
        values, feature="click_count", moment=moment
    )
    np.testing.assert_array_equal(first, second)
    assert diagnostics == repeated
    assert np.equal(first, np.rint(first)).all()
    assert first.min() >= 0.0 and first.max() <= 10.0
    assert int(first.sum()) == round(moment["mean"] * len(first))
    assert diagnostics["rank_violation_count"] == 0
    assert diagnostics["bound_violation_count"] == 0
    assert diagnostics["noninteger_count"] == 0


def test_constant_rank_source_reports_positive_std_as_unidentifiable():
    values = np.ones(7)
    moment = _moment(
        "activity", mean=3.0, std=2.0, minimum=0.0, maximum=10.0
    )
    calibrated, diagnostics = calibrate_observed_values(
        values, feature="activity", moment=moment
    )
    assert not diagnostics["affine_std_identifiable"]
    assert diagnostics["rank_violation_count"] == 0
    assert np.all(calibrated == calibrated[0])
    assert diagnostics["post_std_scaled_error"] == 1.0


def test_assigned_calibrator_preserves_missing_mask_and_is_deterministic():
    card, schema, frame = _fixture()
    outputs = []
    diagnostics = []
    for _ in range(2):
        calibrator = AssignedMomentCalibrator(card, schema, 101)
        outputs.append(calibrator.calibrate(frame))
        diagnostics.append(calibrator.diagnostics)
    pd.testing.assert_frame_equal(outputs[0], outputs[1])
    assert diagnostics[0] == diagnostics[1]
    assert outputs[0][schema.numeric_cols].isna().equals(
        frame[schema.numeric_cols].isna()
    )
    assert diagnostics[0] is not None
    assert diagnostics[0].missing_mask_preserved
    assert diagnostics[0].rank_violation_count == 0
    assert diagnostics[0].bound_violation_count == 0
    assert diagnostics[0].noninteger_count == 0
    assert diagnostics[0].post_mean_scaled_error < diagnostics[0].pre_mean_scaled_error
    assert diagnostics[0].post_std_scaled_error < diagnostics[0].pre_std_scaled_error


def test_c2_constructor_information_boundary_matches_A_and_C():
    assert generator_constructor_has_only_parity_inputs(
        CalibratedStratifiedCardOnlyGenerator
    )


def test_frozen_c_implementation_still_matches_completed_cross_family_manifest():
    manifest_path = (
        ROOT
        / "tests"
        / "experimental_results"
        / "same_card_numeric_cross_family_frozen_c_v2"
        / "protocol_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["frozen_artifacts"]["numeric_implementation"]["sha256"]
    actual = hashlib.sha256(
        (ROOT / "tests" / "experimental_same_card_numeric.py").read_bytes()
    ).hexdigest()
    assert actual == expected
