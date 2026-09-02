import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.summary.card import build_summary_card
from tests.joint_outcome_optimization.compiler import (
    AdditiveRiskOutcomeCompiler,
    OutcomeCompilerConfig,
)


def test_compiler_uses_same_card_and_exact_target_count():
    frame = pd.DataFrame(
        {
            "target": [0] * 60 + [1] * 40,
            "group": (["a", "b"] * 50),
            "value": list(range(100)),
        }
    )
    spec = DatasetSpec(
        name="toy",
        target_col="target",
        id_col="id",
        positive_label=1,
        categorical_cols=["group"],
        numeric_cols=["value"],
        protected_cols=["group"],
        intersectional_pairs=[],
    )
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=1),
    )
    generated = AdditiveRiskOutcomeCompiler(
        card,
        seed=7,
        config=OutcomeCompilerConfig(candidate_draws=2),
    ).generate(n=100)
    repeated = AdditiveRiskOutcomeCompiler(
        card,
        seed=7,
        config=OutcomeCompilerConfig(candidate_draws=2),
    ).generate(n=100)
    pd.testing.assert_frame_equal(generated, repeated)
    assert len(generated) == 100
    assert generated["target"].sum() == 40
    assert list(generated.columns) == ["target", "group", "value"]
    assert generated.attrs["joint_outcome_diagnostics"]["active_numeric"] == "value"


def test_support_gate_keeps_maintained_compiler_for_small_class():
    frame = pd.DataFrame(
        {
            "target": [0] * 60 + [1] * 40,
            "group": ["a", "b"] * 50,
            "value": list(range(100)),
        }
    )
    spec = DatasetSpec(
        name="toy_gate",
        target_col="target",
        id_col="id",
        categorical_cols=["group"],
        numeric_cols=["value"],
        protected_cols=["group"],
    )
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=1),
    )
    current = frame[["target", "group", "value"]].copy()
    generated = AdditiveRiskOutcomeCompiler(
        card,
        seed=7,
        config=OutcomeCompilerConfig(minimum_class_support=50),
    ).generate(n=100, current=current)
    pd.testing.assert_frame_equal(generated, current)
    assert generated.attrs["joint_outcome_diagnostics"]["route"] == "maintained_sparse_compiler"
