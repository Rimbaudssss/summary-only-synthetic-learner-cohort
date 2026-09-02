import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.generation.baselines import SummitLAGenerator, make_generator
from summit_la.generation.outcome import (
    OutcomeCompilerConfig,
    SupportGatedOutcomeCompiler,
)
from summit_la.methods import (
    CONTROLLED_ABLATION_METHODS,
    LOCAL_SUMMARY_ONLY_METHODS,
    METHOD_LABELS,
)
from summit_la.summary.card import build_summary_card


def _card(level: str):
    frame = pd.DataFrame(
        {
            "target": [0] * 60 + [1] * 40,
            "group": ["a", "b"] * 50,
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
        level=level,
        policy=DisclosurePolicy(min_cell=1),
    )
    return card


def _high_support_card(level: str = "S3"):
    n_per_class = 1_100
    frame = pd.DataFrame(
        {
            "target": [0] * n_per_class + [1] * n_per_class,
            "group": (["a", "b"] * (n_per_class // 2)) * 2,
            "value": list(range(n_per_class))
            + list(range(2 * n_per_class, 3 * n_per_class)),
        }
    )
    spec = DatasetSpec(
        name="high_support_toy",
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
        level=level,
        policy=DisclosurePolicy(min_cell=1),
    )
    return card


def test_joint_outcome_compiler_is_deterministic_and_preserves_target_quota():
    card = _card("S4")
    skeleton = SummitLAGenerator(card, seed=7).generate().drop(
        columns="synthetic_id"
    )
    config = OutcomeCompilerConfig(minimum_class_support=1, candidate_draws=2)
    first = SupportGatedOutcomeCompiler(card, seed=7, config=config).compile(skeleton)
    second = SupportGatedOutcomeCompiler(card, seed=7, config=config).compile(skeleton)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 100
    assert first["target"].sum() == 40
    assert list(first.columns) == ["target", "group", "value"]
    assert first.attrs["outcome_compiler_diagnostics"]["active_numeric"] == "value"


def test_joint_outcome_gate_requires_numeric_target_moments_and_support():
    s2 = SupportGatedOutcomeCompiler(_card("S2"), seed=7)
    s4 = SupportGatedOutcomeCompiler(_card("S4"), seed=7)

    assert not s2.is_active
    assert not s2.has_target_numeric_moments
    assert not s4.is_active
    assert s4.has_target_numeric_moments
    assert s4.minimum_class_count == 40


def test_main_generator_reports_inactive_support_gate():
    generated = SummitLAGenerator(_card("S4"), seed=7).generate()
    diagnostics = generated.attrs["generator_diagnostics"]

    assert diagnostics["summit_outcome_compiler_active"] is False
    assert diagnostics["summit_outcome_minimum_class_count"] == 40
    assert diagnostics["summit_numeric_sampling"] == "adaptive_sparse_conditioned_quantiles"


def test_controlled_numeric_ablation_keeps_skeleton_quota_and_determinism():
    card = _high_support_card()
    seed = 17

    full = make_generator("summit", card, seed=seed).generate()
    ablated = make_generator("summit_numeric_ablation", card, seed=seed).generate()
    repeated = make_generator("summit_numeric_ablation", card, seed=seed).generate()

    pd.testing.assert_frame_equal(ablated, repeated)
    non_target = [*card.categorical_cols, *card.numeric_cols]
    pd.testing.assert_frame_equal(full[non_target], ablated[non_target])

    expected_positive = int(
        round(
            len(ablated)
            * card.get_table("target").loc[
                lambda frame: frame[card.target_col].astype(int)
                == int(card.positive_label),
                "count",
            ].sum()
            / card.n
        )
    )
    assert int((ablated[card.target_col] == card.positive_label).sum()) == expected_positive

    diagnostics = ablated.attrs["generator_diagnostics"]
    assert diagnostics["summit_outcome_compiler_active"] is True
    assert diagnostics["summit_outcome_numeric_evidence_enabled"] is False
    assert diagnostics["numeric_evidence_enabled"] is False
    assert diagnostics["effective_numeric_weight"] == 0.0
    assert diagnostics["effective_numeric_constraint_weight"] == 0.0
    assert diagnostics["active_numeric"] == ""
    assert diagnostics["method_role"] == "controlled_ablation"
    assert diagnostics["ablation_component"] == "target_conditioned_numeric_evidence"


def test_controlled_ablation_is_separate_from_six_main_local_methods():
    assert "summit_numeric_ablation" not in LOCAL_SUMMARY_ONLY_METHODS
    assert CONTROLLED_ABLATION_METHODS == ("summit_numeric_ablation",)
    assert (
        METHOD_LABELS["summit_numeric_ablation"]
        == "S3 joint compiler, numeric evidence off"
    )
