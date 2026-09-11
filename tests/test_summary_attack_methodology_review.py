"""A known attack-coverage defect, separate from arithmetic replay tests."""

import pandas as pd
import pytest

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.evaluation.summary_attacks_recent import ZeroKnowledgeAggregateAttack
from summit_la.summary.card import build_summary_card


@pytest.mark.xfail(
    strict=True,
    reason="Known ZK defect: OUT-only variance gate removes informative IN-only coordinates",
)
def test_out_constant_but_in_informative_coordinate_is_preserved(monkeypatch):
    data = pd.DataFrame({"y": [0, 1] * 20, "c": ["rare"] + ["common"] * 39})
    spec = DatasetSpec("review", "y", "id", ["c"], [], [])
    card, _ = build_summary_card(
        data, spec, "S1",
        DisclosurePolicy(min_cell=1, coarsen_low_frequency_categories=False),
    )
    monkeypatch.setattr(
        "summit_la.evaluation.summary_attacks_recent.ConditionalMomentGenerator.generate",
        lambda self, n: data.assign(c="common"),
    )
    attack = ZeroKnowledgeAggregateAttack(card, 22)
    index = next(
        j for j, query in enumerate(attack.queries.queries)
        if query.conditions == (("c", "rare"),)
    )
    candidate = attack.queries.transform(data.iloc[[0]])[0]
    assert (attack.out[:, index] == 0).all()
    assert ((attack.base + candidate)[:, index] == 1).all()
    assert attack.valid[index], "This coordinate perfectly separates shadow IN and OUT"
