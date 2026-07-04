from summit_la.data.toy import make_toy_dataset
from summit_la.config import DisclosurePolicy
from summit_la.summary.card import build_summary_card
from summit_la.generation.baselines import make_generator
from summit_la.evaluation.modeling import train_and_evaluate
from sklearn.model_selection import train_test_split


def test_toy_summary_and_generation():
    df, spec = make_toy_dataset(n=300, seed=1)
    card, _ = build_summary_card(df, spec, level="S4", policy=DisclosurePolicy(min_cell=5))
    gen = make_generator("summit", card, seed=1)
    syn = gen.generate(n=200)
    assert len(syn) == 200
    assert spec.target_col in syn.columns
    assert all(c in syn.columns for c in spec.categorical_cols)
    assert all(c in syn.columns for c in spec.numeric_cols)


def test_toy_tstr():
    df, spec = make_toy_dataset(n=500, seed=2)
    train, test = train_test_split(df, test_size=0.3, random_state=0, stratify=df[spec.target_col])
    card, _ = build_summary_card(train, spec, level="S4", policy=DisclosurePolicy(min_cell=5))
    syn = make_generator("summit", card, seed=0).generate(n=len(train))
    _, metrics, _ = train_and_evaluate(syn, test, spec, model_name="logistic", random_state=0)
    assert "auroc" in metrics
