import sys

import pytest

from summit_la.randomness import (
    STREAM_DERIVATION,
    SYNTHESIS_STREAM,
    named_stream_seed,
    synthesis_stream_seed,
)
from run_experiment import (
    _method_is_eligible,
    _random_stream_config,
    _replicate_stream_metadata,
    parse_args,
)


def test_named_stream_seed_is_stable_and_namespace_separated() -> None:
    observed = {
        (replicate, stream): named_stream_seed(replicate, stream)
        for replicate in (0, 1, 2)
        for stream in ("split", "synthesis")
    }

    assert len(set(observed.values())) == len(observed)
    assert observed[(0, "synthesis")] == named_stream_seed(0, "SYNTHESIS")
    assert STREAM_DERIVATION == "blake2s32:summit-la-rng-v1"


def test_canonical_synthesis_stream_has_locked_known_answers() -> None:
    assert SYNTHESIS_STREAM == "synthesis"
    assert [synthesis_stream_seed(seed) for seed in (0, 1, 2)] == [
        1_913_211_127,
        1_675_705_765,
        1_783_740_298,
    ]


def test_runner_metadata_keeps_split_identity_and_records_named_child() -> None:
    metadata = _replicate_stream_metadata(1)

    assert metadata == {
        "replicate_seed": 1,
        "split_seed": 1,
        "synthesis_stream": "synthesis",
        "synthesis_stream_seed": 1_675_705_765,
        "random_stream_derivation": "blake2s32:summit-la-rng-v1",
    }


def test_run_config_exposes_only_public_replicates_and_versioned_streams() -> None:
    assert _random_stream_config([0, 1, 2]) == {
        "seed_protocol": "prespecified_replicates_with_named_streams",
        "replicate_seeds": [0, 1, 2],
        "split_seed_rule": "replicate_seed_identity",
        "synthesis_stream": "synthesis",
        "synthesis_stream_seeds": {
            "0": 1_913_211_127,
            "1": 1_675_705_765,
            "2": 1_783_740_298,
        },
        "random_stream_derivation": "blake2s32:summit-la-rng-v1",
    }


@pytest.mark.parametrize("dataset", ["oulad_week8", "mooc_harvardx_day28_50k"])
def test_numeric_signal_ablation_is_only_eligible_at_s3(dataset: str) -> None:
    assert _method_is_eligible("summit_numeric_ablation", dataset, "S3")
    assert not _method_is_eligible("summit_numeric_ablation", dataset, "S2")
    assert not _method_is_eligible("summit_numeric_ablation", dataset, "S4")


def test_numeric_signal_ablation_is_not_run_for_uci() -> None:
    assert not _method_is_eligible("summit_numeric_ablation", "uci_both_early", "S3")


def test_existing_method_eligibility_is_unchanged() -> None:
    assert _method_is_eligible("summit", "uci_both_early", "S1")
    assert _method_is_eligible("llm_chatgpt", "oulad_week8", "S4")
    assert not _method_is_eligible("llm_chatgpt", "oulad_week8", "S3")


def test_runner_accepts_controlled_ablation_method(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_experiment.py", "--dataset", "oulad", "--methods", "summit_numeric_ablation"],
    )
    assert parse_args().methods == ["summit_numeric_ablation"]


def test_runner_rejects_removed_synthesis_seed_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_experiment.py", "--dataset", "toy", "--synthesis_seeds", "999"],
    )
    with pytest.raises(SystemExit):
        parse_args()


@pytest.mark.parametrize("seed", [-1, True, 1.5])
def test_named_stream_seed_rejects_invalid_replicates(seed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        named_stream_seed(seed, "synthesis")  # type: ignore[arg-type]


def test_named_stream_seed_rejects_empty_namespace() -> None:
    with pytest.raises(ValueError):
        named_stream_seed(0, "  ")
