from __future__ import annotations

import json

from scripts.retain_experiment_seeds import _filter_synthetic_samples, _update_config
from summit_la.randomness import (
    STREAM_DERIVATION,
    SYNTHESIS_STREAM,
    synthesis_stream_seed,
)


def test_update_config_migrates_retained_seeds_to_named_streams(tmp_path) -> None:
    phase = tmp_path / "uci_summary_grid"
    phase.mkdir()
    config_path = phase / "run_config.json"
    config_path.write_text(
        json.dumps(
            {
                "dataset": "uci",
                "seeds": [0, 1, 2, 3, 4],
                "seed_pairing": "paired_distinct_seed_streams",
                "synthesis_seeds": [11, 22, 33, 44, 55],
                "card_reference_dir": "obsolete/cards",
            }
        ),
        encoding="utf-8",
    )

    _update_config(phase, (0, 2), tmp_path)

    updated = json.loads(config_path.read_text(encoding="utf-8"))
    assert updated["seeds"] == [0, 2]
    assert updated["seed_protocol"] == "prespecified_replicates_with_named_streams"
    assert updated["replicate_seeds"] == [0, 2]
    assert updated["split_seed_rule"] == "replicate_seed_identity"
    assert updated["synthesis_stream"] == SYNTHESIS_STREAM
    assert updated["synthesis_stream_seeds"] == {
        "0": synthesis_stream_seed(0),
        "2": synthesis_stream_seed(2),
    }
    assert updated["random_stream_derivation"] == STREAM_DERIVATION
    assert updated["output_dir"] == "outputs/main/uci_summary_grid"
    assert updated["card_reference_dir"] == "outputs/main/uci_summary_grid/cards"
    assert "seed_pairing" not in updated
    assert "synthesis_seeds" not in updated


def test_filter_synthetic_samples_removes_unretained_replicates(tmp_path) -> None:
    samples = tmp_path / "synthetic_samples"
    samples.mkdir()
    for seed in range(5):
        (samples / f"uci_both_early_seed{seed}_S4_summit.csv.gz").write_bytes(b"sample")

    assert _filter_synthetic_samples(samples, {0, 2}) == 2
    assert {path.name for path in samples.iterdir()} == {
        "uci_both_early_seed0_S4_summit.csv.gz",
        "uci_both_early_seed2_S4_summit.csv.gz",
    }
