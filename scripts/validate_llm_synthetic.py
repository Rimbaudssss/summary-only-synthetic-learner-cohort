from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from summit_la.generation.external import (  # noqa: E402
    LEGACY_API_ARTIFACT_SEEDS,
    LLM_PROVIDERS,
    llm_file_path,
    validation_record,
)
from summit_la.summary.card import SummaryCard  # noqa: E402


CARD_PHASES = {
    "uci_both_early": "uci_summary_grid",
    "oulad_week8": "oulad_summary_grid",
    "mooc_harvardx_day28_50k": "mooc_summary_grid",
}
REPLICATE_SEEDS = (0, 1, 2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the canonical 27 LLM Summary-Card cohorts."
    )
    parser.add_argument("--experiment_root", default="outputs/main")
    parser.add_argument("--llm_root", default="LLM/synthetic_data")
    parser.add_argument("--manifest", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_root = Path(args.experiment_root)
    llm_root = Path(args.llm_root)
    expected_paths: set[Path] = set()
    records: list[dict] = []

    for instance, phase in CARD_PHASES.items():
        for replicate_seed in REPLICATE_SEEDS:
            card_path = (
                experiment_root
                / phase
                / "cards"
                / f"{instance}_seed{replicate_seed}_S4.json"
            )
            card = SummaryCard.load(card_path)
            for provider in LLM_PROVIDERS:
                path = llm_file_path(
                    llm_root,
                    instance,
                    provider,
                    replicate_seed,
                )
                expected_paths.add(path.resolve())
                records.append(
                    validation_record(
                        path,
                        card,
                        provider,
                        replicate_seed,
                        api_artifact_seed=LEGACY_API_ARTIFACT_SEEDS.get(
                            replicate_seed
                        ),
                    )
                )

    observed_paths = {path.resolve() for path in llm_root.rglob("*.csv")}
    missing = sorted(expected_paths - observed_paths)
    extra = sorted(observed_paths - expected_paths)
    if missing or extra:
        raise RuntimeError(
            f"LLM file set mismatch: missing={missing}, extra={extra}"
        )
    if len(records) != 27:
        raise RuntimeError(f"expected 27 accepted LLM cohorts, found {len(records)}")

    payload = {
        "schema_version": 2,
        "replicate_seeds": list(REPLICATE_SEEDS),
        "statistical_unit": "learner_disjoint_replicate",
        "api_artifact_seed_role": "legacy_external_generation_provenance_only",
        "expected_files": 27,
        "accepted_files": len(records),
        "records": records,
    }
    if args.manifest:
        destination = Path(args.manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
