"""Read-only ZK feature-pruning diagnostic; does not change published scores."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.run_summary_attacks import DATASETS, LEVELS, sha, write_json
from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools
from summit_la.evaluation.summary_attacks_recent import ZeroKnowledgeAggregateAttack
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard


def main():
    folder = ROOT / "outputs/main/summary_attacks"
    original_metrics = sha(folder / "attack_metrics.csv")
    rows = []
    for family, instance in DATASETS.items():
        data, spec = load_processed(
            ROOT / f"data/processed/{instance}.csv",
            ROOT / f"data/processed/{instance}.meta.json",
        )
        for seed in range(3):
            train, holdout = binary_group_train_test_split(
                data, target_col=spec.target_col,
                group_col=spec.split_group_col, seed=seed,
            )
            pools = make_pools(train, holdout, spec, seed)
            candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
            for tier in LEVELS:
                key = f"{instance}_seed{seed}_{tier}"
                card = SummaryCard.load(
                    ROOT / f"outputs/main/{family.lower()}_summary_grid/cards/{key}.json"
                )
                attack = ZeroKnowledgeAggregateAttack(
                    card, named_stream_seed(seed, f"summary_zk:{instance}")
                )
                # One prespecified paired shadow is sufficient to witness a
                # candidate effect in a feature removed by the OUT-only gate.
                inside = attack._release(
                    attack.base[0][None, :] + attack.queries.transform(candidates)
                )
                out = attack.out_release[0]
                tolerance = 1e-8 * np.maximum(1.0, np.abs(out))
                pruned_effect = (np.abs(inside - out) > tolerance) & ~attack.valid
                row = dict(
                    dataset_family=family, seed=seed, summary_level=tier,
                    n_candidates=len(candidates),
                    n_removed_coordinates=int((~attack.valid).sum()),
                    n_removed_coordinates_with_effect=int(pruned_effect.any(0).sum()),
                    n_candidates_with_removed_effect=int(pruned_effect.any(1).sum()),
                )
                rows.append(row)
                print(row, flush=True)
    assert sha(folder / "attack_metrics.csv") == original_metrics
    pd.DataFrame(rows).to_csv(folder / "feature_pruning_review.csv", index=False)
    write_json(folder / "methodology_review.json", {
        "status": "issues_found",
        "exact_paper_replication": False,
        "arithmetic_replay": json.loads(
            (folder / "independent_audit.json").read_text(encoding="utf-8")
        )["status"],
        "published_metrics_unchanged": True,
        "metrics_sha256": original_metrics,
        "blocks_reviewed": len(rows),
        "blocks_with_pruned_candidate_effect": sum(
            r["n_candidates_with_removed_effect"] > 0 for r in rows
        ),
        "diagnostic_scope": "first prespecified shadow per block; not attack AUROC",
        "issues": [
            "ZK OUT-only variance filter can remove a candidate's IN/OUT signal",
            "ZK pooled cross-target AUROC differs from source mean per-target AUROC",
            "ZK validation is diagnostic-only, not source decision calibration",
            "Reconstruction uses sparse direct Card queries and 16 paired targets, not source benchmark",
        ],
    })


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
