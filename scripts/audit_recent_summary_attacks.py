"""Independent metrics, complete input audit, and prespecified score replays."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve
from threadpoolctl import threadpool_limits

from scripts.run_recent_summary_attacks import PRIVATE, reconstruction_design
from scripts.run_summary_attacks import sha
from summit_la.config import DisclosurePolicy
from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools
from summit_la.evaluation.summary_attacks import AggregateLikelihoodAttack
from summit_la.evaluation.summary_attacks_recent import (
    LinearSummaryReconstruction,
    ZeroKnowledgeAggregateAttack,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard, build_summary_card
from summit_la.visualization.summary_attacks import load_summary_attacks


def main():
    rows = load_summary_attacks(ROOT)
    counts = {
        "membership_scores": 0,
        "paired_secret_trials": 0,
        "replayed_shadow_models": 0,
        "replayed_lps": 0,
        "max_zk_refit_probability_difference": 0.0,
    }
    for (instance, seed), block in rows.groupby(["dataset_instance", "seed"]):
        data, spec = load_processed(
            ROOT / f"data/processed/{instance}.csv",
            ROOT / f"data/processed/{instance}.meta.json",
        )
        train, holdout = binary_group_train_test_split(
            data,
            target_col=spec.target_col,
            group_col=spec.split_group_col,
            seed=int(seed),
        )
        pools = make_pools(train, holdout, spec, int(seed))
        candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
        labels = np.r_[
            np.ones(len(pools.members), int), np.zeros(len(pools.controls), int)
        ]
        reference = holdout[
            holdout[spec.split_group_col]
            .astype(str)
            .isin(pools.reference[spec.split_group_col].astype(str))
        ]
        shuffled, targets = reconstruction_design(train, spec, int(seed))
        assert shuffled.iloc[targets][spec.split_group_col].nunique() == 16
        for row in block.itertuples():
            key = f"{instance}_seed{seed}_{row.summary_level}"
            card = SummaryCard.load(
                ROOT
                / f"outputs/main/{row.dataset_family.lower()}_summary_grid/cards/{key}.json"
            )
            if row.attack == "linear_reconstruction":
                path = PRIVATE / f"{key}_reconstruction/games.csv"
                assert sha(path) == row.games_sha256
                games = pd.read_csv(path)
                assert len(games) == 32 and set(games.secret_bit) == {0, 1}
                assert games.groupby("target_number").secret_bit.nunique().eq(2).all()
                assert games.max_residual.max() <= 1e-6
                np.testing.assert_array_equal(games.row_index, np.repeat(targets, 2))
                correct = (games.score.to_numpy() >= 0.5) == games.secret_bit.to_numpy()
                np.testing.assert_array_equal(correct, games.correct.astype(bool))
                assert abs(correct.mean() - row.primary_value) < 1e-12
                counts["paired_secret_trials"] += len(games)
                # Re-solve both worlds for target 0, chosen before seeing scores.
                target = int(targets[0])
                for bit in (0, 1):
                    challenge = shuffled.copy()
                    challenge.loc[target, spec.target_col] = bit
                    changed, _ = build_summary_card(
                        challenge,
                        spec,
                        row.summary_level,
                        DisclosurePolicy(**card.policy),
                    )
                    expected = games[
                        (games.target_number == 0) & (games.secret_bit == bit)
                    ].iloc[0]
                    assert changed.canonical_sha256() == expected.challenge_card_sha256
                    inferred, _ = LinearSummaryReconstruction(
                        changed, shuffled.drop(columns=spec.target_col)
                    ).solve()
                    assert abs(inferred[target] - expected.score) < 1e-7
                    counts["replayed_lps"] += 1
            else:
                suffix = "" if row.attack == "aggregate_gaussian_lr" else "_zk_mia"
                path = PRIVATE / f"{key}{suffix}.npz"
                assert sha(path) == row.score_sha256
                with np.load(path) as saved:
                    scores = saved["scores"].copy()
                    np.testing.assert_array_equal(saved["labels"], labels)
                    if row.attack == "zk_mia":
                        expected = expit(
                            saved["coefficients"] @ saved["observed"][0]
                            + saved["intercepts"]
                        )
                        np.testing.assert_allclose(
                            expected, scores, atol=1e-12, rtol=1e-12
                        )
                        # Refit one fixed candidate from each class; all scores
                        # above are independently checked from saved weights.
                        selected = [0, len(pools.members)]
                        attack = ZeroKnowledgeAggregateAttack(
                            card,
                            named_stream_seed(int(seed), f"summary_zk:{instance}"),
                            workers=1,
                        )
                        replay, _ = attack.score(candidates.iloc[selected])
                        # Published fits are sequential so candidate-local
                        # optimization cannot share a concurrent random stream.
                        difference = float(np.max(np.abs(replay - scores[selected])))
                        counts["max_zk_refit_probability_difference"] = max(
                            counts["max_zk_refit_probability_difference"], difference
                        )
                        np.testing.assert_allclose(
                            replay, scores[selected], atol=1e-10, rtol=1e-10
                        )
                        counts["replayed_shadow_models"] += 2
                        assert row.n_reference_rows == 0
                    else:
                        replay, _ = AggregateLikelihoodAttack(card, reference).score(
                            candidates
                        )
                        np.testing.assert_allclose(
                            replay, scores, atol=1e-12, rtol=1e-12
                        )
                assert abs(roc_auc_score(labels, scores) - row.primary_value) < 1e-12
                fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
                for limit, tag in ((0.01, "01"), (0.05, "05")):
                    pos = np.flatnonzero(fpr <= limit)[np.argmax(tpr[fpr <= limit])]
                    assert abs(tpr[pos] - getattr(row, f"tpr_at_fpr_{tag}")) < 1e-12
                    assert abs(fpr[pos] - getattr(row, f"achieved_fpr_{tag}")) < 1e-12
                counts["membership_scores"] += len(scores)
        print(f"Audited {instance} seed {seed}", flush=True)
    report = {
        "status": "passed",
        "n_comparisons": len(rows),
        **counts,
        "protocol_sha256": sha(ROOT / "outputs/main/summary_attacks/protocol.json"),
        "metrics_sha256": sha(ROOT / "outputs/main/summary_attacks/attack_metrics.csv"),
        "audit_implementation_sha256": sha(Path(__file__)),
    }
    (ROOT / "outputs/main/summary_attacks/independent_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"PASS: {counts}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
