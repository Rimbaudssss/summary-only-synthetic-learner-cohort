"""Replay direct Card scores and independently check Gaussian densities/ROC."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import norm, bernoulli
from sklearn.metrics import roc_auc_score, roc_curve

from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools
from scripts.run_summary_attacks import make_attack, score_path
from summit_la.summary.card import SummaryCard
from summit_la.visualization.summary_attacks import load_summary_attacks


def main():
    results = load_summary_attacks(ROOT)  # Full coverage and immutable hashes.
    for (instance, seed), group in results.groupby(["dataset_instance", "seed"]):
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
        reference = holdout[
            holdout[spec.split_group_col]
            .astype(str)
            .isin(pools.reference[spec.split_group_col].astype(str))
        ]
        candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
        labels = np.r_[
            np.ones(len(pools.members), int), np.zeros(len(pools.controls), int)
        ]
        for row in group.itertuples():
            key = f"{instance}_seed{seed}_{row.summary_level}"
            card = SummaryCard.load(
                ROOT
                / f"outputs/main/{row.dataset_family.lower()}_summary_grid/cards/{key}.json"
            )
            path = score_path(key, row.attack)
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row.score_sha256
            with np.load(path) as saved:
                scores = saved["scores"].copy()
                np.testing.assert_array_equal(labels, saved["labels"])
            attack = make_attack(row.attack, card, reference, spec, int(seed))
            replay, _ = attack.score(candidates)
            np.testing.assert_allclose(replay, scores, rtol=1e-12, atol=1e-12)
            if row.attack == "aggregate_gaussian_lr":
                # Separate scipy.stats implementation, not optimized formula.
                x = attack.queries.transform(candidates)[:, attack.valid]
                om, ov = card.n * attack.mean, card.n * attack.variance
                im, iv = (card.n - 1) * attack.mean + x, (card.n - 1) * attack.variance
                observed = attack.observed
                out_cdf = norm.cdf(observed, loc=om, scale=np.sqrt(ov))
                in_cdf = norm.cdf(observed, loc=im, scale=np.sqrt(iv))
                mask = ((out_cdf >= 0.1) & (out_cdf <= 0.9)) | (
                    (in_cdf >= 0.1) & (in_cdf <= 0.9)
                )
                llr = norm.logpdf(observed, loc=im, scale=np.sqrt(iv)) - norm.logpdf(
                    observed, loc=om, scale=np.sqrt(ov)
                )
                np.testing.assert_allclose(
                    np.where(mask, llr, 0).sum(1), scores, rtol=1e-7, atol=1e-10
                )
            elif row.attack == "frequency_lrt":
                x = attack.queries.transform(candidates)[:, attack.valid]
                expected = (
                    bernoulli.logpmf(x, attack.p) - bernoulli.logpmf(x, attack.r)
                ).sum(1)
                np.testing.assert_allclose(expected, scores, rtol=1e-10, atol=1e-10)
            elif row.attack == "robust_tracing":
                x = attack._encode(attack.queries.transform(candidates))
                w_ref = reference[
                    reference[spec.split_group_col].astype(str) != attack.z_group
                ]
                w = attack._encode(attack.queries.transform(w_ref)).mean(0)
                np.testing.assert_allclose(w, attack.w)
                q = attack._encode(attack.queries.transform(train)).mean(0)
                np.testing.assert_allclose(q, attack.q, atol=1e-8, rtol=1e-9)
                expected = (x - attack.z) @ np.minimum(
                    attack.eta, np.maximum(-attack.eta, attack.q - w)
                )
                np.testing.assert_allclose(expected, scores, rtol=1e-10, atol=1e-10)
            assert abs(roc_auc_score(labels, scores) - row.auroc) < 1e-12
            fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
            for limit, tag in ((0.01, "01"), (0.05, "05")):
                index = np.flatnonzero(fpr <= limit)[np.argmax(tpr[fpr <= limit])]
                assert abs(tpr[index] - getattr(row, f"tpr_at_fpr_{tag}")) < 1e-12
                assert abs(fpr[index] - getattr(row, f"achieved_fpr_{tag}")) < 1e-12
    print(
        "PASS: all 108 scores replayed; independent Gaussian/Bernoulli/tracing formulas and ROC agree; inputs unchanged."
    )


if __name__ == "__main__":
    main()
