"""Evaluate all 36 saved Cards directly, without loading synthetic cohorts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools, score_metrics
from summit_la.evaluation.summary_attacks import AggregateLikelihoodAttack, QUERY_FILTER
from summit_la.evaluation.summary_attacks_extended import (
    FrequencyLikelihoodAttack,
    RobustTracingAttack,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard

OUTPUT = ROOT / "outputs/main/summary_attacks"
PRIVATE = ROOT / ".venv/summary_attack_scores"
DATASETS = {
    "UCI": "uci_both_early",
    "OULAD": "oulad_week8",
    "MOOC": "mooc_harvardx_day28_50k",
}
LEVELS = ["S1", "S2", "S3", "S4"]
ATTACKS = ["aggregate_gaussian_lr", "frequency_lrt", "robust_tracing"]


def make_attack(name, card, reference, spec, seed):
    if name == "aggregate_gaussian_lr":
        return AggregateLikelihoodAttack(card, reference)
    if name == "frequency_lrt":
        return FrequencyLikelihoodAttack(card, reference)
    if name == "robust_tracing":
        return RobustTracingAttack(
            card,
            reference,
            spec.split_group_col,
            named_stream_seed(seed, f"summary_tracing:{spec.name}"),
        )
    raise ValueError(f"Unknown summary attack: {name}")


def score_path(key, attack):
    return PRIVATE / (
        f"{key}.npz" if attack == "aggregate_gaussian_lr" else f"{key}_{attack}.npz"
    )


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(frame, group):
    return hashlib.sha256(
        "\n".join(sorted(frame[group].astype(str).unique())).encode()
    ).hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    previous = None
    if (OUTPUT / "attack_metrics.csv").exists():
        existing = pd.read_csv(
            OUTPUT / "attack_metrics.csv", float_precision="round_trip"
        )
        previous = existing[existing.attack.eq("aggregate_gaussian_lr")].copy()
        if len(previous) != 36:
            raise ValueError(
                "Previous Gaussian results are incomplete; preserve/resolve them before rerun"
            )
    baseline = ROOT / "outputs/main/paper/supp_tables/raw_privacy_metrics.csv"
    frozen = {
        str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
        for path in [
            baseline,
            *[
                ROOT / f"outputs/main/{name}/attack_metrics.csv"
                for name in ("privacy_attacks", "domias_attacks", "whitebox_attacks")
            ],
        ]
    }
    protocol = {
        "attacks": ATTACKS,
        "sources": {
            "aggregate_gaussian_lr": "https://doi.org/10.1145/3427228.3427282",
            "frequency_lrt": "https://doi.org/10.1038/ng.436",
            "robust_tracing": "https://doi.org/10.1109/FOCS.2015.46",
        },
        "adaptations": {
            "aggregate_gaussian_lr": "ACSAC 2020 Section 4.4, exact additive bootstrap moments, fixed .1 filter; unchanged",
            "frequency_lrt": "Nature Genetics 2009 M1/binary model on public categorical count predicates; empirical reference probabilities; exclude constant pool/reference probabilities; numeric moments are not used",
            "robust_tracing": "FOCS 2015 large-reference clipped inner-product score; public numeric bounds map additive queries to [-1,1]; disjoint z learner and w reference groups; eta=2/sqrt(m_reference_rows); empirical ROC not theoretical thresholds",
        },
        "query_filter": QUERY_FILTER,
        "n_cards": 36,
        "n_comparisons": 108,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn")
        },
        "replicate_seeds": [0, 1, 2],
        "tiers": LEVELS,
        "score_direction": "higher_is_member; no_posthoc_inversion",
        "pool_rule": "Reuse DOMIAS learner pools, independent half-holdout reference; one candidate row per learner, cap 1000 per class; fit reference uses all rows of reference learners",
        "attacker_inputs": [
            "public_card",
            "known_candidate_modeled_record_including_outcome",
            "independent_auxiliary_reference",
        ],
        "excluded_inputs": [
            "synthetic_records",
            "generator_weights",
            "private_train_records",
            "evaluation_membership_labels",
            "suppressed_counts",
            "private_release_reports",
        ],
        "limitations": "Mixed-table adaptations, not original author code. Dependence, repeated learner rows and small references limit power. Frequency LRT uses categorical counts only; S2 and S3 are identical for this attack. Tracing uses extrema for normalization, not reconstruction. Empirical ROC points are descriptive, not theoretical privacy guarantees or calibrated deployment thresholds. Reference/cohort uncertainty excluded from target bootstrap.",
        "implementation_sha256": {
            name: sha(ROOT / name)
            for name in (
                "scripts/run_summary_attacks.py",
                "summit_la/evaluation/summary_attacks.py",
                "summit_la/evaluation/summary_attacks_extended.py",
                "summit_la/evaluation/domias.py",
                "summit_la/data/splitting.py",
                "summit_la/summary/card.py",
                "summit_la/randomness.py",
            )
        },
        "preserved_files": frozen,
    }
    write_json(OUTPUT / "protocol.json", protocol)
    original = pd.read_csv(baseline)
    rows, inputs, pool_audit = [], {}, []
    for family, instance in DATASETS.items():
        paths = [
            ROOT / f"data/processed/{instance}{suffix}"
            for suffix in (".csv", ".meta.json")
        ]
        inputs.update({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
        data, spec = load_processed(*paths)
        group = spec.split_group_col
        for seed in range(3):
            train, holdout = binary_group_train_test_split(
                data, target_col=spec.target_col, group_col=group, seed=seed
            )
            old = original[
                (original.dataset_family == family)
                & (original.seed == seed)
                & (original.method == "summit")
                & (original.summary_level == "S4")
            ].iloc[0]
            assert fingerprint(train, group) == old.train_group_fingerprint
            assert fingerprint(holdout, group) == old.test_group_fingerprint
            pools = make_pools(train, holdout, spec, seed)
            reference_ids = set(pools.reference[group].astype(str))
            reference = holdout[holdout[group].astype(str).isin(reference_ids)].copy()
            candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
            labels = np.r_[
                np.ones(len(pools.members), int), np.zeros(len(pools.controls), int)
            ]
            assert not (set(candidates[group].astype(str)) & reference_ids)
            assert not (set(train[group].astype(str)) & reference_ids)
            pool = dict(
                dataset_family=family,
                seed=seed,
                member_fingerprint=fingerprint(pools.members, group),
                nonmember_fingerprint=fingerprint(pools.controls, group),
                reference_fingerprint=fingerprint(reference, group),
                n_reference_learners=len(reference_ids),
                n_reference_rows=len(reference),
                n_members=len(pools.members),
                n_nonmembers=len(pools.controls),
                n_train=len(train),
            )
            pool_audit.append(pool)
            for level in LEVELS:
                tick = time.perf_counter()
                key = f"{instance}_seed{seed}_{level}"
                path = (
                    ROOT
                    / f"outputs/main/{family.lower()}_summary_grid/cards/{key}.json"
                )
                inputs[path.relative_to(ROOT).as_posix()] = sha(path)
                card = SummaryCard.load(path)
                assert card.n == len(train) and card.level == level
                # ONLY this constructor sees attacker inputs; train is used below
                # solely by an independent query-reconstruction correctness check.
                attack = make_attack(ATTACKS[0], card, reference, spec, seed)
                totals = attack.queries.transform(train).sum(axis=0)
                np.testing.assert_allclose(
                    totals, attack.queries.observed, rtol=1e-9, atol=1e-7
                )
                for name in ATTACKS:
                    tick = time.perf_counter()
                    attack = make_attack(name, card, reference, spec, seed)
                    if name == "robust_tracing":
                        encoded = attack._encode(attack.queries.transform(train))
                        np.testing.assert_allclose(
                            encoded.mean(axis=0), attack.q, rtol=1e-9, atol=1e-8
                        )
                    scores, used = attack.score(candidates)
                    metric = score_metrics(
                        labels,
                        scores,
                        named_stream_seed(seed, f"summary_lr:{instance}"),
                    )
                    dest = score_path(key, name)
                    np.savez_compressed(
                        dest, labels=labels, scores=scores, used_queries=used
                    )
                    with np.load(dest) as saved:
                        assert (
                            abs(
                                roc_auc_score(saved["labels"], saved["scores"])
                                - metric["auroc"]
                            )
                            < 1e-12
                        )
                    row = dict(
                        pool,
                        summary_level=level,
                        dataset_instance=instance,
                        attack=name,
                        **metric,
                        n_released_queries=len(attack.queries.queries),
                        n_reference_variable_queries=int(attack.valid.sum()),
                        n_used_queries_mean=float(used.mean()),
                        n_zero_evidence_candidates=int((used == 0).sum()),
                        query_totals_verified=True,
                        card_sha256=sha(path),
                        score_sha256=sha(dest),
                        elapsed_seconds=time.perf_counter() - tick,
                    )
                    if name == "robust_tracing":
                        row.update(
                            tracing_eta=attack.eta,
                            tracing_n_center_rows=attack.n_center_rows,
                            tracing_n_center_groups=attack.n_center_groups,
                        )
                    rows.append(row)
                    print(f"{key} {name}: AUC={metric['auroc']:.4f}", flush=True)
    metrics = pd.DataFrame(rows)
    assert (
        len(metrics) == 108
        and not metrics.duplicated(
            ["dataset_family", "seed", "summary_level", "attack"]
        ).any()
    )
    for path, expected in {**inputs, **frozen}.items():
        assert sha(ROOT / path) == expected, path
    if previous is not None:
        keys = ["dataset_family", "summary_level", "seed"]
        compare = [
            "auroc",
            "auroc_ci_low",
            "auroc_ci_high",
            "tpr_at_fpr_01",
            "tpr_at_fpr_05",
            "achieved_fpr_01",
            "achieved_fpr_05",
        ]
        now = metrics[metrics.attack.eq("aggregate_gaussian_lr")].sort_values(keys)
        old = previous.sort_values(keys)
        np.testing.assert_allclose(now[compare], old[compare], rtol=0, atol=1e-15)
    metrics.to_csv(OUTPUT / "attack_metrics.csv", index=False)
    summary = metrics.groupby(["dataset_family", "summary_level", "attack"])[
        ["auroc", "tpr_at_fpr_01", "tpr_at_fpr_05"]
    ].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(OUTPUT / "summary.csv")
    write_json(
        OUTPUT / "audit.json",
        dict(
            status="passed",
            n_cards=36,
            n_comparisons=108,
            previous_gaussian_values_preserved=previous is not None,
            n_pools=9,
            all_query_totals_reconstructed=True,
            no_reference_candidate_overlap=True,
            no_synthetic_data_used=True,
            original_splits_verified=True,
            inputs_sha256=inputs,
            preserved_files=frozen,
            pools=pool_audit,
            protocol_sha256=sha(OUTPUT / "protocol.json"),
            metrics_sha256=sha(OUTPUT / "attack_metrics.csv"),
        ),
    )
    print(
        "Completed 3 attacks x 36 Cards = 108 comparisons; original Gaussian values preserved.",
        flush=True,
    )


if __name__ == "__main__":
    main()
