"""Evaluate two 2024 attacks and consolidate them with the unchanged Gaussian LR.

No primary Cards or benchmark synthetic artifacts are modified. The older
frequency/tracing exploration is not a publication comparator in this bundle.
"""

from __future__ import annotations

import argparse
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
from threadpoolctl import threadpool_limits

from scripts.run_summary_attacks import DATASETS, LEVELS, fingerprint, sha, write_json
from summit_la.config import DisclosurePolicy
from summit_la.data.loaders import load_processed
from summit_la.data.splitting import binary_group_train_test_split
from summit_la.evaluation.domias import make_pools, score_metrics
from summit_la.evaluation.summary_attacks import (
    AggregateLikelihoodAttack,
    ReleasedQueries,
)
from summit_la.evaluation.summary_attacks_recent import (
    LinearSummaryReconstruction,
    ZeroKnowledgeAggregateAttack,
    RECON_TARGETS,
    ZK_REFERENCE_SIZE,
    ZK_TRAIN_PAIRS,
    ZK_VALIDATION_PER_CLASS,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard, build_summary_card

OUTPUT = ROOT / "outputs/main/summary_attacks"
PRIVATE = ROOT / ".venv/summary_attack_scores"
ATTACKS = ["aggregate_gaussian_lr", "zk_mia", "linear_reconstruction"]


def reconstruction_design(train, spec, seed):
    rng = np.random.default_rng(named_stream_seed(seed, f"summary_recon:{spec.name}"))
    shuffled = train.iloc[rng.permutation(len(train))].reset_index(drop=True)
    fields = [*spec.categorical_cols, *spec.numeric_cols]
    unique = ~shuffled.duplicated(fields, keep=False)
    eligible = shuffled[unique].drop_duplicates(spec.split_group_col).index.to_numpy()
    if len(eligible) < RECON_TARGETS:
        raise ValueError("Insufficient unique learner-distinct reconstruction targets")
    return shuffled, rng.choice(eligible, RECON_TARGETS, replace=False)


def reconstruct_games(train, spec, seed, level, policy, private_dir):
    shuffled, targets = reconstruction_design(train, spec, seed)
    nonsecret = shuffled.drop(columns=spec.target_col)
    rows = []
    private_dir.mkdir(parents=True, exist_ok=True)
    for number, target in enumerate(targets):
        for bit in (0, 1):
            # Challenger alone sees y. Attacker gets one counterfactual Card
            # and X, never original outcomes or the original comparison Card.
            game = shuffled.copy()
            game.loc[target, spec.target_col] = bit
            card, _ = build_summary_card(game, spec, level, policy)
            queries = ReleasedQueries(card)
            np.testing.assert_allclose(
                queries.transform(game).sum(0), queries.observed, rtol=1e-9, atol=1e-7
            )
            guess, details = LinearSummaryReconstruction(card, nonsecret).solve()
            rows.append(
                dict(
                    target_number=number,
                    row_index=int(target),
                    secret_bit=bit,
                    score=float(guess[target]),
                    correct=float((guess[target] >= 0.5) == bit),
                    challenge_card_sha256=card.canonical_sha256(),
                    **details,
                )
            )
        print(
            f"  reconstruction {level}: paired targets {number + 1}/{len(targets)}",
            flush=True,
        )
    games = pd.DataFrame(rows)
    games.to_csv(private_dir / "games.csv", index=False)
    paired = games.groupby("target_number").correct.mean().to_numpy()
    rng = np.random.default_rng(
        named_stream_seed(seed, f"summary_recon_ci:{spec.name}")
    )
    boot = rng.choice(paired, size=(500, len(paired)), replace=True).mean(1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return dict(
        primary_metric="paired_secret_accuracy",
        primary_value=float(paired.mean()),
        accuracy=float(paired.mean()),
        accuracy_ci_low=float(low),
        accuracy_ci_high=float(high),
        population_only_baseline=0.5,
        n_targets=len(targets),
        n_trials=len(games),
        n_used_queries_mean=float(games.n_queries.mean()),
        max_lp_residual=float(games.max_residual.max()),
        solver_success_count=len(games),
        query_totals_verified=True,
        games_sha256=sha(private_dir / "games.csv"),
        target_design_sha256=hashlib.sha256(targets.tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", choices=ATTACKS)
    args = parser.parse_args()
    checkpoints = OUTPUT / "cohorts"
    checkpoints.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(OUTPUT / "attack_metrics.csv", float_precision="round_trip")
    previous = previous[previous.attack.eq(ATTACKS[0])].copy()
    if len(previous) != 36:
        raise ValueError("Original Gaussian results must be complete and preserved")
    raw_path = ROOT / "outputs/main/paper/supp_tables/raw_privacy_metrics.csv"
    raw = pd.read_csv(raw_path)
    frozen = {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in [
            raw_path,
            *[
                ROOT / f"outputs/main/{name}/attack_metrics.csv"
                for name in ("privacy_attacks", "domias_attacks", "whitebox_attacks")
            ],
        ]
    }
    implementation = {
        name: sha(ROOT / name)
        for name in (
            "scripts/run_recent_summary_attacks.py",
            "scripts/run_summary_attacks.py",
            "summit_la/evaluation/summary_attacks.py",
            "summit_la/evaluation/summary_attacks_recent.py",
            "summit_la/summary/card.py",
            "summit_la/summary/disclosure.py",
            "summit_la/generation/baselines.py",
            "summit_la/generation/numeric.py",
            "summit_la/generation/ipf.py",
            "summit_la/evaluation/domias.py",
            "summit_la/data/splitting.py",
            "summit_la/randomness.py",
        )
    }
    protocol = dict(
        attacks=ATTACKS,
        n_cards=36,
        n_comparisons=108,
        sources={
            ATTACKS[0]: "https://doi.org/10.1145/3427228.3427282",
            ATTACKS[1]: "https://doi.org/10.56553/popets-2024-0108",
            ATTACKS[
                2
            ]: "https://www.usenix.org/conference/usenixsecurity24/presentation/annamalai-linear",
        },
        implementation_sha256=implementation,
        preserved_files=frozen,
        packages={
            name: importlib.metadata.version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn")
        },
        seeds=[0, 1, 2],
        tiers=LEVELS,
        gaussian="Unchanged ACSAC 2020 LR and real auxiliary reference; original 36 values retained",
        zk=dict(
            reference_size=ZK_REFERENCE_SIZE,
            training_pairs=ZK_TRAIN_PAIRS,
            validation_per_class=ZK_VALIDATION_PER_CLASS,
            classifier="L1 logistic C=1 liblinear tol1e-4 max_iter2000",
            adaptation="fresh Card-only conditional IPF/moment reference replaces geographical trace synthesis; N-row bootstrap; OUT-shadow scaling; reapply suppression in fixed released-query namespace; validation is diagnostic, no final-label tuning",
            knowledge="Card and known candidate only; zero real auxiliary rows",
        ),
        reconstruction=dict(
            targets_per_seed=RECON_TARGETS,
            paired_bits=[0, 1],
            metric="paired secret accuracy at fixed .5 threshold, not MIA AUROC",
            knowledge="all cohort nonsecret rows X; known membership; no secret column",
            adaptation="direct released counts instead of synthetic-estimated counts, plus numeric conditioned sums/squared sums; bounded L1 LP; fresh temporary counterfactual release per bit",
            population_only_control="same guess across the two bit worlds has exactly .5 accuracy",
        ),
        no_primary_artifacts_modified=True,
        no_benchmark_synthetic_data_used=True,
    )
    signature = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    write_json(OUTPUT / "protocol.json", protocol)
    rows, inputs, pools_audit = [], {}, []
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
            old = raw[
                (raw.dataset_family == family)
                & (raw.seed == seed)
                & (raw.method == "summit")
                & (raw.summary_level == "S4")
            ].iloc[0]
            assert fingerprint(train, group) == old.train_group_fingerprint
            assert fingerprint(holdout, group) == old.test_group_fingerprint
            pools = make_pools(train, holdout, spec, seed)
            ids = set(pools.reference[group].astype(str))
            reference = holdout[holdout[group].astype(str).isin(ids)]
            candidates = pd.concat([pools.members, pools.controls], ignore_index=True)
            labels = np.r_[
                np.ones(len(pools.members), int), np.zeros(len(pools.controls), int)
            ]
            assert not (set(candidates[group].astype(str)) & ids)
            pool = dict(
                dataset_family=family,
                dataset_instance=instance,
                seed=seed,
                member_fingerprint=fingerprint(pools.members, group),
                nonmember_fingerprint=fingerprint(pools.controls, group),
                reference_fingerprint=fingerprint(reference, group),
                n_members=len(pools.members),
                n_nonmembers=len(pools.controls),
                n_reference_learners=len(ids),
                n_reference_rows=len(reference),
                n_train=len(train),
            )
            pools_audit.append(pool)
            for tier in LEVELS:
                key = f"{instance}_seed{seed}_{tier}"
                path = (
                    ROOT
                    / f"outputs/main/{family.lower()}_summary_grid/cards/{key}.json"
                )
                inputs[path.relative_to(ROOT).as_posix()] = sha(path)
                card = SummaryCard.load(path)
                queries = ReleasedQueries(card)
                np.testing.assert_allclose(
                    queries.transform(train).sum(0),
                    queries.observed,
                    rtol=1e-9,
                    atol=1e-7,
                )
                for name in ATTACKS:
                    if args.only and name != args.only:
                        continue
                    checkpoint = checkpoints / f"{key}_{name}.json"
                    identity = dict(
                        protocol=signature, card=sha(path), data=sha(paths[0])
                    )
                    if args.resume and checkpoint.exists():
                        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
                        if saved["identity"] != identity:
                            raise ValueError(f"Stale checkpoint: {checkpoint}")
                        row = saved["row"]
                    else:
                        tick = time.perf_counter()
                        row = dict(
                            pool,
                            summary_level=tier,
                            attack=name,
                            card_sha256=sha(path),
                            query_totals_verified=True,
                        )
                        if name == ATTACKS[0]:
                            scores, _ = AggregateLikelihoodAttack(
                                card, reference
                            ).score(candidates)
                            with np.load(PRIVATE / f"{key}.npz") as saved:
                                np.testing.assert_allclose(
                                    scores, saved["scores"], rtol=1e-12, atol=1e-12
                                )
                            prior = previous[
                                (previous.dataset_family == family)
                                & (previous.seed == seed)
                                & (previous.summary_level == tier)
                            ].iloc[0]
                            row.update(
                                {
                                    k: v
                                    for k, v in prior.to_dict().items()
                                    if pd.notna(v)
                                }
                            )
                            row.update(
                                primary_metric="membership_auroc",
                                primary_value=float(prior.auroc),
                            )
                        elif name == ATTACKS[1]:
                            attack = ZeroKnowledgeAggregateAttack(
                                card, named_stream_seed(seed, f"summary_zk:{instance}")
                            )
                            scores, used = attack.score(candidates)
                            result = score_metrics(
                                labels,
                                scores,
                                named_stream_seed(seed, f"summary_lr:{instance}"),
                            )
                            dest = PRIVATE / f"{key}_zk_mia.npz"
                            np.savez_compressed(
                                dest,
                                labels=labels,
                                scores=scores,
                                active_features=used,
                                coefficients=attack.coefficients,
                                intercepts=attack.intercepts,
                                observed=attack.observed,
                                validation_accuracy=attack.validation_accuracy,
                            )
                            row.update(
                                **result,
                                primary_metric="membership_auroc",
                                primary_value=result["auroc"],
                                n_reference_rows=0,
                                n_reference_learners=0,
                                n_attack_synthetic_reference=len(attack.synthetic),
                                n_used_queries_mean=float(used.mean()),
                                n_zero_evidence_candidates=int((used == 0).sum()),
                                shadow_validation_accuracy_mean=float(
                                    attack.validation_accuracy.mean()
                                ),
                                score_sha256=sha(dest),
                            )
                        else:
                            row.update(
                                reconstruct_games(
                                    train,
                                    spec,
                                    seed,
                                    tier,
                                    DisclosurePolicy(**card.policy),
                                    PRIVATE / f"{key}_reconstruction",
                                )
                            )
                            row.update(
                                n_members=0,
                                n_nonmembers=0,
                                n_reference_rows=0,
                                n_reference_learners=0,
                            )
                        row["elapsed_seconds"] = time.perf_counter() - tick
                        write_json(checkpoint, dict(identity=identity, row=row))
                    rows.append(row)
                    write_json(
                        OUTPUT / f"progress_{args.only or 'all'}.json",
                        dict(completed=len(rows), latest=f"{key}:{name}"),
                    )
                    print(
                        f"{key} {name}: {row['primary_metric']}={row['primary_value']:.4f}",
                        flush=True,
                    )
    if args.only:
        print("Checkpoints ready; run --resume without --only to consolidate.")
        return
    metrics = pd.DataFrame(rows)
    assert (
        len(metrics) == 108
        and not metrics.duplicated(
            ["dataset_family", "seed", "summary_level", "attack"]
        ).any()
    )
    for path, expected in {**inputs, **frozen}.items():
        assert sha(ROOT / path) == expected, path
    metrics.to_csv(OUTPUT / "attack_metrics.csv", index=False)
    summary = metrics.groupby(
        ["dataset_family", "summary_level", "attack", "primary_metric"]
    ).primary_value.agg(mean="mean", sd="std", n="count")
    summary.to_csv(OUTPUT / "summary.csv")
    write_json(
        OUTPUT / "audit.json",
        dict(
            status="passed",
            n_cards=36,
            n_comparisons=108,
            previous_gaussian_values_preserved=True,
            original_splits_verified=True,
            all_query_totals_reconstructed=True,
            no_reference_candidate_overlap=True,
            no_benchmark_synthetic_data_used=True,
            n_reconstruction_worlds=36 * RECON_TARGETS * 2,
            inputs_sha256=inputs,
            preserved_files=frozen,
            pools=pools_audit,
            protocol_sha256=sha(OUTPUT / "protocol.json"),
            metrics_sha256=sha(OUTPUT / "attack_metrics.csv"),
        ),
    )
    print("Consolidated 108 attack/tier/seed blocks.", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
