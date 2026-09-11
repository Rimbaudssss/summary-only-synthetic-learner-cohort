"""Controlled, artifact-only privacy stress tests (no generator fitting).

All nearest-neighbor attacks use the project's missing-aware, train-scaled
Gower distance. Anonymeter 1.1.0 supplies the singling-out query generator,
not an anonymity certificate. Real duplicates are deliberately retained and
query-generation shortfalls are reported instead of counted as safe attacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

from summit_la.config import DatasetSpec
from summit_la.evaluation.privacy import (
    _encode_frames,
    _EncodedFrame,
    _learned_neighbor_mia_metrics,
    _nearest_gower,
    _neighbor_attack_features,
    _prepare_frame,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard

ATTACK_TARGET_CAP = 1000
SINGLING_QUERY_BUDGET = 500
SINGLING_MAX_ATTEMPTS = 10000
SINGLING_ARITIES = (3, 5, 7)


@dataclass
class AttackPools:
    train: pd.DataFrame
    control: pd.DataFrame
    train_population: pd.DataFrame
    control_population: pd.DataFrame


def attack_pools(
    train: pd.DataFrame,
    control: pd.DataFrame,
    spec: DatasetSpec,
    seed: int,
    target_cap: int = ATTACK_TARGET_CAP,
) -> AttackPools:
    """Equal-sized pools, one prespecified row per learner, shared by methods."""
    group = spec.split_group_col
    if not group or group not in train or group not in control:
        raise ValueError("Controlled attacks require explicit learner groups")
    if set(train[group].astype(str)) & set(control[group].astype(str)):
        raise ValueError("Attack member and control learners overlap")
    samples = []
    for name, frame in (("member", train), ("control", control)):
        rng = np.random.default_rng(
            named_stream_seed(seed, f"privacy:{spec.name}:{name}")
        )
        one = frame.iloc[rng.permutation(len(frame))].drop_duplicates(group)
        samples.append(one.iloc[rng.permutation(len(one))].reset_index(drop=True))
    n = min(map(len, samples))
    populations = [frame.iloc[:n].copy() for frame in samples]
    return AttackPools(
        populations[0].iloc[:target_cap].copy(),
        populations[1].iloc[:target_cap].copy(),
        *populations,
    )


def _wilson(success: np.ndarray) -> tuple[float, float]:
    n = len(success)
    if not n:
        return np.nan, np.nan
    p, z = float(np.mean(success)), float(norm.ppf(0.975))
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(center - half), float(center + half)


def controlled_rates(
    train_success: np.ndarray,
    control_success: np.ndarray,
    baseline_train: float,
    baseline_control: float,
) -> dict[str, Any]:
    a, b = np.asarray(train_success, bool), np.asarray(control_success, bool)
    if not len(a) or not len(b):
        raise ValueError("An empty attack is not a zero-risk observation")
    train_rate, control_rate = float(a.mean()), float(b.mean())
    lo_a, hi_a = _wilson(a)
    lo_b, hi_b = _wilson(b)
    return {
        "n_train_attacked": len(a),
        "n_control_attacked": len(b),
        "train_successes": int(a.sum()),
        "control_successes": int(b.sum()),
        "train_rate": train_rate,
        "control_rate": control_rate,
        "train_wilson_low": lo_a,
        "train_wilson_high": hi_a,
        "control_wilson_low": lo_b,
        "control_wilson_high": hi_b,
        "baseline_train_rate": float(baseline_train),
        "baseline_control_rate": float(baseline_control),
        "excess": train_rate - control_rate,
        "attack_exceeds_baseline": bool(train_rate > baseline_train),
    }


def _project(
    encoded: _EncodedFrame, spec: DatasetSpec, columns: list[str]
) -> _EncodedFrame:
    cat = [spec.target_col, *spec.categorical_cols]
    ci = [cat.index(c) for c in columns if c in cat]
    ni = [spec.numeric_cols.index(c) for c in columns if c in spec.numeric_cols]
    return _EncodedFrame(
        encoded.cat[:, ci], encoded.num[:, ni], encoded.num_missing[:, ni]
    )


def nearest_reference_indices(
    encoded: list[_EncodedFrame],
    ranges: np.ndarray,
    spec: DatasetSpec,
    columns: list[str],
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One neighbor, with a reproducible randomized reference order for ties."""
    # encoded = full institutional train, member targets, controls, synthetic.
    _, member, control, syn = [_project(frame, spec, columns) for frame in encoded]
    nr = ranges[[spec.numeric_cols.index(c) for c in columns if c in spec.numeric_cols]]
    permutation = np.random.default_rng(seed).permutation(syn.n_rows)
    shuffled = _EncodedFrame(
        syn.cat[permutation], syn.num[permutation], syn.num_missing[permutation]
    )
    answer = []
    for targets in (member, control):
        _, indices = _nearest_gower(
            targets,
            shuffled,
            nr,
            batch_size=128,
            top_k=1,
            return_indices=True,
        )
        answer.append(permutation[indices[:, 0]])
    return tuple(answer)


def empirical_roc_points(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Descriptive ROC operating points; no interpolation or posthoc inversion."""
    labels, scores = np.asarray(labels, int), np.asarray(scores, float)
    if not np.isfinite(scores).all() or set(labels) != {0, 1}:
        raise ValueError(
            "ROC evaluation requires finite scores and both membership classes"
        )
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    result = {"auroc": float(roc_auc_score(labels, scores))}
    for alpha in (0.01, 0.05):
        eligible = np.flatnonzero(fpr <= alpha)
        index = eligible[np.argmax(tpr[eligible])]
        tag = f"{round(alpha * 100):02d}"
        result[f"tpr_at_fpr_{tag}"] = float(tpr[index])
        result[f"achieved_fpr_{tag}"] = float(fpr[index])
    result["n_members"] = int((labels == 1).sum())
    result["n_nonmembers"] = int((labels == 0).sum())
    return result


def artifact_attacks(
    full_train: pd.DataFrame,
    pools: AttackPools,
    syn: pd.DataFrame,
    spec: DatasetSpec,
    card: SummaryCard,
    seed: int,
) -> list[dict[str, Any]]:
    """Outcome/attribute inference, two-view linkage, and sampled membership."""
    frames = [full_train, pools.train, pools.control, syn]
    prepared = [_prepare_frame(frame, spec) for frame in frames]
    encoded, ranges = _encode_frames(prepared, spec)
    _, train_p, control_p, syn_p = prepared
    all_columns = [spec.target_col, *spec.categorical_cols, *spec.numeric_cols]
    rows = []
    # The first protected attribute is fixed by each existing task contract.
    for attack, secret in (
        ("inference_outcome", spec.target_col),
        ("inference_protected", spec.protected_cols[0]),
    ):
        aux = [column for column in all_columns if column != secret]
        idx_a, idx_b = nearest_reference_indices(
            encoded,
            ranges,
            spec,
            aux,
            named_stream_seed(seed, f"privacy:{spec.name}:{attack}:ties"),
        )
        distribution = syn_p[secret].value_counts(normalize=True)
        majority = distribution.index[0]
        truth_a, truth_b = train_p[secret], control_p[secret]
        success_a = syn_p[secret].iloc[idx_a].to_numpy() == truth_a.to_numpy()
        success_b = syn_p[secret].iloc[idx_b].to_numpy() == truth_b.to_numpy()
        random_a = float(truth_a.map(distribution).fillna(0).mean())
        random_b = float(truth_b.map(distribution).fillna(0).mean())
        row = controlled_rates(success_a, success_b, random_a, random_b)
        row.update(
            attack=attack,
            secret=secret,
            auxiliary_columns=aux,
            majority_train_rate=float(truth_a.eq(majority).mean()),
            majority_control_rate=float(truth_b.eq(majority).mean()),
            train_missing_secret_rate=float(
                truth_a.isin(["__MISSING__", "nan"]).mean()
            ),
            control_missing_secret_rate=float(
                truth_b.isin(["__MISSING__", "nan"]).mean()
            ),
        )
        rows.append(row)

    # Fixed schema rule, never selected from observed attack performance.
    predictors = sorted([*spec.categorical_cols, *spec.numeric_cols])
    views = (predictors[::2], predictors[1::2])
    links = [
        nearest_reference_indices(
            encoded,
            ranges,
            spec,
            view,
            named_stream_seed(seed, f"privacy:{spec.name}:linkage:view{i}:ties"),
        )
        for i, view in enumerate(views)
    ]
    chance = 1 / len(syn)
    row = controlled_rates(
        links[0][0] == links[1][0], links[0][1] == links[1][1], chance, chance
    )
    row.update(attack="linkability", auxiliary_columns=views, n_neighbors=1)
    rows.append(row)

    features = [
        _neighbor_attack_features(e, encoded[-1], ranges, batch_size=128)
        for e in encoded[1:3]
    ]
    labels = np.r_[np.ones(len(train_p), int), np.zeros(len(control_p), int)]
    dcr_scores = -np.r_[features[0].syn_dcr_1, features[1].syn_dcr_1]
    rows.append(dict(attack="mia_dcr", **empirical_roc_points(labels, dcr_scores)))
    score_output: dict[str, Any] = {}
    _learned_neighbor_mia_metrics(
        train_p,
        control_p,
        *features,
        card=card,
        train_groups=pools.train[spec.split_group_col].to_numpy(),
        test_groups=pools.control[spec.split_group_col].to_numpy(),
        seed=named_stream_seed(seed, f"privacy:{spec.name}:membership:cv"),
        score_output=score_output,
    )
    if not score_output:
        raise RuntimeError(
            "Learned attack failed; refusing to report a zero or chance score"
        )
    rows.append(
        dict(
            attack="mia_learned_neighbor",
            **empirical_roc_points(
                score_output["labels"],
                score_output["scores"],
            ),
        )
    )
    return rows


def singling_out_attack(
    pools: AttackPools,
    syn: pd.DataFrame,
    spec: DatasetSpec,
    seed: int,
    query_budget: int = SINGLING_QUERY_BUDGET,
    max_attempts: int = SINGLING_MAX_ATTEMPTS,
) -> dict[str, Any]:
    """Anonymeter-generated multivariate queries with equal-pool controls.

    We use its query primitives, not Evaluator's real-row deduplication or
    size-correction fit. Headline rates condition on constructed queries;
    requested-budget yields and achieved query coverage are also retained.
    """
    import polars as pl
    from anonymeter.evaluators.singling_out_evaluator import (
        _convert_polars_dtype,
        _evaluate_queries,
        _generate_singling_out_queries,
        _random_query,
    )

    def frame(data: pd.DataFrame) -> Any:
        return pl.from_pandas(_prepare_frame(data, spec), nan_to_null=True)

    original, control, synthetic = map(
        frame, (pools.train_population, pools.control_population, syn)
    )
    rng = np.random.default_rng(
        named_stream_seed(seed, f"privacy:{spec.name}:singling:queries")
    )
    baseline_rng = np.random.default_rng(
        named_stream_seed(seed, f"privacy:{spec.name}:singling:baseline")
    )
    # Unordered Polars.unique() can change a seeded baseline across runs.
    unique_values = {
        col: synthetic[col].unique(maintain_order=True).to_list()
        for col in synthetic.columns
    }
    column_types = {
        col: _convert_polars_dtype(synthetic[col].dtype) for col in synthetic.columns
    }

    def baseline_queries(n: int, arity: int) -> list:
        return [
            _random_query(
                unique_values=unique_values,
                cols=baseline_rng.choice(
                    synthetic.columns, size=arity, replace=False
                ).tolist(),
                column_types=column_types,
                rng=baseline_rng,
            )
            for _ in range(n)
        ]

    queries, baseline, by_arity = [], [], {}
    arities = sorted({min(arity, synthetic.width) for arity in SINGLING_ARITIES})
    for arity in arities:
        remaining = query_budget - len(queries)
        if remaining == 0:
            break
        generated = _generate_singling_out_queries(
            synthetic,
            mode="multivariate",
            n_attacks=remaining,
            n_cols=arity,
            max_attempts=max_attempts,
            rng=rng,
        )
        queries.extend(generated)
        by_arity[str(arity)] = len(generated)
        # Match the successful query-arity mix, without selecting on real outcomes.
        baseline.extend(baseline_queries(len(generated), arity))

    def evaluate(data: Any, query_list: list) -> np.ndarray:
        if not query_list:
            return np.zeros(0, bool)
        counts = np.asarray(_evaluate_queries(data, query_list), float)
        if not np.isfinite(counts).all():
            raise RuntimeError(
                "A singling-out query failed; refusing silent zero success"
            )
        return counts == 1

    a, b = evaluate(original, queries), evaluate(control, queries)
    if not baseline:
        baseline = baseline_queries(query_budget, arities[-1])
    baseline_a, baseline_b = evaluate(original, baseline), evaluate(control, baseline)
    if len(queries):
        out = controlled_rates(a, b, baseline_a.mean(), baseline_b.mean())
    else:
        out = {
            "n_train_attacked": 0,
            "n_control_attacked": 0,
            "train_successes": 0,
            "control_successes": 0,
            "train_rate": None,
            "control_rate": None,
            "excess": None,
            "baseline_train_rate": float(baseline_a.mean()),
            "baseline_control_rate": float(baseline_b.mean()),
            "attack_exceeds_baseline": False,
        }
    out.update(
        attack="singling_out",
        query_budget=query_budget,
        generated_queries=len(queries),
        query_coverage=len(queries) / query_budget,
        conditional_train_rate=float(a.mean()) if len(a) else None,
        conditional_control_rate=float(b.mean()) if len(b) else None,
        budget_train_yield=float(a.sum() / query_budget),
        budget_control_yield=float(b.sum() / query_budget),
        n_population_train=original.height,
        n_population_control=control.height,
        query_arities=arities,
        queries_by_arity=by_arity,
        status="ok" if len(queries) == query_budget else "query_budget_shortfall",
    )
    return out
