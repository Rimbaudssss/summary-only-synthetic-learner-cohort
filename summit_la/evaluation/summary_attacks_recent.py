"""2024 summary-attack adaptations with explicitly different threat models.

ZK: Guan et al., PoPETs 2024(4), aggregate-derived synthetic reference and
paired IN/OUT shadow aggregates, L1-logistic membership classification.
Recon: Annamalai et al., USENIX Security 2024, bounded L1 linear reconstruction
of secret attributes from aggregate answers and the full nonsecret design X.
Neither class reads benchmark synthetic artifacts, generator weights, or true y.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import warnings

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from summit_la.evaluation.summary_attacks import ReleasedQueries
from summit_la.generation.baselines import ConditionalMomentGenerator

ZK_REFERENCE_SIZE = 5000
ZK_TRAIN_PAIRS = 200  # 400 labeled aggregates, as in the source study.
ZK_VALIDATION_PER_CLASS = 50
RECON_TARGETS = 16  # paired secret=0/1 worlds, fixed before evaluation.


class ZeroKnowledgeAggregateAttack:
    """Card-only attacker; mixed-table sampler replaces geographic trajectories.

    The public IPF/moment sampler builds a fresh, attack-local 5,000-row
    reference. Shadow worlds retain public N using bootstrap sampling, necessary
    when N exceeds the synthetic-reference size. Numeric query coordinates are
    standardized using OUT shadow worlds only. No real reference is accepted.
    """

    def __init__(self, card, seed, workers=1):
        self.queries = ReleasedQueries(card)
        self.card, self.seed, self.workers = card, int(seed), workers
        self.synthetic = ConditionalMomentGenerator(card, seed=self.seed).generate(
            ZK_REFERENCE_SIZE
        )
        ref = self.queries.transform(self.synthetic)
        self.ref = ref
        rng = np.random.default_rng(self.seed)
        weights = rng.multinomial(
            card.n - 1, np.full(len(ref), 1 / len(ref)), size=ZK_TRAIN_PAIRS
        )
        self.base = weights @ ref
        self.out = self.base + ref[rng.integers(len(ref), size=ZK_TRAIN_PAIRS)]
        # Independent IN/OUT validation worlds, never actual membership labels.
        vi = rng.multinomial(
            card.n - 1, np.full(len(ref), 1 / len(ref)), size=ZK_VALIDATION_PER_CLASS
        )
        vo = rng.multinomial(
            card.n, np.full(len(ref), 1 / len(ref)), size=ZK_VALIDATION_PER_CLASS
        )
        self.val_base, self.val_out = vi @ ref, vo @ ref
        self.out_release = self._release(self.out)
        center, scale = self.out_release.mean(0), self.out_release.std(0)
        self.valid = scale > 1e-10 * np.maximum(1.0, np.abs(center))
        self.center, self.scale = center[self.valid], scale[self.valid]
        self.out_encoded = self._encode(self.out_release)
        self.observed = self._encode(self._release(self.queries.observed[None]))

    def _release(self, totals):
        """Encode absent shadow queries with a separate availability indicator.

        This is NOT filling unreported true counts with zero: original missing
        cells are absent from the query list. Reapply the public suppression
        rule to each shadow answer; numeric groups use their observed counts.
        """
        values = np.asarray(totals, float).copy()
        available = np.ones_like(values, dtype=bool)
        numeric_support = {}
        for j, query in enumerate(self.queries.queries):
            if query.kind == "observed":
                numeric_support[query.name.split(":")[1]] = values[:, j]
        threshold = int(self.card.policy.get("min_cell", 10))
        for j, query in enumerate(self.queries.queries):
            if query.kind == "count" and self.card.policy.get(
                "suppress_small_cells", True
            ):
                available[:, j] = values[:, j] >= threshold - 1e-8
            elif query.kind != "count":
                available[:, j] = (
                    numeric_support[query.name.split(":")[1]] >= threshold - 1e-8
                )
        return np.column_stack(
            [np.where(available, values, 0.0), available.astype(float)]
        )

    def _encode(self, values):
        return (values[:, self.valid] - self.center) / self.scale

    def score(self, candidates):
        target = self.queries.transform(candidates)
        labels = np.r_[np.zeros(ZK_TRAIN_PAIRS, int), np.ones(ZK_TRAIN_PAIRS, int)]
        val_labels = np.r_[
            np.zeros(ZK_VALIDATION_PER_CLASS, int),
            np.ones(ZK_VALIDATION_PER_CLASS, int),
        ]

        def fit_one(x):
            if not self.valid.any():
                return 0.5, 0, 0.5, np.zeros(0), 0.0
            inside = self._encode(self._release(self.base + x))
            design = np.vstack([self.out_encoded, inside])
            model = LogisticRegression(
                l1_ratio=1.0,
                solver="liblinear",
                C=1.0,
                tol=1e-4,
                max_iter=2000,
                random_state=self.seed,
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=ConvergenceWarning)
                model.fit(design, labels)
            score = model.predict_proba(self.observed)[0, 1]
            validation = np.vstack(
                [
                    self._encode(self._release(self.val_out)),
                    self._encode(self._release(self.val_base + x)),
                ]
            )
            validation_accuracy = (model.predict(validation) == val_labels).mean()
            return (
                score,
                int(np.count_nonzero(model.coef_)),
                validation_accuracy,
                model.coef_[0],
                model.intercept_[0],
            )

        with threadpool_limits(limits=1):
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                fitted = list(executor.map(fit_one, target))
        self.validation_accuracy = np.array([item[2] for item in fitted])
        self.coefficients = np.array([item[3] for item in fitted])
        self.intercepts = np.array([item[4] for item in fitted])
        return np.array([item[0] for item in fitted]), np.array(
            [item[1] for item in fitted]
        )


class LinearSummaryReconstruction:
    """Bounded L1 reconstruction. Input must omit the entire secret column.

    Released target-conditioned counts/moments become linear equations in t.
    Numeric sums/squared sums are an explicit extension of the source's count
    queries. No unavailable intersection or suppressed count is constructed.
    """

    def __init__(self, card, nonsecret):
        if card.target_col in nonsecret:
            raise ValueError("Secret outcomes must not enter reconstruction inputs")
        if len(nonsecret) != card.n:
            raise ValueError("Strong auxiliary-X model requires all cohort rows")
        self.queries = ReleasedQueries(card)
        zero, one = nonsecret.copy(), nonsecret.copy()
        zero[card.target_col], one[card.target_col] = 0, 1
        f0, f1 = self.queries.transform(zero), self.queries.transform(one)
        coefficient = (f1 - f0).T
        self.used = np.any(coefficient != 0, axis=1)
        coefficient = coefficient[self.used]
        rhs = self.queries.observed[self.used] - f0[:, self.used].sum(0)
        # Public-query unit normalization improves numerical conditioning.
        # Keep a one-row contribution numerically visible. Dividing all
        # constraints by N is algebraically equivalent but can hide individual
        # contributions below the LP solver's absolute feasibility tolerance.
        scale = np.maximum(1.0, np.max(np.abs(coefficient), axis=1))
        self.a = sparse.csr_matrix(coefficient / scale[:, None])
        self.b = rhs / scale
        self.n = card.n

    def solve(self):
        q = len(self.b)
        if q == 0:
            return np.full(self.n, 0.5), {
                "objective": 0.0,
                "max_residual": 0.0,
                "n_queries": 0,
            }
        identity = sparse.eye(q, format="csr")
        equality = sparse.hstack([self.a, -identity, identity], format="csc")
        result = linprog(
            np.r_[np.zeros(self.n), np.ones(2 * q)],
            A_eq=equality,
            b_eq=self.b,
            bounds=[(0.0, 1.0)] * self.n + [(0.0, None)] * (2 * q),
            method="highs",
            options={
                "time_limit": 120.0,
                "dual_feasibility_tolerance": 1e-9,
                "primal_feasibility_tolerance": 1e-9,
            },
        )
        if not result.success:
            raise RuntimeError(f"Reconstruction LP failed: {result.message}")
        secret = np.clip(result.x[: self.n], 0, 1)
        residual = float(np.max(np.abs(self.a @ secret - self.b)))
        if residual > 1e-6:
            raise RuntimeError(f"Inaccurate noiseless query reconstruction: {residual}")
        return secret, {
            "objective": float(result.fun),
            "max_residual": residual,
            "n_queries": q,
        }
