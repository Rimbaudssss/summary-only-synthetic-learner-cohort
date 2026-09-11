"""Two literature-based attacks on public summaries, not synthetic records.

Frequency LRT: Sankararaman et al., Nature Genetics 2009, supplementary M1
and the binary/haplotype model. Robust tracing: Dwork et al., FOCS 2015,
large-reference score (Figure 2 in the authors' full paper). Adaptations and
query coverage are explicit; their independence-based guarantees do not carry
over to dependent, mixed educational data.
"""

from __future__ import annotations

import numpy as np

from summit_la.evaluation.summary_attacks import ReleasedQueries


class FrequencyLikelihoodAttack:
    """Product Bernoulli likelihood ratio on actually published count cells.

    A count predicate is a binary attribute. No numeric distribution is invented
    from moments. Constant pool/reference probabilities are excluded, not epsilon
    imputed; missing suppressed cells never become zero-frequency predicates.
    """

    def __init__(self, card, reference):
        self.queries = ReleasedQueries(card)
        ref = self.queries.transform(reference)
        self.pool_probability = self.queries.observed / card.n
        self.reference_probability = ref.mean(axis=0)
        self.valid = np.array([q.kind == "count" for q in self.queries.queries])
        self.valid &= (self.pool_probability > 0) & (self.pool_probability < 1)
        self.valid &= (self.reference_probability > 0) & (
            self.reference_probability < 1
        )
        self.p = self.pool_probability[self.valid]
        self.r = self.reference_probability[self.valid]

    def score(self, candidates):
        x = self.queries.transform(candidates)[:, self.valid]
        scores = (
            x * np.log(self.p / self.r) + (1 - x) * np.log((1 - self.p) / (1 - self.r))
        ).sum(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite frequency LRT score")
        return scores, np.full(len(x), int(self.valid.sum()), dtype=int)


def public_query_bounds(queries):
    """Bound query contributions using public extrema, including inactive zero.

    For sums/squared sums the extrema are those of the corresponding published
    numeric group. The affine transform therefore reproduces its training mean
    exactly. Reference/candidate contributions outside these public ranges are
    clipped, a mixed-table adaptation rather than a claim of the FOCS theorem.
    """
    lower, upper = [], []
    for query in queries.queries:
        if query.kind in {"count", "observed"}:
            lo, hi = 0.0, 1.0
        else:
            row = queries.card.numeric_moments[int(query.name.split(":")[1])]
            a, b = float(row["min"]), float(row["max"])
            if query.kind == "sum":
                lo, hi = min(0.0, a), max(0.0, b)
            else:
                lo, hi = 0.0, max(a * a, b * b)
        lower.append(lo)
        upper.append(hi)
    return np.asarray(lower), np.asarray(upper)


class RobustTracingAttack:
    """Large-reference clipped inner-product score, with fixed reference rule.

    Split one auxiliary learner off for z; use only other reference learners
    for w. eta=2/sqrt(m) instantiates the paper's m~1/alpha**2 scaling with
    eta=2*alpha. We report empirical ROC, NOT the paper's theoretical threshold.
    """

    def __init__(self, card, reference, group_col, seed):
        if group_col not in reference:
            raise ValueError("Reference learner groups are required")
        self.queries = ReleasedQueries(card)
        lo, hi = public_query_bounds(self.queries)
        raw = self.queries.transform(reference)
        mean, var = raw.mean(axis=0), raw.var(axis=0)
        self.valid = (hi > lo) & (var > 1e-12 * np.maximum(1.0, mean**2))
        self.lo, self.span = lo[self.valid], (hi - lo)[self.valid]
        self.q = (
            2 * ((self.queries.observed[self.valid] / card.n - self.lo) / self.span) - 1
        )
        if np.any(np.abs(self.q) > 1 + 1e-8):
            raise ValueError("Released means violate their public bounds")
        self.q = np.clip(self.q, -1, 1)
        rng = np.random.default_rng(seed)
        ids = reference[group_col].astype(str).to_numpy()
        groups = np.unique(ids)
        if len(groups) < 3:
            raise ValueError("At least three independent reference learners required")
        z_group = rng.choice(groups)
        z_index = int(rng.choice(np.flatnonzero(ids == z_group)))
        w_mask = ids != z_group
        transformed = self._encode(raw)
        self.z = transformed[z_index]
        self.w = transformed[w_mask].mean(axis=0)
        self.n_center_rows = int(w_mask.sum())
        self.n_center_groups = len(groups) - 1
        self.z_group = str(z_group)
        self.eta = min(2.0, 2.0 / np.sqrt(self.n_center_rows))
        self.direction = np.clip(self.q - self.w, -self.eta, self.eta)

    def _encode(self, matrix):
        return 2 * np.clip((matrix[:, self.valid] - self.lo) / self.span, 0, 1) - 1

    def score(self, candidates):
        x = self._encode(self.queries.transform(candidates))
        scores = ((x - self.z) * self.direction).sum(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite robust tracing score")
        return scores, np.full(len(x), int(self.valid.sum()), dtype=int)
