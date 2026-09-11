"""DOMIAS Eq. (2), using the paper's Gaussian-KDE density-estimator variant.

Only released synthetic rows and a learner-disjoint auxiliary reference fit
the attack. Mixed tables use one-hot categories, reference-scaled numbers and
missingness indicators. A fixed covariance ridge handles discrete supports;
this is a documented mixed-table adaptation, not the BNAF experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from summit_la.config import DatasetSpec
from summit_la.evaluation.privacy import _prepare_frame
from summit_la.evaluation.privacy_attacks import empirical_roc_points
from summit_la.randomness import named_stream_seed

TARGET_CAP = 1000
REFERENCE_FRACTION = 0.5
COVARIANCE_RIDGE = 1e-3
BOOTSTRAPS = 500


@dataclass
class DomiasPools:
    members: pd.DataFrame
    controls: pd.DataFrame
    reference: pd.DataFrame


def make_pools(train, holdout, spec, seed, cap=TARGET_CAP):
    """Reserve half the holdout learners for reference, never for scoring."""
    group = spec.split_group_col
    if not group or set(train[group].astype(str)) & set(holdout[group].astype(str)):
        raise ValueError("DOMIAS requires learner-disjoint original cohorts")
    pools = []
    for label, frame in (("members", train), ("holdout", holdout)):
        rng = np.random.default_rng(
            named_stream_seed(seed, f"domias:{spec.name}:{label}")
        )
        one = frame.iloc[rng.permutation(len(frame))].drop_duplicates(group)
        pools.append(one.iloc[rng.permutation(len(one))].reset_index(drop=True))
    member, held = pools
    nref = int(len(held) * REFERENCE_FRACTION)
    reference, control = held.iloc[:nref].copy(), held.iloc[nref:].copy()
    n = min(cap, len(member), len(control))
    if nref < 10 or n < 10:
        raise ValueError("Insufficient independent reference/attack learners")
    result = DomiasPools(member.iloc[:n].copy(), control.iloc[:n].copy(), reference)
    sets = [
        set(f[group].astype(str))
        for f in (result.members, result.controls, result.reference)
    ]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("DOMIAS reference/member/control overlap")
    return result


class DensityEncoder:
    """Candidate-free fitting; nominal labels never become ordinal distances."""

    def fit(self, reference, synthetic, spec: DatasetSpec):
        self.spec = spec
        r, s = [_prepare_frame(f, spec) for f in (reference, synthetic)]
        self.levels = {}
        for col in [spec.target_col, *spec.categorical_cols]:
            self.levels[col] = sorted(set(r[col].astype(str)) | set(s[col].astype(str)))
        self.numeric = {}
        for col in spec.numeric_cols:
            values = pd.to_numeric(r[col], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            median = float(values.median()) if values.notna().any() else 0.0
            scale = float(values.std(ddof=0))
            self.numeric[col] = (
                median,
                scale if np.isfinite(scale) and scale > 1e-8 else 1.0,
            )
        return self

    def transform(self, frame):
        p = _prepare_frame(frame, self.spec)
        columns = []
        for col, levels in self.levels.items():
            values = p[col].astype(str).to_numpy()
            # Full one-hot preserves label permutation invariance. The common
            # singular direction is explicitly regularized, never silently dropped.
            columns.extend([(values == level).astype(float) for level in levels])
            columns.append((~np.isin(values, levels)).astype(float))
        for col, (median, scale) in self.numeric.items():
            x = pd.to_numeric(p[col], errors="coerce").to_numpy(float)
            missing = ~np.isfinite(x)
            columns.extend(
                [(np.where(missing, median, x) - median) / scale, missing.astype(float)]
            )
        result = np.column_stack(columns)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite DOMIAS encoding")
        return result


class GaussianKDE:
    """Scott-bandwidth, full-covariance Gaussian KDE, evaluated in log space.

    H = n**(-2/(d+4)) * (sample_covariance + ridge * I).
    No pdf epsilon, underflow clamping, candidate-dependent bandwidth or label
    selection. The CPU and GPU paths implement the same density exactly.
    """

    def __init__(self, values, ridge=COVARIANCE_RIDGE):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
            raise ValueError("KDE needs finite 2-D density-fit samples")
        self.n, self.d = x.shape
        self.bandwidth = self.n ** (-1.0 / (self.d + 4))
        covariance = np.atleast_2d(np.cov(x, rowvar=False, ddof=1))
        self.cholesky = np.linalg.cholesky(
            (covariance + ridge * np.eye(self.d)) * self.bandwidth**2
        )
        self.origin = x.mean(axis=0)
        self.centers = solve_triangular(
            self.cholesky, (x - self.origin).T, lower=True
        ).T.copy()
        self.normalizer = float(
            np.log(self.n)
            + self.d / 2 * np.log(2 * np.pi)
            + np.log(np.diag(self.cholesky)).sum()
        )

    def logpdf(self, query, device="cpu", batch=128):
        z = solve_triangular(
            self.cholesky, (np.asarray(query) - self.origin).T, lower=True
        ).T.copy()
        scores = []
        if str(device).startswith("cuda"):
            import torch

            centers = torch.as_tensor(self.centers, dtype=torch.float64, device=device)
            norm = centers.square().sum(1)
            with torch.no_grad():
                for start in range(0, len(z), batch):
                    q = torch.as_tensor(
                        z[start : start + batch], dtype=torch.float64, device=device
                    )
                    distance = (
                        q.square().sum(1)[:, None] + norm[None] - 2 * q @ centers.T
                    ).clamp_min(0)
                    scores.append(
                        (torch.logsumexp(-0.5 * distance, 1) - self.normalizer)
                        .cpu()
                        .numpy()
                    )
        else:
            norm = np.square(self.centers).sum(1)
            for start in range(0, len(z), batch):
                q = z[start : start + batch]
                distance = np.maximum(
                    np.square(q).sum(1)[:, None] + norm[None] - 2 * q @ self.centers.T,
                    0,
                )
                scores.append(logsumexp(-0.5 * distance, axis=1) - self.normalizer)
        result = np.concatenate(scores)
        if not np.isfinite(result).all():
            raise ValueError(
                "Non-finite log density; refusing fabricated chance scores"
            )
        return result


def auc_interval(labels, scores, seed, repetitions=BOOTSTRAPS):
    """Conditional, stratified target bootstrap; not a refit-level interval."""
    rng = np.random.default_rng(seed)
    a, b = scores[labels == 1], scores[labels == 0]
    target = np.r_[np.ones(len(a)), np.zeros(len(b))]
    values = [
        roc_auc_score(target, np.r_[rng.choice(a, len(a)), rng.choice(b, len(b))])
        for _ in range(repetitions)
    ]
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {"auroc_ci_low": float(lo), "auroc_ci_high": float(hi)}


def density_attack(reference, synthetic, candidates, spec, device="cpu"):
    """Labels and private generator-training rows are deliberately not inputs."""
    encoder = DensityEncoder().fit(reference, synthetic, spec)
    r, s, q = [encoder.transform(f) for f in (reference, synthetic, candidates)]
    # Remove only dimensions constant on BOTH fit sources. No candidate access.
    # Unseen nominal values retain the all-zero known-category representation.
    keep = np.ptp(np.concatenate([r, s]), axis=0) > 1e-12
    r, s, q = r[:, keep], s[:, keep], q[:, keep]
    if not r.shape[1]:
        raise ValueError("No variable modeled fields for density estimation")
    ref_density, syn_density = GaussianKDE(r), GaussianKDE(s)
    log_ref, log_syn = ref_density.logpdf(q, device), syn_density.logpdf(q, device)
    return (
        log_syn - log_ref,
        log_syn,
        log_ref,
        {
            "density_dimensions": r.shape[1],
            "n_reference": len(reference),
            "n_synthetic": len(synthetic),
            "reference_bandwidth": ref_density.bandwidth,
            "synthetic_bandwidth": syn_density.bandwidth,
            "covariance_ridge": COVARIANCE_RIDGE,
            "density_device": str(device),
        },
    )


def score_metrics(labels, scores, seed):
    return dict(
        empirical_roc_points(labels, scores), **auc_interval(labels, scores, seed)
    )
