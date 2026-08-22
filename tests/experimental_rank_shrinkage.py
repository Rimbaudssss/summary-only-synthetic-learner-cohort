"""Isolated S4+R shrinkage experiment helpers.

This module is deliberately tests-only.  It models an institution-side release
of quantized, support-gated Spearman matrices and a developer-side rank
reordering step that consumes only the S4 Summary Card plus that aggregate
sidecar.  It is not imported by production code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec


GLOBAL_GROUP = "__GLOBAL__"


def _group_key(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return f"str:{value}"
    if np.isfinite(numeric) and numeric.is_integer():
        return f"int:{int(numeric)}"
    return f"str:{value}"


def _stable_seed(*parts: Any) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _nearest_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Deterministic eigenvalue-clipped correlation projection."""

    corr = np.asarray(matrix, dtype=float)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues = np.maximum(eigenvalues, floor)
    projected = (eigenvectors * eigenvalues) @ eigenvectors.T
    scale = np.sqrt(np.maximum(np.diag(projected), floor))
    projected = projected / np.outer(scale, scale)
    projected = np.clip(0.5 * (projected + projected.T), -1.0, 1.0)
    np.fill_diagonal(projected, 1.0)
    return projected


def _spearman_to_gaussian(spearman: np.ndarray) -> np.ndarray:
    out = 2.0 * np.sin(np.pi * np.asarray(spearman, dtype=float) / 6.0)
    np.fill_diagonal(out, 1.0)
    return out


def _gaussian_to_spearman(gaussian: np.ndarray) -> np.ndarray:
    out = (6.0 / np.pi) * np.arcsin(
        np.clip(np.asarray(gaussian, dtype=float) / 2.0, -1.0, 1.0)
    )
    np.fill_diagonal(out, 1.0)
    return out


@dataclass(frozen=True)
class ReleasedRankBlock:
    """One aggregate matrix for one group and one predeclared feature block."""

    group_key: str
    block_name: str
    features: tuple[str, ...]
    released_spearman: np.ndarray
    selected_pairs: np.ndarray
    gaussian_before_projection: np.ndarray
    gaussian_correlation: np.ndarray
    eligible_pair_count: int
    selected_pair_count: int
    pre_psd_min_eigenvalue: float
    psd_frobenius_displacement: float
    psd_spearman_mae: float

    def public_payload(self) -> dict[str, Any]:
        """Return only aggregate release content; no learner rows or pair counts."""

        return {
            "group_key": self.group_key,
            "block_name": self.block_name,
            "features": list(self.features),
            "released_spearman": self.released_spearman.tolist(),
            "selected_pairs": self.selected_pairs.astype(int).tolist(),
            "gaussian_correlation": self.gaussian_correlation.tolist(),
        }


@dataclass(frozen=True)
class ReleasedRankSidecar:
    """Aggregate-only sidecar consumed by the tests-only S4+R generator."""

    release_mode: str
    pair_scope: str
    target_col: str
    numeric_cols: tuple[str, ...]
    preservation_cols: tuple[str, ...]
    min_pair_count: int
    quantization_decimals: int
    blocks: Mapping[str, tuple[ReleasedRankBlock, ...]]

    def public_payload(self) -> dict[str, Any]:
        return {
            "protocol": "tests-only-s4-plus-r-v1",
            "release_mode": self.release_mode,
            "pair_scope": self.pair_scope,
            "target_col": self.target_col,
            "numeric_cols": list(self.numeric_cols),
            "preservation_cols": list(self.preservation_cols),
            "min_pair_count": self.min_pair_count,
            "quantization_decimals": self.quantization_decimals,
            "blocks": {
                key: [block.public_payload() for block in value]
                for key, value in self.blocks.items()
            },
        }


def oulad_semantic_blocks(spec: DatasetSpec) -> dict[str, tuple[str, ...]]:
    """Predeclared OULAD blocks; selection does not inspect outcomes or test data."""

    engagement_prefixes = (
        "clicks_week",
        "active_days_week",
        "vle_events_week",
        "resource_diversity_week",
        "clicks_forumng_week",
        "clicks_homepage_week",
        "clicks_oucontent_week",
        "clicks_resource_week",
        "clicks_subpage_week",
        "clicks_url_week",
    )
    assessment_prefixes = (
        "submitted_count_week",
        "mean_score_week",
        "weighted_score_week",
        "avg_delay_week",
        "late_rate_week",
        "assessments_due_week",
        "missing_assessments_week",
    )
    engagement = tuple(
        col for col in spec.numeric_cols if col.startswith(engagement_prefixes)
    )
    assessment = tuple(
        col for col in spec.numeric_cols if col.startswith(assessment_prefixes)
    )
    if len(engagement) < 2 or len(assessment) < 2:
        raise ValueError("OULAD semantic blocks do not match this dataset schema")
    return {"engagement": engagement, "assessment": assessment}


def _feature_blocks(
    spec: DatasetSpec,
    pair_scope: str,
) -> dict[str, tuple[str, ...]]:
    if pair_scope == "all_supported":
        return {"all_numeric": tuple(spec.numeric_cols)}
    if pair_scope == "semantic_blocks":
        if not str(spec.name).startswith("oulad_"):
            raise ValueError("semantic_blocks is currently predeclared only for OULAD")
        return oulad_semantic_blocks(spec)
    raise ValueError("pair_scope must be all_supported or semantic_blocks")


def _release_one_block(
    frame: pd.DataFrame,
    *,
    group_key: str,
    block_name: str,
    features: Sequence[str],
    min_pair_count: int,
    quantization_decimals: int,
) -> ReleasedRankBlock:
    columns = tuple(features)
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    size = len(columns)
    spearman = np.eye(size, dtype=float)
    selected = np.eye(size, dtype=bool)
    eligible = size * (size - 1) // 2
    selected_count = 0
    observed_corr = values.corr(
        method="spearman", min_periods=min_pair_count
    ).to_numpy(dtype=float)
    support = values.notna().astype(np.int64).T.dot(
        values.notna().astype(np.int64)
    ).to_numpy(dtype=np.int64)
    for left in range(size):
        for right in range(left + 1, size):
            rho = observed_corr[left, right]
            keep = bool(
                support[left, right] >= min_pair_count
                and pd.notna(rho)
                and np.isfinite(float(rho))
            )
            selected[left, right] = selected[right, left] = keep
            if keep:
                value = float(np.round(float(rho), quantization_decimals))
                spearman[left, right] = spearman[right, left] = value
                selected_count += 1
            else:
                spearman[left, right] = spearman[right, left] = 0.0

    gaussian_before = _spearman_to_gaussian(spearman)
    pre_eigen = float(np.linalg.eigvalsh(gaussian_before).min())
    gaussian_after = _nearest_correlation(gaussian_before)
    projected_spearman = _gaussian_to_spearman(gaussian_after)
    triangle = np.triu_indices(size, k=1)
    selected_triangle = selected[triangle]
    if selected_triangle.any():
        psd_mae = float(
            np.mean(
                np.abs(
                    projected_spearman[triangle][selected_triangle]
                    - spearman[triangle][selected_triangle]
                )
            )
        )
    else:
        psd_mae = float("nan")
    return ReleasedRankBlock(
        group_key=group_key,
        block_name=block_name,
        features=columns,
        released_spearman=spearman,
        selected_pairs=selected,
        gaussian_before_projection=gaussian_before,
        gaussian_correlation=gaussian_after,
        eligible_pair_count=int(eligible),
        selected_pair_count=int(selected_count),
        pre_psd_min_eigenvalue=pre_eigen,
        psd_frobenius_displacement=float(
            np.linalg.norm(gaussian_after - gaussian_before, ord="fro")
        ),
        psd_spearman_mae=psd_mae,
    )


def release_rank_sidecar(
    training_frame: pd.DataFrame,
    spec: DatasetSpec,
    *,
    release_mode: str,
    pair_scope: str,
    min_pair_count: int = 30,
    quantization_decimals: int = 3,
) -> ReleasedRankSidecar:
    """Institution-side release of aggregate ranks without retaining raw rows."""

    if release_mode not in {"global", "target_conditioned"}:
        raise ValueError("release_mode must be global or target_conditioned")
    if min_pair_count < 2:
        raise ValueError("min_pair_count must be at least 2")
    required = set(spec.numeric_cols + [spec.target_col])
    missing = sorted(required.difference(training_frame.columns))
    if missing:
        raise ValueError(f"training frame is missing required columns: {missing}")

    definitions = _feature_blocks(spec, pair_scope)
    grouped_frames: list[tuple[str, pd.DataFrame]] = [
        (GLOBAL_GROUP, training_frame)
    ]
    if release_mode == "target_conditioned":
        grouped_frames.extend(
            (_group_key(value), group)
            for value, group in training_frame.groupby(
                spec.target_col, dropna=False, sort=True
            )
            if len(group) >= min_pair_count
        )

    released: dict[str, tuple[ReleasedRankBlock, ...]] = {}
    for key, group in grouped_frames:
        released[key] = tuple(
            _release_one_block(
                group,
                group_key=key,
                block_name=name,
                features=features,
                min_pair_count=min_pair_count,
                quantization_decimals=quantization_decimals,
            )
            for name, features in definitions.items()
        )

    preservation = tuple(
        dict.fromkeys(
            [
                col
                for col in spec.protected_cols
                if col in spec.categorical_cols
            ]
            + [spec.target_col]
        )
    )
    return ReleasedRankSidecar(
        release_mode=release_mode,
        pair_scope=pair_scope,
        target_col=spec.target_col,
        numeric_cols=tuple(spec.numeric_cols),
        preservation_cols=preservation,
        min_pair_count=int(min_pair_count),
        quantization_decimals=int(quantization_decimals),
        blocks=released,
    )


def _blocks_for_row(
    sidecar: ReleasedRankSidecar,
    frame: pd.DataFrame,
    positions: np.ndarray,
) -> tuple[ReleasedRankBlock, ...]:
    if sidecar.release_mode == "global":
        return sidecar.blocks[GLOBAL_GROUP]
    target_value = frame.iloc[int(positions[0])][sidecar.target_col]
    return sidecar.blocks.get(
        _group_key(target_value), sidecar.blocks[GLOBAL_GROUP]
    )


def inject_rank_sidecar(
    synthetic_frame: pd.DataFrame,
    sidecar: ReleasedRankSidecar,
    *,
    shrinkage_lambda: float,
    seed: int,
) -> pd.DataFrame:
    """Rank-reorder within S4-preserving strata using only aggregate matrices.

    ``lambda=0`` is an exact no-op control.  Positive lambda values blend each
    released Gaussian-copula matrix toward the identity before rank reordering.
    """

    lam = float(shrinkage_lambda)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("shrinkage_lambda must be in [0, 1]")
    required = set(sidecar.numeric_cols + sidecar.preservation_cols)
    missing = sorted(required.difference(synthetic_frame.columns))
    if missing:
        raise ValueError(f"synthetic frame is missing required columns: {missing}")
    if lam == 0.0:
        return synthetic_frame.copy()

    out = synthetic_frame.reset_index(drop=True).copy()
    strata = out.groupby(
        list(sidecar.preservation_cols), dropna=False, sort=True
    ).indices
    for stratum_key, raw_positions in strata.items():
        positions = np.asarray(raw_positions, dtype=int)
        if len(positions) < 2:
            continue
        for block in _blocks_for_row(sidecar, out, positions):
            size = len(block.features)
            covariance = (1.0 - lam) * np.eye(size) + lam * np.asarray(
                block.gaussian_correlation, dtype=float
            )
            covariance = _nearest_correlation(covariance)
            rng = np.random.default_rng(
                _stable_seed(seed, sidecar.release_mode, sidecar.pair_scope, stratum_key, block.block_name)
            )
            latent = rng.multivariate_normal(
                np.zeros(size, dtype=float),
                covariance,
                size=len(positions),
                check_valid="raise",
            )
            for feature_index, feature in enumerate(block.features):
                column_index = out.columns.get_loc(feature)
                original = pd.to_numeric(
                    out.iloc[positions, column_index], errors="coerce"
                ).to_numpy(dtype=float)
                finite_relative = np.flatnonzero(np.isfinite(original))
                if len(finite_relative) < 2:
                    continue
                order = np.argsort(
                    latent[finite_relative, feature_index], kind="mergesort"
                )
                destination = positions[finite_relative[order]]
                out.iloc[destination, column_index] = np.sort(
                    original[finite_relative]
                )
    return out


def _observed_spearman(
    frame: pd.DataFrame,
    features: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    values = frame.loc[:, list(features)].apply(pd.to_numeric, errors="coerce")
    corr = values.corr(method="spearman", min_periods=2).to_numpy(dtype=float)
    valid = np.isfinite(corr)
    corr = np.where(valid, corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    np.fill_diagonal(valid, True)
    return corr, valid


def rank_fidelity(
    candidate: pd.DataFrame,
    sidecar: ReleasedRankSidecar,
    *,
    shrinkage_lambda: float,
) -> dict[str, float | int]:
    """Compare candidate ranks only with pairs present in the public sidecar."""

    if sidecar.release_mode == "global":
        groups = [(GLOBAL_GROUP, candidate)]
    else:
        groups = [
            (key, candidate.loc[candidate[sidecar.target_col].map(_group_key).eq(key)])
            for key in sidecar.blocks
            if key != GLOBAL_GROUP
        ]
    full_errors: list[float] = []
    shrunk_errors: list[float] = []
    evaluated = 0
    released = 0
    lam = float(shrinkage_lambda)
    for key, group in groups:
        for block in sidecar.blocks[key]:
            observed, valid = _observed_spearman(group, block.features)
            triangle = np.triu_indices(len(block.features), k=1)
            mask = block.selected_pairs[triangle] & valid[triangle]
            released += int(block.selected_pairs[triangle].sum())
            evaluated += int(mask.sum())
            if not mask.any():
                continue
            full_target = block.released_spearman[triangle]
            shrunk_gaussian = (1.0 - lam) * np.eye(len(block.features)) + lam * block.gaussian_correlation
            shrunk_target = _gaussian_to_spearman(shrunk_gaussian)[triangle]
            full_errors.extend(np.abs(observed[triangle][mask] - full_target[mask]))
            shrunk_errors.extend(np.abs(observed[triangle][mask] - shrunk_target[mask]))
    return {
        "rank_mae_to_full_release": float(np.mean(full_errors)) if full_errors else np.nan,
        "rank_mae_to_shrunk_target": float(np.mean(shrunk_errors)) if shrunk_errors else np.nan,
        "rank_pairs_released": int(released),
        "rank_pairs_evaluated": int(evaluated),
        "rank_evaluation_coverage": float(evaluated / released) if released else np.nan,
    }


def sidecar_diagnostics(sidecar: ReleasedRankSidecar) -> list[dict[str, Any]]:
    total_numeric_pairs = len(sidecar.numeric_cols) * (len(sidecar.numeric_cols) - 1) // 2
    rows: list[dict[str, Any]] = []
    for key, blocks in sidecar.blocks.items():
        for block in blocks:
            rows.append(
                {
                    "release_mode": sidecar.release_mode,
                    "pair_scope": sidecar.pair_scope,
                    "group_key": key,
                    "block": block.block_name,
                    "n_features": len(block.features),
                    "eligible_pair_count": block.eligible_pair_count,
                    "selected_pair_count": block.selected_pair_count,
                    "within_block_support_coverage": (
                        block.selected_pair_count / block.eligible_pair_count
                        if block.eligible_pair_count
                        else np.nan
                    ),
                    "overall_numeric_pair_coverage": (
                        block.selected_pair_count / total_numeric_pairs
                        if total_numeric_pairs
                        else np.nan
                    ),
                    "pre_psd_min_eigenvalue": block.pre_psd_min_eigenvalue,
                    "psd_frobenius_displacement": block.psd_frobenius_displacement,
                    "psd_spearman_mae": block.psd_spearman_mae,
                }
            )
    return rows


def injection_coverage(
    frame: pd.DataFrame,
    sidecar: ReleasedRankSidecar,
) -> dict[str, float | int]:
    """Report how much of the synthetic numeric sample can actually be reordered."""

    work = frame.reset_index(drop=True)
    grouped = work.groupby(
        list(sidecar.preservation_cols), dropna=False, sort=True
    ).indices
    selected_features = sorted(
        {
            feature
            for blocks in sidecar.blocks.values()
            for block in blocks
            for feature in block.features
        }
    )
    total_rows = len(work)
    eligible_rows = 0
    small_strata = 0
    selected_finite = 0
    reorderable_finite = 0
    for raw_positions in grouped.values():
        positions = np.asarray(raw_positions, dtype=int)
        if len(positions) < 2:
            small_strata += 1
        else:
            eligible_rows += len(positions)
        for feature in selected_features:
            count = int(
                pd.to_numeric(
                    work.iloc[positions][feature], errors="coerce"
                ).notna().sum()
            )
            selected_finite += count
            if len(positions) >= 2 and count >= 2:
                reorderable_finite += count
    all_finite = int(
        work[list(sidecar.numeric_cols)].apply(pd.to_numeric, errors="coerce").notna().sum().sum()
    )
    return {
        "preservation_strata_n": int(len(grouped)),
        "small_strata_n": int(small_strata),
        "reorderable_row_coverage": float(eligible_rows / total_rows) if total_rows else np.nan,
        "selected_numeric_feature_n": int(len(selected_features)),
        "selected_finite_value_n": int(selected_finite),
        "reorderable_finite_value_n": int(reorderable_finite),
        "within_selected_reorder_coverage": (
            float(reorderable_finite / selected_finite) if selected_finite else np.nan
        ),
        "overall_numeric_reorder_coverage": (
            float(reorderable_finite / all_finite) if all_finite else np.nan
        ),
    }


def numeric_stratum_signature(
    frame: pd.DataFrame,
    *,
    preservation_cols: Sequence[str],
    numeric_cols: Sequence[str],
) -> str:
    """Hash per-stratum numeric multisets, including missingness counts."""

    digest = hashlib.sha256()
    work = frame.reset_index(drop=True)
    grouped = work.groupby(
        list(preservation_cols), dropna=False, sort=True
    ).indices
    for key, raw_positions in grouped.items():
        digest.update(repr(key).encode("utf-8"))
        positions = np.asarray(raw_positions, dtype=int)
        for feature in numeric_cols:
            digest.update(feature.encode("utf-8"))
            values = pd.to_numeric(
                work.iloc[positions][feature],
                errors="coerce",
            ).to_numpy(dtype="<f8")
            finite = np.sort(values[np.isfinite(values)]).astype("<f8", copy=False)
            # IEEE signed zero has two byte encodings but one numerical value;
            # normalize it so a pure permutation has a stable multiset hash.
            finite[finite == 0.0] = 0.0
            digest.update(np.asarray([len(values), len(finite)], dtype="<i8").tobytes())
            digest.update(finite.tobytes())
    return digest.hexdigest()


def invariant_diagnostics(
    base: pd.DataFrame,
    candidate: pd.DataFrame,
    spec: DatasetSpec,
    sidecar: ReleasedRankSidecar,
    *,
    base_stratum_signature: str | None = None,
) -> dict[str, Any]:
    categorical = spec.categorical_cols + [spec.target_col]
    categorical_exact = bool(base[categorical].equals(candidate[categorical]))
    missing_exact = bool(
        np.array_equal(
            base[spec.numeric_cols].isna().to_numpy(),
            candidate[spec.numeric_cols].isna().to_numpy(),
        )
    )
    base_signature = base_stratum_signature or numeric_stratum_signature(
        base,
        preservation_cols=sidecar.preservation_cols,
        numeric_cols=spec.numeric_cols,
    )
    candidate_signature = numeric_stratum_signature(
        candidate,
        preservation_cols=sidecar.preservation_cols,
        numeric_cols=spec.numeric_cols,
    )
    return {
        "categorical_target_exact": categorical_exact,
        "numeric_missing_mask_exact": missing_exact,
        "s4_stratum_numeric_multisets_exact": base_signature == candidate_signature,
        "base_stratum_signature": base_signature,
        "candidate_stratum_signature": candidate_signature,
    }


def select_lambda_train_only(
    sweep: pd.DataFrame,
    *,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    """Select lambda solely by released-rank fidelity, never held-out utility."""

    required = set(group_cols) | {"shrinkage_lambda", "rank_mae_to_full_release"}
    missing = sorted(required.difference(sweep.columns))
    if missing:
        raise ValueError(f"sweep is missing selection columns: {missing}")
    ordered = sweep.sort_values(
        list(group_cols) + ["rank_mae_to_full_release", "shrinkage_lambda"],
        kind="mergesort",
        na_position="last",
    )
    return ordered.groupby(list(group_cols), dropna=False, sort=True).head(1).copy()
