from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from summit_la.config import DatasetSpec
from summit_la.summary.card import SummaryCard
from summit_la.summary.disclosure import count_table


@dataclass
class _EncodedFrame:
    cat: np.ndarray
    num: np.ndarray
    num_missing: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.cat.shape[0] if self.cat.ndim == 2 else self.num.shape[0])


def _feature_columns(spec: DatasetSpec) -> List[str]:
    return [spec.target_col] + list(spec.categorical_cols) + list(spec.numeric_cols)


def _categorical_columns(spec: DatasetSpec) -> List[str]:
    return [spec.target_col] + list(spec.categorical_cols)


def _prepare_frame(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    cols = _feature_columns(spec)
    out = df.copy()
    for col in cols:
        if col not in out:
            out[col] = np.nan
    for col in _categorical_columns(spec):
        values = out[col]
        out[col] = values.where(values.notna(), "__MISSING__").astype(str)
    for col in spec.numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out[cols].copy()


def _record_presence_rate(left: pd.DataFrame, right: pd.DataFrame, cols: List[str]) -> float:
    if len(left) == 0:
        return np.nan
    right_keys = right[cols].drop_duplicates()
    if right_keys.empty:
        return 0.0
    matched = left[cols].merge(right_keys, on=cols, how="inner")
    return float(len(matched) / len(left))


def _full_profile_exposure(train: pd.DataFrame, syn: pd.DataFrame, spec: DatasetSpec, min_cell: int) -> Dict[str, Any]:
    profile_cols = _categorical_columns(spec)
    if not profile_cols:
        return {
            "full_profile_low_support_rate": np.nan,
            "full_profile_unsupported_rate": np.nan,
            "full_profile_distinct_ratio": np.nan,
        }
    raw_counts = count_table(train, profile_cols)
    raw_counts["is_rare"] = raw_counts["count"] < min_cell
    syn_counts = count_table(syn, profile_cols)
    merged = syn_counts.merge(
        raw_counts[profile_cols + ["count", "is_rare"]],
        on=profile_cols,
        how="left",
        suffixes=("_syn", "_raw"),
    )
    merged["count_syn"] = merged["count_syn"].fillna(0)
    unsupported = merged["count_raw"].isna()
    is_rare = merged["is_rare"].where(merged["is_rare"].notna(), True).astype(bool)
    rare_or_unsupported = unsupported | is_rare
    return {
        "full_profile_low_support_rate": float(merged.loc[rare_or_unsupported, "count_syn"].sum() / max(len(syn), 1)),
        "full_profile_unsupported_rate": float(merged.loc[unsupported, "count_syn"].sum() / max(len(syn), 1)),
        "full_profile_distinct_ratio": float(len(syn_counts) / max(len(syn), 1)),
    }


def _encode_frames(frames: List[pd.DataFrame], spec: DatasetSpec) -> tuple[List[_EncodedFrame], np.ndarray]:
    cat_cols = _categorical_columns(spec)
    num_cols = list(spec.numeric_cols)
    prepared = [_prepare_frame(frame, spec) for frame in frames]

    cat_maps: Dict[str, Dict[Any, int]] = {}
    for col in cat_cols:
        values = pd.concat([frame[col] for frame in prepared], ignore_index=True).astype(str).fillna("__MISSING__")
        levels = sorted(values.unique().tolist())
        cat_maps[col] = {value: i for i, value in enumerate(levels)}

    # Privacy distances must not use held-out extrema.  The first frame is the
    # institutional training cohort and is the sole range reference.
    real = prepared[0]
    ranges = []
    for col in num_cols:
        x = pd.to_numeric(real[col], errors="coerce")
        observed = x.dropna()
        if observed.empty:
            ranges.append(0.0)
        else:
            ranges.append(float(observed.max() - observed.min()))
    ranges_arr = np.asarray(ranges, dtype=np.float64)

    encoded: List[_EncodedFrame] = []
    for frame in prepared:
        if cat_cols:
            cat = np.column_stack([frame[col].astype(str).map(cat_maps[col]).to_numpy(dtype=np.int32) for col in cat_cols])
        else:
            cat = np.zeros((len(frame), 0), dtype=np.int32)
        if num_cols:
            num = frame[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            num_missing = np.isnan(num)
        else:
            num = np.zeros((len(frame), 0), dtype=np.float64)
            num_missing = np.zeros((len(frame), 0), dtype=bool)
        encoded.append(_EncodedFrame(cat=cat, num=num, num_missing=num_missing))
    return encoded, ranges_arr


def _nearest_gower_numpy(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int = 128,
    top_k: int = 1,
    return_indices: bool = False,
) -> np.ndarray:
    n_left = left.n_rows
    n_right = right.n_rows
    n_features = int(left.cat.shape[1] + left.num.shape[1])
    if n_left == 0 or n_right == 0 or n_features == 0:
        empty = np.full((n_left, top_k), np.nan, dtype=np.float64)
        return (empty, np.full(empty.shape, -1, dtype=np.int64)) if return_indices else empty

    out = np.empty((n_left, top_k), dtype=np.float64)
    indices = np.full((n_left, top_k), -1, dtype=np.int64)
    for start in range(0, n_left, batch_size):
        end = min(start + batch_size, n_left)
        b = end - start
        dist = np.zeros((b, n_right), dtype=np.float64)

        for j in range(left.cat.shape[1]):
            dist += left.cat[start:end, j][:, None] != right.cat[None, :, j]

        for j in range(left.num.shape[1]):
            lmiss = left.num_missing[start:end, j][:, None]
            rmiss = right.num_missing[None, :, j]
            one_missing = np.logical_xor(lmiss, rmiss)
            both_observed = ~(lmiss | rmiss)
            add = np.zeros((b, n_right), dtype=np.float64)
            add[one_missing] = 1.0
            if both_observed.any():
                diff = np.abs(left.num[start:end, j][:, None] - right.num[None, :, j])
                scale = float(numeric_ranges[j]) if j < len(numeric_ranges) else 0.0
                if scale <= 0 or not np.isfinite(scale):
                    add[both_observed] = (diff[both_observed] > 0).astype(np.float64)
                else:
                    add[both_observed] = np.minimum(diff[both_observed] / scale, 1.0).astype(np.float64)
            dist += add

        dist /= float(n_features)
        if return_indices:
            k = min(top_k, n_right)
            # Stable ties follow the caller's prespecified reference order.
            chosen = np.argsort(dist, axis=1, kind="stable")[:, :k]
            indices[start:end, :k] = chosen
            out[start:end] = np.nan
            out[start:end, :k] = np.take_along_axis(dist, chosen, axis=1)
        elif top_k == 1:
            out[start:end, 0] = dist.min(axis=1).astype(np.float64)
        else:
            kth = min(top_k - 1, n_right - 1)
            part = np.partition(dist, kth=kth, axis=1)[:, :top_k]
            part.sort(axis=1)
            if part.shape[1] < top_k:
                padded = np.full((b, top_k), np.nan, dtype=np.float64)
                padded[:, : part.shape[1]] = part
                out[start:end] = padded
            else:
                out[start:end] = part.astype(np.float64)
    return (out, indices) if return_indices else out


def _nearest_gower_torch(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int = 128,
    top_k: int = 1,
    return_indices: bool = False,
) -> np.ndarray:
    import torch

    n_left = left.n_rows
    n_right = right.n_rows
    n_features = int(left.cat.shape[1] + left.num.shape[1])
    if n_left == 0 or n_right == 0 or n_features == 0:
        empty = np.full((n_left, top_k), np.nan, dtype=np.float64)
        return (empty, np.full(empty.shape, -1, dtype=np.int64)) if return_indices else empty

    device = torch.device("cuda")
    right_cat = torch.as_tensor(right.cat, dtype=torch.long, device=device)
    right_num = torch.as_tensor(np.nan_to_num(right.num, nan=0.0), dtype=torch.float64, device=device)
    right_missing = torch.as_tensor(right.num_missing, dtype=torch.bool, device=device)
    ranges = torch.as_tensor(numeric_ranges, dtype=torch.float64, device=device)

    out = np.empty((n_left, top_k), dtype=np.float64)
    indices = np.full((n_left, top_k), -1, dtype=np.int64)
    with torch.no_grad():
        for start in range(0, n_left, batch_size):
            end = min(start + batch_size, n_left)
            left_cat = torch.as_tensor(left.cat[start:end], dtype=torch.long, device=device)
            left_num = torch.as_tensor(np.nan_to_num(left.num[start:end], nan=0.0), dtype=torch.float64, device=device)
            left_missing = torch.as_tensor(left.num_missing[start:end], dtype=torch.bool, device=device)
            dist = torch.zeros((end - start, n_right), dtype=torch.float64, device=device)

            for j in range(left.cat.shape[1]):
                dist += (left_cat[:, j : j + 1] != right_cat[:, j].unsqueeze(0)).to(torch.float64)

            for j in range(left.num.shape[1]):
                lmiss = left_missing[:, j : j + 1]
                rmiss = right_missing[:, j].unsqueeze(0)
                one_missing = torch.logical_xor(lmiss, rmiss)
                both_observed = ~(lmiss | rmiss)
                add = torch.zeros_like(dist)
                add[one_missing] = 1.0
                scale = ranges[j] if j < len(ranges) else torch.tensor(0.0, dtype=torch.float64, device=device)
                if torch.isfinite(scale) and float(scale.item()) > 0:
                    diff = torch.abs(left_num[:, j : j + 1] - right_num[:, j].unsqueeze(0))
                    add[both_observed] = torch.clamp(diff[both_observed] / scale, max=1.0)
                else:
                    diff_nonzero = left_num[:, j : j + 1] != right_num[:, j].unsqueeze(0)
                    add[both_observed] = diff_nonzero[both_observed].to(torch.float64)
                dist += add

            dist /= float(n_features)
            k = min(top_k, n_right)
            if return_indices:
                chosen = (
                    torch.argmin(dist, dim=1, keepdim=True)
                    if k == 1
                    else torch.argsort(dist, dim=1, stable=True)[:, :k]
                )
                vals = torch.gather(dist, 1, chosen).cpu().numpy()
                indices[start:end, :k] = chosen.cpu().numpy()
            else:
                vals = torch.topk(dist, k=k, dim=1, largest=False, sorted=True).values.cpu().numpy()
            if k < top_k:
                padded = np.full((end - start, top_k), np.nan, dtype=np.float64)
                padded[:, :k] = vals
                out[start:end] = padded
            else:
                out[start:end] = vals
    return (out, indices) if return_indices else out


def _nearest_gower(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int = 128,
    top_k: int = 1,
    return_indices: bool = False,
) -> np.ndarray:
    try:
        import torch

        if torch.cuda.is_available():
            return _nearest_gower_torch(
                left, right, numeric_ranges, batch_size=batch_size, top_k=top_k,
                return_indices=return_indices,
            )
    except Exception:
        pass
    return _nearest_gower_numpy(
        left, right, numeric_ranges, batch_size=batch_size, top_k=top_k,
        return_indices=return_indices,
    )


def _neighbor_attack_features_numpy(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int,
    top_k: int,
    radii: List[float],
) -> pd.DataFrame:
    n_left = left.n_rows
    n_right = right.n_rows
    n_features = int(left.cat.shape[1] + left.num.shape[1])
    cols = [f"syn_dcr_{k}" for k in range(1, top_k + 1)]
    out = np.full((n_left, top_k), np.nan, dtype=np.float64)
    counts = {r: np.zeros(n_left, dtype=np.float64) for r in radii}
    if n_left == 0 or n_right == 0 or n_features == 0:
        return pd.DataFrame(out, columns=cols)

    for start in range(0, n_left, batch_size):
        end = min(start + batch_size, n_left)
        b = end - start
        dist = np.zeros((b, n_right), dtype=np.float64)
        for j in range(left.cat.shape[1]):
            dist += left.cat[start:end, j][:, None] != right.cat[None, :, j]
        for j in range(left.num.shape[1]):
            lmiss = left.num_missing[start:end, j][:, None]
            rmiss = right.num_missing[None, :, j]
            one_missing = np.logical_xor(lmiss, rmiss)
            both_observed = ~(lmiss | rmiss)
            add = np.zeros((b, n_right), dtype=np.float64)
            add[one_missing] = 1.0
            if both_observed.any():
                diff = np.abs(left.num[start:end, j][:, None] - right.num[None, :, j])
                scale = float(numeric_ranges[j]) if j < len(numeric_ranges) else 0.0
                if scale <= 0 or not np.isfinite(scale):
                    add[both_observed] = (diff[both_observed] > 0).astype(np.float64)
                else:
                    add[both_observed] = np.minimum(diff[both_observed] / scale, 1.0).astype(np.float64)
            dist += add
        dist /= float(n_features)
        k = min(top_k, n_right)
        vals = np.partition(dist, kth=k - 1, axis=1)[:, :k]
        vals.sort(axis=1)
        out[start:end, :k] = vals
        for r in radii:
            counts[r][start:end] = (dist <= r).sum(axis=1)

    frame = pd.DataFrame(out, columns=cols)
    for r in radii:
        suffix = str(r).replace(".", "p")
        frame[f"syn_count_le_{suffix}"] = counts[r]
        frame[f"syn_frac_le_{suffix}"] = counts[r] / max(n_right, 1)
    return frame


def _neighbor_attack_features_torch(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int,
    top_k: int,
    radii: List[float],
) -> pd.DataFrame:
    import torch

    n_left = left.n_rows
    n_right = right.n_rows
    n_features = int(left.cat.shape[1] + left.num.shape[1])
    cols = [f"syn_dcr_{k}" for k in range(1, top_k + 1)]
    out = np.full((n_left, top_k), np.nan, dtype=np.float64)
    counts = {r: np.zeros(n_left, dtype=np.float64) for r in radii}
    if n_left == 0 or n_right == 0 or n_features == 0:
        return pd.DataFrame(out, columns=cols)

    device = torch.device("cuda")
    right_cat = torch.as_tensor(right.cat, dtype=torch.long, device=device)
    right_num = torch.as_tensor(np.nan_to_num(right.num, nan=0.0), dtype=torch.float64, device=device)
    right_missing = torch.as_tensor(right.num_missing, dtype=torch.bool, device=device)
    ranges = torch.as_tensor(numeric_ranges, dtype=torch.float64, device=device)

    with torch.no_grad():
        for start in range(0, n_left, batch_size):
            end = min(start + batch_size, n_left)
            left_cat = torch.as_tensor(left.cat[start:end], dtype=torch.long, device=device)
            left_num = torch.as_tensor(np.nan_to_num(left.num[start:end], nan=0.0), dtype=torch.float64, device=device)
            left_missing = torch.as_tensor(left.num_missing[start:end], dtype=torch.bool, device=device)
            dist = torch.zeros((end - start, n_right), dtype=torch.float64, device=device)
            for j in range(left.cat.shape[1]):
                dist += (left_cat[:, j : j + 1] != right_cat[:, j].unsqueeze(0)).to(torch.float64)
            for j in range(left.num.shape[1]):
                lmiss = left_missing[:, j : j + 1]
                rmiss = right_missing[:, j].unsqueeze(0)
                one_missing = torch.logical_xor(lmiss, rmiss)
                both_observed = ~(lmiss | rmiss)
                add = torch.zeros_like(dist)
                add[one_missing] = 1.0
                scale = ranges[j] if j < len(ranges) else torch.tensor(0.0, dtype=torch.float64, device=device)
                if torch.isfinite(scale) and float(scale.item()) > 0:
                    diff = torch.abs(left_num[:, j : j + 1] - right_num[:, j].unsqueeze(0))
                    add[both_observed] = torch.clamp(diff[both_observed] / scale, max=1.0)
                else:
                    diff_nonzero = left_num[:, j : j + 1] != right_num[:, j].unsqueeze(0)
                    add[both_observed] = diff_nonzero[both_observed].to(torch.float64)
                dist += add
            dist /= float(n_features)
            k = min(top_k, n_right)
            out[start:end, :k] = torch.topk(dist, k=k, dim=1, largest=False, sorted=True).values.cpu().numpy()
            for r in radii:
                counts[r][start:end] = (dist <= r).sum(dim=1).cpu().numpy()

    frame = pd.DataFrame(out, columns=cols)
    for r in radii:
        suffix = str(r).replace(".", "p")
        frame[f"syn_count_le_{suffix}"] = counts[r]
        frame[f"syn_frac_le_{suffix}"] = counts[r] / max(n_right, 1)
    return frame


def _neighbor_attack_features(
    left: _EncodedFrame,
    right: _EncodedFrame,
    numeric_ranges: np.ndarray,
    batch_size: int,
    top_k: int = 10,
    radii: List[float] | None = None,
) -> pd.DataFrame:
    radii = radii or [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
    try:
        import torch

        if torch.cuda.is_available():
            frame = _neighbor_attack_features_torch(left, right, numeric_ranges, batch_size, top_k, radii)
        else:
            frame = _neighbor_attack_features_numpy(left, right, numeric_ranges, batch_size, top_k, radii)
    except Exception:
        frame = _neighbor_attack_features_numpy(left, right, numeric_ranges, batch_size, top_k, radii)

    dcr_cols = [c for c in frame.columns if c.startswith("syn_dcr_")]
    if dcr_cols:
        frame["syn_dcr_top5_mean"] = frame[dcr_cols[: min(5, len(dcr_cols))]].mean(axis=1)
        frame["syn_dcr_top10_mean"] = frame[dcr_cols].mean(axis=1)
        denom = frame["syn_dcr_2"].where(frame["syn_dcr_2"] > 0, np.nan) if "syn_dcr_2" in frame else np.nan
        frame["syn_nndr_1_2"] = frame["syn_dcr_1"] / denom
        frame.loc[(frame.get("syn_dcr_1", np.nan) == 0) & (frame.get("syn_dcr_2", np.nan) == 0), "syn_nndr_1_2"] = 0.0
    return frame


def _summary_card_attack_features(candidates: pd.DataFrame, card: SummaryCard | None) -> pd.DataFrame:
    if card is None or len(candidates) == 0:
        return pd.DataFrame(index=np.arange(len(candidates)))
    table_counts = []
    for _, dims, released, _ in card.iter_tables():
        if released.empty or "count" not in released.columns or not set(dims).issubset(candidates.columns):
            continue
        lookup = released.copy()
        for dim in dims:
            lookup[dim] = lookup[dim].astype(str).fillna("__MISSING__")
        cand = candidates[dims].copy()
        for dim in dims:
            cand[dim] = cand[dim].astype(str).fillna("__MISSING__")
        counts = cand.merge(lookup[dims + ["count"]], on=dims, how="left")["count"].fillna(0).to_numpy(dtype=float)
        table_counts.append(counts)
    if not table_counts:
        return pd.DataFrame(index=np.arange(len(candidates)))
    arr = np.vstack(table_counts).T
    return pd.DataFrame(
        {
            "card_count_min": np.min(arr, axis=1),
            "card_count_max": np.max(arr, axis=1),
            "card_count_mean": np.mean(arr, axis=1),
            "card_log_count_mean": np.mean(np.log1p(arr), axis=1),
            "card_zero_match_frac": np.mean(arr == 0, axis=1),
        }
    )


def _percentile(x: np.ndarray, q: float) -> float:
    vals = np.asarray(x, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.percentile(vals, q))


def _auc_and_advantage(train_scores: np.ndarray, test_scores: np.ndarray) -> tuple[float, float]:
    scores = np.concatenate([train_scores, test_scores]).astype(np.float64)
    labels = np.concatenate([np.ones(len(train_scores), dtype=int), np.zeros(len(test_scores), dtype=int)])
    finite = np.isfinite(scores)
    if finite.sum() == 0 or len(np.unique(labels[finite])) < 2:
        return np.nan, np.nan
    auc = float(roc_auc_score(labels[finite], scores[finite]))
    fpr, tpr, _ = roc_curve(labels[finite], scores[finite])
    advantage = float(np.max(tpr - fpr)) if len(tpr) else np.nan
    return auc, advantage


def _auc_advantage_from_scores(
    labels: np.ndarray,
    scores: np.ndarray,
    allow_invert: bool = False,
) -> tuple[float, float, bool]:
    """Evaluate a prespecified score direction.

    ``allow_invert`` is reserved for explicitly exploratory diagnostics.  A
    learned classifier already returns the probability of the membership
    class, so flipping its out-of-fold scores after observing all labels would
    bias a chance attack upward.
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    if finite.sum() == 0 or len(np.unique(labels[finite])) < 2:
        return np.nan, np.nan, False
    auc = float(roc_auc_score(labels[finite], scores[finite]))
    inverted = False
    if allow_invert and auc < 0.5:
        scores = -scores
        auc = float(roc_auc_score(labels[finite], scores[finite]))
        inverted = True
    fpr, tpr, _ = roc_curve(labels[finite], scores[finite])
    advantage = float(np.max(tpr - fpr)) if len(tpr) else np.nan
    return auc, advantage, inverted


def _learned_neighbor_mia_metrics(
    train_candidates: pd.DataFrame,
    test_candidates: pd.DataFrame,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    card: SummaryCard | None,
    train_groups: np.ndarray,
    test_groups: np.ndarray,
    seed: int = 0,
    score_output: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    train_groups = np.asarray(train_groups, dtype=str)
    test_groups = np.asarray(test_groups, dtype=str)
    if len(train_groups) != len(train_candidates):
        raise ValueError(
            "train_groups must align one-to-one with train membership candidates; "
            f"got {len(train_groups)} groups for {len(train_candidates)} rows"
        )
    if len(test_groups) != len(test_candidates):
        raise ValueError(
            "test_groups must align one-to-one with test membership candidates; "
            f"got {len(test_groups)} groups for {len(test_candidates)} rows"
        )

    train_card = _summary_card_attack_features(train_candidates, card)
    test_card = _summary_card_attack_features(test_candidates, card)
    x_train = pd.concat([train_features.reset_index(drop=True), train_card.reset_index(drop=True)], axis=1)
    x_test = pd.concat([test_features.reset_index(drop=True), test_card.reset_index(drop=True)], axis=1)
    x = pd.concat([x_train, x_test], ignore_index=True)
    labels = np.concatenate([np.ones(len(x_train), dtype=int), np.zeros(len(x_test), dtype=int)])
    groups = np.concatenate(
        [
            np.char.add("train::", np.asarray(train_groups, dtype=str)),
            np.char.add("test::", np.asarray(test_groups, dtype=str)),
        ]
    )

    n_train_groups = len(np.unique(train_groups))
    n_test_groups = len(np.unique(test_groups))
    n_groups = len(np.unique(groups))
    if n_groups != n_train_groups + n_test_groups:
        raise RuntimeError(
            "membership-CV group accounting invariant failed: combined groups do "
            "not equal the train/test group total"
        )

    out: Dict[str, Any] = {
        "learned_neighbor_mia_n_candidates": int(len(labels)),
        "learned_neighbor_mia_n_features": int(x.shape[1]),
        "learned_neighbor_mia_n_groups": int(n_groups),
        "learned_neighbor_mia_n_train_groups": int(n_train_groups),
        "learned_neighbor_mia_n_test_groups": int(n_test_groups),
        "learned_neighbor_mia_group_count_invariant": True,
        "learned_neighbor_mia_cv": "stratified_group",
        "learned_neighbor_mia_score_direction": "membership_probability_class_1",
        "learned_neighbor_mia_posthoc_inversion": False,
        "learned_neighbor_mia_best_feature_role": "exploratory_posthoc_selected_feature",
    }
    if len(np.unique(labels)) < 2 or x.empty:
        out.update(
            {
                "learned_neighbor_mia_auc": np.nan,
                "learned_neighbor_mia_advantage": np.nan,
                "learned_neighbor_mia_best_feature_auc": np.nan,
                "learned_neighbor_mia_best_feature": "",
            }
        )
        return out

    best_auc = -np.inf
    best_adv = np.nan
    best_feature = ""
    best_inverted = False
    for col in x.columns:
        auc, adv, inverted = _auc_advantage_from_scores(labels, x[col].to_numpy(), allow_invert=True)
        if np.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_adv = adv
            best_feature = col
            best_inverted = inverted

    groups_per_class = [len(np.unique(groups[labels == label])) for label in (0, 1)]
    n_splits = min(5, *groups_per_class)
    if n_splits < 2:
        clf_auc, clf_adv = np.nan, np.nan
    else:
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        )
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        try:
            scores = cross_val_predict(
                clf,
                x,
                labels,
                groups=groups,
                cv=cv,
                method="predict_proba",
            )[:, 1]
            if score_output is not None:
                score_output.update(labels=labels, scores=scores, groups=groups)
            clf_auc, clf_adv, _ = _auc_advantage_from_scores(
                labels,
                scores,
                allow_invert=False,
            )
        except Exception:
            clf_auc, clf_adv = np.nan, np.nan

    out.update(
        {
            "learned_neighbor_mia_auc": float(clf_auc) if np.isfinite(clf_auc) else np.nan,
            "learned_neighbor_mia_advantage": float(clf_adv) if np.isfinite(clf_adv) else np.nan,
            "learned_neighbor_mia_best_feature_auc": float(best_auc) if np.isfinite(best_auc) else np.nan,
            "learned_neighbor_mia_best_feature_advantage": float(best_adv) if np.isfinite(best_adv) else np.nan,
            "learned_neighbor_mia_best_feature": str(best_feature),
            "learned_neighbor_mia_best_feature_inverted": bool(best_inverted),
        }
    )
    return out


def exact_privacy_metrics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    syn: pd.DataFrame,
    spec: DatasetSpec,
    card: SummaryCard | None = None,
    min_cell: int = 10,
    batch_size: int = 128,
    seed: int = 0,
    train_groups: Sequence[Any] | np.ndarray | pd.Series | None = None,
    test_groups: Sequence[Any] | np.ndarray | pd.Series | None = None,
) -> Dict[str, Any]:
    """Compute full-data empirical privacy metrics without sampling or approximate neighbors.

    The distance-based metrics use exact batched Gower distances over target,
    categorical, and numerical feature columns. Batching is only a memory strategy;
    every candidate pair is evaluated exactly.
    """
    train_p = _prepare_frame(train, spec)
    test_p = _prepare_frame(test, spec)
    syn_p = _prepare_frame(syn, spec)
    cols = _feature_columns(spec)
    categorical_cols = _categorical_columns(spec)

    group_col = getattr(spec, "split_group_col", None)
    supplied_groups = train_groups is not None or test_groups is not None
    if (train_groups is None) != (test_groups is None):
        raise ValueError("train_groups and test_groups must be supplied together")
    if group_col and not supplied_groups:
        raise ValueError(
            "learner-group privacy evaluation requires explicit train_groups and "
            f"test_groups for split_group_col={group_col!r}; row-level fallback is forbidden"
        )

    if supplied_groups:
        train_group_series = pd.Series(train_groups, copy=False).reset_index(drop=True)
        test_group_series = pd.Series(test_groups, copy=False).reset_index(drop=True)
        if len(train_group_series) != len(train_p):
            raise ValueError(
                "train_groups must align one-to-one with train rows; "
                f"got {len(train_group_series)} groups for {len(train_p)} rows"
            )
        if len(test_group_series) != len(test_p):
            raise ValueError(
                "test_groups must align one-to-one with test rows; "
                f"got {len(test_group_series)} groups for {len(test_p)} rows"
            )
        if train_group_series.isna().any() or test_group_series.isna().any():
            raise ValueError("privacy learner groups contain missing identifiers")
        train_groups_array = train_group_series.astype(str).to_numpy()
        test_groups_array = test_group_series.astype(str).to_numpy()
        overlap = set(train_groups_array).intersection(test_groups_array)
        if overlap:
            raise ValueError(
                "privacy learner groups overlap between train and test; "
                f"observed {len(overlap)} overlapping group(s)"
            )
        group_source = "explicit_split_groups"
    else:
        train_groups_array = np.asarray(
            [f"row_{i}" for i in range(len(train_p))],
            dtype=str,
        )
        test_groups_array = np.asarray(
            [f"row_{i}" for i in range(len(test_p))],
            dtype=str,
        )
        group_source = "generated_row_groups"

    out: Dict[str, Any] = {
        "n_train_privacy": int(len(train_p)),
        "n_test_privacy": int(len(test_p)),
        "n_syn_privacy": int(len(syn_p)),
        "exact_train_match_rate": _record_presence_rate(syn_p, train_p, cols),
        "exact_test_match_rate": _record_presence_rate(syn_p, test_p, cols),
        "train_record_reproduction_rate": _record_presence_rate(train_p, syn_p, cols),
        "test_record_reproduction_rate": _record_presence_rate(test_p, syn_p, cols),
        "categorical_train_match_rate": _record_presence_rate(syn_p, train_p, categorical_cols),
        "categorical_test_match_rate": _record_presence_rate(syn_p, test_p, categorical_cols),
        "categorical_train_reproduction_rate": _record_presence_rate(train_p, syn_p, categorical_cols),
        "categorical_test_reproduction_rate": _record_presence_rate(test_p, syn_p, categorical_cols),
        "exact_match_scope": "target_categorical_numeric_strict",
        "categorical_match_scope": "target_and_categorical",
        "numeric_range_reference": "train_only",
        "learned_neighbor_mia_group_source": group_source,
        "learned_neighbor_mia_group_overlap_count": 0,
    }
    out.update(_full_profile_exposure(train_p, syn_p, spec, min_cell=min_cell))

    (train_e, test_e, syn_e), ranges = _encode_frames([train_p, test_p, syn_p], spec)
    syn_to_train_top2 = _nearest_gower(syn_e, train_e, ranges, batch_size=batch_size, top_k=2)
    syn_to_test = _nearest_gower(syn_e, test_e, ranges, batch_size=batch_size, top_k=1)[:, 0]

    # The raw 70/30 pools mechanically favor the larger training set.  Retain
    # that diagnostic explicitly, but make the headline proximity comparison
    # on deterministic equal-sized row pools.
    matched_n = min(train_e.n_rows, test_e.n_rows)
    rng = np.random.default_rng(int(seed))
    train_idx = np.sort(rng.choice(train_e.n_rows, size=matched_n, replace=False))
    test_idx = np.sort(rng.choice(test_e.n_rows, size=matched_n, replace=False))

    def _take(encoded: _EncodedFrame, indices: np.ndarray) -> _EncodedFrame:
        return _EncodedFrame(
            cat=encoded.cat[indices],
            num=encoded.num[indices],
            num_missing=encoded.num_missing[indices],
        )

    syn_train_min = syn_to_train_top2[:, 0]
    syn_to_train_matched = (
        syn_train_min
        if matched_n == train_e.n_rows
        else _nearest_gower(
            syn_e,
            _take(train_e, train_idx),
            ranges,
            batch_size=batch_size,
            top_k=1,
        )[:, 0]
    )
    syn_to_test_matched = (
        syn_to_test
        if matched_n == test_e.n_rows
        else _nearest_gower(
            syn_e,
            _take(test_e, test_idx),
            ranges,
            batch_size=batch_size,
            top_k=1,
        )[:, 0]
    )
    train_attack_features = _neighbor_attack_features(train_e, syn_e, ranges, batch_size=batch_size, top_k=10)
    test_attack_features = _neighbor_attack_features(test_e, syn_e, ranges, batch_size=batch_size, top_k=10)
    train_to_syn = train_attack_features["syn_dcr_1"].to_numpy(dtype=np.float64)
    test_to_syn = test_attack_features["syn_dcr_1"].to_numpy(dtype=np.float64)

    syn_train_second = syn_to_train_top2[:, 1] if syn_to_train_top2.shape[1] > 1 else np.full_like(syn_train_min, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        nndr = np.divide(
            syn_train_min,
            syn_train_second,
            out=np.full_like(syn_train_min, np.nan, dtype=np.float64),
            where=np.isfinite(syn_train_second) & (syn_train_second > 0),
        )
    both_zero = (syn_train_min == 0) & (syn_train_second == 0)
    nndr[both_zero] = 0.0

    mia_auc, mia_advantage = _auc_and_advantage(-train_to_syn, -test_to_syn)
    out.update(
        {
            "dcr_train_mean": float(np.nanmean(syn_train_min)),
            "dcr_train_p01": _percentile(syn_train_min, 1),
            "dcr_train_p05": _percentile(syn_train_min, 5),
            "dcr_train_median": _percentile(syn_train_min, 50),
            "dcr_test_mean": float(np.nanmean(syn_to_test)),
            "dcr_test_p01": _percentile(syn_to_test, 1),
            "dcr_test_p05": _percentile(syn_to_test, 5),
            "dcr_test_median": _percentile(syn_to_test, 50),
            "dcr_train_zero_rate": float(np.mean(syn_train_min == 0)),
            "dcr_test_zero_rate": float(np.mean(syn_to_test == 0)),
            "dcr_privacy_gap_mean": float(np.nanmean(syn_to_test_matched - syn_to_train_matched)),
            "train_closer_rate": float(np.mean(syn_to_train_matched < syn_to_test_matched)),
            "test_closer_rate": float(np.mean(syn_to_test_matched < syn_to_train_matched)),
            "train_test_distance_tie_rate": float(np.mean(syn_to_test_matched == syn_to_train_matched)),
            "proximity_comparison_scope": "deterministic_equal_row_pools",
            "proximity_comparison_n_per_pool": int(matched_n),
            "raw_train_closer_rate": float(np.mean(syn_train_min < syn_to_test)),
            "raw_test_closer_rate": float(np.mean(syn_to_test < syn_train_min)),
            "raw_train_test_distance_tie_rate": float(np.mean(syn_to_test == syn_train_min)),
            "raw_dcr_privacy_gap_mean": float(np.nanmean(syn_to_test - syn_train_min)),
            "nndr_train_median": _percentile(nndr, 50),
            "nndr_train_p05": _percentile(nndr, 5),
            "mia_dcr_auc": mia_auc,
            "mia_dcr_advantage": mia_advantage,
            "train_to_syn_dcr_mean": float(np.nanmean(train_to_syn)),
            "test_to_syn_dcr_mean": float(np.nanmean(test_to_syn)),
        }
    )
    out.update(
        _learned_neighbor_mia_metrics(
            train_p,
            test_p,
            train_attack_features,
            test_attack_features,
            card=card,
            train_groups=train_groups_array,
            test_groups=test_groups_array,
            seed=seed,
        )
    )
    return out
