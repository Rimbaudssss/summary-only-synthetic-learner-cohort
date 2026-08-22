"""Tests-only factorial composition of categorical and numeric S4 samplers.

The numeric stage receives an internally generated synthetic frame, one exact
JSON-roundtripped SummaryCard, and public DatasetSpec metadata.  It never
receives institution rows, held-out rows, a sidecar, or an augmented Card.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Any, Mapping

import pandas as pd

from experimental_same_card_numeric import (
    MOMENT_FIELD_ALLOWLIST,
    ExistingMomentNumericSampler,
    canonical_json,
    canonical_sha256,
    classification_mismatches,
    json_roundtrip_card,
    json_roundtrip_schema,
    simultaneous_mean_projection,
)
from experiments.same_card_controlled_ipf import SameCardControlledGenerator
from summit_la.config import DatasetSpec
from summit_la.generation.baselines import SummitLAGenerator
from summit_la.summary.card import SummaryCard


PROTOCOL_VERSION = "tests-only-same-card-factorial-v1"


@dataclass(frozen=True)
class NumericArmSpec:
    code: str
    method_name: str
    shrinkage: bool
    stratified_quantiles: bool
    multi_view: bool = False
    feature_mode: str = "all"
    simultaneous_projection: bool = False


NUMERIC_ARM_SPECS = (
    NumericArmSpec(
        code="T",
        method_name="T_classification_fix",
        shrinkage=False,
        stratified_quantiles=False,
        feature_mode="classification_mismatches",
    ),
    NumericArmSpec(
        code="B",
        method_name="B_reliability_shrinkage",
        shrinkage=True,
        stratified_quantiles=False,
    ),
    NumericArmSpec(
        code="C",
        method_name="C_stratified_quantiles",
        shrinkage=False,
        stratified_quantiles=True,
    ),
    NumericArmSpec(
        code="M",
        method_name="M_order_invariant_pooling",
        shrinkage=False,
        stratified_quantiles=False,
        multi_view=True,
    ),
    NumericArmSpec(
        code="D",
        method_name="D_shrinkage_stratified_projection",
        shrinkage=True,
        stratified_quantiles=True,
        simultaneous_projection=True,
    ),
)


def resolve_numeric_arm(name: str) -> NumericArmSpec:
    normalized = str(name).strip().lower()
    matches = [
        spec
        for spec in NUMERIC_ARM_SPECS
        if normalized in {spec.code.lower(), spec.method_name.lower()}
    ]
    if len(matches) != 1:
        choices = ", ".join(
            f"{spec.code}={spec.method_name}" for spec in NUMERIC_ARM_SPECS
        )
        raise ValueError(f"unknown numeric arm {name!r}; choose one of {choices}")
    return matches[0]


def numeric_arm_catalog() -> list[dict[str, Any]]:
    return [dict(spec.__dict__) for spec in NUMERIC_ARM_SPECS]


def _card_bytes(card: SummaryCard) -> bytes:
    return canonical_json(card.to_dict()).encode("utf-8")


def _schema_bytes(schema: DatasetSpec) -> bytes:
    return canonical_json(schema.to_dict()).encode("utf-8")


def _assert_columns_unchanged(
    before: pd.DataFrame,
    after: pd.DataFrame,
    columns: list[str],
) -> None:
    pd.testing.assert_frame_equal(
        before.loc[:, columns].reset_index(drop=True),
        after.loc[:, columns].reset_index(drop=True),
        check_dtype=True,
        check_names=True,
    )


class _FieldAuditDict(dict[str, Any]):
    """Dictionary-compatible moment record that logs projection field reads."""

    def __init__(self, source: Mapping[str, Any], accessed: set[str]):
        super().__init__(source)
        self._accessed = accessed

    def get(self, key: str, default: Any = None) -> Any:
        self._accessed.add(str(key))
        return super().get(key, default)

    def __getitem__(self, key: str) -> Any:
        self._accessed.add(str(key))
        return super().__getitem__(key)


@dataclass
class NumericArmApplication:
    frame: pd.DataFrame
    manifest: dict[str, Any]
    numeric_diagnostics: dict[str, Any]
    projection_diagnostics: dict[str, Any]


def apply_numeric_arm(
    frame: pd.DataFrame,
    card: SummaryCard,
    schema: DatasetSpec,
    *,
    arm_name: str,
    synthesis_seed: int,
) -> NumericArmApplication:
    """Apply T/B/C/M/D without changing categorical rows or release scope."""

    spec = resolve_numeric_arm(arm_name)
    required = set(schema.categorical_cols + [schema.target_col])
    if spec.feature_mode == "classification_mismatches":
        required.update(schema.numeric_cols)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"numeric arm input is missing columns: {missing}")

    source_card_bytes = _card_bytes(card)
    source_schema_bytes = _schema_bytes(schema)
    public_card = json_roundtrip_card(card)
    public_schema = json_roundtrip_schema(schema)
    if _card_bytes(public_card) != source_card_bytes:
        raise RuntimeError("Card JSON round trip changed canonical bytes")
    if _schema_bytes(public_schema) != source_schema_bytes:
        raise RuntimeError("schema JSON round trip changed canonical bytes")

    feature_subset = (
        classification_mismatches(public_card, public_schema)
        if spec.feature_mode == "classification_mismatches"
        else tuple(public_schema.numeric_cols)
    )
    numeric_seed = int(synthesis_seed) + 101
    sampler = ExistingMomentNumericSampler(
        public_card,
        public_schema,
        numeric_seed,
        shrinkage=spec.shrinkage,
        stratified_quantiles=spec.stratified_quantiles,
        multi_view=spec.multi_view,
        feature_subset=feature_subset,
    )
    output = sampler.generate(frame)
    projection_diagnostics: dict[str, Any] = {}
    projection_accessed: set[str] = set()
    if spec.simultaneous_projection:
        plain_moments = [dict(moment) for moment in public_card.numeric_moments]
        public_card.numeric_moments = [
            _FieldAuditDict(moment, projection_accessed)
            for moment in plain_moments
        ]
        try:
            output, projection_diagnostics = simultaneous_mean_projection(
                output, public_card, public_schema
            )
        finally:
            public_card.numeric_moments = plain_moments

    invariant_columns = list(public_schema.categorical_cols) + [
        public_schema.target_col
    ]
    if "synthetic_id" in frame.columns:
        invariant_columns.insert(0, "synthetic_id")
    if len(output) != len(frame):
        raise RuntimeError("numeric arm changed the synthetic row count")
    _assert_columns_unchanged(frame, output, invariant_columns)
    if _card_bytes(public_card) != source_card_bytes:
        raise RuntimeError("numeric arm mutated the serialized Card")
    if _schema_bytes(public_schema) != source_schema_bytes:
        raise RuntimeError("numeric arm mutated public schema metadata")

    numeric_diagnostics = sampler.diagnostics.to_dict()
    accessed = set(numeric_diagnostics["accessed_moment_fields"]).union(
        projection_accessed
    )
    allowed = MOMENT_FIELD_ALLOWLIST.union(
        set(public_schema.categorical_cols + [public_schema.target_col])
    )
    forbidden = sorted(accessed.difference(allowed))
    if forbidden:
        raise RuntimeError(f"numeric arm accessed forbidden Card fields: {forbidden}")
    source_fields = set(card.to_dict())
    after_fields = set(public_card.to_dict())
    manifest = {
        "protocol": PROTOCOL_VERSION,
        "numeric_arm_code": spec.code,
        "numeric_arm_name": spec.method_name,
        "card_sha256": hashlib.sha256(source_card_bytes).hexdigest(),
        "schema_sha256": hashlib.sha256(source_schema_bytes).hexdigest(),
        "card_bytes": len(source_card_bytes),
        "input_card_artifact_count": 1,
        "extra_card_field_count": len(after_fields.difference(source_fields)),
        "sidecar_bytes": 0,
        "raw_train_received": False,
        "heldout_received": False,
        "base_synthetic_frame_is_internal": True,
        "categorical_target_rows_unchanged": True,
        "card_bytes_unchanged": True,
        "schema_bytes_unchanged": True,
        "moment_field_allowlist_respected": True,
        "projection_field_access_instrumented": bool(
            spec.simultaneous_projection
        ),
        "projection_accessed_moment_fields": sorted(projection_accessed),
        "numeric_seed": numeric_seed,
        "feature_subset": list(feature_subset),
        "simultaneous_projection": spec.simultaneous_projection,
    }
    return NumericArmApplication(
        frame=output,
        manifest=manifest,
        numeric_diagnostics=numeric_diagnostics,
        projection_diagnostics=projection_diagnostics,
    )


@dataclass
class CombinedArmBundle:
    frames: Mapping[str, pd.DataFrame]
    manifests: Mapping[str, Mapping[str, Any]]
    stage_seconds: Mapping[str, float]
    numeric_arm: NumericArmSpec


def _base_manifest(
    *,
    role: str,
    card: SummaryCard,
    schema: DatasetSpec,
    card_before: bytes,
    state_count: int | None = None,
    max_cells: int | None = None,
) -> dict[str, Any]:
    after = _card_bytes(card)
    return {
        "protocol": PROTOCOL_VERSION,
        "role": role,
        "card_sha256": hashlib.sha256(card_before).hexdigest(),
        "schema_sha256": canonical_sha256(schema.to_dict()),
        "card_bytes": len(card_before),
        "input_card_artifact_count": 1,
        "extra_card_field_count": 0,
        "sidecar_bytes": 0,
        "raw_train_received": False,
        "heldout_received": False,
        "card_bytes_unchanged": after == card_before,
        "schema_bytes_unchanged": True,
        "state_count": state_count,
        "max_cells": max_cells,
    }


def build_four_arm_bundle(
    card: SummaryCard,
    schema: DatasetSpec,
    *,
    numeric_arm: str,
    n: int | None = None,
    synthesis_seed: int = 0,
    max_cells: int = 200_000,
) -> CombinedArmBundle:
    """Build A, categorical-B, numeric-only, and composed B+numeric arms."""

    selected = resolve_numeric_arm(numeric_arm)
    source_card_bytes = _card_bytes(card)
    source_schema_bytes = _schema_bytes(schema)
    n = int(card.n if n is None else n)

    current_card = json_roundtrip_card(card)
    started = time.perf_counter()
    current = SummitLAGenerator(current_card, seed=int(synthesis_seed)).generate(n=n)
    current_seconds = time.perf_counter() - started
    current_manifest = _base_manifest(
        role="current_A",
        card=current_card,
        schema=schema,
        card_before=source_card_bytes,
    )

    controlled_card = json_roundtrip_card(card)
    started = time.perf_counter()
    controlled_generator = SameCardControlledGenerator(
        controlled_card,
        seed=int(synthesis_seed),
        max_cells=max_cells,
    )
    controlled = controlled_generator.generate(n=n)
    controlled_seconds = time.perf_counter() - started
    controlled_manifest = _base_manifest(
        role="categorical_B",
        card=controlled_card,
        schema=schema,
        card_before=source_card_bytes,
        state_count=len(controlled_generator.fit.states),
        max_cells=max_cells,
    )
    controlled_manifest.update(controlled_generator.last_diagnostics)

    started = time.perf_counter()
    numeric_only = apply_numeric_arm(
        current,
        json_roundtrip_card(card),
        json_roundtrip_schema(schema),
        arm_name=selected.code,
        synthesis_seed=synthesis_seed,
    )
    numeric_seconds = time.perf_counter() - started
    started = time.perf_counter()
    combined = apply_numeric_arm(
        controlled,
        json_roundtrip_card(card),
        json_roundtrip_schema(schema),
        arm_name=selected.code,
        synthesis_seed=synthesis_seed,
    )
    combined_numeric_seconds = time.perf_counter() - started

    method_numeric = f"N_numeric_best__{selected.method_name}"
    method_combined = f"BN_combined__{selected.method_name}"
    frames = {
        "A_current_summit": current,
        "B_categorical_controlled": controlled,
        method_numeric: numeric_only.frame,
        method_combined: combined.frame,
    }
    manifests = {
        "A_current_summit": current_manifest,
        "B_categorical_controlled": controlled_manifest,
        method_numeric: numeric_only.manifest,
        method_combined: combined.manifest,
    }
    hashes = {str(manifest["card_sha256"]) for manifest in manifests.values()}
    if hashes != {hashlib.sha256(source_card_bytes).hexdigest()}:
        raise RuntimeError("four-arm bundle did not receive byte-identical Cards")
    if any(int(manifest["extra_card_field_count"]) for manifest in manifests.values()):
        raise RuntimeError("a factorial arm added a Card field")
    if any(int(manifest["sidecar_bytes"]) for manifest in manifests.values()):
        raise RuntimeError("a factorial arm received a sidecar")
    if not all(
        bool(manifest["card_bytes_unchanged"])
        for manifest in manifests.values()
    ):
        raise RuntimeError("a factorial arm mutated its serialized Card")
    if _schema_bytes(schema) != source_schema_bytes:
        raise RuntimeError("bundle construction mutated schema metadata")

    invariant = list(schema.categorical_cols) + [schema.target_col]
    _assert_columns_unchanged(current, numeric_only.frame, invariant)
    _assert_columns_unchanged(controlled, combined.frame, invariant)
    return CombinedArmBundle(
        frames=frames,
        manifests=manifests,
        stage_seconds={
            "A_current_summit": current_seconds,
            "B_categorical_controlled": controlled_seconds,
            method_numeric: numeric_seconds,
            method_combined: combined_numeric_seconds,
            "N_numeric_base_current_seconds": current_seconds,
            "BN_combined_base_categorical_seconds": controlled_seconds,
        },
        numeric_arm=selected,
    )
