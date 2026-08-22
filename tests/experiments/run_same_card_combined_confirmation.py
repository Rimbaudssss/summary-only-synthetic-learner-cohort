"""Dry-by-default runner for the tests-only same-Card factorial confirmation.

No experiment runs unless both ``--matrix-manifest`` and
``--execute-confirmation`` are supplied.  The frozen manifest must name one
numeric T/B/C/M/D arm and a natural-key matrix disjoint from its declared seen
exploratory matrix.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TESTS_ROOT = REPOSITORY_ROOT / "tests"
RESULTS_ROOT = TESTS_ROOT / "experimental_results"
for path in (REPOSITORY_ROOT, TESTS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_numeric import canonical_json  # noqa: E402
from experiments.factorized_ipf import public_schema_fds  # noqa: E402
from experiments.run_same_card_controlled_ipf import _coerce  # noqa: E402
from experiments.same_card_combined import (  # noqa: E402
    PROTOCOL_VERSION,
    build_four_arm_bundle,
    numeric_arm_catalog,
    resolve_numeric_arm,
)
from experiments.same_card_controlled_ipf import (  # noqa: E402
    functional_dependency_violation_rate,
    released_count_errors,
)
from run_same_card_numeric_experiment import (  # noqa: E402
    released_card_numeric_fidelity,
)
from summit_la.config import DatasetSpec, DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.metrics import dashboard_fidelity, summary_fidelity  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


CONFIRMATION_PROTOCOL = "tests-only-same-card-factorial-confirmation-v1"
METHOD_ROLES = ("A", "B", "N", "BN")
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
EVALUATION_METRICS = (
    *UTILITY_METRICS,
    "summary_l1_mean",
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "fd_violation_rate",
    "released_count_residual_max",
)
CONTRAST_NAMES = frozenset(
    {
        "categorical_B_minus_A",
        "numeric_on_A",
        "numeric_on_B",
        "categorical_under_numeric",
        "combined_BN_minus_A",
        "factorial_interaction",
    }
)
GATE_OPERATORS = frozenset({">", ">=", "<=", "=="})


@dataclass(frozen=True)
class MatrixAxes:
    weeks: tuple[int, ...]
    split_seeds: tuple[int, ...]
    synthesis_seed_offsets: tuple[int, ...]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "MatrixAxes":
        axes = cls(
            weeks=tuple(sorted(int(value) for value in payload.get("weeks", []))),
            split_seeds=tuple(
                sorted(int(value) for value in payload.get("split_seeds", []))
            ),
            synthesis_seed_offsets=tuple(
                sorted(
                    int(value)
                    for value in payload.get("synthesis_seed_offsets", [])
                )
            ),
        )
        for name, values in axes.__dict__.items():
            if not values:
                raise ValueError(f"confirmation matrix axis {name} is empty")
            if len(values) != len(set(values)):
                raise ValueError(f"confirmation matrix axis {name} has duplicates")
        return axes

    def cells(self) -> set[tuple[int, int, int]]:
        return {
            (week, split_seed, offset)
            for week in self.weeks
            for split_seed in self.split_seeds
            for offset in self.synthesis_seed_offsets
        }

    def to_dict(self) -> dict[str, list[int]]:
        return {
            "weeks": list(self.weeks),
            "split_seeds": list(self.split_seeds),
            "synthesis_seed_offsets": list(self.synthesis_seed_offsets),
        }


@dataclass(frozen=True)
class SelectionArtifact:
    path: str
    sha256: str

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "SelectionArtifact":
        artifact = cls(
            path=str(payload.get("path", "")),
            sha256=str(payload.get("sha256", "")).lower(),
        )
        if not artifact.path:
            raise ValueError("selection artifact path is empty")
        if not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256):
            raise ValueError("selection artifact SHA256 must contain 64 hex digits")
        return artifact

    def resolved_path(self) -> Path:
        candidate = (REPOSITORY_ROOT / self.path).resolve()
        try:
            candidate.relative_to(RESULTS_ROOT.resolve())
        except ValueError as error:
            raise ValueError(
                "selection artifact must remain below tests/experimental_results"
            ) from error
        return candidate

    def verify(self) -> None:
        candidate = self.resolved_path()
        if not candidate.is_file():
            raise FileNotFoundError(f"selection artifact is missing: {candidate}")
        observed = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if observed != self.sha256:
            raise ValueError(
                f"selection artifact hash changed for {self.path}: "
                f"expected {self.sha256}, observed {observed}"
            )

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ImplementationArtifact:
    path: str
    sha256: str

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ImplementationArtifact":
        artifact = cls(
            path=str(payload.get("path", "")),
            sha256=str(payload.get("sha256", "")).lower(),
        )
        if not artifact.path:
            raise ValueError("implementation artifact path is empty")
        if not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256):
            raise ValueError("implementation artifact SHA256 must contain 64 hex digits")
        return artifact

    def resolved_path(self) -> Path:
        candidate = (REPOSITORY_ROOT / self.path).resolve()
        try:
            candidate.relative_to(TESTS_ROOT.resolve())
        except ValueError as error:
            raise ValueError(
                "implementation artifact must remain below tests"
            ) from error
        if candidate.suffix.lower() != ".py":
            raise ValueError("implementation artifact must be a Python source file")
        return candidate

    def verify(self) -> None:
        candidate = self.resolved_path()
        if not candidate.is_file():
            raise FileNotFoundError(f"implementation artifact is missing: {candidate}")
        observed = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if observed != self.sha256:
            raise ValueError(
                f"implementation artifact hash changed for {self.path}: "
                f"expected {self.sha256}, observed {observed}"
            )

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class ConfirmationMatrix:
    matrix_id: str
    numeric_arm: str
    axes: MatrixAxes
    seen_axes: MatrixAxes
    selection_artifacts: tuple[SelectionArtifact, ...]
    implementation_artifacts: tuple[ImplementationArtifact, ...]
    gates: tuple[Mapping[str, Any], ...]
    selection_frozen_before_confirmation: bool
    unseen_confirmation: bool
    test_size: float = 0.30
    min_cell: int = 10
    max_cells: int = 200_000
    model: str = "logistic"
    scope_note: str = (
        "Internal unseen-seed confirmation only; not an external independent cohort."
    )

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ConfirmationMatrix":
        required = {
            "matrix_id",
            "numeric_arm",
            "axes",
            "seen_exploratory_axes",
            "selection_artifacts",
            "implementation_artifacts",
            "gates",
            "selection_frozen_before_confirmation",
            "unseen_confirmation",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(f"confirmation manifest is missing fields: {missing}")
        selected = resolve_numeric_arm(str(payload["numeric_arm"]))
        matrix = cls(
            matrix_id=str(payload["matrix_id"]),
            numeric_arm=selected.code,
            axes=MatrixAxes.from_mapping(payload["axes"]),
            seen_axes=MatrixAxes.from_mapping(payload["seen_exploratory_axes"]),
            selection_artifacts=tuple(
                SelectionArtifact.from_mapping(value)
                for value in payload["selection_artifacts"]
            ),
            implementation_artifacts=tuple(
                ImplementationArtifact.from_mapping(value)
                for value in payload["implementation_artifacts"]
            ),
            gates=tuple(dict(value) for value in payload["gates"]),
            selection_frozen_before_confirmation=bool(
                payload["selection_frozen_before_confirmation"]
            ),
            unseen_confirmation=bool(payload["unseen_confirmation"]),
            test_size=float(payload.get("test_size", 0.30)),
            min_cell=int(payload.get("min_cell", 10)),
            max_cells=int(payload.get("max_cells", 200_000)),
            model=str(payload.get("model", "logistic")),
            scope_note=str(
                payload.get(
                    "scope_note",
                    "Internal unseen-seed confirmation only; not an external "
                    "independent cohort.",
                )
            ),
        )
        matrix.validate()
        return matrix

    def validate(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", self.matrix_id):
            raise ValueError("matrix_id must be a short filesystem-safe label")
        if len(self.selection_artifacts) < 1:
            raise ValueError("at least one frozen selection artifact is required")
        if len({artifact.path for artifact in self.selection_artifacts}) != len(
            self.selection_artifacts
        ):
            raise ValueError("selection artifact paths must be unique")
        if len(self.implementation_artifacts) < 1:
            raise ValueError("at least one frozen implementation artifact is required")
        if len({artifact.path for artifact in self.implementation_artifacts}) != len(
            self.implementation_artifacts
        ):
            raise ValueError("implementation artifact paths must be unique")
        gate_names = [str(gate.get("name", "")) for gate in self.gates]
        if not gate_names or any(not name for name in gate_names):
            raise ValueError("every preregistered gate must have a name")
        if len(gate_names) != len(set(gate_names)):
            raise ValueError("preregistered gate names must be unique")
        for gate in self.gates:
            name = str(gate["name"])
            kind = str(gate.get("kind", ""))
            if kind == "protocol_all_pass":
                continue
            if kind in {"contrast_overall", "contrast_each_week"}:
                if str(gate.get("contrast", "")) not in CONTRAST_NAMES:
                    raise ValueError(f"gate {name} has an unknown contrast")
            elif kind == "roles_all_runs_max":
                roles = tuple(str(value) for value in gate.get("roles", []))
                if not roles or not set(roles).issubset(METHOD_ROLES):
                    raise ValueError(f"gate {name} has invalid method roles")
            else:
                raise ValueError(f"gate {name} has unsupported kind {kind!r}")
            if str(gate.get("metric", "")) not in EVALUATION_METRICS:
                raise ValueError(f"gate {name} has an unknown metric")
            if str(gate.get("operator", "")) not in GATE_OPERATORS:
                raise ValueError(f"gate {name} has an unsupported operator")
            try:
                threshold = float(gate["threshold"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"gate {name} has an invalid threshold") from error
            if not np.isfinite(threshold):
                raise ValueError(f"gate {name} threshold must be finite")
        if not self.selection_frozen_before_confirmation:
            raise ValueError("numeric arm selection must be frozen before confirmation")
        if not self.unseen_confirmation:
            raise ValueError("manifest must explicitly declare an unseen confirmation")
        overlap = self.axes.cells().intersection(self.seen_axes.cells())
        if overlap:
            sample = sorted(overlap)[:3]
            raise ValueError(f"confirmation natural keys overlap seen cells: {sample}")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must lie strictly between zero and one")
        if self.min_cell < 1 or self.max_cells < 1:
            raise ValueError("min_cell and max_cells must be positive")
        if self.model != "logistic":
            raise ValueError("the frozen factorial protocol uses logistic only")
        if "not an external independent cohort" not in self.scope_note:
            raise ValueError(
                "scope_note must state that this is not an external independent cohort"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "matrix_id": self.matrix_id,
            "numeric_arm": self.numeric_arm,
            "numeric_arm_name": resolve_numeric_arm(self.numeric_arm).method_name,
            "axes": self.axes.to_dict(),
            "seen_exploratory_axes": self.seen_axes.to_dict(),
            "selection_artifacts": [
                artifact.to_dict() for artifact in self.selection_artifacts
            ],
            "implementation_artifacts": [
                artifact.to_dict() for artifact in self.implementation_artifacts
            ],
            "gates": [dict(gate) for gate in self.gates],
            "selection_frozen_before_confirmation": (
                self.selection_frozen_before_confirmation
            ),
            "unseen_confirmation": self.unseen_confirmation,
            "test_size": self.test_size,
            "min_cell": self.min_cell,
            "max_cells": self.max_cells,
            "model": self.model,
            "scope_note": self.scope_note,
        }

    def verify_frozen_artifacts(self) -> None:
        for artifact in self.selection_artifacts:
            artifact.verify()
        for artifact in self.implementation_artifacts:
            artifact.verify()


def load_confirmation_matrix(path: Path) -> ConfirmationMatrix:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError("confirmation manifest must be a JSON object")
    return ConfirmationMatrix.from_mapping(payload)


def protocol_dry_run(matrix: ConfirmationMatrix | None = None) -> dict[str, Any]:
    return {
        "status": (
            "validated_manifest_waiting_for_execute_flag"
            if matrix is not None
            else "awaiting_frozen_numeric_arm_and_unseen_matrix"
        ),
        "protocol": CONFIRMATION_PROTOCOL,
        "generator_protocol": PROTOCOL_VERSION,
        "production_modified": False,
        "formal_results_written": False,
        "candidate_numeric_arms": numeric_arm_catalog(),
        "four_method_roles": {
            "A": "current SUMMIT-S4",
            "B": "same-card controlled categorical + current numeric",
            "N": "current categorical + frozen numeric arm",
            "BN": "same controlled categorical skeleton + frozen numeric arm",
        },
        "strict_release_boundary": {
            "byte_identical_serialized_card": True,
            "extra_card_fields": 0,
            "sidecar_bytes": 0,
            "raw_train_received_by_generator": False,
            "heldout_received_by_generator": False,
            "rank_spearman_sidecar_allowed": False,
        },
        "required_confirmation_manifest_shape": {
            "matrix_id": "filesystem-safe-label",
            "numeric_arm": "one of T/B/C/M/D after selection is frozen",
            "axes": {
                "weeks": [4, 8, 12],
                "split_seeds": ["unseen integer seeds"],
                "synthesis_seed_offsets": ["unseen integer offsets"],
            },
            "seen_exploratory_axes": {
                "weeks": [4, 8, 12],
                "split_seeds": [0, 1, 2, 3, 4],
                "synthesis_seed_offsets": [0, 10_000, 20_000],
            },
            "selection_artifacts": [
                {
                    "path": "tests/experimental_results/.../REPORT.md",
                    "sha256": "64-hex digest",
                }
            ],
            "implementation_artifacts": [
                {
                    "path": "tests/.../bound_implementation.py",
                    "sha256": "64-hex digest",
                }
            ],
            "gates": [
                {
                    "name": "preregistered gate name",
                    "kind": "supported machine-evaluated gate kind",
                }
            ],
            "selection_frozen_before_confirmation": True,
            "unseen_confirmation": True,
        },
        "validated_matrix": matrix.to_dict() if matrix is not None else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-manifest", type=Path)
    parser.add_argument("--execute-confirmation", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def _serialized_card(card: SummaryCard) -> tuple[bytes, str]:
    encoded = canonical_json(card.to_dict()).encode("utf-8")
    return encoded, hashlib.sha256(encoded).hexdigest()


def _serialized_schema(schema: DatasetSpec) -> tuple[bytes, str]:
    encoded = canonical_json(schema.to_dict()).encode("utf-8")
    return encoded, hashlib.sha256(encoded).hexdigest()


def _finite_mean(records: Sequence[Mapping[str, Any]], key: str) -> float:
    values = pd.to_numeric(
        pd.Series([record.get(key, np.nan) for record in records]),
        errors="coerce",
    )
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else float("nan")


def _categorical_signature(frame: pd.DataFrame, schema: DatasetSpec) -> str:
    columns = list(schema.categorical_cols) + [schema.target_col]
    hashed = pd.util.hash_pandas_object(
        frame[columns].reset_index(drop=True), index=True
    ).to_numpy(dtype=np.uint64)
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _evaluate(
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    card: SummaryCard,
    schema: DatasetSpec,
    *,
    split_seed: int,
) -> dict[str, float]:
    _, utility, _ = train_and_evaluate(
        synthetic,
        test,
        schema,
        model_name="logistic",
        random_state=split_seed,
    )
    summaries = summary_fidelity(synthetic, card)
    numeric = released_card_numeric_fidelity(synthetic, card)
    dashboard = dashboard_fidelity(train, synthetic, schema, min_group_n=10)
    residuals = released_count_errors(synthetic, card)
    fd_rate = functional_dependency_violation_rate(
        synthetic, public_schema_fds(card, schema_name="oulad")
    )
    return {
        **{metric: float(utility[metric]) for metric in UTILITY_METRICS},
        "summary_l1_mean": _finite_mean(summaries, "normalized_l1"),
        **{key: float(value) for key, value in numeric.items()},
        "dashboard_risk_mae_mean": _finite_mean(dashboard, "risk_mae"),
        "dashboard_risk_spearman_mean": _finite_mean(
            dashboard, "risk_spearman"
        ),
        "fd_violation_rate": float(fd_rate),
        "released_count_residual_max": float(residuals["error"].abs().max()),
    }


def _method_roles(methods: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for method in methods:
        if method == "A_current_summit":
            result["A"] = method
        elif method == "B_categorical_controlled":
            result["B"] = method
        elif method.startswith("N_numeric_best__"):
            result["N"] = method
        elif method.startswith("BN_combined__"):
            result["BN"] = method
    if set(result) != set(METHOD_ROLES):
        raise RuntimeError(f"four method roles are incomplete: {result}")
    return result


def _factorial_contrasts(runs: pd.DataFrame) -> pd.DataFrame:
    key = ["week", "split_seed", "synthesis_seed_offset"]
    rows: list[dict[str, Any]] = []
    for natural_key, group in runs.groupby(key, sort=True):
        roles = _method_roles(group["method"].tolist())
        indexed = group.set_index("method")
        definitions = {
            "categorical_B_minus_A": ("B", "A", None),
            "numeric_on_A": ("N", "A", None),
            "numeric_on_B": ("BN", "B", None),
            "categorical_under_numeric": ("BN", "N", None),
            "combined_BN_minus_A": ("BN", "A", None),
            "factorial_interaction": ("BN", "B", ("N", "A")),
        }
        for name, (left, right, subtract) in definitions.items():
            row = {
                **dict(zip(key, map(int, natural_key))),
                "contrast": name,
                "left_role": left,
                "right_role": right,
            }
            for metric in EVALUATION_METRICS:
                delta = float(
                    indexed.loc[roles[left], metric]
                    - indexed.loc[roles[right], metric]
                )
                if subtract is not None:
                    other_left, other_right = subtract
                    delta -= float(
                        indexed.loc[roles[other_left], metric]
                        - indexed.loc[roles[other_right], metric]
                    )
                row[f"delta_{metric}"] = delta
            rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (week, method), group in runs.groupby(["week", "method"], sort=True):
        row: dict[str, Any] = {
            "week": int(week),
            "method": method,
            "n_runs": int(len(group)),
            "n_split_seeds": int(group["split_seed"].nunique()),
            "n_offsets": int(group["synthesis_seed_offset"].nunique()),
        }
        for metric in EVALUATION_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_contrasts(contrasts: pd.DataFrame) -> pd.DataFrame:
    delta_columns = [f"delta_{metric}" for metric in EVALUATION_METRICS]
    split = contrasts.groupby(
        ["week", "contrast", "split_seed"], as_index=False
    )[delta_columns].mean()
    rows: list[dict[str, Any]] = []
    for (week, contrast), group in split.groupby(
        ["week", "contrast"], sort=True
    ):
        row: dict[str, Any] = {
            "week": int(week),
            "contrast": contrast,
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for column in delta_columns:
            values = group[column]
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_sd_across_splits"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_contrasts_overall(contrasts: pd.DataFrame) -> pd.DataFrame:
    delta_columns = [f"delta_{metric}" for metric in EVALUATION_METRICS]
    split = contrasts.groupby(["contrast", "split_seed"], as_index=False)[
        delta_columns
    ].mean()
    rows: list[dict[str, Any]] = []
    for contrast, group in split.groupby("contrast", sort=True):
        row: dict[str, Any] = {
            "contrast": contrast,
            "n_independent_split_seeds": int(group["split_seed"].nunique()),
        }
        for column in delta_columns:
            values = group[column]
            row[f"{column}_mean"] = float(values.mean())
            row[f"{column}_sd_across_splits"] = float(values.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def _compare_gate(observed: float, operator: str, threshold: float) -> bool:
    if not np.isfinite(observed):
        return False
    if operator == ">":
        return bool(observed > threshold)
    if operator == ">=":
        return bool(observed >= threshold)
    if operator == "<=":
        return bool(observed <= threshold)
    if operator == "==":
        return bool(observed == threshold)
    raise ValueError(f"unsupported gate operator: {operator}")


def _evaluate_gates(
    gates: Sequence[Mapping[str, Any]],
    runs: pd.DataFrame,
    contrast_week: pd.DataFrame,
    contrast_overall: pd.DataFrame,
    protocol_checks: Mapping[str, bool],
) -> list[dict[str, Any]]:
    role_methods = _method_roles(runs["method"].unique().tolist())
    results: list[dict[str, Any]] = []
    for gate in gates:
        name = str(gate["name"])
        kind = str(gate.get("kind", ""))
        result: dict[str, Any] = {"name": name, "kind": kind}
        if kind == "protocol_all_pass":
            expected_false = {
                "heldout_used_for_selection",
                "rank_spearman_sidecar_used",
                "learner_or_synthetic_rows_saved",
            }
            passed = all(
                (not bool(value)) if key in expected_false else bool(value)
                for key, value in protocol_checks.items()
            )
            result.update(
                {
                    "passed": bool(passed),
                    "observed": dict(protocol_checks),
                    "expected": "all positive checks true and prohibited-use checks false",
                }
            )
        elif kind in {"contrast_overall", "contrast_each_week"}:
            contrast = str(gate["contrast"])
            metric = str(gate["metric"])
            operator = str(gate["operator"])
            threshold = float(gate["threshold"])
            column = f"delta_{metric}_mean"
            source = contrast_overall if kind == "contrast_overall" else contrast_week
            selected = source.loc[source["contrast"].eq(contrast)]
            if selected.empty or column not in selected:
                raise ValueError(f"gate {name} references unavailable {contrast}/{metric}")
            values = selected[column].to_numpy(dtype=float)
            passed_values = [
                _compare_gate(value, operator, threshold) for value in values
            ]
            observed: Any
            if kind == "contrast_each_week":
                observed = {
                    str(int(week)): float(value)
                    for week, value in zip(selected["week"], values)
                }
            else:
                if len(values) != 1:
                    raise RuntimeError(f"overall gate {name} is not scalar")
                observed = float(values[0])
            result.update(
                {
                    "passed": bool(all(passed_values)),
                    "observed": observed,
                    "operator": operator,
                    "threshold": threshold,
                    "contrast": contrast,
                    "metric": metric,
                }
            )
        elif kind == "roles_all_runs_max":
            roles = tuple(str(value) for value in gate["roles"])
            metric = str(gate["metric"])
            operator = str(gate["operator"])
            threshold = float(gate["threshold"])
            methods = [role_methods[role] for role in roles]
            values = pd.to_numeric(
                runs.loc[runs["method"].isin(methods), metric], errors="coerce"
            )
            observed = float(values.max())
            result.update(
                {
                    "passed": _compare_gate(observed, operator, threshold),
                    "observed": observed,
                    "operator": operator,
                    "threshold": threshold,
                    "roles": list(roles),
                    "metric": metric,
                }
            )
        else:
            raise ValueError(f"unsupported preregistered gate kind: {kind!r}")
        results.append(result)
    return results


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: _json_value(value) for key, value in row.items()}
        for row in frame.to_dict(orient="records")
    ]


def _write_outputs(
    output_dir: Path,
    matrix: ConfirmationMatrix,
    runs: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    aggregate = _aggregate_runs(runs)
    contrasts = _factorial_contrasts(runs)
    contrast_aggregate = _aggregate_contrasts(contrasts)
    contrast_overall = _aggregate_contrasts_overall(contrasts)
    for name, frame in {
        "runs.csv": runs,
        "input_audit.csv": audit,
        "aggregate.csv": aggregate,
        "factorial_contrasts.csv": contrasts,
        "factorial_contrast_split_aggregate.csv": contrast_aggregate,
        "factorial_contrast_overall_split_aggregate.csv": contrast_overall,
    }.items():
        frame.to_csv(output_dir / name, index=False)
    protocol_checks = {
        "natural_keys_unique": not runs.duplicated(
            ["week", "split_seed", "synthesis_seed_offset", "method"]
        ).any(),
        "four_methods_per_cell": bool(
            runs.groupby(["week", "split_seed", "synthesis_seed_offset"])[
                "method"
            ].nunique().eq(4).all()
        ),
        "byte_identical_card_hash": bool(
            runs.groupby(["week", "split_seed", "synthesis_seed_offset"])[
                "card_sha256"
            ].nunique().eq(1).all()
        ),
        "zero_extra_card_fields": bool(runs["extra_card_field_count"].eq(0).all()),
        "zero_sidecar_bytes": bool(runs["sidecar_bytes"].eq(0).all()),
        "card_bytes_unchanged": bool(runs["card_bytes_unchanged"].all()),
        "learner_disjoint": bool(runs["learner_overlap_count"].eq(0).all()),
        "A_and_N_share_categorical_skeleton": bool(
            audit["A_equals_N_categorical_signature"].all()
        ),
        "B_and_BN_share_categorical_skeleton": bool(
            audit["B_equals_BN_categorical_signature"].all()
        ),
        "selection_artifacts_verified": True,
        "implementation_artifacts_verified": True,
        "confirmation_cells_unseen": bool(
            matrix.axes.cells().isdisjoint(matrix.seen_axes.cells())
        ),
        "utility_metrics_finite": bool(
            np.isfinite(runs[list(UTILITY_METRICS)].to_numpy(dtype=float)).all()
        ),
        "heldout_used_for_selection": False,
        "rank_spearman_sidecar_used": False,
        "learner_or_synthetic_rows_saved": False,
    }
    gate_results = _evaluate_gates(
        matrix.gates,
        runs,
        contrast_aggregate,
        contrast_overall,
        protocol_checks,
    )
    gate_frame = pd.DataFrame(
        [
            {
                **result,
                "observed": json.dumps(
                    result.get("observed"),
                    sort_keys=True,
                    ensure_ascii=False,
                ),
            }
            for result in gate_results
        ]
    )
    gate_frame.to_csv(output_dir / "gate_results.csv", index=False)
    payload = {
        "status": (
            "tests_only_unseen_confirmation_all_gates_passed"
            if all(result["passed"] for result in gate_results)
            else "tests_only_unseen_confirmation_gate_failure"
        ),
        "protocol": CONFIRMATION_PROTOCOL,
        "matrix": matrix.to_dict(),
        "frozen_matrix_sha256": hashlib.sha256(
            canonical_json(matrix.to_dict()).encode("utf-8")
        ).hexdigest(),
        "protocol_checks": protocol_checks,
        "input_audit": _records(audit),
        "aggregate": _records(aggregate),
        "factorial_contrast_split_aggregate": _records(contrast_aggregate),
        "factorial_contrast_overall_split_aggregate": _records(
            contrast_overall
        ),
        "gate_results": gate_results,
    }
    (output_dir / "report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    utility_columns = [
        "week",
        "contrast",
        "n_independent_split_seeds",
        "delta_auroc_mean",
        "delta_auroc_sd_across_splits",
        "delta_auprc_mean",
        "delta_top10_recall_mean",
        "delta_ece_mean",
    ]
    lines = [
        "# Same-Card categorical × numeric confirmation",
        "",
        f"Frozen numeric arm: `{resolve_numeric_arm(matrix.numeric_arm).method_name}`.",
        matrix.scope_note,
        "The same serialized S4 Card bytes and public schema are used by all four",
        "arms. No sidecar or added release field is permitted.",
        "",
        "## Factorial paired contrasts",
        "",
        contrast_aggregate[utility_columns].to_markdown(index=False, floatfmt=".6f"),
        "",
        "Offsets are averaged within each split before the five-or-more split seeds",
        "are treated as independent units. `factorial_interaction` is",
        "(BN - B) - (N - A). Held-out data are evaluator-only.",
        "",
        "## Overall paired contrasts",
        "",
        contrast_overall[
            [
                "contrast",
                "n_independent_split_seeds",
                "delta_auroc_mean",
                "delta_auroc_sd_across_splits",
                "delta_auprc_mean",
                "delta_top10_recall_mean",
                "delta_ece_mean",
            ]
        ].to_markdown(index=False, floatfmt=".6f"),
        "",
        "Overall contrasts first average all weeks and offsets within each split.",
        "",
        "## Preregistered gates",
        "",
        gate_frame[["name", "kind", "passed", "observed"]].to_markdown(
            index=False
        ),
        "",
        "## Protocol checks",
        "",
        pd.DataFrame([protocol_checks]).to_markdown(index=False),
    ]
    (output_dir / "REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def execute_confirmation(
    matrix: ConfirmationMatrix,
    output_dir: Path,
) -> None:
    matrix.verify_frozen_artifacts()
    resolved_output = output_dir.resolve()
    try:
        resolved_output.relative_to(RESULTS_ROOT.resolve())
    except ValueError as error:
        raise ValueError(
            f"output directory must remain below {RESULTS_ROOT}"
        ) from error
    if resolved_output.exists() and any(resolved_output.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {resolved_output}")
    resolved_output.mkdir(parents=True, exist_ok=True)

    run_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    total_cells = len(matrix.axes.cells())
    cell_index = 0
    print(
        f"[same-card-combined] start matrix={matrix.matrix_id} "
        f"numeric_arm={resolve_numeric_arm(matrix.numeric_arm).method_name} "
        f"cells={total_cells} runs={total_cells * 4}",
        flush=True,
    )
    for week in matrix.axes.weeks:
        frame, schema = load_processed(
            REPOSITORY_ROOT / "data" / "processed" / f"oulad_week{week}.csv",
            REPOSITORY_ROOT / "data" / "processed" / f"oulad_week{week}.meta.json",
        )
        for split_seed in matrix.axes.split_seeds:
            train, test = binary_group_train_test_split(
                frame,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=matrix.test_size,
                seed=split_seed,
                positive_label=schema.positive_label,
            )
            train, test = _coerce(train, schema), _coerce(test, schema)
            overlap = len(
                set(train[schema.split_group_col].astype(str)).intersection(
                    test[schema.split_group_col].astype(str)
                )
            )
            if overlap:
                raise RuntimeError(f"learner-disjoint split failed: {overlap}")
            institution_card, _ = build_summary_card(
                train,
                schema,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=matrix.min_cell,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            card_bytes, card_hash = _serialized_card(institution_card)
            schema_bytes, schema_hash = _serialized_schema(schema)
            public_payload = json.loads(card_bytes.decode("utf-8"))
            public_schema_payload = json.loads(schema_bytes.decode("utf-8"))
            for offset in matrix.axes.synthesis_seed_offsets:
                cell_index += 1
                synthesis_seed = int(split_seed + offset)
                print(
                    f"[same-card-combined] cell={cell_index}/{total_cells} "
                    f"week={week} split={split_seed} offset={offset} generate",
                    flush=True,
                )
                public_card = SummaryCard.from_dict(public_payload)
                public_schema = DatasetSpec.from_dict(public_schema_payload)
                bundle = build_four_arm_bundle(
                    public_card,
                    public_schema,
                    numeric_arm=matrix.numeric_arm,
                    n=len(train),
                    synthesis_seed=synthesis_seed,
                    max_cells=matrix.max_cells,
                )
                roles = _method_roles(list(bundle.frames))
                signatures = {
                    method: _categorical_signature(synthetic, schema)
                    for method, synthetic in bundle.frames.items()
                }
                if signatures[roles["A"]] != signatures[roles["N"]]:
                    raise RuntimeError("numeric-only arm changed current categorical rows")
                if signatures[roles["B"]] != signatures[roles["BN"]]:
                    raise RuntimeError("combined arm changed controlled categorical rows")
                for role, method in roles.items():
                    print(
                        f"[same-card-combined] cell={cell_index}/{total_cells} "
                        f"role={role} evaluate",
                        flush=True,
                    )
                    synthetic = _coerce(bundle.frames[method], schema)
                    evaluated = _evaluate(
                        synthetic,
                        train,
                        test,
                        public_card,
                        schema,
                        split_seed=split_seed,
                    )
                    manifest = bundle.manifests[method]
                    numeric_stage = (
                        float(bundle.stage_seconds[method])
                        if role in {"N", "BN"}
                        else 0.0
                    )
                    base_stage = float(
                        bundle.stage_seconds[
                            roles["A"] if role in {"A", "N"} else roles["B"]
                        ]
                    )
                    run_rows.append(
                        {
                            "protocol": CONFIRMATION_PROTOCOL,
                            "matrix_id": matrix.matrix_id,
                            "week": int(week),
                            "split_seed": int(split_seed),
                            "synthesis_seed_offset": int(offset),
                            "synthesis_seed": synthesis_seed,
                            "method_role": role,
                            "method": method,
                            "numeric_arm": bundle.numeric_arm.method_name,
                            "n_train": int(len(train)),
                            "n_test": int(len(test)),
                            "learner_overlap_count": overlap,
                            "card_sha256": card_hash,
                            "schema_sha256": schema_hash,
                            "card_bytes": len(card_bytes),
                            "input_card_artifact_count": 1,
                            "extra_card_field_count": int(
                                manifest["extra_card_field_count"]
                            ),
                            "sidecar_bytes": int(manifest["sidecar_bytes"]),
                            "card_bytes_unchanged": bool(
                                manifest["card_bytes_unchanged"]
                            ),
                            "raw_train_received_by_generator": False,
                            "heldout_received_by_generator": False,
                            "categorical_signature": signatures[method],
                            "base_generation_seconds": base_stage,
                            "numeric_stage_seconds": numeric_stage,
                            "logical_total_generation_seconds": (
                                base_stage + numeric_stage
                            ),
                            **evaluated,
                        }
                    )
                audit_rows.append(
                    {
                        "week": int(week),
                        "split_seed": int(split_seed),
                        "synthesis_seed_offset": int(offset),
                        "card_sha256": card_hash,
                        "schema_sha256": schema_hash,
                        "card_bytes": len(card_bytes),
                        "card_field_count": len(public_payload),
                        "unique_arm_card_hash_count": len(
                            {
                                manifest["card_sha256"]
                                for manifest in bundle.manifests.values()
                            }
                        ),
                        "all_extra_card_field_count": sum(
                            int(manifest["extra_card_field_count"])
                            for manifest in bundle.manifests.values()
                        ),
                        "all_sidecar_bytes": sum(
                            int(manifest["sidecar_bytes"])
                            for manifest in bundle.manifests.values()
                        ),
                        "A_equals_N_categorical_signature": (
                            signatures[roles["A"]] == signatures[roles["N"]]
                        ),
                        "B_equals_BN_categorical_signature": (
                            signatures[roles["B"]] == signatures[roles["BN"]]
                        ),
                        "selection_frozen_before_confirmation": True,
                        "heldout_used_for_selection": False,
                    }
                )
                pd.DataFrame(run_rows).to_csv(
                    resolved_output / "runs.csv", index=False
                )
                pd.DataFrame(audit_rows).to_csv(
                    resolved_output / "input_audit.csv", index=False
                )
                print(
                    f"[same-card-combined] cell={cell_index}/{total_cells} done",
                    flush=True,
                )

    runs = pd.DataFrame(run_rows).sort_values(
        ["week", "split_seed", "synthesis_seed_offset", "method_role"]
    )
    audit = pd.DataFrame(audit_rows).sort_values(
        ["week", "split_seed", "synthesis_seed_offset"]
    )
    expected = len(matrix.axes.cells()) * 4
    if len(runs) != expected:
        raise RuntimeError(f"expected {expected} four-arm runs, observed {len(runs)}")
    matrix.verify_frozen_artifacts()
    _write_outputs(resolved_output, matrix, runs, audit)
    print(
        f"[same-card-combined] confirmation complete cells={total_cells} "
        f"runs={len(runs)}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    matrix = (
        load_confirmation_matrix(args.matrix_manifest)
        if args.matrix_manifest is not None
        else None
    )
    if matrix is not None:
        matrix.verify_frozen_artifacts()
    if not args.execute_confirmation:
        print(
            json.dumps(
                protocol_dry_run(matrix),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return
    if matrix is None:
        raise ValueError("--execute-confirmation requires --matrix-manifest")
    output_dir = args.output_dir or (
        RESULTS_ROOT / f"same_card_combined_{matrix.matrix_id}"
    )
    execute_confirmation(matrix, output_dir)
    print(f"[same-card-combined] wrote {output_dir}", flush=True)


if __name__ == "__main__":
    main()
