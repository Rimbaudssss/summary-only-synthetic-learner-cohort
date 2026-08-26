from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_ROOT = (
    REPO_ROOT
    / "tests"
    / "reference"
    / "summit_numeric"
)
SUMMARY_DIRECTORIES = (
    "uci_summary_grid",
    "oulad_summary_grid",
    "mooc_summary_grid",
)
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
FROZEN_SUMMARY_LEVELS = ("S1", "S2", "S3")
SYNTHETIC_KEY = ("dataset_instance", "seed", "summary_level")
REAL_KEY = ("dataset_instance", "seed")
CARD_PATTERN = re.compile(r"^(?P<instance>.+)_seed(?P<seed>[0-4])_(?P<level>S[1-4])\.json$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json(path: Path) -> Any:
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
    return json.loads(data.decode(encoding))


def _require_reference_integrity() -> None:
    final_path = REFERENCE_ROOT / "reference_manifest.json"
    audit_path = REFERENCE_ROOT / "independent_audit.json"
    input_path = REFERENCE_ROOT / "input_audit.csv"
    metrics_path = REFERENCE_ROOT / "method_metrics.csv"
    real_path = REFERENCE_ROOT / "real_reference.csv"
    for path in (final_path, audit_path, input_path, metrics_path, real_path):
        if not path.is_file():
            raise RuntimeError(f"missing frozen reference artifact: {path}")
    final = _load_json(final_path)
    audit = _load_json(audit_path)
    expected_hashes = final.get("output_sha256", {})
    for path in (audit_path, input_path, metrics_path, real_path):
        if expected_hashes.get(path.name) != _sha256(path):
            raise RuntimeError(f"frozen reference {path.name} hash mismatch")
    if (
        final.get("status") != "COMPLETE"
        or final.get("independent_audit_passed") is not True
        or audit.get("passed") is not True
    ):
        raise RuntimeError("frozen reference matrix is not complete and independently audited")


def _load_main_models(run_root: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for directory in SUMMARY_DIRECTORIES:
        path = run_root / directory / "tables" / "model_metrics.csv"
        if not path.is_file():
            raise RuntimeError(f"missing main summary result: {path}")
        frames.append(pd.read_csv(path, low_memory=False))
    return pd.concat(frames, ignore_index=True)


def _normalized_main_summit(frame: pd.DataFrame) -> pd.DataFrame:
    required = {*SYNTHETIC_KEY, "method", *UTILITY_METRICS, "n_train", "n_test"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise RuntimeError(f"main model table lacks columns: {missing}")
    out = frame.loc[frame["method"].astype(str).str.lower().eq("summit")].copy()
    out = out.loc[out["summary_level"].astype(str).isin(FROZEN_SUMMARY_LEVELS)].copy()
    out["seed"] = pd.to_numeric(out["seed"], errors="raise").astype(int)
    if len(out) != 75 or out.duplicated(list(SYNTHETIC_KEY)).any():
        raise RuntimeError(
            f"main SUMMIT natural keys are incomplete or duplicated: rows={len(out)}"
        )
    return out.set_index(list(SYNTHETIC_KEY)).sort_index()


def _normalized_reference_summit() -> pd.DataFrame:
    frame = pd.read_csv(REFERENCE_ROOT / "method_metrics.csv", low_memory=False)
    selected = frame.loc[
        frame["method_role"].astype(str).eq("N")
        & pd.to_numeric(frame["synthesis_seed_offset"], errors="coerce").eq(0)
        & frame["level"].astype(str).isin(FROZEN_SUMMARY_LEVELS)
    ].copy()
    selected = selected.rename(
        columns={
            "instance": "dataset_instance",
            "split_seed": "seed",
            "level": "summary_level",
        }
    )
    selected["seed"] = pd.to_numeric(selected["seed"], errors="raise").astype(int)
    if len(selected) != 75 or selected.duplicated(list(SYNTHETIC_KEY)).any():
        raise RuntimeError(
            f"frozen SUMMIT reference keys are incomplete or duplicated: rows={len(selected)}"
        )
    return selected.set_index(list(SYNTHETIC_KEY)).sort_index()


def _compare_numeric_frames(
    actual: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    keys: tuple[str, ...],
    metrics: tuple[str, ...],
    context: str,
) -> None:
    if not actual.index.equals(expected.index):
        missing = list(expected.index.difference(actual.index)[:5])
        extra = list(actual.index.difference(expected.index)[:5])
        raise RuntimeError(f"{context} key mismatch: missing={missing}, extra={extra}")
    failures: list[str] = []
    for key in actual.index:
        for metric in metrics:
            left = float(actual.at[key, metric])
            right = float(expected.at[key, metric])
            tolerance = 0.0 if metric in {"n_train", "n_test"} else 1e-6
            if not (
                math.isfinite(left)
                and math.isfinite(right)
                and math.isclose(left, right, rel_tol=tolerance, abs_tol=tolerance)
            ):
                failures.append(f"{key}/{metric}: main={left!r}, reference={right!r}")
                if len(failures) == 5:
                    break
        if len(failures) == 5:
            break
    if failures:
        raise RuntimeError(f"{context} mismatch; examples={failures}")


def _audit_summit_metrics(main_models: pd.DataFrame) -> None:
    main = _normalized_main_summit(main_models)
    reference = _normalized_reference_summit()
    _compare_numeric_frames(
        main,
        reference,
        keys=SYNTHETIC_KEY,
        metrics=(*UTILITY_METRICS, "n_train", "n_test"),
        context="promoted SUMMIT utility",
    )


def _audit_real_metrics(main_models: pd.DataFrame) -> None:
    main = main_models.loc[
        main_models["method"].astype(str).str.lower().eq("real")
    ].copy()
    main["seed"] = pd.to_numeric(main["seed"], errors="raise").astype(int)
    if len(main) != 25 or main.duplicated(list(REAL_KEY)).any():
        raise RuntimeError(f"main Real reference keys are incomplete or duplicated: rows={len(main)}")
    main = main.set_index(list(REAL_KEY)).sort_index()

    reference = pd.read_csv(REFERENCE_ROOT / "real_reference.csv", low_memory=False).rename(
        columns={"instance": "dataset_instance", "split_seed": "seed"}
    )
    reference["seed"] = pd.to_numeric(reference["seed"], errors="raise").astype(int)
    if len(reference) != 25 or reference.duplicated(list(REAL_KEY)).any():
        raise RuntimeError("frozen Real reference keys are incomplete or duplicated")
    reference = reference.set_index(list(REAL_KEY)).sort_index()
    _compare_numeric_frames(
        main,
        reference,
        keys=REAL_KEY,
        metrics=(*UTILITY_METRICS, "n_train", "n_test"),
        context="Real split/evaluator",
    )


def _audit_card_hashes(run_root: Path) -> None:
    reference = pd.read_csv(REFERENCE_ROOT / "input_audit.csv", low_memory=False)
    reference = reference.loc[
        pd.to_numeric(reference["synthesis_seed_offset"], errors="coerce").eq(0)
        & reference["level"].astype(str).isin(FROZEN_SUMMARY_LEVELS)
    ].copy()
    reference = reference.rename(
        columns={
            "instance": "dataset_instance",
            "split_seed": "seed",
            "level": "summary_level",
        }
    )
    reference["seed"] = pd.to_numeric(reference["seed"], errors="raise").astype(int)
    reference_hashes = {
        tuple(row[column] for column in SYNTHETIC_KEY): str(row["card_sha256"])
        for row in reference.to_dict(orient="records")
    }
    observed_hashes: dict[tuple[str, int, str], str] = {}
    for directory in SUMMARY_DIRECTORIES:
        cards_dir = run_root / directory / "cards"
        if not cards_dir.is_dir():
            raise RuntimeError(f"missing main Card directory: {cards_dir}")
        for path in sorted(cards_dir.glob("*.json")):
            match = CARD_PATTERN.match(path.name)
            if match is None:
                raise RuntimeError(f"unexpected Card filename: {path}")
            payload = _load_json(path)
            key = (
                match.group("instance"),
                int(match.group("seed")),
                match.group("level"),
            )
            if key[2] not in FROZEN_SUMMARY_LEVELS:
                continue
            if key in observed_hashes:
                raise RuntimeError(f"duplicate main Card key: {key}")
            observed_hashes[key] = _canonical_sha256(payload)
    if observed_hashes.keys() != reference_hashes.keys():
        missing = list(reference_hashes.keys() - observed_hashes.keys())[:5]
        extra = list(observed_hashes.keys() - reference_hashes.keys())[:5]
        raise RuntimeError(f"main Card key mismatch: missing={missing}, extra={extra}")
    mismatches = [
        key
        for key, digest in observed_hashes.items()
        if digest != reference_hashes[key]
    ]
    if mismatches:
        raise RuntimeError(f"main Card hashes differ from the frozen matrix: {mismatches[:5]}")


def audit(run_root: Path) -> None:
    _require_reference_integrity()
    models = _load_main_models(run_root)
    _audit_real_metrics(models)
    _audit_card_hashes(run_root)
    _audit_summit_metrics(models)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the frozen S1-S3 numeric sampler and Real split/evaluator. "
            "The compact target-only S4 has a separate development gate and is "
            "not self-certified against the retired full-hierarchy S4."
        )
    )
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    try:
        audit(args.run_root.expanduser().resolve())
    except Exception as exc:
        print(f"NUMERIC REFERENCE AUDIT FAILED: {type(exc).__name__}: {exc}")
        return 1
    print("NUMERIC REFERENCE AUDIT PASSED: 75 S1-S3 SUMMIT cells and 25 Real references")
    return 0


if __name__ == "__main__":
    sys.exit(main())
