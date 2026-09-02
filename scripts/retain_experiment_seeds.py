from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from summit_la.randomness import (
    STREAM_DERIVATION,
    SYNTHESIS_STREAM,
    synthesis_stream_seed,
)


CARD_SEED_PATTERN = re.compile(r"_seed(?P<seed>[0-9]+)_S[1-4]\.json$")
SYNTHETIC_SEED_PATTERN = re.compile(
    r"_seed(?P<seed>[0-9]+)_S[1-4]_[A-Za-z0-9_]+\.csv\.gz$"
)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _seed(value: Any, context: str) -> int:
    try:
        numeric = float(str(value))
        integer = int(numeric)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{context}: invalid seed {value!r}") from exc
    if numeric != integer:
        raise RuntimeError(f"{context}: non-integral seed {value!r}")
    return integer


def _filter_csv(path: Path, retained: set[int]) -> tuple[int, set[int]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "seed" not in reader.fieldnames:
            raise RuntimeError(f"{path}: missing seed column")
        rows = list(reader)
        fieldnames = list(reader.fieldnames)

    observed = {_seed(row["seed"], str(path)) for row in rows}
    if not retained.issubset(observed):
        raise RuntimeError(
            f"{path}: missing retained seeds {sorted(retained - observed)}; "
            f"observed={sorted(observed)}"
        )
    filtered = [row for row in rows if _seed(row["seed"], str(path)) in retained]

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(filtered)
        temporary = Path(handle.name)
    os.replace(temporary, path)
    return len(filtered), observed


def _filter_cards(cards_dir: Path, retained: set[int]) -> int:
    if not cards_dir.is_dir():
        return 0
    kept = 0
    observed: set[int] = set()
    for path in sorted(cards_dir.glob("*.json")):
        match = CARD_SEED_PATTERN.search(path.name)
        if match is None:
            raise RuntimeError(f"Unexpected Card filename: {path}")
        seed = int(match.group("seed"))
        observed.add(seed)
        if seed in retained:
            kept += 1
        else:
            path.unlink()
    if not retained.issubset(observed):
        raise RuntimeError(
            f"{cards_dir}: missing retained Card seeds {sorted(retained - observed)}"
        )
    return kept


def _filter_synthetic_samples(samples_dir: Path, retained: set[int]) -> int:
    if not samples_dir.is_dir():
        return 0
    kept = 0
    observed: set[int] = set()
    for path in sorted(samples_dir.glob("*.csv.gz")):
        match = SYNTHETIC_SEED_PATTERN.search(path.name)
        if match is None:
            raise RuntimeError(f"Unexpected saved-synthetic filename: {path}")
        seed = int(match.group("seed"))
        observed.add(seed)
        if seed in retained:
            kept += 1
        else:
            path.unlink()
    if not retained.issubset(observed):
        raise RuntimeError(
            f"{samples_dir}: missing retained synthetic seeds {sorted(retained - observed)}"
        )
    return kept


def _filter_references(path: Path, retained: set[int]) -> int:
    if not path.is_file():
        return 0
    references = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(references, list):
        raise RuntimeError(f"{path}: root must be a list")
    observed = {
        _seed(reference.get("split_seed"), str(path))
        for reference in references
        if isinstance(reference, dict)
    }
    if len(observed) != len({reference.get("split_seed") for reference in references}):
        raise RuntimeError(f"{path}: every reference must be an object with an integral split_seed")
    if not retained.issubset(observed):
        raise RuntimeError(
            f"{path}: missing retained reference seeds {sorted(retained - observed)}"
        )
    filtered = [
        reference
        for reference in references
        if _seed(reference["split_seed"], str(path)) in retained
    ]
    _atomic_text(
        path,
        json.dumps(
            filtered,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
    )
    return len(filtered)


def _update_config(phase: Path, retained: tuple[int, ...], repo_root: Path) -> None:
    path = phase / "run_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise RuntimeError(f"{path}: root must be an object")
    config["seeds"] = list(retained)
    config.pop("seed_pairing", None)
    config.pop("synthesis_seeds", None)
    config.update(
        {
            "seed_protocol": "prespecified_replicates_with_named_streams",
            "replicate_seeds": list(retained),
            "split_seed_rule": "replicate_seed_identity",
            "synthesis_stream": SYNTHESIS_STREAM,
            "synthesis_stream_seeds": {
                str(seed): int(synthesis_stream_seed(seed)) for seed in retained
            },
            "random_stream_derivation": STREAM_DERIVATION,
        }
    )
    config["output_dir"] = f"outputs/main/{phase.name}"
    if config.get("card_reference_dir"):
        family = str(config.get("dataset", "")).lower()
        if family not in {"uci", "oulad", "mooc"}:
            raise RuntimeError(f"{path}: cannot infer canonical Card directory")
        config["card_reference_dir"] = f"outputs/main/{family}_summary_grid/cards"
    if config.get("dataset") == "oulad":
        config["oulad_weeks"] = [8]
    _atomic_text(
        path,
        json.dumps(config, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def retain_phase(phase: Path, retained: tuple[int, ...], repo_root: Path) -> None:
    phase = phase.resolve()
    repo_root = repo_root.resolve()
    if not phase.is_dir() or phase.parent.parent.resolve() != (repo_root / "outputs").resolve():
        raise RuntimeError(
            "Phase must be an immediate child of outputs/main or outputs/.main.incomplete: "
            f"{phase}"
        )
    if phase.parent.name not in {"main", ".main.incomplete"}:
        raise RuntimeError(f"Refusing unexpected result root: {phase.parent}")

    retained_set = set(retained)
    tables_dir = phase / "tables"
    tables = sorted(tables_dir.glob("*.csv"))
    if not tables:
        raise RuntimeError(f"{phase}: no result tables")
    print(f"[INFO] phase={phase.name}")
    for table in tables:
        count, observed = _filter_csv(table, retained_set)
        print(
            f"[INFO] table={table.name} retained_rows={count} "
            f"source_seeds={','.join(map(str, sorted(observed)))}"
        )
    card_count = _filter_cards(phase / "cards", retained_set)
    sample_count = _filter_synthetic_samples(phase / "synthetic_samples", retained_set)
    reference_count = _filter_references(phase / "card_references.json", retained_set)
    _update_config(phase, retained, repo_root)
    print(
        f"[INFO] cards={card_count} synthetic_samples={sample_count} "
        f"references={reference_count}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mechanically retain selected completed seeds in an experiment phase."
    )
    parser.add_argument("phase", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    retained = tuple(sorted(set(args.seeds)))
    if not retained or any(seed < 0 for seed in retained):
        raise ValueError("Seeds must be distinct non-negative integers")
    repo_root = Path(__file__).resolve().parents[1]
    retain_phase(args.phase, retained, repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
