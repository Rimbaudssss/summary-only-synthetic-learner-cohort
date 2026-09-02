from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


SUMMARY_RUNS = (
    "uci_summary_grid",
    "oulad_summary_grid",
    "mooc_summary_grid",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    source_root = repo_root / "outputs" / "main"
    staging_root = repo_root / "outputs" / ".main.incomplete"
    if not source_root.is_dir():
        raise RuntimeError(f"canonical result root is missing: {source_root}")
    if not staging_root.is_dir():
        raise RuntimeError(f"staging result root is missing: {staging_root}")

    manifest: list[dict[str, object]] = []
    for run_name in SUMMARY_RUNS:
        source_cards = source_root / run_name / "cards"
        destination_cards = staging_root / run_name / "cards"
        files = sorted(source_cards.glob("*.json"))
        if len(files) != 12:
            raise RuntimeError(
                f"expected 12 preserved Cards in {source_cards}, observed {len(files)}"
            )
        destination_cards.mkdir(parents=True, exist_ok=False)
        for source in files:
            destination = destination_cards / source.name
            shutil.copy2(source, destination)
            source_hash = sha256(source)
            destination_hash = sha256(destination)
            if destination_hash != source_hash:
                raise RuntimeError(f"Card copy hash mismatch: {source}")
            manifest.append(
                {
                    "run": run_name,
                    "file": source.name,
                    "sha256": source_hash,
                    "bytes": source.stat().st_size,
                }
            )

    manifest_path = staging_root / "preserved_cards.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Preserved {len(manifest)} Cards in {staging_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
