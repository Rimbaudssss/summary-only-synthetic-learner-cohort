from __future__ import annotations

import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import requests
from tqdm import tqdm


UCI_STUDENT_URLS = [
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip",
    "https://archive.ics.uci.edu/static/public/320/student%2Bperformance.zip",
]

OULAD_URLS = [
    "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
    "https://archive.ics.uci.edu/static/public/349/open%2Buniversity%2Blearning%2Banalytics%2Bdataset.zip",
    "https://analyse.kmi.open.ac.uk/open-dataset/download",
]


class DownloadError(RuntimeError):
    pass


def _download_one(url: str, dest: Path, timeout: int = 60) -> bool:
    headers = {"User-Agent": "SUMMIT-LA research pipeline/0.1"}
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
            if r.status_code != 200:
                return False
            total = int(r.headers.get("content-length", 0))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as f, tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                desc=f"Downloading {dest.name}",
            ) as pbar:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
            if tmp.stat().st_size < 1024:
                tmp.unlink(missing_ok=True)
                return False
            tmp.replace(dest)
            return True
    except Exception:
        return False


def download_with_fallback(urls: Iterable[str], dest: str | Path, overwrite: bool = False) -> Path:
    dest = Path(dest)
    if dest.exists() and not overwrite and dest.stat().st_size > 1024:
        return dest
    errors = []
    for url in urls:
        ok = _download_one(url, dest)
        if ok:
            return dest
        errors.append(url)
    raise DownloadError(
        "Failed to download dataset from all known URLs. Tried:\n" + "\n".join(errors)
    )


def extract_zip(zip_path: str | Path, out_dir: str | Path, overwrite: bool = False) -> Path:
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    marker = out_dir / ".extracted"
    if marker.exists() and not overwrite:
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    marker.write_text("ok", encoding="utf-8")
    return out_dir


def md5(path: str | Path) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_uci_student(raw_dir: str | Path = "data/raw", overwrite: bool = False) -> Path:
    raw_dir = Path(raw_dir)
    zip_path = raw_dir / "uci_student" / "student_performance.zip"
    extract_dir = raw_dir / "uci_student" / "extracted"
    download_with_fallback(UCI_STUDENT_URLS, zip_path, overwrite=overwrite)
    return extract_zip(zip_path, extract_dir, overwrite=overwrite)


def download_oulad(raw_dir: str | Path = "data/raw", overwrite: bool = False) -> Path:
    raw_dir = Path(raw_dir)
    zip_path = raw_dir / "oulad" / "oulad.zip"
    extract_dir = raw_dir / "oulad" / "extracted"
    download_with_fallback(OULAD_URLS, zip_path, overwrite=overwrite)
    return extract_zip(zip_path, extract_dir, overwrite=overwrite)


def find_file(root: str | Path, filename: str) -> Path:
    root = Path(root)
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]
