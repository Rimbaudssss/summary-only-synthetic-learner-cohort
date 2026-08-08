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

MOOC_HARVARDX_FILE_ID = 3624095
MOOC_HARVARDX_GUESTBOOK = {
    "guestbookResponse": {
        "email": "summit-la@example.org",
        "name": "SUMMIT-LA research pipeline",
        "institution": "University of Oslo",
        "position": "Researcher",
    }
}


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
        _extract_nested_zips(out_dir, overwrite=overwrite)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)
    _extract_nested_zips(out_dir, overwrite=overwrite)
    marker.write_text("ok", encoding="utf-8")
    return out_dir


def _extract_nested_zips(out_dir: Path, overwrite: bool = False) -> None:
    """Extract zip files contained inside dataset archives.

    UCI's Student Performance download currently ships the useful CSV files
    inside an inner student.zip. Keeping this in the generic downloader makes
    processing robust to that archive layout without dataset-specific hacks.
    """
    for nested in sorted(out_dir.rglob("*.zip")):
        target_marker = nested.with_suffix(nested.suffix + ".extracted")
        if target_marker.exists() and not overwrite:
            continue
        with zipfile.ZipFile(nested, "r") as zf:
            zf.extractall(nested.parent)
        target_marker.write_text("ok", encoding="utf-8")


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


def download_mooc_harvardx(raw_dir: str | Path = "data/raw", overwrite: bool = False) -> Path:
    """Download the HarvardX MOOC person-course dataset from Harvard Dataverse.

    The Dataverse file requires a guestbook response. The dataset is unrestricted,
    but the API needs a short guestbook POST before returning a signed URL.
    """
    raw_dir = Path(raw_dir)
    dest = raw_dir / "mooc_harvardx" / "HXPC13_DI_v3_11-13-2019.csv"
    if dest.exists() and not overwrite and dest.stat().st_size > 1024:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    endpoint = f"https://dataverse.harvard.edu/api/access/datafile/{MOOC_HARVARDX_FILE_ID}?format=original"
    headers = {"User-Agent": "SUMMIT-LA research pipeline/0.1"}
    try:
        signed = requests.post(endpoint, json=MOOC_HARVARDX_GUESTBOOK, timeout=60, headers=headers)
        signed.raise_for_status()
        signed_url = signed.json()["data"]["signedUrl"]
        with requests.get(signed_url, stream=True, timeout=120, headers=headers) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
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
                raise DownloadError("Downloaded MOOC file is unexpectedly small.")
            tmp.replace(dest)
    except Exception as exc:
        raise DownloadError(f"Failed to download HarvardX MOOC dataset: {exc}") from exc
    return dest


def find_file(root: str | Path, filename: str) -> Path:
    root = Path(root)
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    return matches[0]
