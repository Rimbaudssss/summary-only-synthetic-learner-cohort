"""Export standalone figure captions from the bundled catalogue."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

CAPTION_CATALOGUE = Path(__file__).with_name("figure_captions.json")


@lru_cache(maxsize=1)
def figure_captions() -> dict[str, str]:
    """Load plain-text descriptions for current and retained result figures."""
    return json.loads(CAPTION_CATALOGUE.read_text(encoding="utf-8"))


def write_figure_caption(output: Path, stem: str) -> None:
    captions = figure_captions()
    if stem not in captions:
        raise ValueError(f"No caption available for figure: {stem}")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{stem}.txt").write_text(captions[stem], encoding="utf-8")
