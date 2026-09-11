"""Export one plain-text caption per figure from the manuscript LaTeX sources.

Captions stay outside the artwork. The paper remains the single source of truth
for caption wording and cross-references; both plotting entry points export the
same UTF-8 sidecars next to their PDF/PNG files.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "paper" / "lak2027"


def _argument(text: str, command: str) -> str:
    """Read a required braced argument, including nested groups."""
    match = re.search(re.escape(command) + r"\s*\{", text)
    if match is None:
        raise ValueError(f"Missing {command} in figure source")
    start = match.end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] not in "{}":
            continue
        preceding = index - 1
        while preceding >= 0 and text[preceding] == "\\":
            preceding -= 1
        if (index - preceding - 1) % 2:
            continue
        depth += 1 if text[index] == "{" else -1
        if depth == 0:
            return text[start:index]
    raise ValueError(f"Unbalanced {command} argument")


def _plain_text(caption: str, references: dict[str, str]) -> str:
    def reference(match: re.Match) -> str:
        label = match.group(1)
        if label not in references:
            raise ValueError(f"Unresolved caption reference: {label}")
        return references[label]

    caption = re.sub(r"\\ref\{([^}]+)\}", reference, caption)
    for command, value in (("summit", "SUMMIT"), ("tstr", "TSTR")):
        caption = re.sub(r"\\" + command + r"\b(?:\{\})?", value, caption)
    caption = caption.replace(r"\%", "%").replace(r"\pm", "±")
    caption = re.sub(r"\\(?:textit|textbf)\{([^{}]*)\}", r"\1", caption)
    caption = caption.replace(r"\dagger", "†").replace(r"\leq", "≤")
    caption = caption.replace(r"\,", " ").replace("~", " ").replace("$", "")
    caption = caption.replace("---", "—").replace("--", "–")
    caption = caption.replace("{", "").replace("}", "")
    if "\\" in caption:
        raise ValueError(f"Unsupported LaTeX in caption: {caption}")
    return " ".join(caption.split())


@lru_cache(maxsize=1)
def figure_captions() -> dict[str, str]:
    """Resolve the main/supplement numbering before rendering any captions."""
    references: dict[str, str] = {}
    figures: dict[str, tuple[str, str]] = {}
    for filename, prefix in (("manuscript.tex", ""), ("supplement.tex", "S")):
        source = (PAPER / "official_template" / filename).read_text(encoding="utf-8")
        blocks = re.findall(r"\\begin\{figure\}(.*?)\\end\{figure\}", source, re.DOTALL)
        for number, block in enumerate(blocks, start=1):
            graphic = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
            if graphic is None:
                raise ValueError(f"Missing figure graphic in {filename}")
            stem = Path(graphic.group(1)).stem
            if stem in figures:
                raise ValueError(f"Duplicate figure caption: {stem}")
            identifier = f"{prefix}{number}"
            references[_argument(block, r"\label")] = identifier
            figures[stem] = identifier, _argument(block, r"\caption")

        for table in re.findall(r"\\input\{tables/([^}]+)\}", source):
            name = Path(table).stem
            match = re.match(r"(supp_)?table_(\d+)_", name)
            if match is None:
                raise ValueError(f"Unrecognized caption table reference: {table}")
            contents = (PAPER / "draft" / "tables" / f"{name}.tex").read_text(
                encoding="utf-8"
            )
            identifier = f"{'S' if match.group(1) else ''}{int(match.group(2))}"
            references[_argument(contents, r"\label")] = identifier

    return {
        stem: f"Figure {identifier}. {_plain_text(caption, references)}\n"
        for stem, (identifier, caption) in figures.items()
    }


def write_figure_caption(output: Path, stem: str) -> None:
    captions = figure_captions()
    if stem not in captions:
        raise ValueError(f"No manuscript caption for figure: {stem}")
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{stem}.txt").write_text(captions[stem], encoding="utf-8")
