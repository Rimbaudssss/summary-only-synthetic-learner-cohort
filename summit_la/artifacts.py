"""Resolve retained artifact references after repository layout changes."""

from pathlib import Path, PurePosixPath

_PATH_ALIASES = (
    ("outputs/main/paper", "outputs/main/reports"),
    ("paper/lak2027/draft/figures", "results/figures"),
    ("paper/lak2027/draft/tables", "results/tables"),
    ("paper/lak2027/figure_data", "results/figure_data"),
    ("paper/lak2027/table_data", "results/table_data"),
    ("paper/lak2027/rq_revised", "results/revised"),
    ("scripts/build_lak2027_figures.py", "scripts/build_result_figures.py"),
    ("scripts/build_paper_outputs.py", "scripts/build_result_outputs.py"),
)


def resolve_artifact_path(root: Path, name: str | Path) -> Path:
    """Locate a stored reference without modifying its recorded name or digest."""
    parts = PurePosixPath(str(name).replace("\\", "/")).parts
    for old, new in _PATH_ALIASES:
        prefix = PurePosixPath(old).parts
        if parts[: len(prefix)] == prefix:
            return root.joinpath(*PurePosixPath(new).parts, *parts[len(prefix) :])
    return root / Path(name)
