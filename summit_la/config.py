from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json


@dataclass
class DatasetSpec:
    name: str
    target_col: str
    id_col: str
    categorical_cols: List[str]
    numeric_cols: List[str]
    protected_cols: List[str]
    intersectional_pairs: List[Tuple[str, str]] = field(default_factory=list)
    course_col: Optional[str] = None
    split_group_col: Optional[str] = None
    week: Optional[int] = None
    positive_label: int = 1

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["intersectional_pairs"] = [list(x) for x in self.intersectional_pairs]
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DatasetSpec":
        d = dict(data)
        d["intersectional_pairs"] = [tuple(x) for x in d.get("intersectional_pairs", [])]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "DatasetSpec":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class DisclosurePolicy:
    min_cell: int = 10
    suppress_small_cells: bool = True
    coarsen_low_frequency_categories: bool = True
    other_label: str = "__OTHER__"
    suppress_zero_cells: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    dataset: str
    summary_levels: List[str]
    methods: List[str]
    models: List[str]
    seeds: List[int]
    min_cell: int
    test_size: float
    n_synthetic_multiplier: float
    output_dir: str
    include_oracles: bool = False
    save_synthetic: bool = True
    compute_privacy: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
