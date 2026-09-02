"""Disabled compatibility entry point for the former selected-result refresh.

Canonical results must be produced as one isolated three-replicate run. A
method-only refresh can mix cohorts created under different random-stream or
compiler contracts, so it is intentionally unavailable.
"""

from __future__ import annotations


def main() -> int:
    raise SystemExit(
        "Selected-result refresh is disabled. Run scripts/run_main_local.ps1 "
        "to build, audit, and atomically publish the complete experiment."
    )


if __name__ == "__main__":
    raise SystemExit(main())
