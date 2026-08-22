"""Canonical method catalogue shared by runners and reporting code.

Only methods in this module are part of the maintained experiment surface.
Summary-only methods consume a released :class:`SummaryCard`; raw generators
fit learner-level training rows inside the trusted institution.
"""

from __future__ import annotations


SUMMARY_LEVELS = ("S1", "S2", "S3", "S4")


SUMMARY_ONLY_METHODS = (
    "independent",
    "outcome_conditioned",
    "ipf",
    "summit",
)

RAW_GENERATOR_METHODS = (
    "ctgan",
    "tvae",
    "tabddpm",
)

PUBLIC_GENERATION_METHODS = SUMMARY_ONLY_METHODS + RAW_GENERATOR_METHODS
REAL_REFERENCE_METHOD = "real"

METHOD_ACCESS = {
    **{method: "summary_only" for method in SUMMARY_ONLY_METHODS},
    **{method: "raw_rows" for method in RAW_GENERATOR_METHODS},
    REAL_REFERENCE_METHOD: "raw_rows",
}

METHOD_LABELS = {
    "independent": "Independent",
    "outcome_conditioned": "Y-conditioned",
    "ipf": "IPF",
    "summit": "SUMMIT-LA",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
    "real": "Real-data reference",
}
