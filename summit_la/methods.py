"""Canonical method catalogue shared by runners and reporting code.

Only methods in this module are part of the maintained experiment surface.
Summary-only methods consume a released :class:`SummaryCard`; raw generators
fit learner-level training rows inside the trusted institution.
"""

from __future__ import annotations


SUMMARY_LEVELS = ("S1", "S2", "S3", "S4")


LOCAL_SUMMARY_ONLY_METHODS = (
    "independent",
    "outcome_conditioned",
    "ipf",
    "conditional_moments",
    "censored_entropy",
    "summit",
)

CONTROLLED_ABLATION_METHODS = (
    "summit_numeric_ablation",
)

EXTERNAL_SUMMARY_ONLY_METHODS = (
    "llm_chatgpt",
    "llm_deepseek",
    "llm_grok",
)

SUMMARY_ONLY_METHODS = (
    LOCAL_SUMMARY_ONLY_METHODS
    + CONTROLLED_ABLATION_METHODS
    + EXTERNAL_SUMMARY_ONLY_METHODS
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
    "conditional_moments": "Conditional moments",
    "censored_entropy": "Censored entropy",
    "summit": "SUMMIT-LA",
    "summit_numeric_ablation": "S3 joint compiler, numeric evidence off",
    "llm_chatgpt": "ChatGPT",
    "llm_deepseek": "DeepSeek",
    "llm_grok": "Grok",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "tabddpm": "TabDDPM",
    "real": "Real-data reference",
}
