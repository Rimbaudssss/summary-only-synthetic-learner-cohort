"""Deterministic random-stream derivation for experiment replicates.

The public experiment unit is a replicate seed (0, 1, or 2 in the paper).
Subsystems receive named child seeds instead of sharing a mutable RNG object or
maintaining a second hand-written seed list.
"""

from __future__ import annotations

import hashlib
from numbers import Integral


STREAM_DERIVATION = "blake2s32:summit-la-rng-v1"
SYNTHESIS_STREAM = "synthesis"


def named_stream_seed(replicate_seed: int, stream: str) -> int:
    """Return a stable 32-bit child seed for one named subsystem.

    The mapping is deliberately independent of Python's randomized ``hash``
    function. Reusing a replicate number for a different stream therefore does
    not reuse or continue another subsystem's RNG state.
    """

    if not isinstance(replicate_seed, Integral) or isinstance(replicate_seed, bool):
        raise TypeError("replicate_seed must be an integer")
    if int(replicate_seed) < 0:
        raise ValueError("replicate_seed must be non-negative")
    namespace = str(stream).strip().lower()
    if not namespace:
        raise ValueError("stream must be a non-empty name")
    material = f"summit-la-rng-v1|{int(replicate_seed)}|{namespace}".encode("utf-8")
    return int.from_bytes(hashlib.blake2s(material, digest_size=4).digest(), "little")


def synthesis_stream_seed(replicate_seed: int) -> int:
    """Return the canonical synthesis child seed for one replicate."""

    return named_stream_seed(replicate_seed, SYNTHESIS_STREAM)
