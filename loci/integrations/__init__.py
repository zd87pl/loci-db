"""Optional integrations for LOCI.

The Rerun Viewer bridge lives in :mod:`loci.integrations.rerun` and is imported
lazily so ``import loci`` stays free of the ``rerun-sdk`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loci.integrations.rerun import (
        LociRerunBridge,
        ReplaySummary,
        RerunBridge,
        attach_rerun_logging,
        ingest_rrd,
        replay_rrd,
    )

__all__ = [
    "LociRerunBridge",
    "ReplaySummary",
    "RerunBridge",
    "attach_rerun_logging",
    "ingest_rrd",
    "replay_rrd",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from loci.integrations import rerun as rerun_mod

        return getattr(rerun_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
