"""Optional integrations for LOCI.

The Rerun Viewer bridge lives in :mod:`loci.integrations.rerun` and the
Foxglove / MCAP importer lives in :mod:`loci.integrations.mcap`. Both are
imported lazily so ``import loci`` stays free of optional extras.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loci.integrations.mcap import (
        McapImportSummary,
        format_import_report,
        import_mcap,
    )
    from loci.integrations.rerun import (
        LociRerunBridge,
        ReplaySummary,
        RerunBridge,
        attach_rerun_logging,
        ingest_rrd,
        replay_rrd,
    )

_RERUN_EXPORTS = (
    "LociRerunBridge",
    "ReplaySummary",
    "RerunBridge",
    "attach_rerun_logging",
    "ingest_rrd",
    "replay_rrd",
)
_MCAP_EXPORTS = (
    "McapImportSummary",
    "format_import_report",
    "import_mcap",
)

__all__ = [
    "LociRerunBridge",
    "McapImportSummary",
    "ReplaySummary",
    "RerunBridge",
    "attach_rerun_logging",
    "format_import_report",
    "import_mcap",
    "ingest_rrd",
    "replay_rrd",
]


def __getattr__(name: str) -> Any:
    if name in _RERUN_EXPORTS:
        from loci.integrations import rerun as rerun_mod

        return getattr(rerun_mod, name)
    if name in _MCAP_EXPORTS:
        from loci.integrations import mcap as mcap_mod

        return getattr(mcap_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals().keys(), *__all__})
