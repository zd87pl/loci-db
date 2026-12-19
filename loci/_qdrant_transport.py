"""HTTP settings for a Qdrant server on this machine (``localhost`` / ``127.0.0.1``).

qdrant-client turns HTTP keep-alive off for those two hosts, so every request
opens a new TCP connection: about 0.4 ms per request, and a bulk load can run
the host out of ephemeral ports.  Keeping connections alive is only safe
together with uncompressed responses: a gzip response is sent chunked, in two
TCP segments once it is larger than about 1 KB, and on a kept-alive loopback
connection the second segment waits for a delayed ACK (measured: about 50 ms
added to one request in ten at 500 returned vectors, and to every batched
update of 25 or more points).  Uncompressed responses carry a
``Content-Length`` and do not stall, and skipping gzip is also faster on
loopback.

Other hosts keep qdrant-client's defaults (keep-alive on, gzip on): there the
compression saves real bandwidth.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

# The hosts for which qdrant-client disables keep-alive.
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})

_KEEPALIVE_CONNECTIONS = 20
# Idle connections are dropped after 3 s, below the 5 s after which the
# Qdrant server closes them itself.
_KEEPALIVE_EXPIRY_S = 3.0


def is_local_qdrant(qdrant_url: str) -> bool:
    """True when *qdrant_url* points at a host qdrant-client treats as local."""
    try:
        host = urlsplit(qdrant_url if "//" in qdrant_url else f"//{qdrant_url}").hostname
    except ValueError:
        return False
    return host in _LOCAL_HOSTS


def qdrant_client_kwargs(qdrant_url: str) -> dict[str, Any]:
    """Extra ``QdrantClient`` / ``AsyncQdrantClient`` arguments for *qdrant_url*.

    Empty for a remote server.  For a local one: kept-alive connections
    (unlimited in number, as before) and uncompressed responses.  httpx is
    what qdrant-client itself talks HTTP with; should it ever be missing,
    the client is simply built as before.
    """
    if not is_local_qdrant(qdrant_url):
        return {}
    try:
        import httpx
    except ImportError:  # pragma: no cover - qdrant-client depends on httpx
        return {}
    return {
        "limits": httpx.Limits(
            max_connections=None,
            max_keepalive_connections=_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=_KEEPALIVE_EXPIRY_S,
        ),
        "metadata": {"Accept-Encoding": "identity"},
    }


def build_for_child_process(client_class: Callable[..., Any], **kwargs: Any) -> Any:
    """Build the Qdrant client a forked child uses in place of the inherited one.

    The server's version was checked when the parent built its client, so
    the check (one more request) is skipped where qdrant-client allows it.
    """
    try:
        return client_class(check_compatibility=False, **kwargs)
    except TypeError:  # a qdrant-client without that argument
        return client_class(**kwargs)
