"""Run identifiers.

ULID-style: sorts lexicographically by creation time at millisecond
granularity (ids minted within the same millisecond are ordered by their
random tail, which is fine -- nothing depends on intra-millisecond order).
"""

from __future__ import annotations

import os
import secrets
import time

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_run_id() -> str:
    """A 26-char identifier: 48-bit millisecond timestamp + 80 random bits."""
    ms = int(time.time() * 1000)
    rand = int.from_bytes(secrets.token_bytes(10), "big")
    value = (ms << 80) | rand
    out = []
    for _ in range(26):
        out.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(out))


def is_run_id(text: str) -> bool:
    return len(text) == 26 and all(c in _CROCKFORD for c in text)


def host_label() -> str:
    try:
        return os.uname().nodename
    except Exception:  # pragma: no cover - non-POSIX
        return "unknown"
