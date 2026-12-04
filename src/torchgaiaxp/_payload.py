"""Size bounds for downloaded and compressed catalogue payloads."""

from __future__ import annotations

import gzip
import io
from operator import index
from typing import BinaryIO

DEFAULT_PAYLOAD_BYTES = 512 * 1024**2
_READ_CHUNK_BYTES = 1024**2


def validate_payload_limit(max_bytes: int) -> int:
    """Normalize a positive byte limit."""
    if isinstance(max_bytes, bool):
        raise TypeError("Payload limit must be an integer number of bytes")
    try:
        max_bytes = index(max_bytes)
    except TypeError as exc:
        raise TypeError("Payload limit must be an integer number of bytes") from exc
    if max_bytes <= 0:
        raise ValueError("Payload limit must be a positive integer number of bytes")
    return max_bytes


def check_size(size: int, max_bytes: int, *, label: str) -> None:
    if size > max_bytes:
        raise ValueError(f"{label} exceeds the {max_bytes} byte limit")


def read_limited(stream: BinaryIO, max_bytes: int, *, label: str) -> bytes:
    """Read incrementally, using one extra byte to detect oversized payloads."""
    result = io.BytesIO()
    while True:
        remaining = max_bytes - result.tell()
        chunk = stream.read(min(_READ_CHUNK_BYTES, remaining + 1))
        if not chunk:
            return result.getvalue()
        check_size(result.tell() + len(chunk), max_bytes, label=label)
        result.write(chunk)


def gunzip_limited(raw: bytes, max_bytes: int, *, label: str) -> bytes:
    """Inflate gzip without materializing its output beyond the byte limit."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
        return read_limited(stream, max_bytes, label=label)


def unwrap_gzip(raw: bytes, max_bytes: int, *, label: str) -> bytes:
    """Decode an optional gzip wrapper before handing bytes to a format reader."""
    if not raw.startswith(b"\x1f\x8b"):
        return raw
    decoded = gunzip_limited(raw, max_bytes, label=label)
    if decoded.startswith(b"\x1f\x8b"):
        raise ValueError(f"{label} contains nested gzip wrappers")
    return decoded
