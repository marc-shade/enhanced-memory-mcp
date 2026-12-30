"""Encode and decode entities.compressed_data / memory_versions.compressed_data.

New data is JSON + zlib only (rules/security.md: JSON only for new data, no
unsafe deserialization). The store still holds rows written by the old write
path as zlib + pickle (measured on a copy of the live DB, 2026-11-12: 2,680
entities rows and 2,931 memory_versions rows). Until
migrations/reencode_legacy_pickle.py has been applied to the live database,
those rows are read through a RESTRICTED unpickler that resolves no global at
all: plain dict/list/str/int/float/bool/None payloads load, anything that
would import or call something raises LegacyPickleError. Setting
ENHANCED_MEMORY_LEGACY_PICKLE=0 turns the guarded path off, after which a
pickled row is a clear error, not a silent fallback.

Other historical shapes stay readable: zlib+json, gzip+json, zlib+plain text
and a 0x01-prefixed JSON variant (rendered as one text observation, as before).

Gaps / not covered: protocol-0/1 pickles (no leading 0x80) are not detected as
pickle; none exist in the measured copy (every non-JSON, non-0x80 payload began
with 'T' or 0x01).
"""

import gzip
import io
import json
import os
import pickle
import zlib
from typing import Any

LEGACY_PICKLE_ENV = "ENHANCED_MEMORY_LEGACY_PICKLE"


class LegacyPickleError(ValueError):
    """A zlib+pickle payload that cannot or may not be decoded."""


class _NoGlobalsUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:  # noqa: D401
        raise LegacyPickleError(f"pickled payload references {module}.{name}; refused")


def legacy_pickle_allowed() -> bool:
    return os.environ.get(LEGACY_PICKLE_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_pickle_payload(raw: bytes) -> bool:
    """True for a decompressed payload that is a pickle (protocol 2+ marker)."""
    return raw[:1] == b"\x80"


def load_legacy_pickle(raw: bytes) -> Any:
    """Decode a pickle with no globals allowed. Raises LegacyPickleError."""
    try:
        return _NoGlobalsUnpickler(io.BytesIO(raw)).load()
    except LegacyPickleError:
        raise
    except Exception as exc:
        raise LegacyPickleError(f"pickled payload is not decodable: {exc}") from exc


def encode_payload(data: Any) -> bytes:
    """JSON then zlib; values JSON cannot express degrade to their str form."""
    return zlib.compress(json.dumps(data, default=str).encode("utf-8"), level=9)


def inflate(compressed: bytes) -> bytes:
    try:
        return zlib.decompress(compressed)
    except zlib.error:
        return gzip.decompress(compressed)


def payload_texts(payload: Any) -> list[Any]:
    """The observations of a decoded payload; an old row can hold a bare list or text."""
    texts = payload.get("observations") if isinstance(payload, dict) else payload
    if not texts:
        return []
    return texts if isinstance(texts, list) else [texts]


def decode_payload(compressed: Any) -> Any:
    """Decode any historical shape. NULL or empty bytes decode to an empty entity."""
    if not compressed:
        return {"observations": []}
    try:
        raw = inflate(compressed)
    except TypeError:
        return {"observations": []}
    if is_pickle_payload(raw):
        if not legacy_pickle_allowed():
            raise LegacyPickleError(
                "row is zlib+pickle and legacy pickle reads are disabled "
                f"({LEGACY_PICKLE_ENV}=0); run migrations/reencode_legacy_pickle.py"
            )
        return load_legacy_pickle(raw)
    try:
        return json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"observations": [raw.decode("utf-8", errors="replace")]}
