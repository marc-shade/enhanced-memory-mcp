"""curate_profiles_tools reads legacy pickled rows without executing them.

`_decompress_entity_data` was the last reader calling `pickle.loads` directly.
It now goes through payload_codec's no-globals unpickler: plain containers
decode, anything that names a class or callable is refused.

Run: python -m pytest -q tests/test_curate_profiles_pickle_safe.py

Gaps / not covered: real legacy rows from the live store are not read here
(migrations/reencode_legacy_pickle.py reports those); only the decode function
is exercised, not curate_profiles end to end.
"""

import json
import pickle
import zlib

import curate_profiles_tools as cpt

MARKER = "curate-pickle-probe-ran"


class _Boom:
    """Unpickling this with plain pickle.loads would call print(MARKER)."""

    def __reduce__(self):
        return (print, (MARKER,))


def test_a_plain_pickled_dict_still_decodes():
    blob = zlib.compress(pickle.dumps({"observations": ["kept"], "n": 3}))
    assert cpt._decompress_entity_data(blob) == {"observations": ["kept"], "n": 3}


def test_a_pickled_list_becomes_observations():
    blob = zlib.compress(pickle.dumps(["a", "b"]))
    assert cpt._decompress_entity_data(blob) == {"observations": ["a", "b"]}


def test_a_pickle_naming_a_callable_is_not_executed(capsys):
    blob = zlib.compress(pickle.dumps(_Boom()))
    out = cpt._decompress_entity_data(blob)
    assert MARKER not in capsys.readouterr().out
    # Refused as a pickle; the bytes fall through to the plain-text reader.
    assert out is None or list(out) == ["observations"]


def test_legacy_pickle_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ENHANCED_MEMORY_LEGACY_PICKLE", "0")
    blob = zlib.compress(pickle.dumps({"observations": ["kept"]}))
    out = cpt._decompress_entity_data(blob)
    assert out != {"observations": ["kept"]}


def test_json_rows_are_unaffected():
    blob = zlib.compress(json.dumps({"observations": ["j"]}).encode())
    assert cpt._decompress_entity_data(blob) == {"observations": ["j"]}
