"""Portable header migration tests; actual feature tests are native C++ fixtures."""
import struct

import pytest

from benchmark_encoder_coverage import coverage_export
from benchmark_compound_move_coverage import compound_export


def export(magic=b"CARDPV10", flags=9, hidden=32, schema=5, pooling=1, context=2):
    payload = struct.pack("<8sII", magic, hidden, flags)
    if magic in (b"CARDPV08", b"CARDPV09", b"CARDPV10"):
        payload += struct.pack("<II", schema, pooling)
    if magic == b"CARDPV10":
        payload += struct.pack("<I", context)
    return payload + bytes(range(128))


@pytest.mark.parametrize("magic", [b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10"])
@pytest.mark.parametrize("flags", [0, 1, 7, 9, 15])
def test_exact_one_bit(magic, flags):
    before = coverage_export(export(magic=magic, flags=flags))
    after = compound_export(before)
    assert before[:12] == after[:12]
    assert before[16:] == after[16:]
    assert len(before) == len(after)
    assert struct.unpack_from("<I", before, 12)[0] ^ struct.unpack_from("<I", after, 12)[0] == 32
    assert struct.unpack_from("<I", after, 12)[0] == flags | 48


@pytest.mark.parametrize("payload", [
    b"", b"CARDPV10", export(flags=9), export(flags=57), export(flags=89), export(flags=24),
    export(flags=25, hidden=0), export(flags=25, hidden=1025), export(flags=25, schema=4),
    export(flags=25, pooling=0), export(flags=25, context=0), export(flags=25, context=3),
    export(magic=b"CARDPV06", flags=25), export(magic=b"INVALID!", flags=25),
    struct.pack("<8sII", b"CARDPV10", 32, 25),
])
def test_reject_invalid_or_wrong_layout(payload):
    with pytest.raises(ValueError):
        compound_export(payload)


def test_reject_second_migration():
    before = coverage_export(export())
    with pytest.raises(ValueError):
        compound_export(compound_export(before))
