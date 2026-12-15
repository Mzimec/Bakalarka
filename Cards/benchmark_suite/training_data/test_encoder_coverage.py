import struct

import pytest

from benchmark_encoder_coverage import coverage_export, summarize


def model(magic=b"CARDPV10", width=32, flags=9, schema=5, pooling=1, context=2):
    header = struct.pack("<8sII", magic, width, flags)
    if magic in (b"CARDPV08", b"CARDPV09", b"CARDPV10"):
        header += struct.pack("<II", schema, pooling)
    if magic == b"CARDPV10":
        header += struct.pack("<I", context)
    return header + bytes(range(64))


@pytest.mark.parametrize("magic", [b"CARDPV07", b"CARDPV08", b"CARDPV09", b"CARDPV10"])
def test_only_feature_flag_changes(magic):
    before = model(magic=magic)
    after = coverage_export(before)
    assert len(before) == len(after)
    assert struct.unpack_from("<I", after, 12)[0] == 25
    assert before[:12] == after[:12] and before[16:] == after[16:]


@pytest.mark.parametrize("before", [b"", b"CARDPV10", model(magic=b"CARDPV06"), model(schema=4),
                                    model(width=0), model(flags=8), model(flags=25), model(pooling=2),
                                    model(context=3)])
def test_invalid_headers_rejected(before):
    with pytest.raises(ValueError):
        coverage_export(before)


def test_summary_retains_all_failures():
    report = summarize(dict(attempts={"ok": 8, "skipped_untap": 1, "unsupported_request": 1},
                            games=[{"status": 0}, {"status": 2}], legacy_probe_parity=None))
    assert report["total"] == 10
    assert report["failures"] == 2
    assert report["failure_fraction"] == pytest.approx(.2)
    assert report["skipped_untap"] == 1
    assert report["game_statuses"] == {"0": 1, "2": 1}
