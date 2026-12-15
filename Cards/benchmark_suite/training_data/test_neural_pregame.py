import struct
from types import SimpleNamespace
import json
import numpy as np
import pytest
from benchmark_neural_pregame import pregame_export, opening_errors, audit_data


@pytest.mark.parametrize("magic,extra", [(b"CARDPV07", b""), (b"CARDPV08", struct.pack("<II",5,1)),
    (b"CARDPV09",struct.pack("<II",5,1)), (b"CARDPV10",struct.pack("<III",5,1,1)),
    (b"CARDPV10",struct.pack("<III",5,1,2))])
@pytest.mark.parametrize("flags", [49,57,63])
def test_exact_header(magic,extra,flags):
    old = struct.pack("<8sII",magic,32,flags)+extra+b"dummy weights"
    new = pregame_export(old)
    assert new[:12] == old[:12] and new[16:] == old[16:]
    assert struct.unpack_from("<I",new,12)[0] == flags|64
    with pytest.raises(ValueError):
        pregame_export(new)


@pytest.mark.parametrize("bad", [b"",struct.pack("<8sII",b"CARDPV06",32,49),
    struct.pack("<8sII",b"CARDPV07",32,17),struct.pack("<8sII",b"CARDPV07",0,49),
    struct.pack("<8sII",b"CARDPV07",32,56),struct.pack("<8sII",b"CARDPV10",32,49)])
def test_bad_header(bad):
    with pytest.raises(ValueError):
        pregame_export(bad)


def test_opening_audit():
    row = {"opening":[{"neural_priors":3,"neural_values":8},{}]}
    assert not opening_errors(row,{0})
    assert opening_errors(row,{1})
    row["opening"][0]["heuristic_priors"] = 1
    assert opening_errors(row,{0}) == ["opening_fallback_seat_0"]


def test_collection_audit(tmp_path):
    (tmp_path/"dataset.json").write_text(json.dumps({"strict_neural":True,"feature_flags":112}))
    np.savez(tmp_path/"train-a.npz",phase=[16,16,1],decision=[6,7,0],sample_buckets=[512,512,1],policy_weight=[1.,1.,1.])
    output = tmp_path/"audit.json"
    audit_data(SimpleNamespace(data=tmp_path,output=output))
    assert json.loads(output.read_text())["counts"]["pregame_policy"] == 2


def test_empty_collection_rejected(tmp_path):
    (tmp_path/"dataset.json").write_text(json.dumps({"strict_neural":True,"feature_flags":112}))
    np.savez(tmp_path/"train-a.npz",phase=[1],decision=[0],sample_buckets=[1])
    with pytest.raises(RuntimeError):
        audit_data(SimpleNamespace(data=tmp_path,output=None))
