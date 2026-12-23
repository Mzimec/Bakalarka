"""Capture exact exported features and live predictions on the frozen Frontier roots."""
import ctypes as c
from hashlib import sha256
import struct

from encoder_cost import native
from benchmark_gumbel_calibration import Calibration, RootRow
from benchmark_timed_search import p45
from native.tools.compare.search_comparison import Result


def bind(dll):
    pointer = c.c_void_p
    size = c.c_size_t
    action = c.POINTER(native._Action)
    knowledge = c.POINTER(native.Knowledge)
    for name, result, args in (
        ("cards_priority_actions", size, (pointer, action, size)),
        ("cards_priority_public_history", pointer, (pointer, pointer)),
        ("cards_visit_entity_features_with_history", c.c_int,
         (pointer, pointer, knowledge, pointer, action, size, native.FEATURE_VISITOR, pointer)),
        ("cards_priority_root_calibration", c.c_int,
         (pointer, c.POINTER(native.Config), c.POINTER(native.CandidateSearchOptions), c.c_int,
          c.POINTER(Calibration), c.POINTER(Result), action, size, c.POINTER(size),
          c.POINTER(RootRow), size, c.POINTER(size), c.POINTER(p45.reuse.Failure))),
        ("cards_native_predict_with_history", c.c_int,
         (pointer, pointer, knowledge, pointer, action, size, native.DOUBLE, native.DOUBLE)),
    ):
        fn = getattr(dll, name)
        fn.restype, fn.argtypes = result, args


def capture(dll, model, pos, config):
    config = native.Config.from_buffer_copy(c.cast(config, c.POINTER(native.Config)).contents)
    n = dll.cards_priority_actions(pos, None, 0)
    menu = (native._Action * n)()
    if not n or dll.cards_priority_actions(pos, menu, n) != n:
        raise ValueError("Frozen legal menu changed")
    history = dll.cards_priority_public_history(config.history, pos)
    digests = []

    @native.FEATURE_VISITOR
    def encoded(_, data, _semantics, _hidden):
        batch = data.contents
        digest = sha256(struct.pack("<QQ", batch.groups, batch.bundles))
        for name, _ in batch._fields_[:6]:
            rows = getattr(batch, name)
            digest.update(struct.pack("<QQ", rows.count, rows.width))
            for col in ("values", "owner", "source", "target", "bundle", "parent"):
                ptr = getattr(rows, col)
                digest.update(bytes([bool(ptr)]))
                if ptr and rows.count:
                    length = rows.count * (rows.width if col == "values" else 1)
                    digest.update(c.string_at(ptr, 8 * length))
        digests.append(digest.hexdigest())

    args = model, pos, c.byref(config.knowledge), history, menu, n
    if not dll.cards_visit_entity_features_with_history(*args, encoded, None) or len(digests) != 1:
        raise ValueError("Feature exporter rejected frozen root")
    logits, value = (c.c_double * n)(), c.c_double()
    if not dll.cards_native_predict_with_history(*args, logits, c.byref(value)):
        raise ValueError("Live prediction rejected frozen root")
    config.model = model
    plans = {}
    options = native.CandidateSearchOptions(0,0,1)
    settings = Calibration(16,0,2.,1.,0.)
    plan, rows = (native._Action*4096)(), (RootRow*4096)()
    for iterations in (128,512,2048):
        config.iterations = iterations
        result, failure = Result(), p45.reuse.Failure()
        count, row_count = c.c_size_t(), c.c_size_t()
        ok = dll.cards_priority_root_calibration(pos,c.byref(config),c.byref(options),4,c.byref(settings),
                                                c.byref(result),plan,len(plan),c.byref(count),
                                                rows,len(rows),c.byref(row_count),c.byref(failure))
        if not ok or not count.value or result.search.trajectories != iterations:
            raise ValueError(f"Fixed selected-plan audit failed at {iterations}")
        plans[str(iterations)] = dict(actions=[bytes(a).hex() for a in plan[:count.value]],
                                     nodes=result.search.nodes, advances=result.search.advances,
                                     root_statistics=sha256(b"".join(bytes(r) for r in rows[:row_count.value])).hexdigest(),
                                     mean_value=struct.pack("<d",result.mean_value).hex())
    return dict(plans=plans, features=digests[0], actions=sha256(bytes(menu)).hexdigest(),
                logits=bytes(logits).hex(), value=bytes(value).hex())
