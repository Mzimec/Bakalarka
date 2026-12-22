"""Bitwise and live-path controls for P41 (set P41_NATIVE_LIBRARY)."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_batched_inference as bench
import benchmark_incremental_inference as inc
from test_batched_inference import fixture, roster


class Controls(unittest.TestCase):
    def test_timing_not_part_of_signature(self):
        r = dict(spec={}, report={}, action_trace="a", work={"search_ns":10,"searches":2})
        other = dict(r, work={"search_ns":20,"searches":2})
        self.assertTrue(inc.same_games([r],[other]))
        self.assertFalse(inc.same_games([r],[dict(other, action_trace="b")]))
        self.assertFalse(inc.same_games([r],[dict(other, work={"search_ns":20,"searches":3})]))


@unittest.skipUnless(os.environ.get("P41_NATIVE_LIBRARY"), "Set P41_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_cached_matches_are_exact(self):
        dll = inc.bind(os.environ["P41_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.pv"
            fixture(path)
            model = dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                args = SimpleNamespace(worlds=2, iterations=16, depth=6, settlement=4,
                                       mode=4, decision_limit=8000, turn_limit=10,
                                       jobs=2, verify_boards=32)
                specs = [dict(colors=["white","blue"],seed=3600000000+j,starter=j) for j in range(2)]
                rosters = roster(dll)
                for precision in (0, 2):
                    if not dll.cards_native_model_set_mixed_projection(model,precision):
                        self.assertEqual(precision,2)
                        continue # portable non-AVX2 builds still test FP64
                    inc.configure(dll,model,0)
                    ref = bench.lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
                    base = inc.stats(dll,model)
                    self.assertGreater(base["boards"],32)
                    self.assertEqual(base["entity_queries"],0)
                    for mode in (1,2,3):
                        counters = inc.verify_mode(dll,model,specs,rosters,args,mode,ref)
                        self.assertEqual(counters["boards"],base["boards"])
                        self.assertGreater(counters["entity_cross"],0)
                        if mode in (2,3):
                            self.assertGreater(counters["requirement_queries"],0)
                        if mode == 2:
                            self.assertGreater(counters["relation_queries"],0)
                    # Disable the optimization and compare to the initial run.
                    inc.configure(dll,model,0)
                    off = bench.lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
                    self.assertTrue(inc.same_games(ref["results"],off["results"]))
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    unittest.main()
