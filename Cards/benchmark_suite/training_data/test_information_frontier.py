"""P50: continue to an information frontier, with bounded traversal and exact reuse."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_timed_search as bench
from test_batched_inference import fixture, roster


@unittest.skipUnless(os.environ.get("P50_NATIVE_LIBRARY"), "Set P50_NATIVE_LIBRARY")
class InformationFrontierTests(unittest.TestCase):
    def test_frontier_cache_parity_and_safety_limits(self):
        dll = bench.bind(os.environ["P50_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.pv"
            fixture(path)
            args = SimpleNamespace(model=path,precision=0,reuse=1,worlds=4,max_iterations=128,
                                   depth=2,settlement=0,turn_limit=6,decision_limit=8000,
                                   opening_iterations=32)
            handles = [bench.p44.load(dll,args) for _ in range(4)]
            a,b,oa,ob = handles
            try:
                rosters = roster(dll)
                spec = dict(lane="arena",pair_id=0,id=0,colors=["white","blue"],
                            seed=4289012345,starter=0,candidate_seat=0)
                def run(profile, cap=256, verify=False, clock=0):
                    for m,n in ((a,profile),(b,bench.BASELINE),(oa,bench.BASELINE),(ob,bench.BASELINE)):
                        bench.p45.configure(dll,m,n,verify if m==a else False)
                    if profile in bench.p45.FRONTIER_PROFILES:
                        self.assertEqual(dll.cards_native_model_set_information_frontier(a,cap),1)
                    game = bench.run_game(dll,a,b,rosters,spec,args,clock,opening_models=[oa,ob])
                    inf = bench.inference_summary(dll,a,profile,game["phase_work"]["postgame"][0])
                    return game,inf
                for base,cached in (("infoset-frontier","infoset-cache-frontier"),
                                    ("infoset-frontier-root-view","infoset-cache-frontier-root-view")):
                    reference = None
                    for profile,cap,verify in ((base,256,False),(base,512,False),
                                               (cached,256,False),(cached,256,True)):
                        game,inf = run(profile,cap,verify)
                        behavior = (game["action_trace"],game["report"],inf["information_expansion"],inf["expansion"])
                        if reference is None:
                            reference = behavior
                        else:
                            self.assertEqual(reference,behavior)
                        stats = inf["frontier"]
                        self.assertGreater(stats["max_steps"],args.depth)
                        self.assertLess(stats["max_steps"],256)
                        self.assertEqual(stats["emergency_cutoffs"]+stats["deadline_cutoffs"],0)
                        self.assertGreater(stats["expansions"],0)
                        if profile == cached:
                            cache = inf["information_cache"]
                            self.assertGreater(cache["hits"],0)
                            self.assertEqual(cache["verified"],cache["hits"] if verify else 0)
                            self.assertEqual(cache["failures"],0)
                _,inf = run("infoset-frontier",cap=1)
                self.assertEqual(inf["frontier"]["max_steps"],1)
                self.assertGreater(inf["frontier"]["emergency_cutoffs"],0)
                self.assertEqual(inf["frontier"]["expansions"],0)
                args.max_iterations = 32768
                _,inf = run("infoset-cache-frontier",clock=1)
                self.assertLessEqual(inf["frontier"]["max_steps"],256)
                self.assertGreater(inf["frontier"]["trajectories"],0)
                for cap in (-1,1025):
                    self.assertEqual(dll.cards_native_model_set_information_frontier(a,cap),0)
                bench.p45.configure(dll,a,bench.BASELINE)
                self.assertEqual(dll.cards_native_model_information_frontier_limit(a),0)
                self.assertFalse(any(bench.p45.information_frontier_stats(dll,a).values()))
                self.assertEqual(dll.cards_native_model_set_information_frontier(a,256),0)
            finally:
                for m in handles:
                    dll.cards_pooled_model_destroy(m)


if __name__ == "__main__":
    unittest.main()
