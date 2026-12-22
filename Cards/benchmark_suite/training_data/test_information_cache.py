"""P49: exact actor-view prediction reuse, including fixed-search behavior parity."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_timed_search as bench
from test_batched_inference import fixture, roster


class AccountingTests(unittest.TestCase):
    def test_cache_savings_and_verification_are_counted_once(self):
        p45 = bench.p45
        work = dict(neural_priors=10,neural_values=9)
        memo = dict.fromkeys(p45.p44.NAMES,0)
        memo.update(requests=4,hits=1,value_stores=3)
        expansion = dict(trajectories=10,stops=5,joint=5,opponent_joint=2,
                         opponent_separate=0,cutoff_values=4,terminal=1)
        info = dict(searches=1,tree_nodes=6,new_nodes=5,new_nodes_with_policy=5,
                    same_actor_separate=0,policy_on_known_nodes=4,policy_on_forced_menus=0,
                    root_policy_calls=1)
        cache = dict(requests=10,hits=3,input_mismatches=1,stores=5,capacity_bypasses=1,
                     verified=0,failures=0,stored_bytes=1024)
        def summarize(counters):
            return p45.summarize_work(work,1,10,memo,expansion,"infoset-cache",info,counters)
        self.assertEqual(summarize(cache)["physical_search_forwards"],10)
        self.assertEqual(summarize(dict(cache,verified=3))["physical_search_forwards"],13)
        classified = dict(cache,**dict.fromkeys(p45.CACHE_MISMATCH_NAMES,0))
        classified["mismatch_entities"] = 1
        self.assertEqual(summarize(classified)["physical_search_forwards"],10)
        with self.assertRaises(RuntimeError):
            summarize(dict(classified,mismatch_state=1))
        for bad in (None,dict(cache,failures=1),dict(cache,verified=4),dict(cache,requests=11),
                    dict(cache,capacity_bypasses=0)):
            with self.assertRaises(RuntimeError):
                summarize(bad)


@unittest.skipUnless(os.environ.get("P49_NATIVE_LIBRARY"), "Set P49_NATIVE_LIBRARY")
class InformationCacheTests(unittest.TestCase):
    def test_fixed_search_parity_and_verified_hits(self):
        dll = bench.bind(os.environ["P49_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.pv"
            fixture(path)
            args = SimpleNamespace(model=path,precision=0,reuse=1,worlds=4,max_iterations=128,
                                   depth=12,settlement=8,turn_limit=6,decision_limit=8000,
                                   opening_iterations=32)
            handles = [bench.p44.load(dll,args) for _ in range(4)]
            a,b,oa,ob = handles
            try:
                rosters = roster(dll)
                spec = dict(lane="arena",pair_id=0,id=0,colors=["white","blue"],
                            seed=4289012345,starter=0,candidate_seat=0)
                for precision in (0,2):
                    for m in handles:
                        self.assertEqual(dll.cards_native_model_set_mixed_projection(m,precision),1)
                    for base,cached in (("infoset-expansion","infoset-cache"),
                                        ("infoset-expansion-root-view","infoset-cache-root-view")):
                        reference = None
                        for profile,verify in ((base,False),(cached,False),(cached,True)):
                            for m,n in ((a,profile),(b,bench.BASELINE),(oa,bench.BASELINE),(ob,bench.BASELINE)):
                                bench.p45.configure(dll,m,n,verify if m==a else False)
                            game = bench.run_game(dll,a,b,rosters,spec,args,0,opening_models=[oa,ob])
                            inf = bench.inference_summary(dll,a,profile,game["phase_work"]["postgame"][0])
                            behavior = (game["action_trace"],game["report"],inf["information_expansion"],inf["expansion"])
                            if reference is None:
                                reference = behavior
                            else:
                                self.assertEqual(reference,behavior)
                                cache = inf["information_cache"]
                                self.assertGreater(cache["hits"],0)
                                self.assertEqual(cache["failures"],0)
                                self.assertEqual(cache["verified"],cache["hits"] if verify else 0)
                                self.assertLessEqual(cache["stored_bytes"],inf["roots"]*(8<<20))
                                self.assertEqual(inf["policy_calls"]-inf["physical_policy_calls"],
                                                 cache["hits"]-cache["verified"])
                # Resetting to a legacy profile must disable and clear the cache.
                bench.p45.configure(dll,a,bench.BASELINE)
                self.assertFalse(any(bench.p45.information_cache_stats(dll,a).values()))
                self.assertEqual(dll.cards_native_model_set_information_cache(a,1,0),0)
                self.assertEqual(dll.cards_native_model_set_information_cache(a,0,1),0)
                self.assertEqual(dll.cards_native_model_set_information_cache(a,2,0),0)
            finally:
                for m in handles:
                    dll.cards_pooled_model_destroy(m)


if __name__ == "__main__":
    unittest.main()
