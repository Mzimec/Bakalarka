"""P48 regression: fixed, identical openings and phase-separated search work."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_timed_search as bench
from test_batched_inference import fixture, roster


class TraceTests(unittest.TestCase):
    def test_london_mulligan_counts(self):
        for m in range(8):
            actions = dict(mulligan=m, keep=int(m<7), put_on_bottom=m*(m+1)//2)
            self.assertEqual(bench.opening_hand_size(actions,7,True),7-m)
            self.assertIsNone(bench.opening_hand_size(actions,7,False))
            with self.assertRaises(RuntimeError):
                bench.opening_hand_size(dict(actions,put_on_bottom=actions["put_on_bottom"]+1),7,True)

    def test_trace_reference_rejects_changed_opening(self):
        game = dict(spec=dict(colors=["white", "blue"], seed=1, starter=0, candidate_seat=0),
                    opening=dict(completed=True, action_trace="a"))
        reference = {}
        self.assertEqual(bench.check_openings([game], reference), 1)
        swapped = deepcopy(game)
        swapped["spec"]["candidate_seat"] = 1
        self.assertEqual(bench.check_openings([swapped], reference), 1)
        swapped["opening"]["action_trace"] = "b"
        with self.assertRaises(RuntimeError):
            bench.check_openings([swapped], reference)
        swapped["opening"]["completed"] = False
        with self.assertRaises(RuntimeError):
            bench.check_openings([swapped], {})


@unittest.skipUnless(os.environ.get("P48_NATIVE_LIBRARY"), "Set P48_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_shared_opening_is_independent_of_postgame_frontier_and_clock(self):
        dll = bench.bind(os.environ["P48_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pv"
            fixture(path)
            args = SimpleNamespace(model=path, precision=0, reuse=1, worlds=4, max_iterations=128,
                                   depth=12, settlement=8, turn_limit=6, decision_limit=8000,
                                   opening_iterations=32)
            handles = []
            try:
                for _ in range(4):
                    handles.append(bench.p44.load(dll, args))
                a,b,oa,ob = handles
                rosters = roster(dll)
                spec = dict(lane="arena", pair_id=0, id=0, colors=["white","blue"],
                            seed=4287012345, starter=0, candidate_seat=0)
                reference = {}
                for name,clock in (("full-memo",0), ("expansion",2), ("infoset-expansion",5),
                                    ("infoset-expansion-root-view",2)):
                    for m,profile in ((a,name),(b,bench.BASELINE),(oa,bench.BASELINE),(ob,bench.BASELINE)):
                        bench.p45.configure(dll,m,profile)
                    # Opening cap intentionally exceeds fixed postgame mirror
                    # cap to prove the two budgets are independent.
                    ceiling = 16 if not clock else None
                    games = [bench.run_game(dll,a,b,rosters,dict(spec,id=i,candidate_seat=i),
                                args,clock,ceiling=ceiling,opening_models=[oa,ob]) for i in (0,1)]
                    self.assertEqual(bench.check_openings(games,reference),1)
                    summary = bench.summarize(games,args,clock)
                    self.assertEqual(summary["opening_audit"]["candidate"],summary["opening_audit"]["opponent"])
                    self.assertEqual(summary["clock_scope"],"postgame")
                    for g in games:
                        for i in (0,1):
                            self.assertTrue(g["opening"]["completed"])
                            self.assertTrue(all(r[1]==32 for r in g["phase_samples"]["opening"][i]))
                            audit=g["opening"]["seats"][i]
                            self.assertEqual(audit["starting_hand_size"],7-audit["mulligan"])
                            opening=g["phase_work"]["opening"][i]
                            post=g["phase_work"]["postgame"][i]
                            self.assertEqual(opening["trajectories"],32*opening["searches"])
                            self.assertEqual(g["work"][i]["trajectories"],opening["trajectories"]+post["trajectories"])
                    for i,(m,om,n) in enumerate(((a,oa,name),(b,ob,bench.BASELINE))):
                        role=("candidate","opponent")[i]
                        work=summary["phase_work"]["postgame"][role]
                        inf=bench.inference_summary(dll,m,n,work)
                        opening_inf=bench.inference_summary(dll,om,bench.BASELINE,summary["phase_work"]["opening"][role])
                        self.assertEqual(inf["trajectories"],summary["clock"][role]["trajectories"])
                        self.assertEqual(opening_inf["trajectories"],summary["opening_clock"][role]["trajectories"])
                        self.assertFalse(any(opening_inf["expansion"].values()))
                        if n.startswith("infoset-expansion"):
                            self.assertEqual(inf["information_expansion"]["tree_nodes"],
                                             summary["clock"][role]["total_tree_nodes"])
                # Alias rejection protects separate model accounting.
                with self.assertRaises(RuntimeError):
                    bench.run_game(dll,a,b,rosters,spec,args,2,opening_models=[a,ob])
            finally:
                for model in handles:
                    dll.cards_pooled_model_destroy(model)


if __name__ == "__main__":
    unittest.main()
