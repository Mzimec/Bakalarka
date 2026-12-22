"""P46 clock accounting and real strict-neural integration."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_timed_search as p46
from test_batched_inference import fixture, roster


class ClockTests(unittest.TestCase):
    def test_clock_summary_reports_overshoots_and_iteration_ceiling(self):
        rows = [(9_000_000, 30, 12), (10_000_000, 40, 15),
                (11_000_000, 50, 16), (13_000_000, 64, 18)]
        s = p46.clock_summary(rows, 10_000_000, 64)
        self.assertEqual(s["searches"], 4)
        self.assertEqual(s["trajectories"], 184)
        self.assertEqual(s["mean_ms"], 10.75)
        self.assertEqual(s["p95_ms"], 13)
        self.assertEqual(s["overshoots"], 2)
        self.assertEqual(s["over_20pct_fraction"], .25)
        self.assertEqual(s["overshoot_total_ns"], 4_000_000)
        self.assertEqual(s["max_overshoot_ms"], 3)
        self.assertEqual(s["ceiling_fraction"], .25)
        self.assertEqual(s["total_tree_nodes"], 61)
        self.assertIsNone(p46.clock_summary(rows, 0, 64)["overshoots"])
        self.assertIsNone(p46.clock_summary([], 10_000_000, 64)["p95_ms"])
        with self.assertRaises(ValueError):
            p46.clock_summary([(1, 65, 1)], 10, 64)

    def test_world_round_accounting(self):
        world = dict.fromkeys(p46.p38d.FIELDS, 0)
        world.update(searches=2, requested_worlds=8, admitted_worlds=7, visited_worlds=7,
                     partial_pool_searches=1, min_load_sum=2, max_load_sum=3)
        p46.validate_exposure(world, 2, 9, 4)
        with self.assertRaises(RuntimeError):
            p46.validate_exposure(dict(world, visited_worlds=6, unused_pool_searches=1), 2, 9, 4)
        valid = dict(zip(p46.DEPTH_FIELDS, (9, 40, 25, 6, 4, 0)))
        p46.validate_depth(valid, 9, 52, 12)
        with self.assertRaises(RuntimeError):
            p46.validate_depth(dict(valid, transition_sum=53), 9, 52, 12)


@unittest.skipUnless(os.environ.get("P46_NATIVE_LIBRARY"), "Set P46_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_fixed_mirror_and_cooperative_deadline_profiles(self):
        dll = p46.bind(os.environ["P46_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pv"
            fixture(path)
            args = SimpleNamespace(model=path, precision=0, reuse=1, worlds=4, max_iterations=256,
                                   depth=8, settlement=4, turn_limit=4, decision_limit=8000)
            a = p46.p44.load(dll, args)
            b = p46.p44.load(dll, args)
            try:
                rosters = roster(dll)
                spec = dict(lane="arena", pair_id=0, id=0, colors=["white", "blue"],
                            seed=4290012345, starter=0, candidate_seat=0)
                for profile in (p46.BASELINE, *p46.DEFAULT_PROFILES, "expansion-root-view"):
                    p46.p45.configure(dll, a, profile)
                    p46.p45.configure(dll, b, p46.BASELINE)
                    # Verify clock-free mirror remains bit-exact for both physical seats.
                    mirror = dict(spec, lane="mirror-candidate")
                    games = [p46.run_game(dll, a, b, rosters, dict(mirror, id=i, candidate_seat=i),
                                          args, 0, ceiling=16) for i in (0, 1)]
                    self.assertTrue(p46.arena.mirror_summary(games)["report_equal"])
                    p46.p45.configure(dll, a, profile)
                    p46.p45.configure(dll, b, p46.BASELINE)
                    # Thin deadline and a high-ish ceiling. Avoid assertions on
                    # exact timings or trajectory counts (machine-dependent).
                    result = p46.run_game(dll, a, b, rosters, spec, args, 2)
                    for i, m, name in ((0, a, profile), (1, b, p46.BASELINE)):
                        w = result["work"][i]
                        self.assertGreater(w["searches"], 0)
                        inf = p46.inference_summary(dll, m, name, w)
                        self.assertGreater(inf["trajectories"], 0)
                        if name == "root-memo":
                            self.assertLessEqual(inf["policy_calls"], inf["roots"])
                        if name.startswith("expansion"):
                            self.assertGreater(inf["expansion"]["stops"], 0)
                        self.assertEqual(result["depth_work"][i]["trajectories"], w["trajectories"])
            finally:
                dll.cards_pooled_model_destroy(a)
                dll.cards_pooled_model_destroy(b)


if __name__ == "__main__":
    unittest.main()
