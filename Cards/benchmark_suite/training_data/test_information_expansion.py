"""P47: the information-set frontier is independent of physical menu novelty."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_timed_search as p46
from test_batched_inference import fixture, roster


@unittest.skipUnless(os.environ.get("P47_NATIVE_LIBRARY"), "Set P47_NATIVE_LIBRARY")
class InformationExpansionTests(unittest.TestCase):
    def test_novel_node_bound_and_policy_accounting(self):
        dll = p46.bind(os.environ["P47_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pv"
            fixture(path)
            args = SimpleNamespace(model=path, precision=0, reuse=1, worlds=4, max_iterations=128,
                                   depth=12, settlement=8, turn_limit=8, decision_limit=8000)
            a, b = p46.p44.load(dll,args), p46.p44.load(dll,args)
            try:
                rosters = roster(dll)
                spec = dict(lane="arena", pair_id=0, id=0, colors=["white","blue"],
                            seed=4286012345, starter=0, candidate_seat=0)
                fixed = {}
                for name in ("infoset-expansion", "infoset-expansion-root-view", "infoset-expansion-no-memo"):
                    for clock in (0, 5):
                        p46.p45.configure(dll,a,name)
                        p46.p45.configure(dll,b,p46.BASELINE)
                        game = p46.run_game(dll,a,b,rosters,spec,args,clock)
                        if not clock:
                            fixed[name] = (game["action_trace"], game["report"])
                        inf = p46.inference_summary(dll,a,name,game["work"][0])
                        info = inf["information_expansion"]
                        rows = game["search_samples"][0]
                        self.assertGreater(info["new_nodes"],0)
                        self.assertEqual(info["tree_nodes"],sum(r[2] for r in rows))
                        self.assertEqual(info["new_nodes"],info["tree_nodes"]-len(rows))
                        self.assertTrue(all(1 <= r[2] <= r[1]+1 for r in rows))
                        self.assertGreater(info["policy_on_known_nodes"],0)
                        if name == "infoset-expansion-root-view":
                            self.assertEqual(inf["expansion"]["opponent_joint"],0)
                            self.assertGreater(inf["expansion"]["opponent_separate"],0)
                        else:
                            self.assertEqual(inf["expansion"]["joint"],info["new_nodes_with_policy"])
                        # A single accounted novel node for each expansion stop;
                        # terminal/depth cutoffs do not create a node.
                        self.assertEqual(info["new_nodes"],inf["expansion"]["stops"])
                self.assertEqual(fixed["infoset-expansion"], fixed["infoset-expansion-no-memo"])
            finally:
                dll.cards_pooled_model_destroy(a)
                dll.cards_pooled_model_destroy(b)


if __name__ == "__main__":
    unittest.main()
