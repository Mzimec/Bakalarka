"""P45 accounting, exact-cache parity and native expansion frontier checks."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_search_efficiency as p45
from test_batched_inference import fixture, roster


class AccountingTests(unittest.TestCase):
    def test_budget_labels(self):
        for label, budget in (("root-memo",128),("root-memo@2x",256),("root-memo@3x",384),
                              ("root-memo@17",17)):
            self.assertEqual(p45.parse_lane(label,128),("root-memo",budget))
        for label in ("bad","root-memo@0","root-memo@4097","root-memo@-1","root-memo@","root-memo@2.5"):
            with self.assertRaises(ValueError):
                p45.parse_lane(label,128)

    def test_training_observer_omits_singleton_search(self):
        # Model the failure: two completed searches, only one emitted
        # training root, memo counts all 258 logical values.
        result=dict(results=[dict(report=dict(searches=[1,1],trajectories=[128,128]),
                                  work=dict(observed_roots=1))],
                    work=dict(observed_roots=1,neural_priors=1,neural_values=129))
        native=dict(searches=2,trajectories=256,neural_priors=2,neural_values=258,
                    heuristic_priors=0,heuristic_values=0)
        accounting=p45.collection_accounting(result,native)
        self.assertEqual(accounting["unobserved_searches"],1)
        self.assertEqual(accounting["unobserved_neural_work"],dict(neural_priors=1,neural_values=129))
        m=dict.fromkeys(p45.p44.NAMES,0)
        m.update(requests=258,hits=30,value_stores=228)
        e=dict.fromkeys(p45.EXP_NAMES,0)
        with self.assertRaises(RuntimeError):
            p45.summarize_work(result["work"],1,256,m,e,"root-memo")
        summary=p45.summarize_work(native,2,256,m,e,"root-memo")
        self.assertEqual(summary["physical_search_forwards"],230)
        # Exact agreement is still required if all searches are observed.
        result["results"][0]["work"]["observed_roots"]=2
        result["work"]["observed_roots"]=2
        with self.assertRaises(RuntimeError):
            p45.collection_accounting(result,native)
        with self.assertRaises(RuntimeError):
            p45.validate_totals(native,3,256)
        with self.assertRaises(RuntimeError):
            p45.validate_totals(dict(native,heuristic_values=1),2,256)

    def test_joint_accounting(self):
        m=dict.fromkeys(p45.p44.NAMES,0)
        m.update(requests=6,hits=2,value_stores=4)
        e=dict(trajectories=12,stops=7,joint=7,opponent_joint=3,
               opponent_separate=0,cutoff_values=4,terminal=1)
        w=dict(neural_priors=9,neural_values=13) # two root values
        r=p45.summarize_work(w,2,12,m,e,"expansion")
        self.assertEqual(r["physical_value_only_calls"],4)
        self.assertEqual(r["physical_search_forwards"],13)
        m["verified"]=2
        self.assertEqual(p45.summarize_work(w,2,12,m,e,"expansion")["physical_search_forwards"],15)
        with self.assertRaises(RuntimeError):
            p45.summarize_work(w,2,13,m,e,"expansion")
        with self.assertRaises(RuntimeError):
            p45.summarize_work(w,2,12,m,e,"expansion-root-view")


@unittest.skipUnless(os.environ.get("P45_NATIVE_LIBRARY"),"Set P45_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_profile_parity_and_expansion(self):
        dll=p45.bind(os.environ["P45_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"
            fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                rosters=roster(dll)
                specs=[dict(colors=["white","blue"],seed=4270000000+j,starter=j%2) for j in range(2)]
                args=SimpleNamespace(worlds=4,iterations=32,depth=8,settlement=4,
                    mode=11,decision_limit=8000,turn_limit=12,jobs=2,export_stride=4,
                    root_noise=0.,move_temperature=0.,temperature_turns=0,tiered=False)
                def run(label,reference=None,verify=False):
                    return p45.collect_lane(dll,model,rosters,specs,args,label,
                                            lambda _:None,reference,verify)
                for precision in (0,2):
                    if not dll.cards_native_model_set_mixed_projection(model,precision):
                        self.assertEqual(precision,2)
                        continue
                    p45.reuse.configure(dll,model,1)
                    full=run("full")
                    full_memo=run("full-memo",full["results"],True)
                    self.assertEqual(full["inference"]["native_search_work"],full_memo["inference"]["native_search_work"])
                    root=run("root-full")
                    root_memo=run("root-memo",root["results"],True)
                    self.assertEqual(root["inference"]["native_search_work"],root_memo["inference"]["native_search_work"])
                    self.assertFalse(dll.cards_native_model_set_search_accounting(model,2))
                    self.assertTrue(dll.cards_native_model_set_search_accounting(model,0))
                    self.assertFalse(any(p45.search_totals(dll,model).values()))
                    p45.reuse.lane(dll,model,specs,rosters,args,reference=root["results"])
                    self.assertFalse(any(p45.search_totals(dll,model).values()))
                    self.assertLessEqual(root_memo["inference"]["policy_calls"],root_memo["inference"]["roots"])
                    for mode in (-1,5):
                        self.assertFalse(dll.cards_native_model_set_expansion_leaf(model,mode))
                    self.assertFalse(dll.cards_native_model_set_expansion_leaf(model,1)) # root-only conflict
                    expansion=run("expansion-no-memo")
                    cached=run("expansion",expansion["results"],True)
                    e=cached["inference"]["expansion"]
                    self.assertGreater(e["joint"],0)
                    self.assertEqual(e["joint"],e["stops"])
                    self.assertGreater(e["opponent_joint"],0)
                    self.assertFalse(dll.cards_native_model_set_search_scope(model,0,0,1,0))
                    self.assertFalse(dll.cards_native_model_set_search_scope(model,-1,0,2,0))
                    control=run("expansion-root-view")
                    self.assertGreater(control["inference"]["expansion"]["opponent_separate"],0)
                    self.assertEqual(control["inference"]["expansion"]["opponent_joint"],0)
                    run("full",full["results"])
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
