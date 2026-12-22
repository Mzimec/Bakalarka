"""P44 native integration: verify scoped policy and same-input value reuse."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_policy_scope as scope
import benchmark_training_reuse as reuse
from test_batched_inference import fixture, roster


@unittest.skipUnless(os.environ.get("P44_NATIVE_LIBRARY"), "Set P44_NATIVE_LIBRARY")
class ScopeTests(unittest.TestCase):
    def test_scope_and_exact_cache(self):
        dll=scope.bind(os.environ["P44_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"
            fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                rosters=roster(dll)
                specs=[dict(colors=["white","blue"],seed=4260000000+j,starter=j%2)
                       for j in range(2)]
                args=SimpleNamespace(worlds=4,iterations=32,depth=8,settlement=4,
                    mode=11,decision_limit=8000,turn_limit=12,jobs=2,export_stride=4,
                    root_noise=0.,move_temperature=0.,temperature_turns=0,tiered=False)
                for precision in (0,2):
                    if not dll.cards_native_model_set_mixed_projection(model,precision):
                        self.assertEqual(precision,2)
                        continue
                    reuse.configure(dll,model,1)
                    scope.configure(dll,model,"full")
                    ref=reuse.lane(dll,model,specs,rosters,args)
                    for bad in ((-2,0,0,0),(0,1,0,0),(-1,65,0,0),
                                (-1,0,3,0),(-1,0,0,1),(-1,0,2,2)):
                        self.assertFalse(dll.cards_native_model_set_search_scope(model,*bad))
                    for name in ("value-memo","joint-memo"):
                        scope.configure(dll,model,name,True)
                        reuse.lane(dll,model,specs,rosters,args,reference=ref["results"])
                        m=scope.stats(dll,model)
                        self.assertGreater(m["hits"],0)
                        self.assertEqual(m["verified"],m["hits"])
                        self.assertEqual(m["failures"],0)
                        if name=="joint-memo":
                            self.assertGreater(m["policy_hits"],0)
                        else:
                            self.assertEqual(m["policy_hits"],0)
                    scope.configure(dll,model,"root-full")
                    uncut=reuse.lane(dll,model,specs,rosters,args)
                    self.assertLessEqual(uncut["work"]["neural_priors"],uncut["work"]["observed_roots"])
                    scope.configure(dll,model,"root-8")
                    root=reuse.lane(dll,model,specs,rosters,args)
                    self.assertGreater(root["work"]["observed_roots"],0)
                    self.assertLessEqual(root["work"]["neural_priors"],root["work"]["observed_roots"])
                    self.assertLess(root["work"]["neural_priors"]/root["work"]["observed_roots"],
                                    ref["work"]["neural_priors"]/ref["work"]["observed_roots"])
                    reuse.lane(dll,model,specs,rosters,args,reference=root["results"])
                    self.assertEqual(scope.stats(dll,model)["hits"],0)
                    scope.configure(dll,model,"full")
                    reuse.lane(dll,model,specs,rosters,args,reference=ref["results"])
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
