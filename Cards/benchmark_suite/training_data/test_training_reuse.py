"""P43 integration and configuration regressions."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_training_reuse as reuse
from test_batched_inference import fixture, roster


@unittest.skipUnless(os.environ.get("P43_NATIVE_LIBRARY"),"Set P43_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_strict_training_parity(self):
        dll=reuse.bind(os.environ["P43_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"
            fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                original=reuse.config(dll,model)
                self.assertIn(original["precision"],(0,1,2))
                self.assertIn((original["projection_cache"],original["feature_cache"]),((0,0),(2,0),(2,2)))
                self.assertIn(original["feature_cache"],(0,2))
                self.assertEqual(original["projection_measure"],0)
                self.assertEqual(original["feature_measure"],0)
                for level,measure,verify in ((3,0,0),(2,2,0),(2,0,1),(0,1,1)):
                    self.assertFalse(dll.cards_native_model_configure_reuse(model,level,measure,verify))
                    self.assertEqual(reuse.config(dll,model),original)
                rosters=roster(dll)
                specs=[dict(colors=["white","blue"],seed=4250000000+j,starter=j%2) for j in range(2)]
                for precision in (0,2):
                    if not dll.cards_native_model_set_mixed_projection(model,precision):
                        self.assertEqual(precision,2)
                        continue
                    for mode in (4,11):
                        args=SimpleNamespace(worlds=4,iterations=32,depth=8,settlement=4,
                            mode=mode,decision_limit=8000,turn_limit=12,jobs=2,export_stride=4,
                            root_noise=.15,move_temperature=.75,temperature_turns=4,tiered=False)
                        reuse.configure(dll,model,0)
                        ref=reuse.lane(dll,model,specs,rosters,args)
                        for level in (1,2):
                            reuse.configure(dll,model,level)
                            reuse.lane(dll,model,specs,rosters,args,reference=ref["results"])
                            self.assertFalse(any(reuse.fc.inc.stats(dll,model)[k]
                                                 for k in reuse.fc.inc.COUNTERS))
                            self.assertFalse(any(reuse.fc.stats(dll,model)[k]
                                                 for k in reuse.fc.COUNTERS))
                        reuse.configure(dll,model,2,True,32)
                        reuse.lane(dll,model,specs,rosters,args,reference=ref["results"])
                        self.assertEqual(reuse.fc.inc.stats(dll,model)["verified_boards"],32)
                        self.assertEqual(reuse.fc.stats(dll,model)["verified_boards"],32)
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
