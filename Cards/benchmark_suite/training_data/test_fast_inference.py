"""P40b: portable NumPy sparse math and real native search smoke."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

import benchmark_batched_inference as bench
import sparse_inference_replay as fast
from test_batched_inference import fixture,roster


@unittest.skipUnless(os.environ.get("P40B_NATIVE_LIBRARY"),"Set P40B_NATIVE_LIBRARY to AVX2 build")
class FastInferenceTests(unittest.TestCase):
    def test_matched_sparse_replay_and_live_hybrid(self):
        dll=bench.bind(os.environ["P40B_NATIVE_LIBRARY"]); fast.bind(dll)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"; fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode()); self.assertTrue(model)
            rows=[]; weights=[]; errors=[]
            @fast.Visitor
            def observe(_,ptr):
                try:
                    s=ptr.contents
                    if not weights: weights.append(fast.Model(s))
                    rows.append(fast.Request.read(s))
                    return int(len(rows)<64)
                except Exception as exc:
                    errors.append(exc); return 0
            args=SimpleNamespace(worlds=2,iterations=8,depth=6,settlement=4,mode=4,decision_limit=600)
            specs=[dict(colors=["white","blue"],seed=3600000000+i,starter=i) for i in range(2)]
            rosters=roster(dll)
            try:
                self.assertTrue(dll.cards_native_model_set_forward_replay(model,observe,None,1,1))
                try:
                    bench.game(dll,model,specs[0],rosters,args,8)
                except RuntimeError:
                    self.assertEqual(len(rows),64)
                finally:
                    dll.cards_native_model_set_forward_replay(model,fast.Visitor(),None,0,1)
                self.assertFalse(errors)
                self.assertEqual(len(rows),64)
                self.assertTrue(any(len(q.reference[0])>1 for q in rows))
                self.assertTrue(any(not len(q.reference[0]) for q in rows))
                self.assertLess(float(np.max([q.errors for q in rows])),2e-4)
                f=fast.Forward(weights[0],np)
                for size in (1,8,32,64):
                    for i in range(0,len(rows),size):
                        subset=rows[i:i+size]
                        for req,results in zip(subset,f.evaluate(fast.Packed(subset))):
                            for a,b in zip(req.reference,results):
                                np.testing.assert_allclose(a,b,rtol=0,atol=2e-4)
                # Actual live C++ sparse hook, not just an isolated forward function.
                self.assertTrue(dll.cards_native_model_set_mixed_projection(model,2))
                with fast.LiveBackend(dll,model,weights[0],np,1,128,2,0) as backend:
                    bench.lane(dll,model,specs,rosters,args,6,2)
                    self.assertGreater(backend.summary()["requests"],0)
                    self.assertFalse(backend.errors)
                self.assertTrue(dll.cards_native_model_set_mixed_projection(model,0))
                bench.game(dll,model,specs[0],rosters,args,6)
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
