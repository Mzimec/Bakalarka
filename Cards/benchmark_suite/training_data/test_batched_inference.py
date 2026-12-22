"""Portable numerical and native integration tests for P40."""
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import batched_inference as fast
import benchmark_batched_inference as bench


def fixture(path,h=32):
    # Dynamic, contextual schema 5: known layout, deliberately nonzero weights.
    widths=(72+13*(h+1),36+3*h,336,139+h,305+2*h,296+3*h)
    n=2*h+1+sum((x+1)*h for x in widths)+h*h
    path.write_bytes(b"CARDPV10"+struct.pack("<5I",h,112,5,1,2)+
                     np.random.default_rng(42).normal(0,.05,n).astype("<f8").tobytes())


def roster(dll):
    data={"white":("Plains","Serra Angel","Pacifism","Fencing Ace","Hallowed Priest",
                  "Impassioned Orator","Angel of Vitality","Spiritual Guardian",
                  "Moorland Inquisitor","Tactical Advantage"),
          "blue":("Island","Counterspell","Sworn Guardian","Opt","Unsummon","Cloudkin Seer",
                  "Winged Words","Wall of Runes","Frilled Sea Serpent","Waterknot")}
    result={}
    for color,names in data.items():
        ids=[dll.cards_definition_id(n.encode(),len(n.encode())) for n in names]
        assert all(ids)
        result[color]=[ids[0]]*24+[i for i in ids[1:] for _ in range(4)]
    return result


class BatchTests(unittest.TestCase):
    def test_graphs_are_isolated_in_batch(self):
        rng=np.random.default_rng(42)
        h,g=4,12
        f=fast.Forward.__new__(fast.Forward)
        f.xp,f.h=np,h
        def random(shape):
            return rng.normal(0,.1,shape).astype(np.float32)
        f.layers={name:(random((width,h)),random((h,))) for name,width in
                  dict(state=2+(g+1)*(h+1),action=3+3*h,entity=4+h,
                       relation=5+2*h,argument=2+3*h).items()}
        f.sem,f.tree,f.policy,f.value,f.bias=random((3,h)),random((h,h)),random(h),random(h),0.
        def request(empty=False):
            def row(x,**indices):
                return dict(x=np.asarray(x,np.float32),**{k:np.asarray(v,np.int64) for k,v in indices.items()})
            r=dict(states=row(random((1,2))),entities=row(random((3,4)),owner=[0,2,1],bundle=[0,1,2]),
                   relations=row([[0,0,0,1,0],[0,0,0,0,1]],owner=[0,0],source=[0,0],target=[1,2]))
            if empty:
                r.update(actions=row(np.empty((0,3)),owner=[],source=[],bundle=[]),
                         arguments=row(np.empty((0,2)),owner=[],source=[],target=[],bundle=[],parent=[]))
            else:
                r.update(actions=row(random((2,3)),owner=[0,0],source=[1,-1],bundle=[0,2]),
                         arguments=row(random((3,2)),owner=[0,0,1],source=[1,-1,2],
                                       target=[2,2,-1],bundle=[1,2,0],parent=[-1,0,-1]))
            return fast.Request(r,g,1,True,2)
        requests=[request(),request(True),request()]
        actual=f.evaluate(requests)
        for req,group in zip(requests,actual):
            for expected,observed in zip(f.evaluate([req])[0],group):
                np.testing.assert_allclose(observed,expected,rtol=1e-5,atol=1e-6)


@unittest.skipUnless(os.environ.get("P40_NATIVE_LIBRARY"),"Set P40_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_strict_live_numpy_parity(self):
        dll=bench.bind(os.environ["P40_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"
            fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                args=SimpleNamespace(worlds=2,iterations=8,depth=6,settlement=4,mode=4,decision_limit=8000)
                specs=[dict(colors=["white","blue"],seed=3600000000+j,starter=j) for j in range(2)]
                rosters=roster(dll)
                bench.lane(dll,model,specs,rosters,args,8,2)
                with fast.Backend(dll,model,np,8,100,2e-4) as backend:
                    # Raises on any native rejection, callback error or heuristic fallback.
                    bench.lane(dll,model,specs,rosters,args,8,2)
                    summary=backend.summary()
                    self.assertGreater(summary["validation_requests"],10)
                    self.assertIsNotNone(summary["policy_top1_agreement"])
                    self.assertLess(max(summary["max_abs_error"]),2e-4)
                    self.assertFalse(backend.errors)
                # Detaching the hook restores the native path.
                bench.lane(dll,model,specs,rosters,args,8,2)
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
