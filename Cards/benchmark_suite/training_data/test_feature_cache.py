"""P42 native feature and action-row equality on live search cache hits."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import benchmark_feature_cache as fc
from test_batched_inference import fixture, roster


@unittest.skipUnless(os.environ.get("P42_NATIVE_LIBRARY"),"Set P42_NATIVE_LIBRARY")
class NativeTests(unittest.TestCase):
    def test_exact_cache_hits_in_live_search(self):
        dll=fc.bind(os.environ["P42_NATIVE_LIBRARY"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.pv"
            fixture(path)
            model=dll.cards_pooled_model_load(str(path).encode())
            self.assertTrue(model)
            try:
                args=SimpleNamespace(worlds=4,iterations=32,depth=8,settlement=4,
                                     mode=4,decision_limit=8000,turn_limit=12,jobs=2)
                specs=[dict(colors=["white","blue"],seed=4201000000+j,starter=j%2) for j in range(3)]
                rosters=roster(dll)
                # Additional colors exercise tokens, mana creatures and life effects.
                for color,names in {
                    "black":("Swamp","Typhoid Rats","Murder","Cruel Cut","Vampire Opportunist",
                             "Sanitarium Skeleton","Unlikely Aid","Compound Fracture","Malakir Cullblade","Savage Gorger"),
                    "red":("Mountain","Shock","Nest Robber","Molten Ravager","Volcanic Dragon",
                           "Goblin Gathering","Goblin Gang Leader","Tin Street Cadet","Raid Bombardment","Burn Bright"),
                    "green":("Forest","Jungle Delver","Sentinel Spider","Wildwood Patrol","Gigantosaurus",
                             "Rumbling Baloth","Stony Strength","Woodland Mystic","Ilysian Caryatid","Rabid Bite"),
                }.items():
                    ids=[dll.cards_definition_id(n.encode(),len(n.encode())) for n in names]
                    self.assertTrue(all(ids))
                    rosters[color]=[ids[0]]*24+[i for i in ids[1:] for _ in range(4)]
                specs += [dict(colors=list(pair),seed=4201000100+j,starter=j%2)
                          for j,pair in enumerate((("black","red"),("blue","green"),("red","green")))]
                for precision in (0,2):
                    if not dll.cards_native_model_set_mixed_projection(model,precision):
                        self.assertEqual(precision,2)
                        continue
                    baseline=fc.checked(dll,model,specs,rosters,args,0,verify=64)
                    for m in (1,2,3,4):
                        result=fc.checked(dll,model,specs,rosters,args,m,baseline,verify=64)
                        f=result["features"]
                        self.assertEqual(f["verified_boards"],64)
                        self.assertGreaterEqual(f["verified_chunks"],64)
                        self.assertEqual(f["verify_failures"],0)
                    # Audit every hit in an entire small arena, including
                    # late positions and resource-only transitions, not only
                    # the first sample. The deliberately oversized quota is
                    # expected to remain partially unused in this test.
                    fc.configure(dll,model,4,1_000_000)
                    audited=fc.bench.lane(dll,model,specs,rosters,args,args.turn_limit,args.jobs)
                    all_hits=fc.stats(dll,model)
                    self.assertTrue(fc.inc.same_games(baseline["results"],audited["results"]))
                    self.assertEqual(all_hits["verified_boards"],
                                     all_hits["graph_hits"]+all_hits["topology_hits"])
                    self.assertEqual(all_hits["verified_topology"],all_hits["topology_hits"])
                    self.assertEqual(all_hits["verify_failures"],0)
                    off=fc.checked(dll,model,specs,rosters,args,0,baseline)
                    self.assertEqual(off["features"]["graph_queries"],0)
                    self.assertEqual(off["features"]["node_queries"],0)
            finally:
                dll.cards_pooled_model_destroy(model)


if __name__=="__main__":
    unittest.main()
