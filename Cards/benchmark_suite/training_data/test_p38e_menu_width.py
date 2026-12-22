import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_p38e_menu_width as d


class MenuCostTests(TestCase):
    def test_strata(self):
        self.assertEqual([d.bucket(w) for w in (0,1,2,4,5,16,17,64,65,128,129)],
                         ["0-1","0-1","2-4","2-4","5-8","9-16","17-32","33-64","65-128","65-128","129+"])
        roots=[dict(width=i,decision=1 if i in (0,1) else 0) for i in range(20)]
        ix,wide=d.choose_roots(roots,8,4,1,1)
        self.assertEqual(len(ix),8)
        self.assertEqual(len(set(ix)),8)
        self.assertTrue(set(wide)&{0,1})
        self.assertEqual((ix,wide),d.choose_roots(roots,8,4,1,1))
        self.assertEqual(d.choose_roots([],8,4,1,1),([],[]))

    def test_identity_validation(self):
        configs=d.lanes(8,2)
        root=dict(root_id=1,turn=3,phase=4,decision=0,actor=0,width=8)
        game=dict(roots=[root],root_indices=[0],labels=[
            dict(root,lane=x["name"],seed=14,status=1) for x in configs])
        self.assertEqual(len(d.group_roots(game,dict(lanes=configs))),1)
        game["labels"][0]["seed"]=15
        with self.assertRaisesRegex(ValueError,"seeds differ"):
            d.group_roots(game,dict(lanes=configs))

    @skipUnless(os.environ.get("P38E_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38E_NATIVE_LIBRARY and P38_MODEL for native integration")
    def test_native_matched_probe(self):
        dll=d.bind(Path(os.environ["P38E_NATIVE_LIBRARY"]))
        model=dll.cards_pooled_model_load(str(Path(os.environ["P38_MODEL"]).resolve()).encode("utf-8"))
        self.assertTrue(model)
        try:
            def card(name):
                key=name.encode()
                result=dll.cards_definition_id(key,len(key))
                self.assertTrue(result)
                return result
            identity=dict(worlds=2,driver_iterations=8,depth=4,settlement=4,limits=[8,8000],
                lanes=d.lanes(16,2),rosters={
                    "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                            [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                    "red":[card("Mountain")]*48+[card("Shock")]*4+
                          [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            spec=dict(id=0,colors=["white","red"],seed=3540000000,starter=0)
            control=d.run_match(dll,model,spec,identity)
            indices,wide=d.choose_roots(control["roots"],8,4,1,spec["seed"])
            self.assertTrue(indices)
            probed=d.run_match(dll,model,spec,identity,indices)
            for k in ("report","action_trace","roots"):
                self.assertEqual(control[k],probed[k])
            probed.update(root_indices=indices,wide_indices=wide,spec=spec)
            report=d.summarize([probed],identity)
            for x in identity["lanes"]:
                self.assertGreater(report["attempts"][x["name"]].get("status_0",0),0)
            self.assertGreater(report["paired_cost"]["macro-puct_vs_atomic-puct/all"]["n"],0)
        finally:
            dll.cards_pooled_model_destroy(model)
