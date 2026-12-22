import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_p38f_prefilter as d


class PrefilterTests(TestCase):
    def test_grid(self):
        lanes=d.lanes(128,4,"macro-gumbel",512)
        self.assertEqual([x["cap"] for x in lanes],[0,16,8,4,2,0])
        self.assertEqual([x["mode"] for x in lanes],[6,6,6,6,6,4])
        self.assertEqual([x["iterations"] for x in lanes],[128]*5+[512])
        self.assertEqual({x["stream"] for x in lanes},{0})
        self.assertEqual({x["root_width"] for x in lanes},{64})

    def test_counts(self):
        w=dict.fromkeys(d.FIELDS,0)
        w.update(root_before=12,root_after=4,root_required=1,menus=1,before=12,
                 after=4,required=1,binding_menus=1,policy_calls=1,policy_rows=4)
        d.validate_counts(w,4)
        with self.assertRaises(ValueError):
            d.validate_counts(w,0)
        w.update(root_after=5,after=5,policy_rows=5)
        with self.assertRaises(ValueError):
            d.validate_counts(w,4)
        # A declaration with five creatures must retain at least five options.
        w.update(root_required=5,required=5,overflow_menus=1,combat_menus=1,
                 combat_before=12,combat_after=5,combat_overflow_menus=1)
        d.validate_counts(w,4)

    def test_reference_support(self):
        reference=dict(world_fingerprint=3, rows=[
            dict(plan=1,selected=True,visits=9,q=.5),
            dict(plan=2,selected=False,visits=5,q=.2),
            dict(plan=3,selected=False,visits=0,q=0.)])
        candidate=dict(world_fingerprint=3, rows=[dict(plan=2,selected=True),dict(plan=1,selected=False)])
        result=d.compare(candidate,reference,4)
        self.assertTrue(result["retained"])
        self.assertFalse(result["agreement"])
        self.assertAlmostEqual(result["q_gap"],.3)
        candidate["world_fingerprint"]=4
        self.assertIsNone(d.compare(candidate,reference,4)["q_gap"])
        candidate["rows"]=[dict(plan=9,selected=True)]
        result=d.compare(candidate,reference,4)
        self.assertFalse(result["retained"])
        self.assertFalse(result["reference_contains_choice"])
        self.assertIsNone(result["q_gap"])

    @skipUnless(os.environ.get("P38F_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38F_NATIVE_LIBRARY and P38_MODEL for native integration")
    def test_native_matched_probe(self):
        dll=d.bind(Path(os.environ["P38F_NATIVE_LIBRARY"]))
        model=dll.cards_pooled_model_load(str(Path(os.environ["P38_MODEL"]).resolve()).encode("utf-8"))
        self.assertTrue(model)
        try:
            def card(name):
                key=name.encode()
                result=dll.cards_definition_id(key,len(key))
                self.assertTrue(result)
                return result
            identity=dict(worlds=2,driver_iterations=8,depth=4,settlement=4,limits=[12,8000],
                min_q_visits=2,rosters={
                    "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                            [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                    "red":[card("Mountain")]*48+[card("Shock")]*4+
                          [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            spec=dict(id=0,colors=["white","red"],seed=3540000000,starter=0)
            for mode in d.MODES:
                identity["lanes"]=d.lanes(16,2,mode,32)
                control=d.run_match(dll,model,spec,identity)
                indices,wide=d.e.choose_roots(control["roots"],12,6,1,spec["seed"])
                self.assertTrue(indices)
                data=d.run_match(dll,model,spec,identity,indices)
                for k in ("report","action_trace","roots"):
                    self.assertEqual(control[k],data[k])
                data.update(root_indices=indices,wide_indices=wide,spec=spec)
                report=d.summarize([data],identity)
                for lane in identity["lanes"]:
                    self.assertGreater(report["attempts"][lane["name"]].get("status_0",0),0)
                self.assertGreater(report["work"]["sample-2/all"]["proposal_totals"]["binding_menus"],0)
                self.assertGreater(report["quality_vs_reference"]["sample-2/all"]["n"],0)
                # Full baseline and all filtered repeats must preserve pass on
                # any root where the macro menu actually contains a pass plan.
                for root in d.group_roots(data,identity).values():
                    if root["full"]["status"] or root["full"]["decision"]!=0:
                        continue
                    passes={x["plan"] for x in root["full"]["rows"] if x["key"][0]==0}
                    if not passes:
                        continue
                    for name,r in root.items():
                        if not r["status"]:
                            self.assertTrue(passes & {x["plan"] for x in r["rows"]})
        finally:
            dll.cards_pooled_model_destroy(model)
