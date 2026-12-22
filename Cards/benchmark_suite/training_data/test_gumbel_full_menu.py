import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_gumbel_full_menu as p38


def identity():
    budgets=[8,16]
    modes=list(p38.MODES)
    return dict(budgets=budgets,modes=modes,worlds=2,root_cap=2,reference_iterations=32,
                driver_iterations=4,depth=4,settlement=4,roots_per_game=3,wide_roots=2,
                stride=1,seed=3500000000,min_q_visits=2,limits=[8,8000],
                library_sha256="fixture",model_sha256="fixture",
                lanes=p38.label_lanes(budgets,modes,2,2,32))


def synthetic():
    config=identity()
    labels=[]
    for l in config["lanes"]:
        n=l["iterations"]
        # Three legal actions; cap keeps the two highest clean priors.
        rows=[dict(key=[k],policy_key=[k],prior=v,plan=k,visits=n//3+(k<n%3),
                   q=.3-k*.1,selected=k==0) for k,v in enumerate((.5,.3,.2))]
        if l["root_width"]:
            rows=[dict(r,prior=r["prior"]/.8,visits=n//2) for r in rows[:2]]
        labels.append(dict(lane=l["name"],root_id=12,turn=5,phase=4,decision=0,actor=0,
            requested_iterations=n,trajectories=n,advances=100,elapsed_ns=1000000,worlds=2,
            world_fingerprint=120+l["stream"],seed=200+l["stream"],status=0,root_actions=len(rows),
            covered_actions=len(rows),neural_priors=1,neural_values=n,rows=rows))
    game=dict(spec=dict(id=0,colors=["white","red"]),roots=[dict(root_id=12,turn=5,phase=4,decision=0,
        actor=0,width=5)],root_indices=[0],wide_indices=[0],labels=labels,control=dict(report=True,
        action_trace=True,roots=True))
    return config,game


class FullMenuTests(TestCase):
    def test_lane_grid_and_references(self):
        lanes=p38.label_lanes([128,512],list(p38.MODES),4,16,2048)
        self.assertEqual(len(lanes),26)
        self.assertEqual(len({l["name"] for l in lanes}),26)
        self.assertEqual(sum(l["iterations"] for l in lanes),11776)
        self.assertEqual([l["stream"] for l in lanes[-2:]],[2,3])
        self.assertTrue(all(l["root_width"]==16 for l in lanes if l["mode"]>=15))

    def test_wide_root_sampling_is_repeatable(self):
        roots=[dict(width=w) for w in [1,2,4,50,5,60,8]]
        selected,wide=p38.choose_roots(roots,3,2,1,1)
        self.assertEqual(len(selected),3)
        self.assertTrue({3,5} <= set(selected))
        self.assertEqual((selected,wide),p38.choose_roots(roots,3,2,1,1))
        self.assertEqual(p38.choose_roots([],3,2,1,1),([],set()))

    def test_full_menu_and_exact_cap(self):
        config,game=synthetic()
        self.assertEqual(len(p38.group_roots(game,config)),1)
        out=p38.summarize([game],config)
        self.assertEqual(out["roots"]["complete"],1)
        self.assertEqual(out["roots"]["cap_binding"],1)
        self.assertEqual(out["comparisons"]["cap-binding/t8/full-puct"]["agreement"]["roots"],1)
        self.assertEqual(out["work"]["t8/capped-puct"]["mean_root_actions"],2)
        label=next(x for x in game["labels"] if x["lane"]=="t8/capped-puct/a")
        label["rows"][0]["prior"]+=.01
        with self.assertRaises(ValueError):
            p38.group_roots(game,config)

    def test_rejection_retained_not_scored(self):
        config,game=synthetic()
        failed=next(x for x in game["labels"] if x["lane"]=="t8/full-gumbel-k16/a")
        failed.update(status=2,failure=dict(kind=1,status=2,phase=4,decision=0))
        out=p38.summarize([game],config)
        self.assertEqual(out["roots"]["complete"],0)
        self.assertEqual(out["roots"]["informative"],1)
        self.assertEqual(out["attempts"]["t8/full-gumbel-k16"]["neural_rejected"],1)
        self.assertNotIn("all/t8/full-gumbel-k16",out["comparisons"])
        self.assertIn("all/t8/full-puct",out["comparisons"])
        for l in game["labels"]:
            if l["lane"]=="reference-a":
                l.update(status=2,failure=dict(kind=1,status=2,phase=4,decision=0))
        out=p38.summarize([game],config)
        self.assertEqual(out["roots"]["reference_rejected"],1)
        self.assertFalse(out["comparisons"])

    def test_matched_belief_drift_rejected(self):
        config,game=synthetic()
        game["labels"][0]["world_fingerprint"]+=10
        with self.assertRaises(ValueError):
            p38.group_roots(game,config)

    @skipUnless(os.environ.get("P38_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38_NATIVE_LIBRARY and P38_MODEL for integration")
    def test_native_driver_isolation_and_full_capped_rows(self):
        dll=p38.bind(Path(os.environ["P38_NATIVE_LIBRARY"]))
        model=dll.cards_pooled_model_load(str(Path(os.environ["P38_MODEL"]).resolve()).encode("utf-8"))
        self.assertTrue(model)
        try:
            self.assertEqual(dll.cards_native_model_schema(model),5)
            def card(name):
                key=name.encode()
                d=dll.cards_definition_id(key,len(key))
                self.assertTrue(d)
                return d
            config=dict(identity(),rosters={
                "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                    [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                "red":[card("Mountain")]*48+[card("Shock")]*4+
                    [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            total_success=0
            active_caps=0
            for j in (0,1):
                spec=dict(id=j,colors=["white","red"],seed=3500000000+j,starter=j)
                driver=p38.run_match(dll,model,spec,config)
                ix,wide=p38.choose_roots(driver["roots"],3,2,1,spec["seed"])
                self.assertTrue(ix)
                probed=p38.run_match(dll,model,spec,config,ix)
                for k in ("report","action_trace","roots"):
                    self.assertEqual(probed[k],driver[k])
                probed.update(root_indices=ix,wide_indices=sorted(wide),spec=spec,
                              control=dict(report=True,action_trace=True,roots=True))
                self.assertEqual(len(probed["labels"]),len(ix)*len(config["lanes"]))
                report=p38.summarize([probed],config)
                total_success+=report["roots"].get("informative",0)
                active_caps+=report["roots"].get("cap_binding",0)
            self.assertGreater(total_success,0,"All reference rows rejected; inspect the encoder")
            self.assertGreater(active_caps,0,"Fixture did not exercise a binding cap")
        finally:
            dll.cards_pooled_model_destroy(model)
