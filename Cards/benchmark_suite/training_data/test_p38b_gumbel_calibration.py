"""Regression tests for the P38b calibration harness and its native ABI."""
from copy import deepcopy
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_p38b_gumbel_calibration as p38b
import benchmark_gumbel_full_menu as p38
from test_gumbel_full_menu import identity as baseline_identity


def config(phase="calibration",budgets=(16,32)):
    cells,contrasts=p38b.presets(phase,0.,20.,True,0,(2,4,8))
    return dict(baseline_identity(),phase=phase,calibrated=True,budgets=list(budgets),
        modes=list(cells),cells=cells,contrasts=contrasts,width_strata=[2,4,8],
        reference_iterations=64,lanes=p38b.label_lanes(budgets,cells,2,64))


def fixture():
    design=config("menus")
    labels=[]
    for lane in design["lanes"]:
        n=lane["iterations"]
        width=lane["root_width"] or 3
        width=min(width,3)
        rows=[dict(key=[k],policy_key=[k],prior=v,plan=k,visits=n//width+(k<n%width),
                   q=.3-k*.1,selected=k==0) for k,v in enumerate((.5,.3,.2)[:width])]
        if width==2:
            for r in rows:
                r["prior"] /= .8
        gumbel=lane["mode"] in (13,14,16,17)
        for r in rows:
            # At elimination each visited arm has seen a full two-world cycle.
            r.update(decision_visits=2 if gumbel else r["visits"],
                     decision_worlds=2 if gumbel else -1,noise=0.,
                     log_prior=0.,decision_q=r["q"],decision_scale=20.,
                     decision_score=20.*r["q"])
        labels.append(dict(lane=lane["name"],root_id=12,turn=5,phase=4,decision=0,actor=0,
            requested_iterations=n,trajectories=n,advances=100,elapsed_ns=1000000,worlds=2,
            world_fingerprint=120+lane["stream"],seed=200+lane["stream"],status=0,root_actions=len(rows),
            covered_actions=len(rows),neural_priors=1,neural_values=n,rows=rows))
    game=dict(spec=dict(id=0,colors=["white","red"]),roots=[dict(root_id=12,turn=5,phase=4,decision=0,
        actor=0,width=5)],root_indices=[0],wide_indices=[0],labels=labels,control=dict(report=True,
        action_trace=True,roots=True),report={},action_trace="fixture")
    return design,game


class CalibrationTests(TestCase):
    def test_grid_is_prespecified_and_controls_are_identical(self):
        cells,contrasts=p38b.presets("calibration")
        self.assertEqual(len(cells),13)
        self.assertEqual(cells["full-gumbel-adaptive"]["calibration"],p38b.settings())
        self.assertEqual(cells["full-gumbel-k16"]["calibration"],p38b.settings(top_k=16))
        self.assertEqual(cells["full-gumbel-n0-world"]["calibration"]["world_aware"],1)
        self.assertEqual(cells["full-gumbel-n0-q50"]["calibration"]["q_scale"],50)
        self.assertIn(("full-gumbel-n0-world","full-gumbel-n0"),contrasts)
        lanes=p38b.label_lanes([128,512],cells,4,2048)
        self.assertEqual(len(lanes),54)
        self.assertEqual(sum(l["iterations"] for l in lanes),20736)
        self.assertEqual(len({l["name"] for l in lanes}),len(lanes))
        self.assertEqual([l["stream"] for l in lanes[-2:]],[2,3])

    def test_sweep_reports_paired_contrasts_and_world_coverage(self):
        design,game=fixture()
        out=p38b.summarize([game],design,0)
        self.assertEqual(out["roots"]["complete"],1)
        self.assertEqual(out["work"]["t16/capped-gumbel-2"]["complete_world_arm_fraction"],1.)
        self.assertIn("all/t16/capped-gumbel-2-minus-t16/capped-puct-2",out["paired_deltas"])
        self.assertIn("width-over-2/t16/capped-gumbel-2-minus-t16/full-gumbel-tuned",out["paired_deltas"])
        self.assertIn("all/full-gumbel-tuned/t32-minus-t16",out["budget_deltas"])
        self.assertEqual(out["budget_deltas"]["all/full-gumbel-tuned/t32-minus-t16"]["agreement"]["mean"],0.)

    def test_bad_score_or_world_cycle_is_rejected(self):
        design,game=fixture()
        row=next(x for x in game["labels"] if x["lane"]=="t16/full-gumbel-tuned/a")["rows"][0]
        row["decision_score"]+=1
        with self.assertRaisesRegex(ValueError,"elimination score"):
            p38.group_roots(game,design)
        row["decision_score"]-=1
        row.update(decision_visits=1,decision_worlds=1)
        with self.assertRaisesRegex(ValueError,"world cycle"):
            p38.group_roots(game,design)

    def test_control_ignores_only_time_and_new_row_fields(self):
        _,game=fixture()
        old=deepcopy(game)
        for label in old["labels"]:
            label["elapsed_ns"]=123
            for row in label["rows"]:
                for k in ("decision_q","decision_scale","decision_score","log_prior"):
                    row.pop(k)
        self.assertEqual(p38b.check_control(game,old),len(old["labels"]))
        old["labels"][0]["rows"][0]["q"]+=0.1
        with self.assertRaisesRegex(ValueError,"row drift"):
            p38b.check_control(game,old)

    @skipUnless(os.environ.get("P38_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38_NATIVE_LIBRARY and P38_MODEL for native integration")
    def test_live_override_and_legacy_abi(self):
        dll=p38.bind(Path(os.environ["P38_NATIVE_LIBRARY"]),True)
        path=Path(os.environ["P38_MODEL"]).resolve()
        model=dll.cards_pooled_model_load(str(path).encode("utf-8"))
        self.assertTrue(model)
        try:
            def card(name):
                key=name.encode()
                d=dll.cards_definition_id(key,len(key))
                self.assertTrue(d)
                return d
            design=dict(config(),rosters={
                "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                    [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                "red":[card("Mountain")]*48+[card("Shock")]*4+
                    [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            legacy=dict(design,calibrated=False,lanes=[l for l in design["lanes"]
                if l["name"].startswith("reference") or l["name"].split("/")[1]
                in ("full-puct","full-gumbel-adaptive","full-gumbel-k16")])
            legacy["lanes"]=[{k:v for k,v in l.items() if k!="calibration"} for l in legacy["lanes"]]
            spec=dict(id=0,colors=["white","red"],seed=3500000000,starter=0)
            driver=p38.run_match(dll,model,spec,design)
            ix,wide=p38.choose_roots(driver["roots"],3,2,1,spec["seed"])
            self.assertTrue(ix)
            old=p38.run_match(dll,model,spec,legacy,ix)
            new=p38.run_match(dll,model,spec,design,ix)
            for record in (old,new):
                for k in ("report","action_trace","roots"):
                    self.assertEqual(record[k],driver[k])
                record.update(spec=spec,root_indices=ix,wide_indices=sorted(wide),
                              control=dict(report=True,action_trace=True,roots=True))
            self.assertEqual(p38b.check_control(new,old),len(old["labels"]))
            report=p38b.summarize([new],design,len(old["labels"]))
            self.assertEqual(report["roots"]["complete"],len(ix))
            world=report["work"]["t32/full-gumbel-n0-world"]
            self.assertEqual(world["complete_world_arm_fraction"],1.)
            self.assertGreater(world["decision_arms"],0)
        finally:
            dll.cards_pooled_model_destroy(model)
