import os
from pathlib import Path
from unittest import TestCase, skipUnless

from benchmark_bootstrap_teacher import (arena_summary, bind, clustered, label_lanes, metrics,
    policy, roster_ids, run_match, sample_indices)


def label(actions, selected, world=1):
    return dict(world_fingerprint=world, rows=[
        dict(key=[k,i], policy_key=[k], visits=v, q=q, selected=i == selected)
        for i,(k,v,q) in enumerate(actions)])


class TeacherCalibrationTests(TestCase):
    def test_stratified_sampling(self):
        for seed in range(10):
            roots = sample_indices(100, 4, 1, seed)
            self.assertEqual(len(roots),4)
            self.assertEqual([x//25 for x in roots],[0,1,2,3])
            self.assertEqual(roots,sample_indices(100,4,1,seed))
        self.assertEqual(sample_indices(0,3,8,2),[])
        self.assertEqual(sample_indices(1,3,8,2),[0])

    def test_grouped_payment_statistics_and_signed_gap(self):
        a = label([(1,4,.2),(1,6,.4),(2,8,.1)],1)
        b = label([(1,12,.5),(2,12,.25)],0,world=2)
        anchor = label([(1,8,.1),(2,12,.5)],1)
        groups, selected, total = policy(a)
        self.assertEqual((selected,total),((1,),18))
        self.assertAlmostEqual(groups[(1,)][1]/10,.32)
        m = metrics(a,b,anchor,8)
        self.assertEqual(m["agreement"],1.)
        self.assertEqual(m["same_worlds"],0.)
        self.assertAlmostEqual(m["q_gap"],-.25)
        self.assertAlmostEqual(m["aligned_tv"],1/18)
        self.assertEqual(m["pairwise_rank_agreement"],1.)

    def test_missing_action_or_low_visits_are_not_imputed(self):
        a = label([(1,16,.5),(2,1,.1)],0)
        b = label([(2,7,.1),(3,16,.8)],1)
        m = metrics(a,b,b,8)
        self.assertEqual(m["selected_supported"],0.)
        self.assertIsNone(m["q_gap"])
        self.assertIsNone(m["aligned_tv"])
        self.assertAlmostEqual(m["menu_jaccard"],1/3)
        self.assertIsNone(m["pairwise_rank_agreement"])

    def test_equal_game_weight_and_no_fake_interval(self):
        rows = [("a",0,{"x":0.})]*10+[("a",1,{"x":1.}),("b",2,{"x":None})]
        self.assertEqual(clustered(rows,"x")["mean"],.5)
        self.assertEqual(clustered(rows,"x")["roots"],11)
        self.assertIsNone(clustered([("a",0,{"x":1.})],"x")["bootstrap_95"])

    def test_arena_capped_games_unknown(self):
        games = [dict(spec=dict(colors=["white","red"],seed=1,starter=0,candidate_seat=seat),
                      budget=8,reference=16,outcome=outcome)
                 for seat,outcome in enumerate(("candidate","turn_limit"))]
        summary=arena_summary(games)
        self.assertEqual(summary["completed_pairs"],0)
        self.assertEqual(summary["all_game_score_bounds"],[.5,1.])
        self.assertIsNone(summary["paired_score"])

    @skipUnless(os.environ.get("P37_NATIVE_LIBRARY"),"Set P37_NATIVE_LIBRARY for native integration")
    def test_native_labels_do_not_change_driver(self):
        dll=bind(Path(os.environ["P37_NATIVE_LIBRARY"]))
        def card(name):
            key=name.encode()
            result=dll.cards_definition_id(key,len(key))
            self.assertTrue(result)
            return result
        ids={"white":[card("Plains")]*48+[card("Boros Recruit")]*4+
             [card("Ornithopter")]*4+[card("Rally the Line")]*4,
             "red":[card("Mountain")]*48+[card("Shock")]*4+
             [card("Blaze")]*4+[card("Burst Lightning")]*4}
        identity=dict(rosters=ids,worlds=2,depth=4,settlement=4,limits=[8,8000],
                      lanes=label_lanes([8,16],32))
        spec=dict(colors=["white","red"],seed=3200000000,starter=0)
        control=run_match(dll,spec,identity,[4,4])
        roots=sample_indices(sum(control["report"]["searches"]),3,1,spec["seed"])
        self.assertTrue(roots)
        probed=run_match(dll,spec,identity,[4,4],roots)
        self.assertEqual(control["report"],probed["report"])
        self.assertEqual(control["action_trace"],probed["action_trace"])
        self.assertEqual(len(probed["labels"]),len(roots)*4)
        for i in range(0,len(probed["labels"]),4):
            group=probed["labels"][i:i+4]
            self.assertEqual(len({x["root_id"] for x in group}),1)
            self.assertEqual(len({x["seed"] for x in group[:3]}),1)
            self.assertNotEqual(group[0]["seed"],group[-1]["seed"])
