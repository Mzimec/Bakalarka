import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_bootstrap_teacher as p37
import benchmark_uct_world_allocation as p37b


def label(lane, seed, rows, selected=0, admitted=None):
    return dict(lane=lane["name"], root_id=12, turn=8, phase=4, decision=0, actor=0,
        seed=seed, requested_worlds=lane["worlds"], worlds=admitted or lane["worlds"],
        world_fingerprint=seed+lane["worlds"], trajectories=lane["iterations"], advances=123,
        elapsed_ns=1000000, rollouts=dict(runs=10,steps=100,terminal=9,capped=1,deck_outs=0),
        history_attempts=5,history_advances=15,history_worlds=0,history_candidates=0,history_draws=0,
        rows=[dict(key=[k],policy_key=[k],visits=n,q=q,selected=i==selected,plan=0)
              for i,(k,n,q) in enumerate(rows)])


def fixture():
    lanes = p37b.label_lanes([2,4],32,4,64)
    labels = [label(l,100+l["stream"],[(1,20,.5),(2,12,.1)]) for l in lanes]
    return dict(lanes=lanes,world_counts=[2,4],worlds=2,budget=32,reference_worlds=4,
                reference_iterations=64,min_q_visits=8), labels


class WorldAllocationTests(TestCase):
    def test_seed_pairing_and_context(self):
        identity,labels=fixture()
        self.assertEqual(len(p37b.group_roots(labels,identity)),1)
        labels[1]["seed"]=labels[0]["seed"]
        with self.assertRaises(ValueError):
            p37b.group_roots(labels,identity)
        identity,labels=fixture()
        labels[2]["turn"]+=1
        with self.assertRaises(ValueError):
            p37b.group_roots(labels,identity)
        identity,labels=fixture()
        with self.assertRaises(ValueError):
            p37b.group_roots(labels[:-1],identity)

    def test_signed_gap_cross_fit_and_averaging(self):
        lanes = p37b.label_lanes([2,4],32,4,64)
        candidate = [label(lanes[0],100,[(1,20,.2),(2,12,.1)],0),
                     label(lanes[1],101,[(1,20,.1),(2,12,.2)],1)]
        reference = [label(lanes[-2],102,[(1,30,.8),(2,34,.2)],0),
                     label(lanes[-1],103,[(1,30,.3),(2,34,.5)],1)]
        row=p37b.against_reference(candidate,reference,8)
        self.assertAlmostEqual(row["agreement"],.5)
        # Eval in ref A compares ref B's action (.2) with candidates .8/.2;
        # eval in ref B compares ref A's action (.3) with candidates .3/.5.
        self.assertAlmostEqual(row["q_gap"],-.2)
        self.assertEqual(row["q_gap_supported"],1.)
        self.assertIsNone(p37b.repeatability(*candidate,8)["q_gap"])

    def test_missing_q_is_not_imputed(self):
        lanes=p37b.label_lanes([2,4],32,4,64)
        a=label(lanes[0],100,[(1,20,.5),(3,12,.1)],0)
        b=label(lanes[1],101,[(1,20,.5),(3,12,.1)],0)
        refs=[label(lanes[-2],102,[(2,30,.3),(3,34,.2)],0),
              label(lanes[-1],103,[(2,30,.3),(3,34,.2)],0)]
        result=p37b.against_reference((a,b),refs,8)
        self.assertIsNone(result["q_gap"])
        self.assertEqual(result["q_gap_supported"],0.)
        self.assertEqual(result["selected_supported"],0.)

    def test_paired_delta_uses_only_common_direction_support(self):
        a = {name: .5 for name in p37b.DELTA}
        b = {name: .2 for name in p37b.DELTA}
        missing = dict(a,q_gap=None,pairwise_rank_agreement=None)
        delta = p37b.paired_directional_delta([a,missing],[missing,b])
        self.assertIsNone(delta["q_gap"])
        self.assertIsNone(delta["pairwise_rank_agreement"])
        self.assertEqual(delta["q_gap_pair_support"],0.)
        self.assertAlmostEqual(delta["agreement"],.15)

    def test_world_accounting(self):
        identity,labels=fixture()
        a,b=labels[2],labels[3]
        a["worlds"]=2
        a["history_worlds"]=2
        work=p37b.work_summary([a,b])
        self.assertEqual(work["requested_world_slots"],8)
        self.assertEqual(work["admitted_world_slots"],6)
        self.assertEqual(work["full_pool_fraction"],.5)
        self.assertEqual(work["history_attempted_direct_fallback_probes"],1)
        self.assertEqual(work["admitted_histogram"],{2:1,4:1})

    def test_summary_counts_root_not_direction(self):
        identity,labels=fixture()
        game=dict(spec=dict(id=0,colors=["white","red"]),report=dict(status="win"),
            labels=labels,control=True,control_elapsed_ns=1,elapsed_ns=2)
        report=p37b.summarize([game],identity)
        self.assertEqual(report["roots"]["informative"],1)
        self.assertEqual(report["comparisons"]["w2/independent-reference"]["agreement"]["roots"],1)
        self.assertEqual(report["work"]["w2"]["probes"],2)
        self.assertEqual(report["paired_deltas"]["w4-minus-w2"]["agreement"]["mean"],0.)
        self.assertIsNone(report["paired_deltas"]["w4-minus-w2"]["agreement"]["bootstrap_95"])

    @skipUnless(os.environ.get("P37B_NATIVE_LIBRARY"),"Set P37B_NATIVE_LIBRARY for native integration")
    def test_native_legacy_compatibility_and_world_limit(self):
        dll=p37b.bind(Path(os.environ["P37B_NATIVE_LIBRARY"]))
        def card(name):
            key=name.encode()
            result=dll.cards_definition_id(key,len(key))
            self.assertTrue(result)
            return result
        ids={"white":[card("Plains")]*48+[card("Boros Recruit")]*4+
             [card("Ornithopter")]*4+[card("Rally the Line")]*4,
             "red":[card("Mountain")]*48+[card("Shock")]*4+
             [card("Blaze")]*4+[card("Burst Lightning")]*4}
        identity=dict(rosters=ids,worlds=2,driver_iterations=4,depth=4,settlement=4,
                      limits=[8,8000],budget=64,world_counts=[2,64],
                      lanes=p37b.label_lanes([2,64],64,64,128))
        spec=dict(id=0,colors=["white","red"],seed=3200000000,starter=0)
        control=p37.run_match(dll,spec,identity,[4,4])
        roots=p37.sample_indices(sum(control["report"]["searches"]),1,1,spec["seed"])
        self.assertTrue(roots)
        probed=p37b.run_probe(dll,spec,identity,roots)
        self.assertEqual(control["report"],probed["report"])
        self.assertEqual(control["action_trace"],probed["action_trace"])
        self.assertEqual(len(probed["labels"]),6)
        self.assertEqual(len(p37b.group_roots(probed["labels"],identity)),1)
        for row in probed["labels"]:
            self.assertLessEqual(row["worlds"],row["requested_worlds"])
        self.assertTrue(any(row["worlds"] > 2 for row in probed["labels"]
                            if row["requested_worlds"] == 64))
        old=dict(identity,lanes=p37.label_lanes([64],128))
        legacy=p37.run_match(dll,spec,old,[4,4],roots)
        for result in (legacy,probed):
            result.update(spec=spec,root_indices=roots)
        self.assertTrue(p37b.check_p37(legacy,probed,identity))
        invalid=dict(identity,lanes=[dict(name="invalid",iterations=128,stream=0,worlds=65)])
        with self.assertRaises(ValueError):
            p37b.run_probe(dll,spec,invalid,roots)
