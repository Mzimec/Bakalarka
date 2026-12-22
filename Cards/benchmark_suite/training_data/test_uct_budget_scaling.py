import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_bootstrap_teacher as p37
import benchmark_uct_world_allocation as p37b
import benchmark_uct_budget_scaling as p37d
import benchmark_uct_world_arena as arena
from test_uct_world_allocation import label
from test_uct_world_arena import fixture as arena_fixture


def identity():
    return dict(budgets=[8,16],world_counts=[2,4],reference_iterations=32,reference_worlds=4,
        depth=4,settlement=4,min_q_visits=2,seed=3200000000,worlds=2,driver_iterations=4,
        games_per_matchup=2,roots_per_game=1,stride=1,limits=[8,8000],
        lanes=p37d.label_lanes([8,16],[2,4],4,32))


def synthetic():
    config=identity()
    labels=[label(l,100+l["stream"],[(1,l["iterations"]-4,.5),(2,4,.1)]) for l in config["lanes"]]
    game=dict(spec=dict(id=0,colors=["white","red"]),report=dict(status="win"),labels=labels,
              control=dict(report=True,action_trace=True),control_elapsed_ns=1,elapsed_ns=2,
              action_trace="abc",root_indices=[12])
    return config,game


class BudgetScalingTests(TestCase):
    def test_grid_size_and_streams(self):
        lanes=p37d.label_lanes([512,2048,4096],[4,16,64],64,8192)
        self.assertEqual(len(lanes),20)
        self.assertEqual(sum(l["iterations"] for l in lanes),56320)
        self.assertEqual(len({l["name"] for l in lanes}),20)
        self.assertEqual([l["stream"] for l in lanes],[0,1]*9+[2,3])

    def test_interaction_on_common_support(self):
        def row(n,missing=False):
            return {k:None if missing and k in ("q_gap","pairwise_rank_agreement") else n
                    for k in p37b.DELTA}
        report=p37d.interaction([[row(.8),row(.9,True)],[row(.4),row(.4)],
                                 [row(.3),row(.2)],[row(.2),row(.1)]])
        self.assertAlmostEqual(report["q_gap"],.3)
        self.assertAlmostEqual(report["agreement"],.35)
        self.assertEqual(report["q_gap_pair_support"],.5)
        self.assertEqual(report["rank_pair_support"],.5)
        with self.assertRaises(ValueError):
            p37d.interaction([[row(0)]]*3)

    def test_summary_is_root_clustered_and_reports_effort(self):
        config,game=synthetic()
        result=p37d.summarize([game],config)
        self.assertEqual(result["roots"],{"informative":1})
        self.assertEqual(result["comparisons"]["t16-w4/independent-reference"]["agreement"]["roots"],1)
        self.assertEqual(result["paired_deltas"]["budget/t16-w4-minus-t8-w4"]["agreement"]["mean"],0)
        self.assertEqual(result["interaction_effects"]["t16-w4-minus-t16-w2-minus-t8-w4+t8-w2"]
                         ["agreement"]["mean"],0)
        self.assertEqual(result["work"]["t16-w4"]["nominal_trajectories_per_world"],4)
        self.assertEqual(result["work"]["t16-w4"]["mean_trajectories_per_admitted_world"],4)

    def test_archive_control_checks_all_non_timing_fields(self):
        config,game=synthetic()
        old=dict(game,labels=[dict(x,lane=x["lane"].removeprefix("t8-"),elapsed_ns=42)
                              for x in game["labels"] if x["lane"].startswith("t8-")
                              or x["lane"] in p37b.REFERENCE])
        self.assertTrue(p37d.check_p37b(old,game,config))
        old["labels"][0]["advances"]+=1
        with self.assertRaises(ValueError):
            p37d.check_p37b(old,game,config)

    def test_different_seat_budgets_and_mirrors(self):
        config=dict(candidate_worlds=64,opponent_worlds=4,budget=512,
                    candidate_budget=4096,opponent_budget=512)
        for lane in ("arena","mirror-candidate","mirror-opponent"):
            for seat in (0,1):
                game=arena_fixture(0,seat,"candidate",lane)
                budgets=arena.seat_budgets(game["spec"],config)
                expected={"arena":[4096,512] if seat==0 else [512,4096],
                          "mirror-candidate":[4096,4096],"mirror-opponent":[512,512]}[lane]
                self.assertEqual(budgets,expected)
                game["seat_iterations"]=budgets
                game["iterations"]=budgets[0] if budgets[0]==budgets[1] else None
                for i,b in enumerate(budgets):
                    game["work"][i]["trajectories"]=game["work"][i]["searches"]*b
                    game["report"]["trajectories"][i]=game["work"][i]["trajectories"]
                arena.validate_game(game,game["spec"],config)
                game["seat_iterations"]=list(reversed(budgets)) if lane=="arena" else [1,1]
                with self.assertRaises(ValueError):
                    arena.validate_game(game,game["spec"],config)

    @skipUnless(os.environ.get("P37D_NATIVE_LIBRARY"),"Set P37D_NATIVE_LIBRARY for native integration")
    def test_native_crossed_probe_and_unequal_budget_arena(self):
        dll=p37b.bind(Path(os.environ["P37D_NATIVE_LIBRARY"]))
        def card(name):
            key=name.encode()
            d=dll.cards_definition_id(key,len(key))
            self.assertTrue(d)
            return d
        ids={"white":[card("Plains")]*48+[card("Boros Recruit")]*4+
             [card("Ornithopter")]*4+[card("Rally the Line")]*4,
             "red":[card("Mountain")]*48+[card("Shock")]*4+
             [card("Blaze")]*4+[card("Burst Lightning")]*4}
        config=dict(identity(),rosters=ids)
        spec=dict(id=0,colors=["white","red"],seed=3200000000,starter=0)
        driver=p37.run_match(dll,spec,config,[4,4])
        roots=p37.sample_indices(sum(driver["report"]["searches"]),1,1,spec["seed"])
        self.assertTrue(roots)
        crossed=p37b.run_probe(dll,spec,config,roots)
        old=p37b.run_probe(dll,spec,dict(config,lanes=p37b.label_lanes([2,4],8,4,32)),roots)
        for g in (crossed,old):
            g.update(spec=spec,root_indices=roots,control={k:g[k]==driver[k] for k in ("report","action_trace")})
            self.assertTrue(all(g["control"].values()))
        self.assertEqual(len(p37b.group_roots(crossed["labels"],config)),1)
        self.assertTrue(p37d.check_p37b(old,crossed,config))
        # Verify the independent arena obeys its two per-seat budgets.
        config.update(candidate_worlds=4,opponent_worlds=2,budget=8,candidate_budget=16,
                      opponent_budget=8,limits=[4,8000])
        dll=arena.bind(Path(os.environ["P37D_NATIVE_LIBRARY"]))
        specs=arena.schedule([("white","red")],3400000000,1,1)
        games=[arena.run_game(dll,s,config) for s in specs]
        for lane in ("mirror-candidate","mirror-opponent"):
            self.assertTrue(arena.mirror_summary([g for g in games if g["spec"]["lane"]==lane])
                            ["action_trace_equal"])
        main=[g for g in games if g["spec"]["lane"]=="arena"]
        self.assertEqual([g["seat_iterations"] for g in main],[[16,8],[8,16]])
        self.assertTrue(all(sum(g["report"]["searches"])>0 for g in main))
        self.assertEqual(arena.arena_summary(main)["scheduled_pairs"],1)
