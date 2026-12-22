import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_uct_world_arena as arena


def fixture(pair_id, seat, result, lane="arena", colors=("white","red")):
    worlds=[64,4] if seat==0 else [4,64]
    if lane=="mirror-candidate":
        worlds=[64,64]
    elif lane=="mirror-opponent":
        worlds=[4,4]
    work=[{k:0 for k in arena.WORK} for _ in range(2)]
    for i,w in enumerate(work):
        w.update(decisions=4,searches=2,trajectories=1024,advances=100,
                 search_elapsed_ns=1000000*(i+1),decision_elapsed_ns=2000000*(i+1))
    report=dict(status="win" if result in ("candidate","opponent") else result,
                lost_players=(1<<(seat if result=="opponent" else 1-seat)) if result in ("candidate","opponent") else 0,
                **{k:[w[k] for w in work] for k in ("decisions","searches","trajectories","advances")})
    return dict(spec=dict(id=pair_id*2+seat,pair_id=pair_id,lane=lane,colors=list(colors),
                          seed=3300000000+pair_id,starter=pair_id%2,candidate_seat=seat),
                seat_worlds=worlds,iterations=512,outcome=result,report=report,work=work,
                action_trace="same_physical_trace",elapsed_ns=10000000)


class WorldArenaTests(TestCase):
    def test_schedule_pairing_and_seed_separation(self):
        pairings=[("white","blue"),("red","green")]
        specs=arena.schedule(pairings,3300000000,5,3)
        main=[x for x in specs if x["lane"]=="arena"]
        self.assertEqual(len(main),20)
        controls=[x for x in specs if x["lane"]!="arena"]
        self.assertEqual(len(controls),12)
        self.assertFalse({x["seed"] for x in main}&{x["seed"] for x in controls})
        for i in range(0,len(main),2):
            a,b=main[i:i+2]
            self.assertEqual(a["seed"],b["seed"])
            self.assertEqual(a["colors"],b["colors"])
            self.assertEqual(a["starter"],b["starter"])
            self.assertEqual([a["candidate_seat"],b["candidate_seat"]],[0,1])
        self.assertEqual({x["seed"] for x in controls if x["lane"]=="mirror-candidate"},
                         {x["seed"] for x in controls if x["lane"]=="mirror-opponent"})

    def test_bounds_and_completed_pair_score(self):
        games=[fixture(0,0,"candidate"),fixture(0,1,"opponent"),
               fixture(1,0,"candidate"),fixture(1,1,"turn_limit")]
        report=arena.arena_summary(games)
        self.assertEqual(report["completed_pairs"],1)
        self.assertEqual(report["completed_pair_score"]["mean"],.5)
        self.assertEqual(report["paired_ties"],1)
        self.assertAlmostEqual(report["known_game_score"],2/3)
        self.assertEqual(report["all_game_score_bounds"],[.5,.75])
        self.assertEqual(report["selection"],"inconclusive_retain_opponent_default")
        self.assertEqual(report["work"]["candidate"]["trajectories"],4096)
        self.assertAlmostEqual(report["work"]["candidate"]["mean_search_decision_ms"],.75)

    def test_decisive_selection_requires_paired_uncertainty(self):
        games=[fixture(3*j+i,s,"candidate",colors=colors)
               for j,colors in enumerate(arena.p37.PAIRINGS) for i in range(3) for s in (0,1)]
        report=arena.arena_summary(games)
        self.assertEqual(report["selection"],"promote_candidate")
        self.assertEqual(report["lower_bound_bootstrap"]["bootstrap_95"],[1.,1.])
        games=[fixture(3*j+i,s,"opponent",colors=colors)
               for j,colors in enumerate(arena.p37.PAIRINGS) for i in range(3) for s in (0,1)]
        self.assertEqual(arena.arena_summary(games)["selection"],"retain_opponent_evidence")
        single=[fixture(0,s,"candidate") for s in (0,1)]
        self.assertEqual(arena.arena_summary(single)["selection"],"inconclusive_retain_opponent_default")

    def test_capped_pairs_not_scored_as_draws(self):
        report=arena.arena_summary([fixture(0,0,"decision_limit"),fixture(0,1,"turn_limit")])
        self.assertIsNone(report["completed_pair_score"]["mean"])
        self.assertIsNone(report["known_game_score"])
        self.assertEqual(report["all_game_score_bounds"],[0.,1.])

    def test_mirror_detects_physical_trace_mismatch(self):
        a,b=fixture(0,0,"candidate","mirror-opponent"),fixture(0,1,"opponent","mirror-opponent")
        self.assertTrue(arena.mirror_summary([a,b])["action_trace_equal"])
        b["action_trace"]="different"
        with self.assertRaises(ValueError):
            arena.mirror_summary([a,b])
        with self.assertRaises(ValueError):
            arena.group_pairs([a])

    def test_fixed_budget_validation(self):
        game=fixture(0,0,"candidate")
        identity=dict(candidate_worlds=64,opponent_worlds=4,budget=512)
        arena.validate_game(game,game["spec"],identity)
        game["work"][0]["trajectories"]-=1
        with self.assertRaises(ValueError):
            arena.validate_game(game,game["spec"],identity)

    @skipUnless(os.environ.get("P37C_NATIVE_LIBRARY"),"Set P37C_NATIVE_LIBRARY for native integration")
    def test_native_unequal_worlds_and_mirror(self):
        dll=arena.bind(Path(os.environ["P37C_NATIVE_LIBRARY"]))
        def card(name):
            key=name.encode()
            d=dll.cards_definition_id(key,len(key))
            self.assertTrue(d)
            return d
        ids={"white":[card("Plains")]*48+[card("Boros Recruit")]*4+
             [card("Ornithopter")]*4+[card("Rally the Line")]*4,
             "red":[card("Mountain")]*48+[card("Shock")]*4+
             [card("Blaze")]*4+[card("Burst Lightning")]*4}
        identity=dict(rosters=ids,candidate_worlds=64,opponent_worlds=4,budget=64,
                      depth=4,settlement=4,limits=[4,8000])
        specs=arena.schedule([("white","red")],3300000000,1,1)
        games=[arena.run_game(dll,s,identity) for s in specs]
        for lane in ("mirror-candidate","mirror-opponent"):
            self.assertTrue(arena.mirror_summary([g for g in games if g["spec"]["lane"]==lane])
                            ["action_trace_equal"])
        main=[g for g in games if g["spec"]["lane"]=="arena"]
        self.assertEqual(main[0]["seat_worlds"],[64,4])
        self.assertEqual(main[1]["seat_worlds"],[4,64])
        self.assertEqual(arena.arena_summary(main)["scheduled_pairs"],1)
        self.assertTrue(all(sum(g["report"]["searches"])>0 for g in main))
        # Confirm that world allocation actually reaches the native sampler;
        # this measures accepted history slots, not all admitted worlds.
        for g in main:
            seat=g["spec"]["candidate_seat"]
            self.assertGreater(g["work"][seat]["history_worlds"],4*g["work"][seat]["searches"])
