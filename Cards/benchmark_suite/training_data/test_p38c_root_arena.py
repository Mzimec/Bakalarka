"""P38c scheduling, score bounds, strict ABI and common-opening tests."""
from copy import deepcopy
import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_p38c_root_arena as a

p37,p38,arena=a.p37,a.p38,a.arena


def identity():
    return dict(worlds=2,opening_iterations=8,candidate_budget=8,opponent_budget=16,
        budget=8,depth=4,settlement=4,limits=[8,8000],
        gumbel=a.calibration.settings(top_k=0,noise=0.,q=50.,world=False),cache_menus=1)


def fake_game(spec):
    design=identity()
    budgets=arena.seat_budgets(spec,design)
    work,opening=a.empty_work(),a.empty_opening()
    trace,ot=sha256(),sha256()
    for actor in (0,1):
        for phase,budget in ((a.PREGAME,8),(4,budgets[actor])):
            event=arena.Event()
            event.actor,event.phase,event.turn,event.options=actor,phase,1,2
            event.trajectories,event.advances=budget,budget*2
            event.neural_priors,event.neural_values=1,budget
            event.elapsed_ns,event.root_actions,event.covered_actions=10,2,2
            a.observe_event(event,work,opening,trace,ot,budgets,8)
    report=dict(status="turn_limit",turn=9,lost_players=0,
        **{k:[w[k] for w in work] for k in ("decisions","searches","trajectories","advances")})
    data=dict(spec=spec,seat_modes=a.seat_modes(spec),seat_worlds=[2,2],seat_iterations=budgets,
        iterations=budgets[0] if budgets[0]==budgets[1] else None,report=report,
        outcome="turn_limit",work=work,opening_work=opening,action_trace=trace.hexdigest(),
        opening_trace=ot.hexdigest(),elapsed_ns=100)
    a.validate_game(data,spec,design)
    return data


class RootArenaTests(TestCase):
    def test_schedule_roles_openings_and_caps(self):
        specs=arena.schedule([["white","red"]],3520000000,1,1)
        games=[fake_game(s) for s in specs]
        for lane,mode in (("mirror-candidate",14),("mirror-opponent",1)):
            control=[g for g in games if g["spec"]["lane"]==lane]
            self.assertTrue(all(g["seat_modes"]==[mode,mode] for g in control))
            self.assertTrue(a.mirror_summary(control)["action_trace_equal"])
        main=[g for g in games if g["spec"]["lane"]=="arena"]
        self.assertEqual(main[0]["seat_modes"],[14,1])
        self.assertEqual(main[1]["seat_modes"],[1,14])
        self.assertEqual(main[0]["seat_iterations"],[8,16])
        self.assertEqual(main[1]["seat_iterations"],[16,8])
        result=a.summarize(main)
        self.assertEqual(result["opening_pairs_equal"],1)
        self.assertEqual(result["all_game_score_bounds"],[0.,1.])
        self.assertIsNone(result["completed_pair_score"]["mean"])
        self.assertEqual(result["screening_direction"],"inconclusive")

    def test_reject_corrupt_opening_and_work(self):
        specs=[s for s in arena.schedule([["white","red"]],3520000000,1,1) if s["lane"]=="arena"]
        games=[fake_game(s) for s in specs]
        corrupt=deepcopy(games)
        corrupt[0]["opening_trace"]="different"
        with self.assertRaisesRegex(ValueError,"opening diverged"):
            a.summarize(corrupt)
        g=deepcopy(games[0])
        g["opening_work"][0]["trajectories"]+=1
        with self.assertRaisesRegex(ValueError,"trajectory accounting"):
            a.validate_game(g,specs[0],identity())
        g=deepcopy(games[0])
        g["work"][0]["heuristic_values"]+=1
        with self.assertRaisesRegex(ValueError,"strict"):
            a.validate_game(g,specs[0],identity())

    def test_wrong_budget_or_heuristic_observer(self):
        e=arena.Event()
        e.actor,e.options,e.phase,e.trajectories=0,2,a.PREGAME,16
        with self.assertRaisesRegex(ValueError,"trajectory budget"):
            a.observe_event(e,a.empty_work(),a.empty_opening(),sha256(),sha256(),[16,8],8)
        e.trajectories,e.heuristic_priors=8,1
        with self.assertRaisesRegex(ValueError,"heuristic fallback"):
            a.observe_event(e,a.empty_work(),a.empty_opening(),sha256(),sha256(),[16,8],8)

    @skipUnless(os.environ.get("P38C_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38C_NATIVE_LIBRARY and P38_MODEL for native integration")
    def test_native_mirrors_and_unequal_budget_opening(self):
        dll=a.bind(Path(os.environ["P38C_NATIVE_LIBRARY"]))
        model=dll.cards_pooled_model_load(str(Path(os.environ["P38_MODEL"]).resolve()).encode("utf-8"))
        self.assertTrue(model)
        try:
            def card(name):
                key=name.encode()
                d=dll.cards_definition_id(key,len(key))
                self.assertTrue(d)
                return d
            design=dict(identity(),rosters={
                "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                    [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                "red":[card("Mountain")]*48+[card("Shock")]*4+
                    [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            specs=arena.schedule([["white","red"]],3520000000,1,1)
            games=[a.run_game(dll,model,s,design) for s in specs]
            for lane in ("mirror-opponent","mirror-candidate"):
                group=[g for g in games if g["spec"]["lane"]==lane]
                self.assertTrue(a.mirror_summary(group)["report_equal"])
            result=a.summarize([g for g in games if g["spec"]["lane"]=="arena"])
            self.assertEqual(result["opening_pairs_equal"],1)
            for role in ("candidate","opponent"):
                self.assertGreater(result["work"][role]["postgame_searches"],0)
                self.assertEqual(result["work"][role]["heuristic_values"],0)
            # Explicitly invalid settings must fail before committing any action.
            invalid=dict(design,gumbel=dict(design["gumbel"],q_scale=-1.))
            with self.assertRaisesRegex(ValueError,'"ok": 0'):
                a.run_game(dll,model,specs[-1],invalid)
            # PUCT-only path at a constant budget is exactly the old strict API.
            oldspec=next(s for s in specs if s["lane"]=="mirror-opponent")
            constant=dict(design,opening_iterations=16)
            new=a.run_game(dll,model,oldspec,constant)
            class Options(c.Structure):
                _fields_=[("root_random_width",p37.I),("internal_random_width",p37.I),("cache_menus",p37.I)]
            fn=dll.cards_play_neutral_candidate_match
            fn.argtypes=(c.POINTER(p37.Game),c.POINTER(p37.Agent),p37.I,p37.I,c.POINTER(p37.Report),
                         arena.Observer,c.c_void_p,c.POINTER(Options),c.POINTER(p37.I),c.POINTER(p38.Failure))
            fn.restype=p37.I
            game=p37.make_game(oldspec,constant["rosters"])
            agents=(p37.Agent*2)(*[p37.Agent(55,3,2,16,4,4,model) for _ in range(2)])
            report,failure=p37.Report(),p38.Failure()
            trace,opening_trace=sha256(),sha256()
            work,opening=a.empty_work(),a.empty_opening()
            errors=[]
            @arena.Observer
            def observe(_,event):
                try:
                    a.observe_event(event.contents,work,opening,trace,opening_trace,[16,16],16)
                    return 1
                except Exception as exc:
                    errors.append(str(exc))
                    return 0
            ok=fn(c.byref(game),agents,*constant["limits"],c.byref(report),observe,None,
                  (Options*2)(Options(0,0,1),Options(0,0,1)),(p37.I*2)(1,1),c.byref(failure))
            self.assertTrue(ok)
            self.assertFalse(errors)
            self.assertEqual(failure.kind,0)
            self.assertEqual(new["report"],p37.snapshot(report))
            self.assertEqual(new["action_trace"],trace.hexdigest())
        finally:
            dll.cards_pooled_model_destroy(model)
