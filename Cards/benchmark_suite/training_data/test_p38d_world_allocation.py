"""P38d: matched factorial contrasts, native exposure and fixed-pregame controls."""
from copy import deepcopy
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import benchmark_p38d_world_allocation as d


def exposure(**values):
    return dict({name: 0 for name in d.FIELDS}, **values)


def simple_pair(seed, outcomes):
    return [dict(spec=dict(colors=["white", "red"], seed=seed, starter=0,
        pair_id=seed, candidate_seat=seat), outcome=outcome)
        for seat, outcome in enumerate(outcomes)]


class WorldAllocationTests(TestCase):
    def test_grid_and_planned_contrasts(self):
        self.assertEqual(len(d.NAMES), 9)
        self.assertEqual(list(d.NAMES.values())[:3], [(128,4),(512,16),(2048,64)])
        self.assertEqual(set(d.NAMES.values()), {(b,w) for b in d.BUDGETS for w in d.WORLDS})
        for weights in d.planned_contrasts().values():
            self.assertEqual(sum(weights.values()), 0)
            self.assertTrue(set(weights) <= set(d.NAMES))

    def test_paired_contrast_preserves_cap_bounds(self):
        # Same two physical pairs. Pair 1: baseline exact .5, new exact 1.
        # Pair 2: baseline [0,.5], new [0,.5]. Delta [0,.5] over both.
        base = d.pair_bounds(simple_pair(1, ["candidate","opponent"]) +
                             simple_pair(2, ["opponent","turn_limit"]))
        new = d.pair_bounds(simple_pair(1, ["candidate","candidate"]) +
                            simple_pair(2, ["opponent","decision_limit"]))
        result = d.contrast({"base":base, "new":new}, {"base":-1, "new":1})
        self.assertEqual(result["all_pair_delta_bounds"], [0.,.5])
        self.assertEqual(result["completed_pair_delta"]["mean"], .5)
        self.assertEqual(result["completed_pair_delta"]["pairs"], 1)
        reverse = d.contrast({"base":base, "new":new}, {"base":1, "new":-1})
        self.assertEqual(reverse["all_pair_delta_bounds"], [-.5,0.])
        mismatched = d.pair_bounds(simple_pair(3, ["candidate","opponent"]))
        with self.assertRaisesRegex(ValueError, "same nonempty"):
            d.contrast({"base":base,"new":mismatched}, {"base":-1,"new":1})

    def test_interaction_uses_whole_pair_signed_bounds(self):
        key = (("white","red"), 11, 0, 0)
        weights = d.planned_contrasts()["extreme-budget-by-world-interaction"]
        by_cell = {name:{key:(.5,.5,True)} for name in weights}
        by_cell["b2048-w64"][key] = (1.,1.,True)
        by_cell["b128-w64"][key] = (0.,.5,False)
        result = d.contrast(by_cell, weights)
        self.assertEqual(result["all_pair_delta_bounds"], [.5,1.])
        self.assertIsNone(result["completed_pair_delta"]["mean"])

    def test_exposure_validation(self):
        puct = exposure(searches=1, requested_worlds=64, admitted_worlds=63,
            visited_worlds=63, partial_pool_searches=1, min_load_sum=2, max_load_sum=3)
        d.validate_exposure(puct, 1, 128, 64, False)
        corrupt = dict(puct, visited_worlds=32, unused_pool_searches=1)
        with self.assertRaisesRegex(ValueError, "PUCT"):
            d.validate_exposure(corrupt, 1, 128, 64, False)
        gumbel = exposure(searches=1, requested_worlds=64, admitted_worlds=64,
            visited_worlds=32, unused_pool_searches=1, min_load_sum=0, max_load_sum=5,
            gumbel_searches=1, gumbel_menu_arms=4, gumbel_decision_arms=4,
            gumbel_decision_worlds=45, gumbel_decision_slots=256,
            gumbel_selected_worlds=24, gumbel_selected_slots=64)
        d.validate_exposure(gumbel, 1, 128, 64, True)
        with self.assertRaisesRegex(ValueError, "elimination"):
            d.validate_exposure(dict(gumbel,gumbel_selected_worlds=65), 1, 128, 64, True)
        with self.assertRaisesRegex(ValueError, "searched-root"):
            d.validate_exposure(gumbel, 1, 128, 16, True)
        d.validate_exposure(exposure(), 0, 128, 64, True)

    def test_cross_cell_opening_mismatch(self):
        game = simple_pair(1, ["candidate","opponent"])[0]
        game.update(opening_trace="a", opening_work=[{},{}],
            world_work={"opening":[exposure(),exposure()]})
        reference = {}
        d.check_openings([game], reference)
        d.check_openings([deepcopy(game)], reference)
        corrupt = deepcopy(game)
        corrupt["world_work"]["opening"][0]["requested_worlds"] = 1
        with self.assertRaisesRegex(ValueError, "Common opening"):
            d.check_openings([corrupt], reference)

    @skipUnless(os.environ.get("P38D_NATIVE_LIBRARY") and os.environ.get("P38_MODEL"),
                "Set P38D_NATIVE_LIBRARY and P38_MODEL for native integration")
    def test_native_fixed_opening_exposure_and_p38c_compatibility(self):
        dll = d.bind(Path(os.environ["P38D_NATIVE_LIBRARY"]))
        model = dll.cards_pooled_model_load(str(Path(os.environ["P38_MODEL"]).resolve()).encode("utf-8"))
        self.assertTrue(model)
        try:
            def card(name):
                key=name.encode()
                kind=dll.cards_definition_id(key,len(key))
                self.assertTrue(kind)
                return kind
            common = dict(opening_iterations=16, opening_worlds=4, budget=128,
                candidate_budget=128, opponent_budget=128, depth=4, settlement=4,
                limits=[5,8000], cache_menus=1, gumbel=d.p38c.calibration.settings(
                    top_k=0,noise=0.,q=50.,world=False), rosters={
                    "white":[card("Plains")]*48+[card("Serra Angel")]*4+
                            [card("Fencing Ace")]*4+[card("Pacifism")]*4,
                    "red":[card("Mountain")]*48+[card("Shock")]*4+
                          [card("Nest Robber")]*4+[card("Molten Ravager")]*4})
            specs = d.arena.schedule([["white","red"]],3530000000,1,1)
            ref={}
            for worlds in (4,64):
                identity=dict(common,worlds=worlds)
                games=[d.run_game(dll,model,s,identity) for s in specs]
                d.check_openings(games,ref)
                for lane in ("mirror-candidate","mirror-opponent"):
                    self.assertTrue(d.check_mirrors([g for g in games if g["spec"]["lane"]==lane])
                                    ["world_work_equal"])
                main=[g for g in games if g["spec"]["lane"]=="arena"]
                metrics=d.exposure_summary(main)
                for role in ("candidate","opponent"):
                    self.assertGreater(metrics[role]["searches"],0)
                    self.assertEqual(metrics[role]["mean_requested_worlds"],worlds)
                    self.assertLessEqual(metrics[role]["mean_visited_worlds"],worlds)
                self.assertEqual(metrics["opponent"]["visited_pool_fraction"],1.)
                self.assertIsNone(metrics["opponent"]["gumbel_arm_world_coverage"])
                self.assertGreater(metrics["candidate"]["gumbel_decision_arms"],0)
                if worlds==4:
                    # Same physical world/trajectory settings, old ABI versus
                    # new instrumentation: no behavioral change.
                    for game in main:
                        old=d.p38c.run_game(dll,model,game["spec"],identity)
                        for field in ("report","action_trace","opening_trace","opening_work"):
                            self.assertEqual(game[field],old[field])
            with self.assertRaisesRegex(ValueError,'"ok": 0'):
                d.run_game(dll,model,specs[-1],dict(common,worlds=4,opening_worlds=17))
        finally:
            dll.cards_pooled_model_destroy(model)
