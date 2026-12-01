"""Exercise a complete native tournament through the production entry point."""

import ctypes as c
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from native.checks.differential import Action, CAPACITY, PASS, load_library, python_position, target_binding
from game.ai.agents.modular_agent import ModularAgent
from game.bin.tournament import main
from game.game_actions.data_structs.game_action import PassPriorityAction
from game.game_actions.generation.decision_abstraction.options import DeclareAttackersOption, DeclareBlockersOption
from game.rules.lands import LandPlayAction
from game.cards.decks import load_arena_starter
from game.simulation.match_runner import TournamentPlayer, run_tournament


def check(library, build_directory):
    players = (
        TournamentPlayer("IS-MCTS", load_arena_starter("green"), {"type": "native-ismcts"}),
        TournamentPlayer("PIMC", load_arena_starter("blue"), {"type": "native-pimc"}),
    )
    limited = run_tournament(None, players, seed=13, max_decisions=1,
                             native_library=library, collect_decision_stats=False)
    assert [result.status for result in limited] == ["decision_limit", "decision_limit"]
    assert all(not result.decision_timing for result in limited)
    azorius = Path(__file__).resolve().parents[2] / "data" / "decks" / "control" / "azorius_stage1.txt"
    with TemporaryDirectory(dir=build_directory) as directory:
        settings = Path(directory) / "settings.json"
        settings.write_text('{"selection":"heuristic_puct"}', encoding="utf-8")
        output = Path(directory) / "output"
        assert main([
            "--agent1", "native-ismcts", "--deck1", str(azorius),
            "--agent2", "native-pimc", "--deck2", "blue",
            "--mcts-known-decks", "--rounds", "1", "--seed", "13",
            "--native-library", str(library), "--native-settings", str(settings), "--output", str(output), "--log-matches",
        ]) == 0
        run, = output.iterdir()
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert summary["global"]["games"] == summary["global"]["completed_games"] == 2
        matches = sorted(run.glob("*.jsonl"))
        assert len(matches) == 2
        for starter, path in enumerate(matches):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert rows[0]["kind"] == "match" and rows[0]["starting_player"] == starter
            assert rows[0]["colors"][0] == azorius.stem
            assert all(agent["selection"] == "heuristic_puct" for agent in rows[0]["metadata"]["controllers"])
            assert rows[-1]["kind"] == "result"
            assert rows[-1]["decisions"] == len(rows) - 2
            assert all(agent["trajectories"] > 0 for agent in rows[-1]["search_diagnostics"])
            search_rows = [row for row in rows[1:-1] if row["details"]["trajectories"]]
            assert search_rows
            admitted = False
            for row in search_rows:
                details = row["details"]
                root = details["root_statistics"]
                assert len(root) == details["root_actions"]
                assert sum(row["visits"] for row in root) == details["trajectories"]
                assert 0 <= details["history_attempts"] <= 16
                assert 0 <= details["history_advances"] <= 6 * details["history_attempts"]
                assert 0 <= details["history_worlds"] == details["history_candidates"] <= 4
                assert 0 <= details["history_draws"] <= 6
                if row["player"] == "native-ismcts":
                    admitted |= details["history_worlds"] == 4
                else:
                    assert details["history_attempts"] == 0
            assert admitted
            assert path.with_suffix(".txt").is_file()


def check_modular_choices(library):
    dll = load_library(library)
    dll.cards_modular_create.argtypes = ()
    dll.cards_modular_create.restype = c.c_void_p
    dll.cards_modular_destroy.argtypes = (c.c_void_p,)
    dll.cards_modular_destroy.restype = None
    dll.cards_modular_choose.argtypes = (c.c_void_p, c.c_void_p, c.POINTER(Action))
    dll.cards_modular_choose.restype = c.c_int

    fixtures = (
        ("land_play", (), 2),
        ("answered_shock", (), 1),
        ("cast_guardian", (), 1),
        ("cast_angel", (), 1),
        ("rabid_bite", (PASS,) * 2, 1),
        ("activated_delver", (), 14),
        ("waterknot_untap", (PASS,) * 2, 1),
        ("upkeep", (), 0),
        ("combat_flying", (PASS,) * 6, 3),
        ("guardian_declared_group", (PASS,) * 6, 4),
        ("combat_flying", (PASS,) * 6 + ((4, 2, CAPACITY + 1), PASS, PASS), 5),
    )
    for name, prefix, kind in fixtures:
        captured = []
        root, menu = python_position(name, prefix, observe=lambda request, _: captured.append(request))
        request, = captured
        option = ModularAgent().decide(request).value
        ids = request.state.card_ids
        if isinstance(option, PassPriorityAction):
            expected = PASS
        elif isinstance(option, LandPlayAction):
            expected = (2, ids[id(option.card)], -1)
        elif isinstance(option, (DeclareAttackersOption, DeclareBlockersOption)):
            card = root.decision_card - 1
            targets = {ids[id(source)]: target for source, target in option.declarations.items()}
            if card not in targets:
                expected = (3, card, -1)
            elif isinstance(option, DeclareAttackersOption):
                expected = (4, card, CAPACITY + targets[card].idx)
            else:
                expected = (5, card, ids[id(targets[card])])
        else:
            binding = option.action_generator.binding
            bite = option.source.name == "Rabid Bite"
            first, _ = target_binding(binding, ids, slot="own" if bite else None)
            second = target_binding(binding, ids, slot="other")[0] if bite else -1
            expected = Action(1 if option.ability.is_spell else 14, ids[id(option.source)], first, 0, second).key()
        assert expected[0] == kind and expected in menu, (name, expected)

        native = dll.create(c.byref(root))
        policy = dll.cards_modular_create()
        assert native and policy
        try:
            original = dll.hash(native)
            choice = Action(*PASS)
            assert dll.cards_modular_choose(policy, native, c.byref(choice))
            assert choice.key() == expected, (name, expected, choice.key())
            assert dll.hash(native) == original and dll.mark(native) == 0
            if name == "activated_delver":
                assert dll.cards_modular_choose(policy, native, c.byref(choice))
                assert choice.key() == PASS
        finally:
            dll.cards_modular_destroy(policy)
            dll.destroy(native)


def check_modular_tournament(library):
    first = TournamentPlayer("Modular", load_arena_starter("white"), {"type": "native-modular"})
    blue = load_arena_starter("blue")
    ismcts = TournamentPlayer("IS-MCTS", blue, {"type": "native-ismcts"})
    pimc = TournamentPlayer("PIMC", blue, {"type": "native-pimc"})
    for second in (first, ismcts, pimc):
        results = run_tournament(None, (first, second), seed=13, native_library=library)
        assert len(results) == 2 and all(result.status in ("win", "draw") for result in results)
        for result in results:
            statistics = result.search_diagnostics
            assert statistics[0]["searches"] == statistics[0]["trajectories"] == statistics[0]["advances"] == 0
            assert bool(statistics[1]["trajectories"]) == (second is not first)


def check_interactive(executable, agent="native-ismcts"):
    flags = [] if agent == "native-modular" else ["--mcts-known-decks"]
    result = subprocess.run([
        sys.executable, "-B", "-m", "game.bin.play", "--ai-agent", agent, *flags,
        "--native-executable", str(executable), "--human-deck", "green", "--ai-deck", "black",
        "--seed", "2026", "--starting-player", "human", "--max-decisions", "1",
    ], input="1\n", capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Your hand:" in result.stdout and "Decision limit reached." in result.stdout, result.stdout


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    check_modular_choices(Path(sys.argv[1]).resolve())
    check_modular_tournament(Path(sys.argv[1]).resolve())
    check_interactive(Path(sys.argv[3]).resolve())
    check_interactive(Path(sys.argv[3]).resolve(), "native-modular")
