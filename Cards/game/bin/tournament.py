from __future__ import annotations
import argparse
import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from game.cards.decks import ARENA_STARTERS, DeckList, load_arena_starter
from game.simulation.match_runner import TournamentPlayer, run_tournament
from game.simulation.native_match import NATIVE_CONTROLLERS, NATIVE_SEARCH_CONTROLLERS


OLLAMA_SETTINGS = Path(__file__).resolve().parents[2] / "configs" / "ollama_play.json"
MCTS_SETTINGS = Path(__file__).resolve().parents[2] / "configs" / "mcts_play_128_native.json"
NATIVE_LIBRARY = Path(__file__).resolve().parents[2] / "artifacts" / "cpp-priority-build" / "Release" / "cards_priority.dll"
AGENT_CONFIGS = {
    "trivial": {"type": "trivial"},
    "simple": {
        "type": "simple",
    },
    "modular": {
        "type": "modular",
        "candidates": {
            "target_limit": 24,
            "cost_limit": 4,
            "keep_per_ability": 4,
        },
        "combat": {
            "max_assignments": 512,
        },
    },
}


def _deck(value):
    if value in ARENA_STARTERS:
        return load_arena_starter(value)
    path = Path(value)
    return DeckList.from_arena(path.read_text(encoding="utf-8-sig"), path.stem)


def main(argv=None) -> int:
    """!
    @brief Run this command-line entry point.
    """
    parser = argparse.ArgumentParser()
    agent_choices = (*AGENT_CONFIGS, "ollama", "mcts", *NATIVE_CONTROLLERS)

    parser.add_argument(
        "--agent1",
        choices=agent_choices,
        default="modular"
    )

    parser.add_argument(
        "--deck1",
        default="white",
        metavar="COLOR_OR_FILE",
        help="A starter color or an Arena-format deck list.",
    )

    parser.add_argument(
        "--agent2",
        choices=agent_choices,
        default="simple"
    )

    parser.add_argument(
        "--deck2",
        default="white",
        metavar="COLOR_OR_FILE",
        help="A starter color or an Arena-format deck list.",
    )

    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--llm-settings", type=Path,
                        help="Ollama settings JSON. Defaults to configs/ollama_play.json.")
    parser.add_argument("--mcts-settings", type=Path,
                        help="MCTS settings JSON. Defaults to configs/mcts_play_128_native.json.")
    parser.add_argument("--mcts-known-decks", action="store_true",
                        help="Let MCTS know both starting deck lists. Hands and deck order stay hidden.")
    parser.add_argument("--native-library", type=Path, help="Compiled Cards library for two native agents.")
    parser.add_argument("--native-settings", type=Path, help="JSON search limits and selection for native agents.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-decisions", type=int, default=10000)
    parser.add_argument("--no-decision-stats", action="store_true",
                        help="Disable decision timing and option statistics; keep decision limits.")
    parser.add_argument("--profile-functions", action="store_true",
                        help="Save all-function call counts, averages and maxima in function-profile/ (adds substantial timing overhead).")

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional parent directory for tournament output logs; default: memory only.",
    )

    parser.add_argument(
        "--log-matches",
        action="store_true",
    )

    args = parser.parse_args(argv)
    if (args.profile_functions or args.log_matches) and args.output is None:
        parser.error('--profile-functions/--log-matches require an explicit --output directory')
    try:
        first_deck, second_deck = _deck(args.deck1), _deck(args.deck2)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    selected_agents = (args.agent1, args.agent2)
    native_count = sum(agent in NATIVE_CONTROLLERS for agent in selected_agents)
    if native_count == 1:
        parser.error("A native tournament needs two native participants")
    if not native_count and (args.native_library is not None or args.native_settings is not None):
        parser.error("--native-library/--native-settings require native participants")
    uses_ollama = "ollama" in selected_agents
    if args.llm_settings is not None and not uses_ollama:
        parser.error("--llm-settings requires an Ollama participant")
    uses_mcts = "mcts" in selected_agents
    uses_native_search = any(agent in NATIVE_SEARCH_CONTROLLERS for agent in selected_agents)
    if args.native_settings is not None and not uses_native_search:
        parser.error("--native-settings require a native search participant")
    if (uses_mcts or uses_native_search) and not args.mcts_known_decks:
        parser.error("MCTS requires --mcts-known-decks")
    if ((not uses_mcts and args.mcts_settings is not None)
            or (not (uses_mcts or uses_native_search) and args.mcts_known_decks)):
        parser.error("MCTS flags require an MCTS participant")

    agent_configs = AGENT_CONFIGS.copy()
    if native_count:
        try:
            native_settings = (json.loads(args.native_settings.read_text(encoding="utf-8-sig"))
                               if args.native_settings else {})
            if not isinstance(native_settings, dict) or "type" in native_settings:
                raise ValueError("Native settings must be a JSON object without a controller type")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        for agent in selected_agents:
            agent_configs[agent] = {"type": agent, **(native_settings if agent in NATIVE_SEARCH_CONTROLLERS else {})}
    if uses_mcts:
        from game.simulation.search_config import SearchAgentConfig

        try:
            path = args.mcts_settings or MCTS_SETTINGS
            settings = json.loads(path.read_text(encoding="utf-8-sig"))
            SearchAgentConfig.parse(settings)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        agent_configs["mcts"] = {"type": "mcts", "mcts": settings}

    if uses_ollama:
        from game.ai.agents.llm_policy import make_llm_selector

        try:
            path = args.llm_settings or OLLAMA_SETTINGS
            settings = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(settings, dict) or settings.get("provider", "ollama") != "ollama":
                raise ValueError("Tournament Ollama mode requires an Ollama settings object")
            make_llm_selector(settings).check_model()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        agent_configs["ollama"] = {**AGENT_CONFIGS["modular"], "type": "llm", "llm": settings}

    players = (
        TournamentPlayer(
            name=args.agent1,
            deck=first_deck,
            controller=agent_configs[args.agent1],
        ),
        TournamentPlayer(
            name=args.agent2,
            deck=second_deck,
            controller=agent_configs[args.agent2],
        ),
    )

    output = args.output / f"tournament-{datetime.now():%Y%m%d-%H%M%S-%f}" if args.output is not None else None
    profiler = None
    if args.profile_functions:
        from benchmarks.function_profile import FunctionProfile
        from benchmarks.environment import collect_environment
        root = Path(__file__).resolve().parents[2]
        profiler = FunctionProfile(root)
        environment = collect_environment(root)
        environment["instrumentation"]["component_profiler_enabled"] = False
        environment["instrumentation"]["function_profiler_enabled"] = True
    try:
        with profiler if profiler is not None else nullcontext():
            results = run_tournament(
                output,
                players,
                games=args.rounds,
                seed=args.seed,
                max_turns=args.max_turns,
                max_decisions=args.max_decisions,
                log_matches=args.log_matches,
                log_batch=output is not None,
                collect_decision_stats=not args.no_decision_stats,
                native_library=(args.native_library or NATIVE_LIBRARY) if native_count else None,
            )
    except (OSError, ValueError) as exc:
        if not native_count:
            raise
        parser.error(str(exc))
    if profiler is not None:
        profiler.write(output / "function-profile", dict(environment=environment,
                       arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}))
        print("Function profiling was enabled: tournament timings include profiler overhead.")
    print(f"Tournament results: {output.resolve()}" if output is not None else f"Completed {len(results)} games (memory only)")

    return int(
        any(
            result.status in {"error", "unsupported"}
            for result in results
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
