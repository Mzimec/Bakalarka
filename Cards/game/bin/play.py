from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from secrets import randbits
import subprocess

from game.cards.decks import ARENA_STARTERS, load_arena_starter
from game.console.demo_game import ConsoleDecisionMaker
from game.paths import ARTIFACTS_DIR, DATA_DIR
from game.simulation.config import make_controller
from game.simulation.match_runner import run_match
from game.simulation.native_match import NATIVE_CONTROLLERS, NATIVE_SEARCH_CONTROLLERS, NATIVE_SELECTIONS, _agent


AI_CONFIG = {
    "type": "modular",
    "candidates": {
        "target_limit": 24,
        "cost_limit": 4,
        "keep_per_ability": 4,
    },
    "combat": {
        "max_assignments": 512,
    },
}

OLLAMA_SETTINGS = Path(__file__).resolve().parents[2] / 'configs/ollama_play.json'


class ConsoleLLMSelector:
    """Show waiting/fallback status without exposing or changing model inputs."""

    def __init__(self, selector):
        self.selector = selector
        self.fallbacks = 0

    @property
    def last_error(self):
        return self.selector.last_error

    def choose(self, observation, candidates):
        if len(candidates) > 1:
            print(f'Ollama ({self.selector.model}) is choosing among {len(candidates)} actions...', flush=True)
        choice = self.selector.choose(observation, candidates)
        if self.last_error:
            self.fallbacks += 1
            print(f'Ollama fallback to heuristic: {self.last_error}', flush=True)
        return choice


def play_native(args, parser):
    """Launch the interactive console with the rules and search in the same C++ process."""
    executable = args.native_executable
    if executable is None:
        name = "cards_native.exe" if os.name == "nt" else "cards_native"
        build = ARTIFACTS_DIR / "cpp-priority-build"
        executable = build / "Release" / name
        if not executable.is_file() and (build / name).is_file():
            executable = build / name
    if not executable.is_file():
        parser.error(f"Native executable missing at {executable}. Build Cards/native or pass --native-executable.")
    seed = args.seed if args.seed is not None else randbits(32)
    if not 0 <= seed <= 0xFFFFFFFF:
        parser.error("Native seed must fit in an unsigned 32-bit integer")
    try:
        settings = json.loads(args.native_settings.read_text(encoding="utf-8-sig")) if args.native_settings else {}
        if not isinstance(settings, dict) or "type" in settings:
            raise ValueError("Native settings must be a JSON object without a controller type")
        agent = _agent({"type": args.ai_agent, **settings})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    deck_folder = DATA_DIR / "decks" / "arena_anb"
    decks = [deck_folder / f"{ARENA_STARTERS[color][1]}.txt" for color in (args.human_deck, args.ai_deck)]
    model = ["--model", str(Path(settings["pooled_model"]).resolve())] if "pooled_model" in settings else []
    search = [] if args.ai_agent == "native-modular" else [
        "--selection", NATIVE_SELECTIONS[agent.selection], "--worlds", str(agent.worlds),
        "--iterations", str(agent.iterations), "--depth", str(agent.depth),
        "--settlement-steps", str(agent.settlement_steps), *model,
    ]
    try:
        return subprocess.run([
            str(executable.resolve()), "--decks", *map(str, decks), "--seed", str(seed),
            "--starting-player", "1" if args.starting_player == "human" else "2",
            "--max-turns", str(args.max_turns), "--max-decisions", str(args.max_decisions),
            "--search", args.ai_agent.removeprefix("native-"), *search,
        ], check=False).returncode
    except OSError as exc:
        parser.error(str(exc))


def main(argv=None) -> int:
    """!
    @brief Run one interactive human-versus-AI match.
    """
    parser = argparse.ArgumentParser(
        description="Play one match against the current primary AI."
    )

    parser.add_argument(
        "--human-deck",
        choices=tuple(ARENA_STARTERS),
        default="white",
    )
    parser.add_argument(
        "--ai-deck",
        choices=tuple(ARENA_STARTERS),
        default="white",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--starting-player",
        choices=("human", "ai"),
        default="human",
    )

    parser.add_argument(
        "--max-turns",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument("--ai-agent", choices=("modular", "mcts", "ollama", *NATIVE_CONTROLLERS), default="modular")
    parser.add_argument('--llm-settings', type=Path,
                        help='Ollama settings JSON; defaults to configs/ollama_play.json.')
    parser.add_argument('--llm-model', help='Override the local Ollama model name.')
    parser.add_argument("--mcts-known-decks", action="store_true",
                        help="Explicitly let experimental MCTS know both starting deck lists (not hands/order).")
    parser.add_argument("--mcts-settings", type=Path,
                        help="JSON object of MCTS settings; see docs/AI_SEARCH.md.")
    parser.add_argument('--mcts-workers', type=int,
                        help='Override parallel_workers from the MCTS JSON (1 = serial).')
    parser.add_argument('--mcts-parallel-backend', choices=('process', 'thread'),
                        help='Override parallel_backend; processes can use multiple CPU cores.')
    parser.add_argument('--mcts-checkpoint', type=Path,
                        help='Load trained policy/value checkpoint (UCT uses value only).')
    parser.add_argument('--native-executable', type=Path, help='Path to the compiled cards_native executable.')
    parser.add_argument('--native-settings', type=Path, help='JSON search limits and selection for the native agent.')

    args = parser.parse_args(argv)
    native = args.ai_agent in NATIVE_CONTROLLERS
    if args.ai_agent != 'ollama' and (args.llm_settings or args.llm_model is not None):
        parser.error('LLM flags require --ai-agent ollama')
    if not native and (args.native_executable is not None or args.native_settings is not None):
        parser.error("Native flags require native-ismcts, native-pimc, or native-modular")
    if native:
        if args.ai_agent in NATIVE_SEARCH_CONTROLLERS and not args.mcts_known_decks:
            parser.error("Native search requires --mcts-known-decks")
        if args.mcts_settings or args.mcts_workers is not None or args.mcts_parallel_backend or args.mcts_checkpoint:
            parser.error("Native search settings belong in --native-settings")
        if args.output is not None:
            parser.error("Interactive native games do not support --output")
        return play_native(args, parser)
    if args.ai_agent == "mcts" and not args.mcts_known_decks:
        parser.error("--ai-agent mcts requires --mcts-known-decks: both deck lists are an explicit model assumption")
    if args.ai_agent != "mcts" and (args.mcts_known_decks or args.mcts_settings
                                  or args.mcts_workers is not None or args.mcts_parallel_backend or args.mcts_checkpoint):
        parser.error("MCTS flags require --ai-agent mcts")
    if args.mcts_workers is not None and not 1 <= args.mcts_workers <= 61:
        parser.error('--mcts-workers must be in [1, 61]')

    human_deck = load_arena_starter(args.human_deck)
    ai_deck = load_arena_starter(args.ai_deck)

    # Adjust this line only if ConsoleDecisionMaker requires constructor arguments.
    human = ConsoleDecisionMaker()

    starting_player = (
        0
        if args.starting_player == "human"
        else 1
    )
    ai_name = {'mcts': 'MCTS', 'modular': 'Modular', 'ollama': 'Ollama'}[args.ai_agent]
    ai_config = AI_CONFIG
    origin = None
    if args.ai_agent == "mcts":
        from game.ai.sampling.game_origin import GameOrigin
        from game.cards.catalog import game_catalog
        settings = json.loads(args.mcts_settings.read_text(encoding="utf-8")) if args.mcts_settings else {}
        if not isinstance(settings, dict):
            parser.error("--mcts-settings must contain a JSON object")
        if args.mcts_workers is not None:
            settings['parallel_workers'] = args.mcts_workers
        if args.mcts_parallel_backend:
            settings['parallel_backend'] = args.mcts_parallel_backend
        if args.mcts_checkpoint:
            settings['model_checkpoint'] = str(args.mcts_checkpoint.resolve())
            settings['value_model'] = 'neural'
            settings['prior'] = 'neural' if settings.get('selection','uct') != 'uct' else 'uniform'
        ai_config = {"type": "mcts", "mcts": {"deck_knowledge": "both_lists", **settings}}
        origin = GameOrigin((human_deck, ai_deck), game_catalog,
                            names=("Human", ai_name), starting_player_idx=starting_player)
    elif args.ai_agent == 'ollama':
        from game.ai.agents.llm_policy import make_llm_selector
        try:
            settings = json.loads((args.llm_settings or OLLAMA_SETTINGS).read_text(encoding='utf-8-sig'))
            if not isinstance(settings, dict) or settings.get('provider', 'ollama') != 'ollama':
                raise ValueError('Interactive Ollama mode requires an Ollama settings object')
            if args.llm_model is not None:
                settings['model'] = args.llm_model
            make_llm_selector(settings).check_model()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        ai_config = {**AI_CONFIG, 'type': 'llm', 'llm': settings}
    ai = make_controller(ai_config, seed=None if args.seed is None else args.seed + 1,
                         max_decisions=args.max_decisions, search_origin=origin)
    if args.ai_agent == 'ollama':
        ai.selector = ConsoleLLMSelector(ai.selector)
        print(f'Human vs local Ollama ({settings["model"]}). Enter help for console commands.', flush=True)
    if args.ai_agent == "mcts":
        print("Experimental MCTS: knows both starting deck lists; hands and library order remain hidden.")
        def show_search(request, detail):
            if detail["reason"] != "forced_choice":
                metrics = (detail.get("search") or {}).get("metrics", {})
                print(f"MCTS {type(request).__name__}: {detail['reason']}, {detail['elapsed_ms']:.0f} ms; "
                      f"root coverage={metrics.get('root_actions_visited', 0)}/{detail['options']}, "
                      f"completed simulations={metrics.get('iterations_completed', 0)}, "
                      f"engine calls={metrics.get('simulator_advance_calls', 0)}, "
                      f"cached transitions={metrics.get('transition_cache_hits', 0)}, "
                      f"workers={metrics.get('parallel_workers', 1)} {metrics.get('parallel_backend', 'serial')}")
                path = (detail.get("unsupported_detail") or {}).get("reference_path")
                if path:
                    print("  Snapshot reference path: " + " -> ".join(path))
        ai.on_search_decision = show_search

    result = run_match(
        (human_deck.name, ai_deck.name),
        args.output,
        seed=args.seed,
        starting_player=starting_player,
        max_turns=args.max_turns,
        max_decisions=args.max_decisions,
        controllers=(human, ai),
        names=("Human", ai_name),
        decklists=(human_deck, ai_deck),
        metadata={
            "mode": "human_vs_ai",
            "players": [
                {
                    "name": "Human",
                    "deck": human_deck.name,
                    "controller": "console",
                },
                {
                    "name": ai_name,
                    "deck": ai_deck.name,
                    "controller": ai_config,
                },
            ],
        },
    )

    print(
        f"{result.status}, "
        f"winner={result.winner}, "
        f"turns={result.turns}, "
        f"seed={result.seed}"
    )

    if result.error:
        print(result.error)
    if args.ai_agent == 'ollama':
        print(f'Ollama requests: {ai.selector.selector.requests}; heuristic fallbacks: {ai.selector.fallbacks}')
    for row in result.search_diagnostics:
        print(f"MCTS: {row['searched_decisions']}/{row['search_attempts']} searches usable, "
              f"{row['fallback_decisions']} fallbacks; decision p95={row['decision_ms_p95']:.0f} ms; "
              f"reasons={row['reasons']}")
        print(f"  Search decisions only: median={row['search_decision_ms_median']:.0f} ms, "
              f"p95={row['search_decision_ms_p95']:.0f} ms")

    return int(result.status in {"error", "unsupported"})


if __name__ == "__main__":
    raise SystemExit(main())
