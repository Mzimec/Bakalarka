"""Recover exact native search roots by replaying a recorded tournament game."""

from copy import copy
from dataclasses import replace
import json
from unittest.mock import patch

from game.ai.decisions.search_actions import PlayerAction
from game.ai.search.contracts import ActionEstimate, InformationSearchMetrics, InformationSearchResult
from game.ai.search.information_set_search import InformationSetSearch


class ReplayComplete(BaseException):
    """Stop replay after the last requested live decision has been verified."""


def _result(row):
    record = dict(row["search"])
    record["choice"] = PlayerAction(**record["choice"])
    record["estimates"] = tuple(ActionEstimate(**(estimate | {"action": PlayerAction(**estimate["action"])}))
                                for estimate in record["estimates"])
    record["metrics"] = InformationSearchMetrics(**record["metrics"])
    return InformationSearchResult(**record)


def replay_searches(path, indices, iterations, compare):
    """Replay logged decisions and pass selected roots to a serial CPU callback."""
    from game.ai.sampling.game_origin import GameOrigin
    from game.cards.catalog import game_catalog
    from game.cards.decks import DeckList
    from game.simulation.config import make_controller
    from game.simulation.match_runner import run_match

    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        rows = [row for line in stream if (row := json.loads(line))["kind"] == "search_decision"
                and row["used_search"] and row["search"] is not None]
    players = header["metadata"]["players"]
    configs = tuple(player["controller"] for player in players)
    search_seat, = (i for i, config in enumerate(configs) if config["type"] == "mcts")
    names = tuple(player["name"] for player in players)
    decks = tuple(DeckList(deck["name"], tuple(map(tuple, deck["cards"]))) for deck in header["decklists"])
    origin = GameOrigin(decks, game_catalog, names=names, starting_player_idx=header["starting_player"])
    controllers = tuple(make_controller(config, seed=header["seed"] + i, search_origin=origin,
                                        max_decisions=header["max_decisions"])
                        for i, config in enumerate(configs))
    if max(indices) > len(rows):
        raise ValueError(f"Log has only {len(rows)} searches")
    original = InformationSetSearch.search
    cursor, verified = 0, 0

    def fresh_planner(search):
        planner = copy(search)
        planner.tree_memory = copy(search.tree_memory)
        planner.tree_memory.nodes = {}
        if iterations is not None:
            planner.budget = replace(search.budget, iterations=iterations)
        return planner

    def replay_search(search, factory, root, **kwargs):
        nonlocal cursor
        cursor += 1
        logged = rows[cursor - 1]
        if cursor in indices:
            def run(evaluator=None, *, runtime_observations=None, tree_reuse_size=None):
                planner = fresh_planner(search)
                if evaluator is not None:
                    planner.evaluator = evaluator
                if runtime_observations is not None:
                    planner.runtime_observations = runtime_observations
                if tree_reuse_size is not None:
                    planner.tree_reuse_size = tree_reuse_size
                return original(planner, factory, root, **kwargs)

            compare(cursor, logged, run)
        return _result(logged)

    def verify_root(request, detail):
        nonlocal verified
        if not detail["used_search"] or detail["search"] is None:
            return
        row = rows[verified]
        verified += 1
        if (detail["information_key"] != row["information_key"]
                or type(request).__name__ != row["request"]):
            raise AssertionError(f"Logged information key or request diverged at search {verified}")
        if verified == max(indices):
            raise ReplayComplete()

    controllers[search_seat].on_search_decision = verify_root
    with patch.object(InformationSetSearch, "search", replay_search):
        try:
            result = run_match(tuple(deck.name for deck in decks), seed=header["seed"],
                               starting_player=header["starting_player"], decklists=decks,
                               names=names, controllers=controllers, max_turns=header["max_turns"],
                               max_decisions=header["max_decisions"], collect_decision_stats=False)
            raise RuntimeError(f"Replay ended after {verified} searches: {result.status}: {result.error}")
        except ReplayComplete:
            pass
