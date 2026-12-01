"""Replay Python pregame rules against native positions using a shared test shuffle."""

import argparse
import ctypes as c
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

from game.ai.agents.decision_maker import DecisionMaker, DecisionResult
from game.cards.decks import DeckList, load_arena_starter
from game.game_actions.generation.decision_abstraction.auxiliary import StartingPlayerRequest
from game.game_actions.generation.decision_abstraction.requests import MulliganBottomRequest, MulliganRequest
from game.game_actions.resolution.action_processor import ActionProcessor
from game.game_actions.resolution.event_bus import EventBus
from game.game_actions.resolution.operation_executor import OperationExecutor
from game.game_actions.resolution.resolution_engine import ResolutionEngine
from game.game_loop.game_loop import GameLoop
from game.game_loop.setup import SetupConfig, create_game

from native.checks.differential import (
    Action, CAPACITY, CATALOG, KIND, PositionImage, ReferenceResolutionEngine, ScriptedController,
    SearchResult, TokenReferenceState, ZONE, load_library, project_position,
)

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
PREGAME = 16
START, KEEP, MULLIGAN, BOTTOM = 8, 9, 10, 11


class GameConfig(c.Structure):
    _fields_ = [
        ("seed", c.c_uint32),
        *[(field, c.c_int32) for field in (
            "starting_player", "starting_life", "opening_hand_size", "minimum_deck_size", "maximum_copies",
        )],
        ("deck_size", c.c_int32 * 2),
        ("definitions", c.c_int32 * CAPACITY),
        ("menu_flags", c.c_int32),
        ("copy_entries", c.c_int32), ("event_programs", c.c_int32),
    ]


class ReferenceShuffle:
    """Inject the portable stream while keeping Python setup and its choices real."""

    def __init__(self, seed):
        self.seed = seed
        self.cursor = 0

    def randrange(self, stop):
        threshold = ((-stop) & MASK32) % stop
        while True:
            n = ((self.seed << 32 | self.cursor) + 0x9E3779B97F4A7C15) & MASK64
            self.cursor = (self.cursor + 1) & MASK32
            n = ((n ^ (n >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            n = ((n ^ (n >> 27)) * 0x94D049BB133111EB) & MASK64
            bits = (n ^ (n >> 31)) & MASK32
            if bits >= threshold:
                return bits % stop

    def shuffle(self, cards):
        cards.sort(key=lambda card: int(card.key.rsplit("card", 1)[1]))
        for i in range(len(cards) - 1, 0, -1):
            j = self.randrange(i + 1)
            cards[i], cards[j] = cards[j], cards[i]


class NativeReplay:
    def __init__(self, dll, position, config):
        self.dll = dll
        self.position = position
        self.config = config
        self.actions = 0
        self.mulligans = [0, 0]

    def read(self):
        image = PositionImage()
        self.dll.image(self.position, c.byref(image))
        return image

    def menu(self):
        count = self.dll.actions(self.position, None, 0)
        actions = (Action * count)()
        assert self.dll.actions(self.position, actions, count) == count
        return {action.key() for action in actions}

    def card_id(self, card):
        offset = self.config.deck_size[0] if card.owner.idx else 0
        return offset + int(card.key.rsplit("card", 1)[1])

    def check(self, state):
        image = self.read()
        assert image.card_count == sum(self.config.deck_size)
        assert image.active == state.active_player_idx
        assert image.priority == state.priority.current_player.idx
        assert image.random_seed & MASK32 == state.rng.seed
        assert image.random_cursor & MASK32 == state.rng.cursor
        assert tuple(image.life) == tuple(player.health for player in state.players)
        assert list(image.mulligans) == self.mulligans
        for player in state.players:
            deck_order = [self.card_id(card) for card in reversed(player.deck.values())]
            order = []
            card = image.library_top[player.idx]
            while card != -1:
                assert 0 <= card < image.card_count and len(order) < image.card_count
                order.append(card)
                card = image.cards[card].next_in_library
            assert order == deck_order, (player.idx, order, deck_order)
            for card in (*player.hand.values(), *player.deck.values()):
                row = image.cards[self.card_id(card)]
                actual = (row.kind, row.owner, row.zone, row.revision)
                expected = (
                    KIND[card.name], player.idx, ZONE[card.zone], card.zone_revision,
                )
                assert actual == expected, (card.key, actual, expected)
        return image

    def choose(self, action, expected):
        assert self.menu() == expected, (self.menu(), expected)
        before = self.read()
        key = self.dll.hash(self.position)
        mark = self.dll.mark(self.position)
        assert self.dll.apply(self.position, Action(*action))
        after = self.read()
        after_key = self.dll.hash(self.position)
        assert after_key == self.dll.recompute_hash(self.position)
        restored = self.dll.create(c.byref(after))
        assert restored, (action, after.phase, after.decision, after.setup_actor, after.setup_pending, after.setup_redraw)
        try:
            assert self.dll.hash(restored) == after_key
        finally:
            self.dll.destroy(restored)
        assert self.dll.undo(self.position, mark)
        assert bytes(self.read()) == bytes(before) and self.dll.hash(self.position) == key
        assert self.dll.apply(self.position, Action(*action))
        assert bytes(self.read()) == bytes(after) and self.dll.hash(self.position) == after_key
        self.dll.cards_priority_clear_undo(self.position)
        self.actions += 1

class SetupController(DecisionMaker):
    def __init__(self, native, takes):
        self.native = native
        self.takes = takes
        self.redraw = set()

    def _decide(self, request):
        native = self.native
        actor = request.player.idx
        if isinstance(request, StartingPlayerRequest):
            page = native.read()
            assert page.phase == PREGAME and page.decision == 5 and page.setup_actor == actor
            assert all(row.zone == 1 for row in page.cards[:page.card_count])
            options = {(START, 0, CAPACITY + option.selected.idx): option for option in request.options}
            chosen = (START, 0, CAPACITY + 1 - actor)
            native.choose(chosen, options.keys())
            return DecisionResult(options[chosen])
        if isinstance(request, MulliganBottomRequest) and self.redraw:
            for player in self.redraw:
                native.mulligans[player] += 1
            self.redraw.clear()
        image = native.check(request.state)
        assert image.phase == PREGAME and image.setup_actor == actor
        if isinstance(request, MulliganRequest):
            assert image.decision == 6 and native.mulligans[actor] == request.mulligans_taken
            options = {(MULLIGAN if option.take_mulligan else KEEP, 0, -1): option for option in request.options}
            chosen = (MULLIGAN if request.mulligans_taken < self.takes[actor] else KEEP, 0, -1)
            if chosen[0] == MULLIGAN:
                self.redraw.add(actor)
            native.choose(chosen, options.keys())
            return DecisionResult(options[chosen])
        assert isinstance(request, MulliganBottomRequest) and image.decision == 7
        choices = [(tuple(native.card_id(card) for card in option.cards), option) for option in request.options]
        for index in range(request.count):
            menu = {(BOTTOM, ids[index], -1) for ids, _ in choices}
            # Reverse-ID order exercises a bottom order different from deck construction.
            chosen = max(menu)
            native.choose(chosen, menu)
            choices = [(ids, option) for ids, option in choices if ids[index] == chosen[1]]
        assert len(choices) == 1
        return DecisionResult(choices[0][1])


def check_case(dll, label, decks, size, starter, takes, seed, *, play_duel=False, duel_runner=None,
               state_type=TokenReferenceState):
    setup = SetupConfig(opening_hand_size=size, minimum_deck_size=min(deck.size for deck in decks))
    config = GameConfig(seed, -1 if starter is None else starter, setup.starting_life,
                        size, setup.minimum_deck_size, setup.maximum_copies)
    ids = []
    for index, deck in enumerate(decks):
        config.deck_size[index] = deck.size
        ids.extend(KIND[name] for name, count in deck.cards for _ in range(count))
    config.definitions[:len(ids)] = ids
    position = dll.cards_start_game(c.byref(config))
    assert position, label
    try:
        native = NativeReplay(dll, position, config)
        controller = SetupController(native, takes)
        root = native.read()
        expected = native.menu()
        result = SearchResult()
        assert dll.search(position, 12, 5, c.byref(result)) and result.choice.key() in expected
        assert bytes(native.read()) == bytes(root) and dll.mark(position) == 0
        with patch("game.game_loop.setup.Random", ReferenceShuffle), patch("game.game_loop.setup.State", state_type):
            state = create_game(decks, (controller, controller), CATALOG, seed=seed, starting_player_idx=starter,
                                config=setup)
        processor = ActionProcessor(ResolutionEngine(OperationExecutor(), EventBus()))
        GameLoop(None, processor).step(state)
        end = native.check(state)
        assert end.phase == state.turn.phase.value and end.turn == state.turn.number
        assert tuple(end.mulligans) == state.mulligans_taken == takes
        assert end.active == end.priority and end.decision == 0
        assert not any(end.bottom_draft)
        print(f"{label}: {native.actions} decisions, mulligans={tuple(end.mulligans)}, "
              f"hands={tuple(len(p.hand) for p in state.players)}")
        choices = native.actions
        if duel_runner is not None:
            duel_runner(native, state, seed)
        elif play_duel:
            play_game(native, state, seed)
        return choices
    finally:
        dll.destroy(position)


class DuelController(ScriptedController):
    """Advance the native runtime at each real Python choice, keeping both worlds live."""

    def __init__(self, native, state, seed):
        super().__init__((), native.config.menu_flags)
        self.native = native
        self.state = state
        self.cards = sorted((card for player in state.players for card in player.get_cards()), key=native.card_id)
        self.card_ids = state.card_ids = {id(card): native.card_id(card) for card in self.cards}
        state.roster = len(self.cards)
        self.tie_breaker = Random(seed)
        self.casts = self.attacks = 0
        self.recent = ()

    def check(self, stop=0):
        state, native = self.state, self.native
        actual = native.read()
        expected = project_position(state, self.cards, self, True, native.config.menu_flags, stop)
        expected.opening_hand_size = native.config.opening_hand_size
        expected.mulligans[:] = state.mulligans_taken
        expected.random_seed = state.rng.seed
        expected.random_cursor = state.rng.cursor
        if bytes(actual) != bytes(expected):
            words = c.c_int32 * (c.sizeof(actual) // c.sizeof(c.c_int32))
            differences = [(i, a, b) for i, (a, b) in enumerate(
                zip(words.from_buffer_copy(expected), words.from_buffer_copy(actual))) if a != b]
            raise AssertionError((state.turn.number, state.turn.phase, native.actions, self.recent, differences[:24]))
        return actual

    def _next(self, options):
        if self.native.actions >= 5000:
            raise AssertionError("Duel exceeded 5,000 setup and gameplay choices")
        image = self.check()
        actor = (image.trigger_player if image.decision in (8, 11)
                 else 1 - image.active if image.decision == 2 else image.priority)

        def preference(action):
            kind, _, target = action[:3]
            if kind == 2:
                return 3
            if kind == 1:
                hostile = (target == CAPACITY + 1 - actor or 0 <= target < image.card_count
                           and image.cards[target].owner != actor)
                return 2 + int(hostile) / 2
            if kind in (4, 5, 19):
                return 2
            if kind in (0, 3, 20):
                return 0
            return 1

        chosen = max(sorted(options), key=lambda action: (preference(action), self.tie_breaker.random()))
        try:
            self.native.choose(chosen, set(options))
        except AssertionError as error:
            raise AssertionError((self.state.turn.number, self.state.turn.phase, chosen, self.recent,
                                  self.native.menu(), list(options))) from error
        self.casts += chosen[0] == 1
        self.attacks += chosen[0] == 4
        self.recent = (*self.recent[-4:], chosen)
        return chosen


def play_game(native, state, seed):
    controller = DuelController(native, state, seed)
    start_choices = native.actions
    for player in state.players:
        player.controller = controller
    processor = ActionProcessor(ReferenceResolutionEngine(controller))
    GameLoop(None, processor).run(state)
    end = controller.check(stop=2)
    assert controller.casts and controller.attacks and end.closed == 2
    print(f"Full duel: {native.actions - start_choices} choices, {controller.casts} spells, "
          f"{controller.attacks} attacks, turn {end.turn}, loss mask {end.lost_players}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--duels", action="store_true")
    parser.add_argument("--duel-matrix", action="store_true", help="Replay all ordered starter and Azorius pairings")
    args = parser.parse_args()
    dll = load_library(args.library)
    dll.cards_start_game.restype = c.c_void_p
    dll.cards_start_game.argtypes = (c.POINTER(GameConfig),)
    dll.cards_priority_clear_undo.restype = None
    dll.cards_priority_clear_undo.argtypes = (c.c_void_p,)
    standard = (DeckList("White", (("Plains", 56), ("Fencing Ace", 4))),
                DeckList("Blue", (("Island", 56), ("Counterspell", 4))))
    short = (DeckList("Red", (("Mountain", 1), ("Shock", 1))),
             DeckList("Black", (("Swamp", 1), ("Typhoid Rats", 1))))
    total = sum(check_case(dll, *case) for case in (
        ("ordered_rounds", standard, 7, 1, (2, 2), 0xDEADBEEF),
        ("choose_starter", standard, 7, None, (0, 1), 17),
        ("mulligan_limit", short, 2, 0, (2, 1), 1),
        ("empty_initial", short, 0, None, (0, 0), 2),
    ))
    print(f"{total} reversible setup decisions")
    if args.duels or args.duel_matrix:
        white, blue, black, red, green = map(load_arena_starter, ("white", "blue", "black", "red", "green"))
        stage1 = Path(__file__).resolve().parents[2] / "data" / "decks" / "control" / "azorius_stage1.txt"
        control = DeckList.from_arena(stage1.read_text(encoding="utf-8"), "Azorius")
        if args.duels:
            matchups = ((red, green), (black, blue), (white, control), (blue, white), (green, black), (red, white))
            for index, decks in enumerate(matchups):
                check_case(dll, " vs ".join(deck.name for deck in decks), decks, 7, int(index >= 3), (0, 0),
                           2026 + index, play_duel=True)
        all_decks = (white, blue, black, red, green, control)
        for index, decks in enumerate(product(all_decks, repeat=2)):
            if args.duel_matrix or index in (7, 8, 32):
                check_case(dll, " vs ".join(deck.name for deck in decks), decks, 7, index % 2, (0, 0),
                           6100 + index, play_duel=True)


if __name__ == "__main__":
    main()
