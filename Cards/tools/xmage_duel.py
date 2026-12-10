"""Play a supported two-player XMage duel through the mage-bench headless bridge."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import ctypes as c
import json
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "artifacts/cpp-priority-build/Release/cards_priority.dll"
BASIC_LANDS = {"Plains", "Island", "Swamp", "Mountain", "Forest"}
CREATURES = {"Sworn Guardian", "Nest Robber", "Rumbling Baloth", "Gigantosaurus",
             "Serra Angel", "Volcanic Dragon"}
FLYERS = {"Serra Angel", "Volcanic Dragon"}
COLORS = "WUBRG"
UNIFORM_UCT_BACKENDS = {
    "uct-uniform": 27, "uct-c04": 28, "uct-robust": 29, "uct-c04-robust": 30, "uct-terminal": 32,
    "uct-fresh": 34, "uct-tuned": 35, "uct-fpu": 36, "uct-mast": 37,
    "uct-adaptive": 38, "uct-staged": 39, "uct-paired": 40, "uct-legal": 41, "uct-staged-amaf": 44, "uct-solved": 46,
    "uct-staged-amaf-legal": 47,
    "uct-combat-ranked": 48,
    "uct-combat-ranked-80": 49,
    "uct-ranked-requests": 50,
    "uct-mana-requests": 51,
    "uct-uniform-mana": 52,
}
ZONE = {"library": 1, "hand": 2, "battlefield": 3, "graveyard": 5, "exile": 6}
PRIORITY, ATTACKERS, BLOCKERS, DISCARD = 0, 1, 2, 4
PASS, CAST, LAND, SKIP, ATTACK, BLOCK, DISCARD_CARD = 0, 1, 2, 3, 4, 5, 7
MAIN_STEPS = {"PRECOMBAT_MAIN": 4, "POSTCOMBAT_MAIN": 13}
CONTEXT = re.compile(r"T(\d+)\s+([^(/]+)(?:/([^()]+))?")
DECK_LINE = re.compile(r"(\d+)\s+(?:\[[^\]]+\]\s+)?(.+)")


class ProjectedCard(c.Structure):
    _fields_ = [(name, c.c_int32) for name in
                ("definition", "owner", "zone", "tapped", "summoning_sick", "attacking")]


class ProjectedDuel(c.Structure):
    _fields_ = [("life", c.c_int32 * 2), ("mana", (c.c_int32 * 2) * 5),
                *((name, c.c_int32) for name in ("phase", "turn", "active", "decision", "lands_played")),
                ("seed", c.c_uint32)]


class Action(c.Structure):
    _fields_ = [(name, c.c_int32) for name in ("kind", "card", "target", "ability", "second_target", "cost_card")]


class Agent(c.Structure):
    _fields_ = [*((name, c.c_int32) for name in ("backend", "selection", "worlds", "iterations", "depth", "settlement")),
                ("model", c.c_void_p)]

class SearchWork(c.Structure):
    _fields_ = [(name, c.c_int64) for name in ("trajectories", "neural_priors", "neural_values")]


class TreeSearchWork(SearchWork):
    _fields_ = [(name, c.c_int64) for name in ("tree_updates", "rollout_calls", "deadline_stops")]


class ChoiceSearchWork(TreeSearchWork):
    _fields_ = [(name, c.c_int64) for name in ("tree_choices", "forced_tree_choices", "rollout_choices")]


class NativeSearch:
    """Own the checkpoint and import each public snapshot into a disposable native position."""

    def __init__(self, path, model, prior_only, backend, worlds, iterations, depth, time_ms=0,
                 track_work=False, combat_plans=True, track_tree_work=False, track_choices=False, choice_budget=0,
                 frontier_expansions=1):
        if frontier_expansions != 1 and not track_choices:
            raise ValueError("Frontier experiments require simulator choice telemetry.")
        if track_choices and (backend not in UNIFORM_UCT_BACKENDS or not combat_plans or model):
            raise ValueError("Choice budgets require a projected UCT backend with complete combat output.")
        if track_tree_work and not track_choices and (backend != "uct-uniform" or not combat_plans or model):
            raise ValueError("Unbudgeted tree telemetry requires baseline UCT with complete combat declarations.")
        track_tree_work |= track_choices
        self.dll = c.CDLL(str(path.resolve(strict=True)))
        ptr = c.POINTER
        for symbol, result, args in (
            ("cards_definition_id", c.c_int, (c.c_char_p, c.c_size_t)),
            ("cards_project_duel", c.c_void_p, (ptr(ProjectedDuel), ptr(ProjectedCard), c.c_size_t)),
            ("cards_priority_destroy", None, (c.c_void_p,)),
            ("cards_priority_actions", c.c_size_t, (c.c_void_p, ptr(Action), c.c_size_t)),
            ("cards_choose_projected_duel", c.c_int,
             (c.c_void_p, ptr(Agent), c.c_uint32, ptr(Action), c.c_size_t, ptr(c.c_size_t))),
            ("cards_pooled_model_load", c.c_void_p, (c.c_char_p,)),
            ("cards_pooled_model_destroy", None, (c.c_void_p,)),
            ("cards_native_model_schema", c.c_int, (c.c_void_p,)),
        ):
            function = getattr(self.dll, symbol)
            function.argtypes, function.restype = args, result
        self.budget_ns = time_ms * 1_000_000
        self.track_work = track_work or bool(time_ms) or track_tree_work
        self.track_tree_work = track_tree_work
        self.track_choices = track_choices
        self.choice_budget = choice_budget
        self.frontier_expansions = frontier_expansions
        self.work = ChoiceSearchWork() if track_choices else TreeSearchWork() if track_tree_work else SearchWork()
        if self.track_work:
            if frontier_expansions != 1:
                self.choose_measured = self.dll.cards_choose_projected_duel_frontier_work
            elif track_choices:
                self.choose_measured = self.dll.cards_choose_projected_duel_choice_work
            elif track_tree_work:
                self.choose_measured = self.dll.cards_choose_projected_duel_tree_work
            else:
                self.choose_measured = (self.dll.cards_choose_projected_duel_timed if combat_plans
                                        else self.dll.cards_choose_projected_duel_staged)
            timed = self.choose_measured
            timed.restype = c.c_int
            limits = (c.c_int64, c.c_int64) if track_choices else (c.c_int64,)
            if frontier_expansions != 1:
                limits += (c.c_int32,)
            timed.argtypes = (*self.dll.cards_choose_projected_duel.argtypes, *limits, ptr(type(self.work)))
        self.model = self.dll.cards_pooled_model_load(str(model.resolve()).encode()) if model else None
        if model and (not self.model or self.dll.cards_native_model_schema(self.model) != 2):
            self.close()
            raise ValueError("The bridge requires a native schema-2 checkpoint.")
        backend_code = UNIFORM_UCT_BACKENDS.get(backend, 3 if backend == "modular" else 16 if prior_only else 0)
        selection = 0 if backend == "modular" or backend in UNIFORM_UCT_BACKENDS else 3 if model else 2
        self.agent = Agent(backend_code, selection, worlds, iterations, depth, 8, self.model)
        self.kinds = {}

    def close(self):
        if self.model:
            self.dll.cards_pooled_model_destroy(self.model)
            self.model = None

    def kind(self, name):
        if name not in self.kinds:
            encoded = name.encode()
            self.kinds[name] = self.dll.cards_definition_id(encoded, len(encoded))
        if not self.kinds[name]:
            raise ValueError(f"{name} has no native definition.")
        return self.kinds[name]

    @contextmanager
    def position(self, duel, rows, damage=None):
        cards = (ProjectedCard * len(rows))(*rows)
        if damage and any(damage):
            project = self.dll.cards_project_duel_with_damage
            project.argtypes = (*self.dll.cards_project_duel.argtypes, c.POINTER(c.c_int32))
            project.restype = c.c_void_p
            position = project(c.byref(duel), cards, len(cards), (c.c_int32 * len(rows))(*damage))
        else:
            position = self.dll.cards_project_duel(c.byref(duel), cards, len(cards))
        if not position:
            raise ValueError("Native engine rejected the XMage projection.")
        try:
            yield position
        finally:
            self.dll.cards_priority_destroy(position)

    def menu(self, position):
        count = self.dll.cards_priority_actions(position, None, 0)
        actions = (Action * count)()
        if not count or self.dll.cards_priority_actions(position, actions, count) != count:
            raise ValueError("Native projection has no legal menu.")
        return actions

    def choose(self, position, seed, capacity):
        actions, size = (Action * capacity)(), c.c_size_t()
        args = (position, c.byref(self.agent), seed, actions, capacity, c.byref(size))
        if self.frontier_expansions != 1:
            ok = self.choose_measured(*args, self.budget_ns, self.choice_budget,
                                      self.frontier_expansions, c.byref(self.work))
        elif self.track_choices:
            ok = self.choose_measured(*args, self.budget_ns, self.choice_budget, c.byref(self.work))
        elif self.track_work:
            ok = self.choose_measured(*args, self.budget_ns, c.byref(self.work))
        else:
            ok = self.dll.cards_choose_projected_duel(*args)
        if not ok:
            raise ValueError("Native search could not choose from the projected state.")
        return actions[:size.value]


def load_deck(path):
    cards = Counter()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "NAME:", "LAYOUT")) or line == "Deck":
            continue
        match = DECK_LINE.fullmatch(line)
        if not match or match[2] not in BASIC_LANDS | CREATURES or int(match[1]) < 1:
            raise ValueError(f"Unsupported deck entry in {path.name}: {line}")
        cards[match[2]] += int(match[1])
    if not cards:
        raise ValueError(f"Empty deck: {path}")
    return cards


def project(search, request, rosters, phase, decision, seed):
    players = sorted(request["board"], key=lambda player: not player["is_you"])
    context = CONTEXT.match(request["context"])
    if (len(players) != 2 or [player["is_you"] for player in players] != [True, False]
            or sum(player["is_active"] for player in players) != 1
            or not context or int(context[1]) < 1 or request.get("stack")):
        raise ValueError("Expected a two-player snapshot at a supported decision with an empty stack.")
    if any(player.get("counters") or player.get("command") or player["life"] <= 0 for player in players):
        raise ValueError("Player state is outside the duel projection.")
    active = int(not players[0]["is_active"])
    if active != int(decision == BLOCKERS):
        raise ValueError("XMage decision is not assigned to the expected actor.")
    groups = request.get("combat") or []
    if decision == BLOCKERS and (not groups or any(g.get("blockers") or g.get("blocked") for g in groups)):
        raise ValueError("Expected the beginning of a block declaration.")
    if decision == ATTACKERS and (groups or request.get("already_attacking")):
        raise ValueError("Expected the beginning of an attack declaration.")
    attackers = {card["id"] for group in groups for card in group["attackers"]} if decision == BLOCKERS else set()
    if decision == BLOCKERS and attackers != {card["id"] for card in request["incoming_attackers"]}:
        raise ValueError("The XMage combat view and decision disagree about attackers.")
    duel = ProjectedDuel(phase=phase, turn=int(context[1]), active=active, decision=decision, seed=seed,
                         lands_played=request["land_drops_used"] if decision == PRIORITY else 0)
    rows, identifiers = [], []
    for seat, player in enumerate(players):
        duel.life[seat] = player["life"]
        mana = player.get("mana_pool", {})
        if set(mana) - set(COLORS):
            raise ValueError("Colorless mana is outside the duel projection.")
        for i, color in enumerate(COLORS):
            duel.mana[i][seat] = mana.get(color, 0)
        remaining = rosters[seat].copy()
        if seat == 1 and player.get("hand"):
            raise ValueError("Expected only the actor's private hand.")
        for zone in ("hand", "battlefield", "graveyard", "exile"):
            known = player.get(zone, [])
            if zone == "hand" and seat == 0 and len(known) != player["hand_size"]:
                raise ValueError("The actor's hand is incomplete.")
            for card in known:
                name = card["name"]
                if remaining[name] <= 0 or any(card.get(field) for field in
                                               ("token", "copy", "face_down", "modified", "counters", "original_card")):
                    raise ValueError(f"Card is outside the supported roster or state: {name}")
                remaining[name] -= 1
                identifiers.append(card["id"])
                rows.append(ProjectedCard(search.kind(name), seat, ZONE[zone], int(card.get("tapped", False)),
                                          int(card.get("summoning_sick", False)), int(card["id"] in attackers)))
        # Fill placeholders from the public roster. Native IS-MCTS re-samples the unknown slots.
        hidden = [name for name in sorted(remaining) for _ in range(remaining[name])]
        unknown_hand = player["hand_size"] if seat else 0
        if not 0 <= unknown_hand <= len(hidden) or len(hidden) != player["library_size"] + unknown_hand:
            raise ValueError("Visible zones and hidden counts disagree with the supplied deck.")
        for i, name in enumerate(hidden):
            zone = "hand" if i < unknown_hand else "library"
            identifiers.append(None)
            rows.append(ProjectedCard(search.kind(name), seat, ZONE[zone], 0, 0, 0))
    known_ids = [identifier for identifier in identifiers if identifier is not None]
    if len(set(known_ids)) != len(known_ids) or not attackers.issubset(known_ids):
        raise ValueError("Duplicate or unknown card identifiers in the XMage projection.")
    return duel, rows, identifiers


def decide(search, request, rosters, seed):
    action_type = request["action_type"]
    message = (request.get("message") or "").lower()
    choices = request.get("choices") or []
    combat = request.get("combat_phase")
    if action_type == "GAME_ASK" and "mulligan" in message:
        return "keep", {"choice": "no"}
    if action_type == "GAME_TARGET" and message == "select a starting player":
        (self_choice,) = [choice["id"] for choice in choices if choice.get("is_you")]
        return "play_first", {"choice": self_choice}
    if action_type == "GAME_ASK" and ("play first" in message or "play or draw" in message):
        return "play_first", {"choice": "yes"}
    if action_type == "GAME_SELECT" and request.get("response_type") == "boolean" and not choices and not combat:
        return "forced_pass", {"choice": "no"}
    if combat == "declare_attackers":
        phase, decision, declaration = 6, ATTACKERS, ATTACK
    elif combat == "declare_blockers":
        phase, decision, declaration = 8, BLOCKERS, BLOCK
    elif action_type == "GAME_TARGET" and "discard" in message:
        phase, decision, declaration = 15, DISCARD, None
    elif action_type == "GAME_SELECT" and choices:
        context = CONTEXT.match(request["context"])
        step = (context[3] or context[2]).strip().upper().replace(" ", "_") if context else ""
        phase = MAIN_STEPS.get(step)
        if phase is None or any(option.get("action") not in ("land", "cast") for option in choices):
            raise ValueError("Expected a main-phase menu of basic lands and creature spells.")
        decision, declaration = PRIORITY, None
    else:
        raise ValueError(f"Unsupported XMage decision {action_type}: {message}")

    duel, rows, identifiers = project(search, request, rosters, phase, decision, seed)
    if declaration:
        eligible = {entry["id"] for entry in choices if entry.get("choice_type") ==
                    ("attacker" if declaration == ATTACK else "blocker")}
        if declaration == BLOCK:
            # XMage's blocker prompt lists untapped creatures before it validates individual pairs.
            if all(attacker["name"] in FLYERS for attacker in request["incoming_attackers"]):
                eligible = {entry["id"] for entry in choices
                            if entry["id"] in eligible and entry["name"] in FLYERS}
            if not eligible:
                return "forced_no_block", {"choice": "no"}
    marked = {card["id"]: card["marked_damage"] for player in request["board"] for card in player.get("battlefield", [])
              if card.get("marked_damage")}
    damage = [marked.get(identifier, 0) for identifier in identifiers] if marked else None
    with search.position(duel, rows, damage) as position:
        if declaration is None:
            expected = {(DISCARD_CARD if decision == DISCARD else LAND if row["action"] == "land" else CAST,
                         row["id"]) for row in choices}
            menu = {(move.kind, None if move.kind == PASS else identifiers[move.card])
                    for move in search.menu(position)}
            if decision == PRIORITY:
                expected.add((PASS, None))
            if menu != expected:
                raise ValueError(f"Engine menus diverge: native={sorted(menu)}, XMage={sorted(expected)}")
        discard_count = request.get("discard_count", 1) if decision == DISCARD else 1
        moves = search.choose(position, seed, len(rows) if declaration else discard_count)

    if declaration is None:
        if decision == DISCARD and "discard_count" in request:
            if len(moves) != discard_count or any(move.kind != DISCARD_CARD for move in moves):
                raise ValueError("Native cleanup did not choose the requested discards.")
            return "search", {"discards": [identifiers[move.card] for move in moves]}
        move = moves[0]
        return "search", {"choice": "no" if move.kind == PASS else identifiers[move.card], "auto_tap": True}
    if {identifiers[move.card] for move in moves} != eligible:
        raise ValueError("Engines disagree on which creatures can be declared.")
    selected = [move for move in moves if move.kind == declaration]
    if any(move.kind not in (declaration, SKIP) for move in moves):
        raise ValueError("Native combat plan contains an unexpected action.")
    if not selected:
        return "search", {"choice": "no"}
    if declaration == ATTACK:
        return "search", {"attackers": ",".join(identifiers[move.card] for move in selected)}
    attackers = {entry["id"] for entry in request["incoming_attackers"]}
    if any(identifiers[move.target] not in attackers for move in selected):
        raise ValueError("Native blocker targets an attacker missing from XMage.")
    return "search", {"blockers": ",".join(f"{identifiers[move.card]}:{identifiers[move.target]}" for move in selected)}


class Bridge:
    """Client for the mage-bench bridge's local MCP JSON-RPC endpoint."""

    def __init__(self, port, timeout):
        self.url = f"http://127.0.0.1:{port}/mcp"
        self.timeout = timeout
        self.sequence = 0

    def rpc(self, method, params):
        self.sequence += 1
        body = {"jsonrpc": "2.0", "id": self.sequence, "method": method, "params": params}
        request = Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)
        if reply.get("id") != self.sequence or "error" in reply:
            raise ValueError(f"XMage bridge rejected {method}: {reply.get('error', 'wrong response id')}")
        return reply["result"]

    def call(self, name, **args):
        result = self.rpc("tools/call", {"name": name, "arguments": args})
        if result.get("isError"):
            raise ValueError(f"{name}: {result.get('content')}")
        payload = result["structuredContent"]
        if payload.get("error"):
            raise ValueError(f"{name}: {payload['error']}")
        return payload


def run(bridge, search, rosters, seed, max_requests, log):
    bridge.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                             "clientInfo": {"name": "cards-xmage", "version": "1"}})
    request = None
    counts = Counter()
    for index in range(max_requests):
        if request is None:
            request = bridge.call("pass_priority")
        if request.get("game_over") or request.get("player_dead"):
            return dict(game_over=bool(request.get("game_over")), player_dead=bool(request.get("player_dead")),
                        decisions=dict(counts))
        if not request.get("action_pending"):
            request = None
            time.sleep(.1)
            continue
        try:
            mode, action = decide(search, request, rosters, (seed + index) % (1 << 32))
        except (KeyError, TypeError, ValueError) as error:
            if log:
                print(json.dumps(dict(error=str(error), request=request)), file=log, flush=True)
            raise
        result = bridge.call("choose_action", **action)
        if not result.get("success") or result.get("interrupted") or result.get("failed"):
            raise ValueError(f"XMage rejected or interrupted {action}: {result}")
        counts[mode] += 1
        if log:
            print(json.dumps(dict(context=request.get("context"), mode=mode, action=action,
                                  game_seq=request.get("game_seq"))), file=log, flush=True)
        request = result if result.get("action_pending") or result.get("game_over") else None
    raise ValueError("XMage decision limit reached.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bridge-port", type=int)
    source.add_argument("--snapshot", type=Path, help="offline mage-bench action result")
    parser.add_argument("--decks", type=Path, nargs=2, required=True, metavar=("OURS", "OPPONENT"))
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--backend", choices=("ismcts", "modular"), default="ismcts")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--prior-only", action="store_true")
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=128)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-requests", type=int, default=2000)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if (not 1 <= args.worlds <= min(64, args.iterations) or args.iterations > 1_000_000
            or not 1 <= args.depth <= 128 or not 0 <= args.seed < 2**32
            or args.max_requests < 1 or args.timeout < 1
            or (args.bridge_port is not None and not 1 <= args.bridge_port <= 65535)
            or (args.prior_only and not args.model) or (args.model and args.backend == "modular")):
        parser.error("invalid bridge port, model or search budget")
    try:
        rosters = tuple(load_deck(path) for path in args.decks)
        search = NativeSearch(args.library, args.model, args.prior_only, args.backend,
                              args.worlds, args.iterations, args.depth)
        try:
            if args.snapshot:
                payload = json.loads(args.snapshot.read_text(encoding="utf-8-sig"))
                mode, action = decide(search, payload, rosters, args.seed)
                result = dict(mode=mode, action=action)
            else:
                stream = args.log.open("x", encoding="utf-8") if args.log else nullcontext()
                with stream as log:
                    result = run(Bridge(args.bridge_port, args.timeout), search, rosters,
                                 args.seed, args.max_requests, log)
            print(json.dumps(result), flush=True)
        finally:
            search.close()
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.exit(1, f"XMage duel stopped: {error}\n")


if __name__ == "__main__":
    main()
