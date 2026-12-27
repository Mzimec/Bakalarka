"""Generate bounded native runtime assertions from authored JSON scenarios.

No rule expectations are inferred from the compiler. Scenario authors supply
initial cards, action sequences and expected observations. The generated test
checks application, incremental hashes and undo in addition to those assertions.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from catalog_input import obj, sequence, int_range, string, reject_duplicate_keys

ZONES = {"hand", "battlefield", "library", "graveyard", "exile"}
COLORS = {"white", "blue", "black", "red", "green"}
# Start only at ordinary priority windows, not during an unfinished choice.
INITIAL_PHASES = {"precombat_main", "begin_combat", "postcombat_main", "end_step"}
PHASES = INITIAL_PHASES | {"upkeep", "draw", "declare_attackers", "declare_blockers",
                           "first_combat_damage", "combat_damage", "end_combat", "cleanup"}
# Explicit C++ enum names, never interpolate unrestricted authored strings.
KEYWORDS = {"flying", "reach", "vigilance", "haste", "first_strike", "double_strike",
            "deathtouch", "trample", "lifelink", "defender", "unblockable", "indestructible",
            "hexproof", "cant_block", "forced_block"}


def enum(value, allowed, where):
    value = string(value, where)
    if value not in allowed:
        raise ValueError(f"{where}: unsupported value {value!r}")
    return value


def scalar(value, where, low=0, high=32767):
    return int_range(value, where, low, high)


def generate_cases(paths, identities, overlay_ids, *, require_coverage=False):
    """Return C++ fixture and explicit action-source coverage metadata."""
    lookup = {row["id"]: row["native_id"] for row in identities}
    overlay_ids = set(overlay_ids)
    seen, exercised, descriptions, functions = set(), set(), [], []
    for path in paths:
        document = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicate_keys)
        batch = obj(document, "runtime cases", required=("schema_version", "cases"))
        if type(batch["schema_version"]) is not int or batch["schema_version"] != 1:
            raise ValueError("runtime cases: expected schema_version 1")
        for raw in sequence(batch["cases"], "cases"):
            case = obj(raw, "case", required=("id", "cards", "actions", "expect"), optional=("mana", "initial"))
            key = string(case["id"], "case.id")
            if not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in seen:
                raise ValueError("invalid or duplicate runtime case ID")
            seen.add(key)
            rows = sequence(case["cards"], key + ".cards")
            if not 1 <= len(rows) <= 64:
                raise ValueError("runtime cases require 1–64 slots")
            slots, libraries = [], [[], []]
            for i, raw_card in enumerate(rows):
                card = obj(raw_card, "slot", required=("id", "zone"), optional=("owner", "tapped", "controlled_since"))
                card_id = string(card["id"], "slot.id")
                if card_id not in lookup:
                    raise ValueError(f"unknown staged card ID: {card_id}")
                zone = enum(card["zone"], ZONES, "slot.zone")
                owner = scalar(card.get("owner", 0), "slot.owner", 0, 1)
                if ("tapped" in card or "controlled_since" in card) and zone != "battlefield":
                    raise ValueError("tapped/controlled_since require battlefield")
                if type(card.get("tapped", False)) is not bool:
                    raise ValueError("slot.tapped must be boolean")
                scalar(card.get("controlled_since", 0), "slot.controlled_since", 0, 2)
                slots.append((card_id, zone, owner))
                if zone == "library":
                    libraries[owner].append(i)
            links = {a: b for library in libraries for a, b in zip(library, library[1:])}
            lines = [f"void test_{key}() {{", "    auto root = base();", f"    root.card_count = {len(slots)};"]
            initial = obj(case.get("initial", {}), "initial", optional=("phase", "active", "priority", "offer_mana"))
            phase = enum(initial.get("phase", "precombat_main"), INITIAL_PHASES, "initial.phase")
            active = scalar(initial.get("active", 0), "initial.active", 0, 1)
            priority = scalar(initial.get("priority", active), "initial.priority", 0, 1)
            if initial:
                lines += [f"    root.phase = static_cast<int>(Phase::{phase});",
                          f"    root.main_phase = {int(phase in ('precombat_main', 'postcombat_main'))};",
                          f"    root.active = {active}; root.priority = {priority};"]
            if type(initial.get("offer_mana", False)) is not bool:
                raise ValueError("initial.offer_mana must be boolean")
            if initial.get("offer_mana"):
                lines.append("    root.menu_flags |= MenuFlag::offer_mana;")
            for owner, library in enumerate(libraries):
                if library:
                    lines.append(f"    root.library_top[{owner}] = {library[0]};")
            for i, (card_id, zone, owner) in enumerate(slots):
                nxt = links.get(i, "no_target")
                lines.append(f"    root.cards[{i}] = {{{lookup[card_id]}, {owner}, static_cast<int>(Zone::{zone}), "
                             f"{int(rows[i].get('tapped', False))}, 1, 0, no_target, {nxt}}};")
                if "controlled_since" in rows[i]:
                    lines.append(f"    root.cards[{i}].controlled_since = {rows[i]['controlled_since']};")
            seen_mana = set()
            for item in sequence(case.get("mana", []), "mana"):
                mana = obj(item, "mana", required=("color", "amount"), optional=("player",))
                color = enum(mana["color"], COLORS, "mana.color")
                player = scalar(mana.get("player", 0), "mana.player", 0, 1)
                amount = scalar(mana["amount"], "mana.amount", 0, 255)
                if (color, player) in seen_mana:
                    raise ValueError("duplicate mana entry")
                seen_mana.add((color, player))
                lines.append(f"    root.mana[static_cast<int>(Color::{color})][{player}] = {amount};")
            lines += ["    Position position(cards_priority_create(&root), &cards_priority_destroy);",
                      f'    require(static_cast<bool>(position), "{key}: root");',
                      "    const auto initial_hash = cards_priority_hash(position.get());"]
            steps = sequence(case["actions"], "actions")
            if len(steps) > 128:
                raise ValueError("runtime cases allow at most 128 actions")
            sources = set()
            for index, raw_action in enumerate(steps):
                action = obj(raw_action, "action", required=("kind",),
                             optional=("source", "target_slot", "target_player", "payment", "x", "mode", "pending_index", "cost_slot", "activation_index"))
                kind = enum(action["kind"], {"cast", "activate", "pass", "attack",
                                             "skip_combat_card", "order_trigger", "target_trigger", "block"}, "action.kind")
                if kind == "pass":
                    obj(action, "pass", required=("kind",))
                    code = "{static_cast<int>(ActionKind::pass), no_target, no_target}"
                elif kind in ("attack", "skip_combat_card", "order_trigger", "target_trigger", "block"):
                    # These are decisions, not casts/activations; do not mark action-source coverage.
                    required = {"kind", "source"}
                    if kind == "attack":
                        required.add("target_player")
                    elif kind == "order_trigger":
                        required.add("pending_index")
                    elif kind == "block":
                        required.add("target_slot")
                    elif kind == "target_trigger":
                        if ("target_slot" in action) == ("target_player" in action):
                            raise ValueError("target_trigger requires exactly one target")
                        required.add("target_slot" if "target_slot" in action else "target_player")
                    obj(action, "combat/trigger decision", required=required)
                    source = scalar(action["source"], "action.source", 0, len(slots)-1)
                    target = (f"first_player_target + {scalar(action['target_player'], 'target_player', 0, 1)}"
                              if "target_player" in action else
                              str(scalar(action["target_slot"], "target_slot", 0, len(slots)-1))
                              if "target_slot" in action else
                              str(scalar(action["pending_index"], "pending_index", 0, 63))
                              if kind == "order_trigger" else "no_target")
                    code = f"{{static_cast<int>(ActionKind::{kind}), {source}, {target}}}"
                else:
                    if "pending_index" in action:
                        raise ValueError("pending_index only applies to order_trigger")
                    if "cost_slot" in action and kind != "activate":
                        raise ValueError("cost_slot only applies to activate")
                    if "source" not in action:
                        raise ValueError("cast/activate requires source")
                    source = scalar(action["source"], "action.source", 0, len(slots)-1)
                    if "target_slot" in action and "target_player" in action:
                        raise ValueError("ambiguous action target")
                    target = "no_target"
                    if "target_slot" in action:
                        target = scalar(action["target_slot"], "target_slot", 0, len(slots)-1)
                    if "target_player" in action:
                        target = f"first_player_target + {scalar(action['target_player'], 'target_player', 0, 1)}"
                    payment = scalar(action.get("payment", 0), "payment", 0, 31)
                    x = scalar(action.get("x", 0), "x", 0, 2047)
                    mode = scalar(action.get("mode", 0), "mode", 0, 8)
                    if kind == "activate" and any(field in action for field in ("payment", "x", "mode")):
                        raise ValueError("only default activation key is supported")
                    if "activation_index" in action and kind != "activate":
                        raise ValueError("activation_index only applies to activate")
                    activation = scalar(action.get("activation_index", 0), "activation_index", 0, 4)
                    ability = (f"cards::cast_key({mode}, cards::payment_key({payment}, {x}))" if kind == "cast"
                               else f"cards::activation_key({activation}, 0)")
                    cost = scalar(action["cost_slot"], "cost_slot", 0, len(slots)-1) if "cost_slot" in action else "no_target"
                    code = f"{{static_cast<int>(ActionKind::{kind}), {source}, {target}, {ability}, no_target, {cost}}}"
                    sources.add(slots[source][0])
                lines.append(f'    apply(position.get(), {code}, "{key}: action {index}");')
            expected = obj(case["expect"], "expect",
                           optional=("life", "zones", "stats", "mana", "stack_size", "phase", "active",
                                     "token_counts", "activation_available", "activation_cost_slots", "target_choices", "permanents",
                                     "cast_available", "activation_keys"))
            if not sources and (not initial or "phase" not in expected):
                raise ValueError("case must exercise a cast or activation, or specify initial and expected phase")
            if not expected:
                raise ValueError("case needs explicit postconditions")
            lines.append("    const auto end = view(position.get());")
            checks = []
            if "life" in expected:
                life = sequence(expected["life"], "expect.life")
                if len(life) != 2:
                    raise ValueError("expect.life needs both player totals")
                for i, value in enumerate(life):
                    checks.append(f"end.life[{i}] == {scalar(value, 'life', -32768, 32767)}")
            if "phase" in expected:
                phase_name = enum(expected["phase"], PHASES, "expect.phase")
                checks.append(f"end.phase == static_cast<int>(Phase::{phase_name})")
            if "active" in expected:
                checks.append(f"end.active == {scalar(expected['active'], 'active', 0, 1)}")
            if "stack_size" in expected:
                checks.append(f"end.stack_size == {scalar(expected['stack_size'], 'stack_size', 0, 64)}")
            for raw_zone in sequence(expected.get("zones", []), "expect.zones"):
                zone = obj(raw_zone, "zone assertion", required=("slot", "zone"))
                slot = scalar(zone["slot"], "zone.slot", 0, len(slots)-1)
                name = enum(zone["zone"], ZONES, "zone")
                checks.append(f"end.cards[{slot}].zone == static_cast<int>(Zone::{name})")
            for raw_mana in sequence(expected.get("mana", []), "expect.mana"):
                mana = obj(raw_mana, "mana assertion", required=("color", "amount"), optional=("player",))
                color = enum(mana["color"], COLORS, "mana.color")
                player = scalar(mana.get("player", 0), "mana.player", 0, 1)
                checks.append(f"end.mana[static_cast<int>(Color::{color})][{player}] == {scalar(mana['amount'], 'mana.amount', 0, 255)}")
            for index, raw_stats in enumerate(sequence(expected.get("stats", []), "expect.stats")):
                stats = obj(raw_stats, "stats assertion", required=("slot", "power", "toughness"),
                            optional=("keywords", "artifact", "damage", "counters", "tapped"))
                slot = scalar(stats["slot"], "stats.slot", 0, len(slots)-1)
                power = scalar(stats["power"], "stats.power", -32768, 32767)
                toughness = scalar(stats["toughness"], "stats.toughness", -32768, 32767)
                lines.append(f"    TriggerFacts stats_{index}{{}};")
                checks.append(f"cards_priority_permanent_facts(position.get(), {slot}, &stats_{index}) "
                              f"&& stats_{index}.power == {power} && stats_{index}.toughness == {toughness}")
                if "keywords" in stats:
                    keywords = [enum(k, KEYWORDS, "stats.keywords") for k in
                                sequence(stats["keywords"], "stats.keywords")]
                    if len(set(keywords)) != len(keywords):
                        raise ValueError("duplicate expected keyword")
                    mask = " | ".join("cards::" + k for k in keywords) or "0"
                    checks.append(f"stats_{index}.keywords == ({mask})")
                if "artifact" in stats:
                    artifact = stats["artifact"]
                    if type(artifact) is not bool:
                        raise ValueError("stats.artifact must be boolean")
                    checks.append(f"stats_{index}.types == (creature_type" +
                                  (" | artifact_type)" if artifact else ")"))
                if "damage" in stats:
                    checks.append(f"stats_{index}.damage == {scalar(stats['damage'], 'stats.damage')}")
                if "counters" in stats:
                    checks.append(f"stats_{index}.counters == {scalar(stats['counters'], 'stats.counters')}")
                if "tapped" in stats:
                    if type(stats["tapped"]) is not bool:
                        raise ValueError("stats.tapped must be boolean")
                    checks.append(f"stats_{index}.tapped == {int(stats['tapped'])}")
            for index, raw_permanent in enumerate(sequence(expected.get("permanents", []), "expect.permanents")):
                permanent = obj(raw_permanent, "permanent", required=("slot", "types"), optional=("tapped",))
                slot = scalar(permanent["slot"], "permanent.slot", 0, len(slots)-1)
                types = [enum(kind, {"creature", "artifact", "enchantment", "land"}, "permanent.type")
                         for kind in sequence(permanent["types"], "permanent.types")]
                if not types or len(set(types)) != len(types):
                    raise ValueError("permanent types must be nonempty and unique")
                mask = " | ".join(kind + "_type" for kind in types)
                lines.append(f"    TriggerFacts permanent_{index}{{}};")
                checks.append(f"cards_priority_permanent_facts(position.get(), {slot}, &permanent_{index}) "
                              f"&& permanent_{index}.types == ({mask})")
                if "tapped" in permanent:
                    if type(permanent["tapped"]) is not bool:
                        raise ValueError("permanent.tapped must be boolean")
                    checks.append(f"permanent_{index}.tapped == {int(permanent['tapped'])}")
            for raw_targets in sequence(expected.get("target_choices", []), "expect.target_choices"):
                target = obj(raw_targets, "target choices", required=("slot", "kind", "card_slots", "players"))
                source_slot = scalar(target["slot"], "target_choices.slot", 0, len(slots)-1)
                kind = enum(target["kind"], {"cast", "activate", "target_trigger"}, "target_choices.kind")
                cards = [scalar(slot, "target_choices.card_slot", 0, len(slots)-1)
                         for slot in sequence(target["card_slots"], "target_choices.card_slots")]
                players = [scalar(player, "target_choices.player", 0, 1)
                           for player in sequence(target["players"], "target_choices.players")]
                if len(set(cards)) != len(cards) or len(set(players)) != len(players):
                    raise ValueError("duplicate expected target")
                choices = ", ".join([*map(str, sorted(cards)), *(f"first_player_target + {p}" for p in sorted(players))])
                checks.append(f"target_choices(position.get(), {source_slot}, ActionKind::{kind}) == std::vector<int>{{{choices}}}")
            seen_counts = set()
            for raw_count in sequence(expected.get("token_counts", []), "expect.token_counts"):
                token = obj(raw_count, "token count", required=("id", "amount"), optional=("owner",))
                key_token = enum(token["id"], {"goblin_token", "spirit_token", "cat_token"}, "token.id")
                owner = scalar(token.get("owner", 0), "token.owner", 0, 1)
                amount = scalar(token["amount"], "token.amount", 0, 256)
                if key_token not in lookup or (key_token, owner) in seen_counts:
                    raise ValueError("unknown or duplicate token count")
                seen_counts.add((key_token, owner))
                checks.append(f"count_tokens(end, {lookup[key_token]}, {owner}) == {amount}")
            for raw_activation in sequence(expected.get("activation_available", []), "expect.activation_available"):
                availability = obj(raw_activation, "activation availability", required=("slot", "available"))
                slot = scalar(availability["slot"], "activation.slot", 0, len(slots)-1)
                if type(availability["available"]) is not bool:
                    raise ValueError("activation.available must be boolean")
                checks.append(f"has_activation(position.get(), {slot}) == {str(availability['available']).lower()}")
            for availability in sequence(expected.get("cast_available", []), "expect.cast_available"):
                row = obj(availability, "cast availability", required=("slot", "available"))
                slot = scalar(row["slot"], "cast.slot", 0, len(slots)-1)
                if type(row["available"]) is not bool:
                    raise ValueError("cast.available must be boolean")
                checks.append(f"has_cast(position.get(), {slot}) == {str(row['available']).lower()}")
            for raw_keys in sequence(expected.get("activation_keys", []), "expect.activation_keys"):
                row = obj(raw_keys, "activation keys", required=("slot", "indices"))
                slot = scalar(row["slot"], "activation.slot", 0, len(slots)-1)
                indices = [scalar(i, "activation index", 0, 4) for i in sequence(row["indices"], "indices")]
                if len(set(indices)) != len(indices):
                    raise ValueError("duplicate expected activation index")
                keys = ", ".join(map(str, sorted(indices)))
                checks.append(f"activation_keys(position.get(), {slot}) == std::vector<int>{{{keys}}}")
            for raw_costs in sequence(expected.get("activation_cost_slots", []), "expect.activation_cost_slots"):
                costs = obj(raw_costs, "activation cost slots", required=("slot", "cost_slots"))
                source_slot = scalar(costs["slot"], "activation.slot", 0, len(slots)-1)
                choices = [scalar(slot, "activation.cost_slot", 0, len(slots)-1)
                           for slot in sequence(costs["cost_slots"], "activation.cost_slots")]
                if len(set(choices)) != len(choices):
                    raise ValueError("duplicate expected activation cost slot")
                choices = ", ".join(map(str, sorted(choices)))
                checks.append(f"activation_cost_slots(position.get(), {source_slot}) == std::vector<int>{{{choices}}}")
            if not checks:
                raise ValueError("case needs nonempty postconditions")
            for index, check in enumerate(checks):
                lines.append(f'    require({check}, "{key}: assertion {index}");')
            lines += [f'    require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == initial_hash, "{key}: undo");',
                      "}"]
            exercised.update(sources & overlay_ids)
            descriptions.append({"id": key, "action_sources": sorted(sources), "assertions": len(checks)})
            functions.append("\n".join(lines))
    if not descriptions:
        raise ValueError("no runtime cases supplied")
    missing = sorted(overlay_ids - exercised)
    if require_coverage and missing:
        raise ValueError("runtime cases do not exercise overlay IDs: " + ", ".join(missing))
    source = HEADER + "\n".join(functions) + "\n} // namespace\nint main() {\n"
    source += "".join(f"    test_{case['id']}();\n" for case in descriptions) + "}\n"
    return source, {"cases": descriptions, "exercised_overlay_ids": sorted(exercised),
                    "unexercised_overlay_ids": missing, "coverage_kind": "action_source_only"}


HEADER = """// Generated runtime scenario fixture; expectations are authored, not inferred.
#include "priority.hpp"
#include "../rules/card_rules.hpp"
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <iostream>
#include <memory>
namespace {
using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\\n'; std::exit(EXIT_FAILURE); }
}
PositionImage base() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.main_phase = 1;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.library_top[0] = image.library_top[1] = no_target;
    return image;
}
PositionImage view(PriorityPosition* position) {
    PositionImage image{};
    cards_priority_image(position, &image);
    return image;
}
int count_tokens(const PositionImage& image, int kind, int owner) {
    return static_cast<int>(std::count_if(image.cards, image.cards + image.card_count,
        [&](const CardRow& row) { return row.kind == kind && row.owner == owner
            && row.zone == static_cast<int>(Zone::battlefield); }));
}
std::vector<int> activation_cost_slots(PriorityPosition* position, int slot) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    cards_priority_actions(position, menu.data(), menu.size());
    std::vector<int> choices;
    for (const auto& action : menu)
        if (action.kind == static_cast<int>(ActionKind::activate) && action.card == slot)
            choices.push_back(action.cost_card);
    std::sort(choices.begin(), choices.end());
    choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
    return choices;
}
std::vector<int> target_choices(PriorityPosition* position, int slot, ActionKind kind) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    cards_priority_actions(position, menu.data(), menu.size());
    std::vector<int> choices;
    for (const auto& action : menu)
        if (action.kind == static_cast<int>(kind) && action.card == slot) choices.push_back(action.target);
    std::sort(choices.begin(), choices.end());
    choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
    return choices;
}
bool has_activation(PriorityPosition* position, int slot) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    cards_priority_actions(position, menu.data(), menu.size());
    return std::any_of(menu.begin(), menu.end(), [&](PriorityAction action) {
        return action.kind == static_cast<int>(ActionKind::activate) && action.card == slot;
    });
}
bool has_cast(PriorityPosition* position, int slot) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    cards_priority_actions(position, menu.data(), menu.size());
    return std::any_of(menu.begin(), menu.end(), [&](const PriorityAction& action) {
        return action.kind == static_cast<int>(ActionKind::cast) && action.card == slot;
    });
}
std::vector<int> activation_keys(PriorityPosition* position, int slot) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    cards_priority_actions(position, menu.data(), menu.size());
    std::vector<int> keys;
    for (const auto& action : menu)
        if (action.kind == static_cast<int>(ActionKind::activate) && action.card == slot)
            keys.push_back(cards::activation_index(action.ability));
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    return keys;
}
void apply(PriorityPosition* position, PriorityAction action, const char* message) {
    require(cards_priority_apply(position, action), message);
    require(cards_priority_hash(position) == cards_priority_recompute_hash(position), "incremental hash");
}
"""


def subtype_contract(entity_catalog, identities):
    """Emit a compile-time comparison of all known neural subtype memberships."""
    from build_catalogs import NEURAL_SUBTYPE_COLUMNS
    marker = "constexpr CardEntityTemplate cards_v4[] = {"
    if entity_catalog.count(marker) != 1:
        raise ValueError("missing or duplicate schema-4 subtype table")
    table = entity_catalog.split(marker, 1)[1].split("};", 1)[0]
    lines = [line for line in table.splitlines() if line.strip()]
    if not lines or lines.pop(0).strip() != "{}, // absent":
        raise ValueError("missing schema-4 absent row")
    rows = []
    for line in lines:
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\{(\d+)ULL,.*// (.+)", line)
        if not match:
            raise ValueError("invalid schema-4 subtype row")
        rows.append((int(match[1]), match[2].strip()))
    if len(rows) != len(identities):
        raise ValueError("subtype parity table count mismatch")
    columns = ", ".join("cards::Subtype::" + name.lower() for name in NEURAL_SUBTYPE_COLUMNS)
    code = ["\nnamespace {",
            "constexpr bool catalog_subtype_matches(int id, std::uint64_t mask) {",
            f"    constexpr std::array columns{{{columns}}};",
            "    for (unsigned i = 0; i < columns.size(); ++i)",
            "        if (cards::definition(id).has_subtype(columns[i]) != bool(mask & (std::uint64_t{1} << i)))",
            "            return false;",
            "    return true;", "}"]
    for i, ((mask, name), row) in enumerate(zip(rows, identities), 1):
        if name != row["name"] or row["native_id"] != i or mask >= 1 << len(NEURAL_SUBTYPE_COLUMNS):
            raise ValueError(f"subtype parity row mismatch at {i}")
        code.append(f'static_assert(catalog_subtype_matches({i}, {mask}ULL), "native subtype mismatch at definition {i}");')
    code.append("}\n")
    return "\n".join(code), len(rows)
