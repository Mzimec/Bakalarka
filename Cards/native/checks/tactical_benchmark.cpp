/*!
 * @file tactical_benchmark.cpp
 * @brief Measure search decisions against scripted, rule-verified tactical outcomes.
 *
 * Each checkpoint is independent of the agent's previous choices. Witness lines
 * show why the labelled action matters within the scenario's stated horizon.
 */
#include "priority.hpp"
#include "../ai/cast_scheduler.hpp"
#include "../cli/deck_list.hpp"
#include "../model/encoder.hpp"
#include "../rules/card_rules.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
using cards::detail::CastScheduler;

template<class Enum>
constexpr int code(Enum value) { return static_cast<int>(value); }

constexpr PriorityAction pass{code(ActionKind::pass), no_target, no_target};
constexpr PriorityAction cast(int spell, int target, int second = no_target) {
    return {code(ActionKind::cast), spell, target, 0, second};
}
constexpr PriorityAction attack(int creature, int defender = 1) {
    return {code(ActionKind::attack), creature, first_player_target + defender};
}
constexpr PriorityAction block(int creature, int attacker) { return {code(ActionKind::block), creature, attacker}; }
constexpr PriorityAction skip(int creature) { return {code(ActionKind::skip_combat_card), creature, no_target}; }

void require(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

Position load(const PositionImage& image, std::source_location location = std::source_location::current()) {
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    if (!position) throw std::runtime_error("invalid tactical position at " + std::to_string(location.line()));
    return position;
}

auto snapshot(const Position& position) {
    auto image = std::make_unique<PositionImage>();
    cards_priority_image(position.get(), image.get());
    return image;
}

void play(const Position& position, PriorityAction move, CastScheduler* scheduler = nullptr) {
    const auto before = scheduler ? snapshot(position) : nullptr;
    if (!cards_priority_apply(position.get(), move)) {
        const auto image = snapshot(position);
        throw std::runtime_error("illegal action in tactical witness (kind=" + std::to_string(move.kind)
            + ", card=" + std::to_string(move.card) + ", target=" + std::to_string(move.target)
            + ", phase=" + std::to_string(image->phase) + ", decision=" + std::to_string(image->decision)
            + ", actor=" + std::to_string(cards_priority_actor(position.get())) + ")");
    }
    if (scheduler) scheduler->observe(move, *before, *snapshot(position));
}

template<class Stop>
void pass_until(const Position& position, Stop stop, CastScheduler* scheduler = nullptr) {
    auto image = std::make_unique<PositionImage>();
    for (int step = 0; step < 32; ++step) {
        cards_priority_image(position.get(), image.get());
        if (stop(*image)) return;
        require(!image->closed && image->decision == code(Decision::priority),
                "tactical witness reached an unexpected decision");
        play(position, pass, scheduler);
    }
    throw std::runtime_error("tactical witness exceeded its pass limit");
}

void settle_stack(const Position& position) {
    pass_until(position, [](const PositionImage& image) { return !image.stack_size; });
}

void declare_attack(const Position& position, int creature, int defender = 1, CastScheduler* scheduler = nullptr) {
    pass_until(position, [](const PositionImage& image) { return image.decision == code(Decision::attackers); }, scheduler);
    play(position, attack(creature, defender), scheduler);
}

void finish_combat(const Position& position, CastScheduler* scheduler = nullptr) {
    pass_until(position, [](const PositionImage& image) {
        return image.closed || image.phase == code(Phase::postcombat_main);
    }, scheduler);
}

void await_blocks(const Position& position, CastScheduler* scheduler = nullptr) {
    pass_until(position, [](const PositionImage& image) { return image.decision == code(Decision::blockers); }, scheduler);
}

void await_damage_window(const Position& position, CastScheduler* scheduler = nullptr) {
    pass_until(position, [](const PositionImage& image) {
        return image.phase == code(Phase::declare_blockers) && image.decision == code(Decision::priority);
    }, scheduler);
}

struct Board {
    PositionImage image{};

    explicit Board(int opponent_life) {
        image.life[0] = 20;
        image.life[1] = opponent_life;
        image.phase = code(Phase::precombat_main);
        image.main_phase = 1;
        image.turn = 7;
        image.library_top[0] = image.library_top[1] = no_target;
        for (int player = 0; player < 2; ++player) {
            for (int i = 0; i < 6; ++i) add(CardKind::mountain, player, Zone::library);
        }
    }

    int add(CardKind kind, int owner, Zone zone) {
        const int slot = image.card_count++;
        auto& row = image.cards[slot];
        row = {code(kind), owner, code(zone), 0, int(zone != Zone::library), 0, no_target, no_target};
        if (zone == Zone::library) {
            row.next_in_library = image.library_top[owner];
            image.library_top[owner] = slot;
        }
        return slot;
    }
};

struct Checkpoint {
    std::string_view name;
    std::unique_ptr<PositionImage> image;
    PriorityAction expected;
    SearchKnowledge knowledge{};
};
using Suite = std::vector<Checkpoint>;

// Keep the verified fixture setup and its search evidence in one native ABI archive.
void export_fixtures(const Suite& suite, const std::filesystem::path& output) {
    require(!std::filesystem::exists(output), "fixture archive already exists");
    std::ofstream stream(output, std::ios::binary);
    const auto write = [&stream](const auto& value) {
        stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    stream.write("CARDFIX1", 8);
    for (const auto width : {sizeof(PositionImage), sizeof(SearchKnowledge), sizeof(PriorityAction), suite.size()}) {
        write(static_cast<std::uint32_t>(width));
    }
    for (const auto& point : suite) {
        write(static_cast<std::uint32_t>(point.name.size()));
        stream.write(point.name.data(), static_cast<std::streamsize>(point.name.size()));
        write(*point.image);
        write(point.knowledge);
        write(point.expected);
    }
    stream.close();
    require(bool(stream), "could not write fixture archive");
}

void record(Suite& suite, std::string_view name, const Position& position, PriorityAction expected,
            SearchKnowledge knowledge = {}) {
    const auto count = cards_priority_actions(position.get(), nullptr, 0);
    std::vector<PriorityAction> legal(count);
    cards_priority_actions(position.get(), legal.data(), legal.size());
    require(legal.size() > 1 && std::ranges::find(legal, expected) != legal.end(), name);
    suite.push_back({name, snapshot(position), expected, knowledge});
}

SearchKnowledge revealed_in_hand(int slot) {
    SearchKnowledge knowledge{};
    knowledge.public_hand[slot / 32] = std::uint32_t{1} << (slot % 32);
    return knowledge;
}

void removal(Suite& suite, bool wide = false, bool bounded = false) {
    Board board(4);
    if (bounded) {
        for (int i = 0; i < 10; ++i) {
            board.image.cards[board.add(CardKind::sworn_guardian, 0, Zone::battlefield)].tapped = 1;
            board.add(CardKind::sworn_guardian, 1, Zone::battlefield);
        }
    }
    const int attacker = board.add(CardKind::serra_angel, 0, Zone::battlefield);
    const int spider = board.add(CardKind::sentinel_spider, 1, Zone::battlefield);
    const int rats = board.add(CardKind::typhoid_rats, 1, Zone::battlefield);
    const int bite = board.add(CardKind::rabid_bite, 0, Zone::hand);
    if (wide) {
        for (const auto kind : {CardKind::sworn_guardian, CardKind::nest_robber, CardKind::fencing_ace}) {
            const int slot = board.add(kind, 0, Zone::battlefield);
            board.image.cards[slot].tapped = 1;
        }
        board.add(CardKind::sworn_guardian, 1, Zone::battlefield);
        board.add(CardKind::baloth_packhunter, 1, Zone::battlefield);
    }
    board.image.mana[code(Color::green)][0] = 2;
    auto good = load(board.image);
    const auto name = bounded ? "removal/bounded-target-menu"
        : wide ? "removal/wide-target-menu" : "removal/blocker-enables-lethal";
    record(suite, name, good, cast(bite, attacker, spider));
    play(good, cast(bite, attacker, spider));
    settle_stack(good);
    declare_attack(good, attacker);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2, "removal witness must win in combat");

    auto wrong = load(board.image);
    play(wrong, cast(bite, attacker, rats));
    settle_stack(wrong);
    declare_attack(wrong, attacker);
    await_blocks(wrong);
    play(wrong, block(spider, attacker));
    finish_combat(wrong);
    require(snapshot(wrong)->life[1] == 4, "removing the other target must leave a legal defense");
}

void pump_before_removal(Suite& suite) {
    Board board(3);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int blocker = board.add(CardKind::baloth_packhunter, 1, Zone::battlefield);
    const int strength = board.add(CardKind::stony_strength, 0, Zone::hand);
    const int bite = board.add(CardKind::rabid_bite, 0, Zone::hand);
    board.image.mana[code(Color::green)][0] = 3;
    auto good = load(board.image);
    play(good, cast(bite, attacker, blocker));
    record(suite, "sequence/pump-before-bite-resolves", good, cast(strength, attacker));
    auto wrong = load(*snapshot(good));
    play(good, cast(strength, attacker));
    settle_stack(good);
    declare_attack(good, attacker);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2, "pump then removal must win in combat");

    settle_stack(wrong);
    play(wrong, cast(strength, attacker));
    settle_stack(wrong);
    declare_attack(wrong, attacker);
    await_blocks(wrong);
    play(wrong, block(blocker, attacker));
    finish_combat(wrong);
    require(snapshot(wrong)->life[1] == 3, "the reversed order must leave a blocker");
}

void battledriver_sequence(Suite& suite) {
    Board board(4);
    const int driver = board.add(CardKind::ogre_battledriver, 0, Zone::hand);
    const int recruit = board.add(CardKind::nest_robber, 0, Zone::hand);
    board.image.mana[code(Color::red)][0] = 6;
    auto good = load(board.image);
    record(suite, "sequence/ogre-before-recruit", good, cast(driver, no_target));
    play(good, cast(driver, no_target));
    settle_stack(good);
    record(suite, "sequence/recruit-after-ogre", good, cast(recruit, no_target));
    play(good, cast(recruit, no_target));
    settle_stack(good);
    declare_attack(good, recruit);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2, "Ogre followed by the recruit must be lethal");

    auto reversed = load(board.image);
    play(reversed, cast(recruit, no_target));
    settle_stack(reversed);
    play(reversed, cast(driver, no_target));
    settle_stack(reversed);
    declare_attack(reversed, recruit);
    finish_combat(reversed);
    require(snapshot(reversed)->life[1] == 2, "the reversed order must miss the Ogre's bonus");
}

void attacking_with_trick(Suite& suite) {
    Board board(4);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int blocker = board.add(CardKind::sworn_guardian, 1, Zone::battlefield);
    const int trick = board.add(CardKind::tactical_advantage, 0, Zone::hand);
    board.add(CardKind::plains, 0, Zone::battlefield);
    auto position = load(board.image);
    pass_until(position, [](const PositionImage& image) { return image.decision == code(Decision::attackers); });
    record(suite, "combat/attack-with-trick", position, attack(attacker));
    play(position, attack(attacker));
    await_blocks(position);
    auto unblocked = load(*snapshot(position));
    play(unblocked, skip(blocker));
    finish_combat(unblocked);
    const auto unblocked_result = snapshot(unblocked);
    require(unblocked_result->life[1] == 2 && unblocked_result->cards[trick].zone == code(Zone::hand),
            "an unblocked attack must deal damage and preserve Tactical Advantage");

    play(position, block(blocker, attacker));
    await_damage_window(position);
    record(suite, "combat/pump-after-block", position, cast(trick, attacker));
    auto no_trick = load(*snapshot(position));
    finish_combat(no_trick);
    require(snapshot(no_trick)->cards[attacker].zone == code(Zone::graveyard), "unassisted attacker must die");
    play(position, cast(trick, attacker));
    settle_stack(position);
    finish_combat(position);
    const auto result = snapshot(position);
    require(result->cards[attacker].zone == code(Zone::battlefield)
            && result->cards[blocker].zone == code(Zone::graveyard), "the pump must turn combat into a favorable trade");
}

void hold_protection(Suite& suite) {
    Board board(2);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int glint = board.add(CardKind::glint, 0, Zone::hand);
    const int shock = board.add(CardKind::shock, 1, Zone::hand);
    board.add(CardKind::island, 0, Zone::battlefield);
    board.add(CardKind::island, 0, Zone::battlefield);
    board.add(CardKind::mountain, 1, Zone::battlefield);
    auto good = load(board.image);
    declare_attack(good, attacker);
    await_damage_window(good);
    const auto root = snapshot(good);
    record(suite, "bluff/hold-glint-revealed-shock", good, pass, revealed_in_hand(shock));
    record(suite, "bluff/hold-glint-hidden-shock", good, pass);
    auto swapped = snapshot(good);
    std::swap(swapped->cards[shock].kind, swapped->cards[swapped->library_top[1]].kind);
    auto hidden_in_library = load(*swapped);
    record(suite, "bluff/hold-glint-hidden-land", hidden_in_library, pass);
    finish_combat(hidden_in_library);
    const auto unneeded_glint = snapshot(hidden_in_library);
    require(unneeded_glint->lost_players == 2 && unneeded_glint->cards[glint].zone == code(Zone::hand),
            "holding Glint must preserve the card on a winning line without Shock");

    play(good, pass);
    play(good, cast(shock, attacker));
    pass_until(good, [](const PositionImage& image) { return image.priority == 0; });
    record(suite, "bluff/protect-in-response", good, cast(glint, attacker));
    play(good, cast(glint, attacker));
    settle_stack(good);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2, "holding protection must beat Shock and win in combat");

    auto early = load(*root);
    play(early, cast(glint, attacker));
    pass_until(early, [](const PositionImage& image) { return image.priority == 1; });
    play(early, cast(shock, attacker));
    settle_stack(early);
    finish_combat(early);
    require(snapshot(early)->life[1] == 2 && snapshot(early)->cards[attacker].zone == code(Zone::graveyard),
            "proactive Glint must let Shock win the stack exchange");
}

void hold_counter_mana(Suite& suite) {
    Board board(20);
    board.image.life[0] = 2;
    const int counter = board.add(CardKind::counterspell, 0, Zone::hand);
    const int wall = board.add(CardKind::wall_of_runes, 0, Zone::hand);
    const int shock = board.add(CardKind::shock, 1, Zone::hand);
    board.add(CardKind::island, 0, Zone::battlefield);
    board.add(CardKind::island, 0, Zone::battlefield);
    board.add(CardKind::mountain, 1, Zone::battlefield);
    auto good = load(board.image);
    record(suite, "mana/leave-counterspell-open", good, pass, revealed_in_hand(shock));
    play(good, pass);
    play(good, cast(shock, first_player_target));
    pass_until(good, [](const PositionImage& image) { return image.priority == 0; });
    record(suite, "mana/counter-lethal-shock", good, cast(counter, shock));
    play(good, cast(counter, shock));
    settle_stack(good);
    require(snapshot(good)->life[0] == 2 && snapshot(good)->cards[shock].zone == code(Zone::graveyard),
            "keeping both Islands available must beat lethal Shock");

    auto tapped_out = load(board.image);
    play(tapped_out, cast(wall, no_target));
    pass_until(tapped_out, [](const PositionImage& image) { return image.priority == 1; });
    play(tapped_out, cast(shock, first_player_target));
    pass_until(tapped_out, [](const PositionImage& image) { return image.lost_players != 0; });
    require(snapshot(tapped_out)->lost_players == 1, "tapping out must let Shock win");
}

void verify_deferred_with_tapped_attacker(Suite& suite, std::string_view name, Board& board, int attacker,
                                          PriorityAction move) {
    board.image.cards[attacker].tapped = 1;
    auto later = load(board.image);
    record(suite, name, later, pass);
    finish_combat(later);
    play(later, move);
    settle_stack(later);

    auto earlier = load(board.image);
    play(earlier, move);
    settle_stack(earlier);
    finish_combat(earlier);
    require(cards_priority_hash(earlier.get()) == cards_priority_hash(later.get()),
            "with the attacker tapped, both timings must reach the same second main phase");
}

void raid_before_combat(Suite& suite) {
    Board board(3);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int raid = board.add(CardKind::raid_bombardment, 0, Zone::hand);
    for (int i = 0; i < 3; ++i) board.add(CardKind::mountain, 0, Zone::battlefield);

    auto early = load(board.image);
    record(suite, "phases/raid-before-combat", early, cast(raid, no_target));
    play(early, cast(raid, no_target));
    settle_stack(early);
    declare_attack(early, attacker);
    finish_combat(early);
    require(snapshot(early)->lost_players == 2, "Raid upon declaration must make this attack lethal");

    auto late = load(board.image);
    declare_attack(late, attacker);
    finish_combat(late);
    play(late, cast(raid, no_target));
    settle_stack(late);
    require(snapshot(late)->life[1] == 1, "Raid played in the second main phase must miss this attack");
    verify_deferred_with_tapped_attacker(suite, "phases/raid-can-wait-tapped-attacker", board, attacker,
                                        cast(raid, no_target));
}

void guardian_before_combat(Suite& suite) {
    Board board(4);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int rats = board.add(CardKind::typhoid_rats, 1, Zone::battlefield);
    const int guardian = board.add(CardKind::angelic_guardian, 0, Zone::hand);
    for (int i = 0; i < 6; ++i) board.add(CardKind::plains, 0, Zone::battlefield);

    const auto attack_into_rats = [&](const Position& position) {
        declare_attack(position, attacker);
        await_blocks(position);
        play(position, block(rats, attacker));
        finish_combat(position);
    };
    auto early = load(board.image);
    record(suite, "phases/guardian-before-combat", early, cast(guardian, no_target));
    play(early, cast(guardian, no_target));
    settle_stack(early);
    attack_into_rats(early);
    const auto protected_attack = snapshot(early);
    require(protected_attack->cards[attacker].zone == code(Zone::battlefield)
                && protected_attack->cards[rats].zone == code(Zone::graveyard),
            "Guardian's attack trigger must protect the attacker from the Rats");

    auto late = load(board.image);
    attack_into_rats(late);
    play(late, cast(guardian, no_target));
    settle_stack(late);
    require(snapshot(late)->cards[attacker].zone == code(Zone::graveyard),
            "Guardian played after combat must miss the protection window");
    verify_deferred_with_tapped_attacker(suite, "phases/guardian-can-wait-tapped-attacker", board, attacker,
                                        cast(guardian, no_target));
}

void pump_after_attack_trigger(Suite& suite) {
    Board board(4);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    board.add(CardKind::raid_bombardment, 0, Zone::battlefield);
    const int strength = board.add(CardKind::stony_strength, 0, Zone::hand);
    board.add(CardKind::forest, 0, Zone::battlefield);

    auto late = load(board.image);
    record(suite, "phases/hold-pump-for-raid-trigger", late, pass);
    declare_attack(late, attacker);
    await_damage_window(late);
    require(snapshot(late)->life[1] == 3, "the attack trigger must deal damage before the pump");
    record(suite, "phases/pump-after-raid-trigger", late, cast(strength, attacker));
    play(late, cast(strength, attacker));
    settle_stack(late);
    finish_combat(late);
    require(snapshot(late)->lost_players == 2, "pumping after the attack trigger must be lethal");

    auto early = load(board.image);
    play(early, cast(strength, attacker));
    settle_stack(early);
    declare_attack(early, attacker);
    finish_combat(early);
    require(snapshot(early)->life[1] == 1, "pumping before declaration must suppress the Raid trigger");
}

void creature_after_combat(Suite& suite) {
    Board board(4);
    const int attacker = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int blocker = board.add(CardKind::sworn_guardian, 1, Zone::battlefield);
    const int creature = board.add(CardKind::charmed_stray, 0, Zone::hand);
    const int trick = board.add(CardKind::tactical_advantage, 0, Zone::hand);
    board.add(CardKind::plains, 0, Zone::battlefield);

    auto held = load(board.image);
    record(suite, "phases/hold-creature-to-represent-trick", held, pass);
    declare_attack(held, attacker);
    await_blocks(held);
    auto blocked = load(*snapshot(held));
    play(held, skip(blocker));
    finish_combat(held);
    record(suite, "phases/deploy-creature-after-unblocked-attack", held, cast(creature, no_target));
    play(held, cast(creature, no_target));
    settle_stack(held);
    const auto unblocked = snapshot(held);
    require(unblocked->life[1] == 2 && unblocked->cards[creature].zone == code(Zone::battlefield)
                && unblocked->cards[trick].zone == code(Zone::hand),
            "an unblocked attack must leave mana to deploy the creature after combat");

    play(blocked, block(blocker, attacker));
    await_damage_window(blocked);
    record(suite, "phases/spend-held-mana-on-trick-when-blocked", blocked, cast(trick, attacker));
    play(blocked, cast(trick, attacker));
    settle_stack(blocked);
    finish_combat(blocked);
    const auto saved = snapshot(blocked);
    require(saved->cards[attacker].zone == code(Zone::battlefield)
                && saved->cards[blocker].zone == code(Zone::graveyard) && saved->cards[creature].zone == code(Zone::hand),
            "mana held for the trick must let the attacker survive the block");

    auto early = load(board.image);
    play(early, cast(creature, no_target));
    settle_stack(early);
    declare_attack(early, attacker);
    await_blocks(early);
    play(early, block(blocker, attacker));
    finish_combat(early);
    require(snapshot(early)->cards[attacker].zone == code(Zone::graveyard),
            "deploying the creature early must leave the attacker vulnerable");
}

void removal_for_next_turn(Suite& suite) {
    Board board(20);
    board.image.life[0] = 4;
    board.image.phase = code(Phase::postcombat_main);
    const int skeleton = board.add(CardKind::sanitarium_skeleton, 0, Zone::hand);
    const int murder = board.add(CardKind::murder, 0, Zone::hand);
    const int dragon = board.add(CardKind::volcanic_dragon, 1, Zone::hand);
    for (int i = 0; i < 3; ++i) board.add(CardKind::swamp, 0, Zone::battlefield);
    for (int i = 0; i < 6; ++i) board.add(CardKind::mountain, 1, Zone::battlefield);
    const auto deploy_dragon = [&](const Position& position) {
        pass_until(position, [](const PositionImage& image) {
            return image.active == 1 && image.phase == code(Phase::precombat_main);
        });
        play(position, cast(dragon, no_target));
        settle_stack(position);
    };

    auto held = load(board.image);
    record(suite, "next-turn/keep-murder-open-for-haste", held, pass, revealed_in_hand(dragon));
    deploy_dragon(held);
    pass_until(held, [](const PositionImage& image) { return image.priority == 0; });
    record(suite, "next-turn/remove-dragon-before-attack", held, cast(murder, dragon));
    play(held, cast(murder, dragon));
    settle_stack(held);
    finish_combat(held);
    require(snapshot(held)->life[0] == 4 && snapshot(held)->cards[dragon].zone == code(Zone::graveyard),
            "saving removal must survive the opponent's next combat");

    auto tapped_out = load(board.image);
    play(tapped_out, cast(skeleton, no_target));
    settle_stack(tapped_out);
    deploy_dragon(tapped_out);
    declare_attack(tapped_out, dragon, 0);
    finish_combat(tapped_out);
    require(snapshot(tapped_out)->lost_players == 1,
            "deploying the expendable creature must leave the next turn's haste attack lethal");
}

void trick_to_open_next_attack(Suite& suite) {
    Board board(2);
    board.image.life[0] = 3;
    const int attacker = board.add(CardKind::moorland_inquisitor, 0, Zone::battlefield);
    const int drake = board.add(CardKind::windstorm_drake, 1, Zone::battlefield);
    const int creature = board.add(CardKind::charmed_stray, 0, Zone::hand);
    const int trick = board.add(CardKind::tactical_advantage, 0, Zone::hand);
    board.add(CardKind::plains, 0, Zone::battlefield);

    auto held = load(board.image);
    record(suite, "next-turn/hold-trick-to-clear-flying-threat", held, pass);
    declare_attack(held, attacker);
    await_blocks(held);
    auto no_block = load(*snapshot(held));
    play(no_block, skip(drake));
    finish_combat(no_block);
    require(snapshot(no_block)->lost_players == 2, "the Drake must block to avoid lethal");

    play(held, block(drake, attacker));
    await_damage_window(held);
    record(suite, "next-turn/kill-drake-with-trick", held, cast(trick, attacker));
    play(held, cast(trick, attacker));
    settle_stack(held);
    finish_combat(held);
    pass_until(held, [](const PositionImage& image) {
        return image.active == 0 && image.phase == code(Phase::precombat_main);
    });
    declare_attack(held, attacker);
    finish_combat(held);
    require(snapshot(held)->lost_players == 2, "saving the trick must win on the next friendly attack");

    for (const bool attack_anyway : {false, true}) {
        auto early = load(board.image);
        play(early, cast(creature, no_target));
        settle_stack(early);
        pass_until(early, [](const PositionImage& image) { return image.decision == code(Decision::attackers); });
        if (attack_anyway) {
            play(early, attack(attacker));
            await_blocks(early);
            play(early, block(drake, attacker));
        } else {
            play(early, skip(attacker));
        }
        finish_combat(early);
        pass_until(early, [](const PositionImage& image) {
            return image.active == 1 && image.phase == code(Phase::precombat_main);
        });
        declare_attack(early, drake, 0);
        finish_combat(early);
        require(snapshot(early)->lost_players == 1,
                "spending the mana early must leave the Drake's next attack lethal");
    }
}

void instant_at_opponent_end_step(Suite& suite) {
    Board board(20);
    board.image.phase = code(Phase::postcombat_main);
    board.image.active = board.image.priority = 1;
    const int angel = board.add(CardKind::serra_angel, 0, Zone::battlefield);
    const int spider = board.add(CardKind::sentinel_spider, 1, Zone::battlefield);
    const int opt = board.add(CardKind::opt, 0, Zone::hand);
    board.add(CardKind::counterspell, 0, Zone::hand);
    const int bite = board.add(CardKind::rabid_bite, 1, Zone::hand);
    for (int i = 0; i < 2; ++i) {
        board.add(CardKind::island, 0, Zone::battlefield);
        board.add(CardKind::forest, 1, Zone::battlefield);
    }

    const auto cast_opt = [&](const Position& position) {
        const auto top = snapshot(position)->library_top[0];
        play(position, cast(opt, no_target));
        pass_until(position, [](const PositionImage& image) { return image.decision == code(Decision::scry); });
        play(position, {code(ActionKind::scry_keep), top, no_target});
        require(snapshot(position)->cards[top].zone == code(Zone::hand), "Opt must draw in the timing witness");
    };

    auto later = load(board.image);
    play(later, pass);
    record(suite, "end-step/hold-opt-known-bite", later, pass, revealed_in_hand(bite));
    record(suite, "end-step/hold-opt-hidden-bite", later, pass);
    play(later, pass);
    play(later, pass);
    require(snapshot(later)->phase == code(Phase::end_step) && cards_priority_actor(later.get()) == 0,
            "the nonactive player must receive priority at the opponent's end step");
    record(suite, "end-step/cast-opt-after-sorcery-window", later, cast(opt, no_target), revealed_in_hand(bite));
    cast_opt(later);
    pass_until(later, [](const PositionImage& image) { return image.priority == 1; });
    const auto count = cards_priority_actions(later.get(), nullptr, 0);
    std::vector<PriorityAction> legal(count);
    cards_priority_actions(later.get(), legal.data(), legal.size());
    require(std::ranges::find(legal, cast(bite, spider, angel)) == legal.end()
                && snapshot(later)->cards[angel].zone == code(Zone::battlefield),
            "end-step Opt must leave no Rabid Bite window that turn");

    auto earlier = load(board.image);
    play(earlier, pass);
    cast_opt(earlier);
    pass_until(earlier, [](const PositionImage& image) { return image.priority == 1; });
    play(earlier, cast(bite, spider, angel));
    settle_stack(earlier);
    require(snapshot(earlier)->cards[angel].zone == code(Zone::graveyard),
            "Opt in the opponent's main phase must leave too little mana to counter Rabid Bite");
}

// Kill the blocker while it can still be prevented from blocking. Once the
// Baloth is blocked, killing the Rats saves it but cannot make it hit the player.
void removal_before_blocks(Suite& suite) {
    Board board(4);
    const int attacker = board.add(CardKind::rumbling_baloth, 0, Zone::battlefield);
    const int rats = board.add(CardKind::typhoid_rats, 1, Zone::battlefield);
    const int shock = board.add(CardKind::shock, 0, Zone::hand);
    board.add(CardKind::mountain, 0, Zone::battlefield);
    auto early = load(board.image);
    declare_attack(early, attacker);
    const auto removal = cast(shock, rats);
    record(suite, "combat/remove-blocker-before-declaration", early, removal);
    auto late = load(*snapshot(early));

    play(early, removal);
    settle_stack(early);
    finish_combat(early);
    require(snapshot(early)->lost_players == 2, "removal before blockers must clear lethal combat damage");

    await_blocks(late);
    play(late, block(rats, attacker));
    await_damage_window(late);
    play(late, removal);
    settle_stack(late);
    finish_combat(late);
    const auto result = snapshot(late);
    require(result->life[1] == 4 && result->cards[attacker].zone == code(Zone::battlefield),
            "a blocked creature without trample must deal no player damage when its blocker disappears");
}

// Both spells are legal Counterspell targets. Losing the creature is acceptable
// because only the second Shock threatens to end the game this turn.
void counter_the_lethal_spell(Suite& suite, std::string_view name = "stack/counter-lethal-instead-of-bait",
                              bool lethal_first = false, bool reverse_slots = false, bool player_bait = false) {
    Board board(20);
    board.image.life[0] = 2;
    board.image.active = board.image.priority = 1;
    const int creature = board.add(CardKind::nest_robber, 0, Zone::battlefield);
    const int counter = board.add(CardKind::counterspell, 0, Zone::hand);
    const int first = board.add(CardKind::shock, 1, Zone::hand);
    const int second = board.add(CardKind::shock, 1, Zone::hand);
    const int bait = reverse_slots ? second : first;
    const int lethal = reverse_slots ? first : second;
    board.image.mana[code(Color::blue)][0] = 2;
    board.image.mana[code(Color::red)][1] = 2;
    auto good = load(board.image);
    const auto bait_cast = cast(bait, player_bait ? first_player_target + 1 : creature);
    const auto lethal_cast = cast(lethal, first_player_target);
    play(good, lethal_first ? lethal_cast : bait_cast);
    play(good, lethal_first ? bait_cast : lethal_cast);
    play(good, pass);
    record(suite, name, good, cast(counter, lethal));
    auto wrong = load(*snapshot(good));

    play(good, cast(counter, lethal));
    settle_stack(good);
    const auto saved = snapshot(good);
    require(saved->life[0] == 2 && (player_bait ? saved->life[1] == 18 : saved->cards[creature].zone == code(Zone::graveyard)),
            "countering the lethal Shock must save the player and leave the other Shock to resolve");

    play(wrong, cast(counter, bait));
    pass_until(wrong, [](const PositionImage& image) { return image.lost_players != 0; });
    require(snapshot(wrong)->lost_players == 1, "countering the bait must leave lethal damage on the stack");
}

// Unsummon can reuse an allied entry trigger. We start in M2 so bouncing an
// opposing blocker cannot also let the Archer attack for lethal this turn.
void replay_entry_damage(Suite& suite) {
    Board board(1);
    board.image.phase = code(Phase::postcombat_main);
    const int archer = board.add(CardKind::skeleton_archer, 0, Zone::battlefield);
    const int rats = board.add(CardKind::typhoid_rats, 1, Zone::battlefield);
    const int bounce = board.add(CardKind::unsummon, 0, Zone::hand);
    board.image.mana[code(Color::blue)][0] = 1;
    board.image.mana[code(Color::black)][0] = 4;
    auto good = load(board.image);
    record(suite, "sequence/bounce-own-archer-for-lethal", good, cast(bounce, archer));
    play(good, cast(bounce, archer));
    settle_stack(good);
    play(good, cast(archer, no_target));
    pass_until(good, [](const PositionImage& image) { return image.decision == code(Decision::trigger_target); });

    const PriorityAction face{code(ActionKind::target_trigger), archer, first_player_target + 1};
    record(suite, "trigger/archer-damage-to-player", good, face);
    auto removal = load(*snapshot(good));
    play(good, face);
    settle_stack(good);
    require(snapshot(good)->lost_players == 2, "replaying the Archer must deal the last point of damage");

    play(removal, {code(ActionKind::target_trigger), archer, rats});
    settle_stack(removal);
    const auto result = snapshot(removal);
    require(result->life[1] == 1 && result->cards[rats].zone == code(Zone::graveyard),
            "using the trigger for removal must miss lethal");

    auto wrong_bounce = load(board.image);
    play(wrong_bounce, cast(bounce, rats));
    settle_stack(wrong_bounce);
    const auto bounced = snapshot(wrong_bounce);
    require(bounced->life[1] == 1 && bounced->cards[archer].zone == code(Zone::battlefield)
                && bounced->cards[rats].zone == code(Zone::hand),
            "bouncing the opposing creature must leave the Archer without a new entry trigger");
}

// Supreme Verdict clears both sides. Resolve it first so the hasty attacker
// survives the sweeper and can use the opening immediately.
void sweep_before_haste(Suite& suite) {
    Board board(2);
    board.add(CardKind::typhoid_rats, 1, Zone::battlefield);
    board.add(CardKind::sworn_guardian, 1, Zone::battlefield);
    const int verdict = board.add(CardKind::supreme_verdict, 0, Zone::hand);
    const int robber = board.add(CardKind::nest_robber, 0, Zone::hand);
    // Both orders must be payable even if the generic part uses white mana first.
    board.image.mana[code(Color::white)][0] = 3;
    board.image.mana[code(Color::blue)][0] = 1;
    board.image.mana[code(Color::red)][0] = 3;
    auto good = load(board.image);
    record(suite, "sequence/sweep-before-hasty-attacker", good, cast(verdict, no_target));
    play(good, cast(verdict, no_target));
    settle_stack(good);
    play(good, cast(robber, no_target));
    settle_stack(good);
    declare_attack(good, robber);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2, "sweeping first must leave the hasty attacker free to win");

    auto reversed = load(board.image);
    play(reversed, cast(robber, no_target));
    settle_stack(reversed);
    play(reversed, cast(verdict, no_target));
    settle_stack(reversed);
    const auto result = snapshot(reversed);
    require(result->life[1] == 2 && result->cards[robber].zone == code(Zone::graveyard),
            "playing the attacker first must let the sweeper destroy it");
}

// Ignore the larger attacker. A double striker kills the small
// lifelinker before it deals damage, keeping the return attack exactly lethal.
void block_lifelink_for_return_lethal(Suite& suite) {
    Board board(3);
    board.image.active = board.image.priority = 1;
    board.image.life[0] = 3;
    const int flyer = board.add(CardKind::windstorm_drake, 0, Zone::battlefield);
    board.image.cards[flyer].tapped = 1;
    const int blocker = board.add(CardKind::fencing_ace, 0, Zone::battlefield);
    const int robber = board.add(CardKind::nest_robber, 1, Zone::battlefield);
    const int stray = board.add(CardKind::charmed_stray, 1, Zone::battlefield);
    auto good = load(board.image);
    declare_attack(good, robber, 0);
    play(good, attack(stray, 0));
    await_blocks(good);
    record(suite, "combat/block-lifelink-for-return-lethal", good, block(blocker, stray));
    auto wrong = load(*snapshot(good));
    const auto return_attack = [&](const Position& position) {
        finish_combat(position);
        pass_until(position, [](const PositionImage& image) {
            return image.active == 0 && image.phase == code(Phase::precombat_main);
        });
        declare_attack(position, flyer);
        if (snapshot(position)->decision == code(Decision::attackers)) play(position, skip(blocker));
        finish_combat(position);
    };

    play(good, block(blocker, stray));
    return_attack(good);
    require(snapshot(good)->lost_players == 2 && snapshot(good)->life[0] == 1,
            "preventing the lifelink damage must keep the return attack lethal");

    play(wrong, block(blocker, robber));
    return_attack(wrong);
    require(snapshot(wrong)->life[1] == 1 && snapshot(wrong)->life[0] == 2,
            "blocking the larger attacker must let lifelink put the opponent out of reach");
}

// Three attackers share a static bonus from a tapped Goblin Trashmaster.
// Killing one token leaves four damage. Removing the source leaves only three.
void remove_the_goblin_lord(Suite& suite) {
    Board board(20);
    board.image.life[0] = 4;
    board.image.active = board.image.priority = 1;
    const int lord = board.add(CardKind::goblin_trashmaster, 1, Zone::battlefield);
    board.image.cards[lord].tapped = 1;
    const int murder = board.add(CardKind::murder, 0, Zone::hand);
    for (int i = 0; i < 3; ++i) board.add(CardKind::swamp, 0, Zone::battlefield);
    // Tokens follow the physical cards in the exported position image.
    const int first = board.add(CardKind::goblin_token, 1, Zone::battlefield);
    const int second = board.add(CardKind::goblin_token, 1, Zone::battlefield);
    const int third = board.add(CardKind::goblin_token, 1, Zone::battlefield);
    auto good = load(board.image);
    declare_attack(good, first, 0);
    play(good, attack(second, 0));
    play(good, attack(third, 0));
    await_damage_window(good);
    pass_until(good, [](const PositionImage& image) { return image.priority == 0; });
    record(suite, "removal/kill-lord-instead-of-attacker", good, cast(murder, lord));
    auto wrong = load(*snapshot(good));

    play(good, cast(murder, lord));
    settle_stack(good);
    finish_combat(good);
    require(snapshot(good)->life[0] == 1, "removing the static bonus must shrink all attackers");

    play(wrong, cast(murder, first));
    settle_stack(wrong);
    finish_combat(wrong);
    require(snapshot(wrong)->lost_players == 1, "killing one token must leave lethal boosted damage");
}

// The top Plains is visible during scry. All other cards in this test library
// are Shock, so the lethal draw is guaranteed without exposing a hidden order.
void scry_to_find_lethal(Suite& suite) {
    Board board(2);
    for (int i = board.image.library_top[0]; i != no_target; i = board.image.cards[i].next_in_library) {
        board.image.cards[i].kind = code(CardKind::shock);
    }
    const int top = board.add(CardKind::plains, 0, Zone::library);
    const int next = board.image.cards[top].next_in_library;
    const int opt = board.add(CardKind::opt, 0, Zone::hand);
    board.add(CardKind::island, 0, Zone::battlefield);
    board.add(CardKind::mountain, 0, Zone::battlefield);
    board.image.lands_played[0] = 1;
    auto good = load(board.image);
    play(good, cast(opt, no_target));
    pass_until(good, [](const PositionImage& image) { return image.decision == code(Decision::scry); });
    const PriorityAction bottom{code(ActionKind::scry_bottom), top, no_target};
    record(suite, "scry/bottom-land-to-draw-lethal", good, bottom);
    auto keep = load(*snapshot(good));

    play(good, bottom);
    require(snapshot(good)->cards[next].zone == code(Zone::hand), "sending Plains to the bottom must draw Shock");
    play(good, cast(next, first_player_target + 1));
    settle_stack(good);
    require(snapshot(good)->lost_players == 2, "the fresh Shock must be lethal");

    play(keep, {code(ActionKind::scry_keep), top, no_target});
    const auto result = snapshot(keep);
    require(result->life[1] == 2 && result->cards[top].zone == code(Zone::hand),
            "keeping Plains must consume Opt's draw without reaching lethal");
}

// Both payment forms buff the attacker. Paying two life puts us at one while
// the opponent's revealed Shock can still resolve before combat damage.
void pay_mana_to_play_around_shock(Suite& suite) {
    Board board(6);
    board.image.life[0] = 3;
    const int attacker = board.add(CardKind::rumbling_baloth, 0, Zone::battlefield);
    const int growth = board.add(CardKind::mutagenic_growth, 0, Zone::hand);
    const int shock = board.add(CardKind::shock, 1, Zone::hand);
    board.add(CardKind::forest, 0, Zone::battlefield);
    board.add(CardKind::mountain, 1, Zone::battlefield);
    auto good = load(board.image);
    declare_attack(good, attacker);
    await_damage_window(good);
    const auto mana = cast(growth, attacker);
    record(suite, "mana/pay-green-around-lethal-shock", good, mana, revealed_in_hand(shock));
    auto wrong = load(*snapshot(good));
    const auto respond = [&](const Position& position) {
        play(position, pass);
        play(position, cast(shock, first_player_target));
    };

    play(good, mana);
    respond(good);
    settle_stack(good);
    finish_combat(good);
    require(snapshot(good)->lost_players == 2 && snapshot(good)->life[0] == 1,
            "paying green must leave enough life to survive Shock and attack for lethal");

    auto life = mana;
    life.ability = 1; // Alternative payment form defined by Mutagenic Growth.
    play(wrong, life);
    respond(wrong);
    pass_until(wrong, [](const PositionImage& image) { return image.lost_players != 0; });
    require(snapshot(wrong)->lost_players == 1, "paying life must let Shock win before the buff resolves");
}

struct Mode {
    std::string_view name;
    SearchBackend backend;
    SearchSelection selection;
    int random_candidates = no_target;
};
constexpr Mode modes[]{{"uct", SearchBackend::ismcts, SearchSelection::uct},
                       {"heuristic-puct", SearchBackend::ismcts, SearchSelection::heuristic_puct},
                       {"widening-puct", SearchBackend::ismcts_widening, SearchSelection::heuristic_puct},
                       {"delay-tiebreak", SearchBackend::ismcts_delay_tiebreak, SearchSelection::heuristic_puct},
                       {"delay-prior", SearchBackend::ismcts_delay_prior, SearchSelection::heuristic_puct},
                       {"scheduler", SearchBackend::ismcts_scheduled, SearchSelection::heuristic_puct}};

constexpr Mode rollout_modes[]{
    {"final-material", SearchBackend::ismcts_final_material, SearchSelection::neural_puct},
    {"greedy-8", SearchBackend::ismcts_final_greedy_8, SearchSelection::neural_puct},
    {"greedy-32", SearchBackend::ismcts_final_greedy_32, SearchSelection::neural_puct},
    {"terminal-greedy", SearchBackend::ismcts_terminal_greedy, SearchSelection::neural_puct},
    {"terminal-softmax", SearchBackend::ismcts_terminal_softmax, SearchSelection::neural_puct},
    {"terminal-softmax-2", SearchBackend::ismcts_terminal_softmax_twice, SearchSelection::neural_puct},
    {"softmax-8-2", SearchBackend::ismcts_final_softmax_8_twice, SearchSelection::neural_puct},
    {"softmax-32-2", SearchBackend::ismcts_final_softmax_32_twice, SearchSelection::neural_puct},
};

constexpr Mode uniform_rollout{"uct-uniform", SearchBackend::ismcts_terminal_uniform, SearchSelection::uct};

void rollout_kernel_study(int repeats, bool uniform_only = false) {
    constexpr std::array<std::array<const char*, 3>, 3> pairings{{
        {"red/green", "goblins-everywhere.txt", "large-and-in-charge.txt"},
        {"blue/white", "aerial-domination.txt", "keep-the-peace.txt"},
        {"black/white", "cold-blooded-killers.txt", "keep-the-peace.txt"},
    }};
    const std::filesystem::path decks = "Cards/data/decks/arena_anb";
    constexpr std::uint32_t seeds[]{7, 31, 101, 2026};
    std::cout << "matchup,seed,mode,runs,steps,terminal,capped,deck_outs,ms\n" << std::setprecision(9);
    for (const auto& [label, first, second] : pairings) {
        GameConfig game{0, 0, 20, 7, 60, 4};
        cards::load_deck(decks / first, game, 0);
        cards::load_deck(decks / second, game, 1);
        for (const auto seed : seeds) {
            game.seed = seed;
            const Position position(cards_start_game(&game), &cards_priority_destroy);
            require(bool(position), "cannot build rollout kernel fixture");
            const auto key = cards_priority_hash(position.get());
            for (const auto& mode : {rollout_modes[3], rollout_modes[4], rollout_modes[5], uniform_rollout}) {
                if (uniform_only && mode.backend != uniform_rollout.backend) continue;
                if (!uniform_only && mode.backend == uniform_rollout.backend) continue;
                RolloutStatistics work{};
                const auto start = std::chrono::steady_clock::now();
                const auto ok = cards_priority_rollout_kernel(position.get(), mode.backend, seed, repeats, &work);
                const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
                const auto samples = mode.backend == SearchBackend::ismcts_terminal_softmax_twice ? 2 : 1;
                require(ok && work.runs == samples * repeats && work.runs == work.terminal + work.capped
                        && work.steps <= 1000 * work.runs && cards_priority_hash(position.get()) == key,
                        "invalid rollout kernel result");
                std::cout << label << ',' << seed << ',' << mode.name << ',' << work.runs << ',' << work.steps << ','
                          << work.terminal << ',' << work.capped << ',' << work.deck_outs << ',' << elapsed.count() << '\n';
            }
        }
    }
}

void rollout_length_study(const Suite& suite, const PooledModel* model, int iterations, int worlds, int depth) {
    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    std::cout << "checkpoint,seed,mode,iterations,depth,worlds,hit,advances,ms,runs,rollout_steps,terminal,capped,deck_outs\n"
              << std::setprecision(9);
    for (const auto& point : suite) {
        const auto position = load(*point.image);
        const auto key = cards_priority_hash(position.get());
        const auto mark = cards_priority_mark(position.get());
        for (std::size_t repeat = 0; repeat < std::size(seeds); ++repeat) {
            const auto seed = seeds[repeat];
            const SampledSearchConfig settings{seed, worlds, iterations, depth, point.knowledge,
                                               SearchSelection::neural_puct, 8, model};
            int admitted_worlds = 0;
            for (std::size_t offset = 0; offset < std::size(rollout_modes); ++offset) {
                const auto& mode = rollout_modes[(repeat + offset) % std::size(rollout_modes)];
                SampledSearchResult result{};
                RolloutStatistics work{};
                const auto start = std::chrono::steady_clock::now();
                const auto ok = cards_priority_rollout_report(position.get(), &settings, mode.backend, &result, &work);
                const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
                if (!offset) admitted_worlds = result.worlds;
                require(ok && result.worlds == admitted_worlds && result.search.trajectories == iterations
                        && work.terminal + work.capped == work.runs && work.steps <= result.search.advances
                        && cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == mark,
                        point.name);
                std::cout << point.name << ',' << seed << ',' << mode.name << ',' << iterations << ',' << depth << ','
                          << result.worlds << ',' << (result.search.choice == point.expected) << ','
                          << result.search.advances << ',' << elapsed.count() << ',' << work.runs << ',' << work.steps
                          << ',' << work.terminal << ',' << work.capped << ',' << work.deck_outs << '\n';
            }
        }
    }
}

struct Trial {
    SampledSearchResult result{};
    std::vector<RootActionStatistics> rows;
    double milliseconds = 0;
};

Trial search(const Checkpoint& point, const Mode& mode, std::uint32_t seed, int iterations, int worlds, int depth,
             const PooledModel* model = nullptr, bool complete_plans = false) {
    auto position = load(*point.image);
    const auto key = cards_priority_hash(position.get());
    const auto mark = cards_priority_mark(position.get());
    const SampledSearchConfig settings{seed, worlds, iterations, depth, point.knowledge, mode.selection, 8, model};
    Trial trial;
    if (!complete_plans) trial.rows.resize(cards_priority_actions(position.get(), nullptr, 0));
    std::array<PriorityAction, spell_binding_capacity + 1> plan{};
    std::size_t count = 0;
    const auto start = std::chrono::steady_clock::now();
    const auto ok = complete_plans
        ? cards_priority_choose_plan(position.get(), &settings, mode.backend, &trial.result, plan.data(), plan.size(), &count)
        : mode.random_candidates == no_target
            ? cards_priority_search_report(position.get(), &settings, mode.backend,
                                           &trial.result, trial.rows.data(), trial.rows.size(), &count)
            : cards_priority_ranked_search_report(position.get(), &settings, mode.random_candidates,
                                                  &trial.result, trial.rows.data(), trial.rows.size(), &count);
    trial.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    require(ok && count <= (complete_plans ? plan.size() : trial.rows.size())
            && trial.result.search.trajectories == iterations, point.name);
    require(cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == mark,
            "search mutated its tactical checkpoint");
    if (!complete_plans) trial.rows.resize(count);
    return trial;
}

void request_study(const Suite& suite, int iterations, int worlds, int depth, int random_candidates) {
    constexpr auto ranked = SearchBackend::ismcts_uct_ranked_requests;
    std::vector<Mode> variants{
        {"uct-combat-ranked", SearchBackend::ismcts_uct_ranked_combat, SearchSelection::uct},
        {"uct-ranked-requests", ranked, SearchSelection::uct, default_ranked_random_candidates},
    };
    if (random_candidates != default_ranked_random_candidates) {
        variants.push_back({"uct-ranked-requests-custom", ranked, SearchSelection::uct, random_candidates});
    }
    std::cout << "checkpoint,seed,mode,random_candidates,iterations,worlds,depth,hit,expected_visits,first_targets,root_actions,covered,advances,ms\n"
              << std::setprecision(9);
    for (const auto& checkpoint : suite) {
        for (std::uint32_t seed = 1; seed <= 32; ++seed) {
            for (std::size_t offset = 0; offset < std::size(variants); ++offset) {
                const auto& mode = variants[(seed + offset) % std::size(variants)];
                const auto trial = search(checkpoint, mode, seed, iterations, worlds, depth);
                std::array<bool, cards_capacity> first{};
                int expected_visits = 0;
                for (const auto& row : trial.rows) {
                    if (row.action == checkpoint.expected) expected_visits = row.visits;
                    if (row.visits && row.action.kind == checkpoint.expected.kind && row.action.card == checkpoint.expected.card) {
                        first[row.action.target] = true;
                    }
                }
                std::cout << checkpoint.name << ',' << seed << ',' << mode.name << ','
                          << (mode.random_candidates == no_target ? default_ranked_random_candidates : mode.random_candidates)
                          << ',' << iterations << ','
                          << trial.result.worlds << ',' << depth << ',' << (trial.result.search.choice == checkpoint.expected)
                          << ',' << expected_visits << ',' << std::ranges::count(first, true) << ','
                          << trial.result.root_actions << ',' << trial.result.covered_actions << ','
                          << trial.result.search.advances << ',' << trial.milliseconds << '\n';
            }
        }
    }
}

void teacher_budgets(const Suite& suite) {
    // Keep the high-budget comparison fixed across trials that change a single axis.
    constexpr std::array<int, 3> budgets[]{{128, 4, 16}, {512, 4, 16}, {512, 8, 16}, {512, 8, 32}};
    constexpr std::uint32_t seeds[]{7, 31, 101, 2026};
    std::cout << "checkpoint,seed,iterations,worlds,depth,worlds_admitted,hit,reference_hit,reference_expected,"
                 "covered_actions,advances,ms\n" << std::setprecision(9);
    for (const auto& point : suite) {
        for (const auto seed : seeds) {
            const auto reference = search(point, uniform_rollout, seed, 2048, 16, 32);
            for (std::size_t offset = 0; offset < std::size(budgets); ++offset) {
                const auto [iterations, worlds, depth] = budgets[(seed + offset) % std::size(budgets)];
                const auto trial = search(point, uniform_rollout, seed, iterations, worlds, depth);
                std::cout << point.name << ',' << seed << ',' << iterations << ',' << worlds << ',' << depth << ','
                          << trial.result.worlds << ',' << (trial.result.search.choice == point.expected) << ','
                          << (trial.result.search.choice == reference.result.search.choice) << ','
                          << (reference.result.search.choice == point.expected) << ',' << trial.result.covered_actions
                          << ',' << trial.result.search.advances << ',' << trial.milliseconds << '\n';
            }
        }
    }
}

void t1_study(const Suite& suite, const PooledModel* model, int iterations, int worlds, int depth, int reference_budget) {
    constexpr Mode t3{"greedy-32", SearchBackend::ismcts_final_greedy_32, SearchSelection::neural_puct};
    constexpr Mode variants[]{uniform_rollout,
        {"uct-softmax", SearchBackend::ismcts_terminal_softmax, SearchSelection::uct},
        {"uct-greedy-32", SearchBackend::ismcts_final_greedy_32, SearchSelection::uct}, t3};
    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    constexpr int min_reference_visits = 16;
    std::cout << "checkpoint,seed,mode,iterations,worlds,depth,hit,gold_hit,gold_reference_hit,regret,rank_correct,"
                 "rank_pairs,advances,ms\n" << std::setprecision(9);
    for (const auto& point : suite) {
        for (std::size_t repeat = 0; repeat < std::size(seeds); ++repeat) {
            const auto seed = seeds[repeat];
            const auto gold = search(point, t3, seed, reference_budget, worlds, depth, model);
            for (std::size_t offset = 0; offset < std::size(variants); ++offset) {
                const auto& mode = variants[(repeat + offset) % std::size(variants)];
                const auto trial = search(point, mode, seed, iterations, worlds, depth,
                                          mode.selection == SearchSelection::neural_puct ? model : nullptr);
                require(trial.result.worlds == gold.result.worlds && trial.rows.size() == gold.rows.size(), point.name);
                if (mode.selection == SearchSelection::uct) require(!trial.result.neural_priors, "UCT used a neural prior");
                std::vector<std::pair<double, double>> ranks;
                double best = -std::numeric_limits<double>::infinity(), chosen{};
                bool measured = false;
                const auto move = trial.result.search.choice;
                for (std::size_t i = 0; i < trial.rows.size(); ++i) {
                    const auto& observed = trial.rows[i];
                    const auto& reference = gold.rows[i];
                    require(observed.action == reference.action, "gold and candidate root menus differ");
                    if (reference.visits < min_reference_visits) continue;
                    best = std::max(best, reference.mean_value);
                    if (observed.action == move) {
                        measured = true;
                        chosen = reference.mean_value;
                    }
                    if (observed.visits) ranks.emplace_back(reference.mean_value, observed.mean_value);
                }
                double correct = 0;
                std::size_t pairs = 0;
                for (std::size_t i = 0; i < ranks.size(); ++i) {
                    for (std::size_t j = 0; j < i; ++j) {
                        const auto reference = ranks[i].first - ranks[j].first;
                        if (std::abs(reference) <= 1e-9) continue;
                        const auto observed = ranks[i].second - ranks[j].second;
                        correct += std::abs(observed) <= 1e-9 ? 0.5 : (reference > 0) == (observed > 0);
                        ++pairs;
                    }
                }
                std::cout << point.name << ',' << seed << ',' << mode.name << ',' << iterations << ',' << trial.result.worlds
                          << ',' << depth << ',' << (move == point.expected) << ',' << (move == gold.result.search.choice)
                          << ',' << (gold.result.search.choice == point.expected) << ',';
                if (measured) std::cout << best - chosen;
                std::cout << ',' << correct << ',' << pairs << ',' << trial.result.search.advances << ',' << trial.milliseconds << '\n';
            }
        }
    }
}

void leaf_value_study(const Suite& suite, const PooledModel* model, int iterations, int worlds, int depth,
                      int reference_iterations, bool bounded) {
    constexpr Mode legacy_variants[]{
        {"material", SearchBackend::ismcts_neural_prior, SearchSelection::neural_puct},
        {"neural", SearchBackend::ismcts, SearchSelection::neural_puct},
        {"playout", SearchBackend::ismcts_greedy_playout, SearchSelection::neural_puct},
        {"mixed", SearchBackend::ismcts_neural_playout, SearchSelection::neural_puct},
    };
    constexpr Mode bounded_variants[]{
        {"material", SearchBackend::ismcts_bounded_prior, SearchSelection::neural_puct},
        {"neural", SearchBackend::ismcts_final_neural_bounded, SearchSelection::neural_puct},
        {"value-only", SearchBackend::ismcts_bounded_value, SearchSelection::neural_puct},
        {"heuristic", SearchBackend::ismcts_final_neural_bounded, SearchSelection::heuristic_puct},
    };
    const auto variants = bounded ? std::span<const Mode>(bounded_variants) : std::span<const Mode>(legacy_variants);
    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    std::cout << "checkpoint,seed,mode,iterations,depth,worlds,hit,reference_agreement,advances,ms,"
                 "neural_priors,neural_values,value_fallbacks\n" << std::setprecision(9);
    for (const auto& point : suite) {
        for (std::size_t repeat = 0; repeat < std::size(seeds); ++repeat) {
            const auto seed = seeds[repeat];
            const auto reference = search(point, variants[0], seed, reference_iterations, worlds, depth, model, bounded);
            const auto report = [&](std::string_view mode, int budget, const Trial& trial) {
                const auto& result = trial.result;
                require(result.worlds == reference.result.worlds, "leaf variants admitted different world counts");
                std::cout << point.name << ',' << seed << ',' << mode << ',' << budget << ',' << depth << ','
                          << result.worlds << ',' << (result.search.choice == point.expected) << ','
                          << (result.search.choice == reference.result.search.choice) << ',' << result.search.advances
                          << ',' << trial.milliseconds << ',' << result.neural_priors << ',' << result.neural_values
                          << ',' << result.heuristic_values << '\n';
            };
            for (std::size_t offset = 0; offset < std::size(variants); ++offset) {
                const auto& variant = variants[(repeat + offset) % std::size(variants)];
                const auto* weights = variant.name == "heuristic" ? nullptr : model;
                report(variant.name, iterations, search(point, variant, seed, iterations, worlds, depth, weights, bounded));
            }
            report("reference", reference_iterations, reference);
        }
    }
}

bool same_root_statistics(const Trial& a, const Trial& b) {
    return std::ranges::equal(a.rows, b.rows, [](const RootActionStatistics& x, const RootActionStatistics& y) {
        return x.action == y.action && x.visits == y.visits && x.mean_value == y.mean_value;
    });
}

const Checkpoint& find_checkpoint(const Suite& suite, std::string_view name) {
    const auto point = std::ranges::find(suite, name, &Checkpoint::name);
    require(point != suite.end(), name);
    return *point;
}

std::string_view trace_card_name(const PositionImage& image, int slot) {
    if (slot < 0 || slot >= image.card_count) return {};
    const auto kind = image.cards[slot].kind;
    return kind > 0 && static_cast<std::size_t>(kind) <= cards::names.size() ? cards::names[kind - 1]
                                                                           : std::string_view{};
}

void trace_murder(const Suite& suite, const PooledModel* model, std::uint32_t seed, int iterations, int worlds, int depth) {
    const auto& point = find_checkpoint(suite, "next-turn/keep-murder-open-for-haste");
    constexpr Mode material{"material", SearchBackend::ismcts_neural_prior, SearchSelection::neural_puct};
    constexpr Mode playout{"playout", SearchBackend::ismcts_greedy_playout, SearchSelection::neural_puct};
    const auto baseline = search(point, material, seed, iterations, worlds, depth, model);
    const auto untraced = search(point, playout, seed, iterations, worlds, depth, model);
    auto position = load(*point.image);
    const auto key = cards_priority_hash(position.get());
    const auto mark = cards_priority_mark(position.get());
    const SampledSearchConfig settings{seed, worlds, iterations, depth, point.knowledge, playout.selection, 8, model};
    auto buffer = std::make_unique<PositionImage>();
    std::cout << "trajectory,world,stage,step,turn,phase,decision,actor,life0,life1,stack,lost,action,card,target,value\n"
              << std::setprecision(9);
    const auto visit = [](void* context, const PriorityPosition* state, const GreedyTraceEvent* event) {
        auto& image = *static_cast<PositionImage*>(context);
        cards_priority_image(state, &image);
        constexpr std::string_view stages[]{"tree", "early_start", "leaf_start", "playout_step", "playout_end", "backup"};
        std::cout << event->trajectory << ',' << event->world << ',' << stages[code(event->stage)] << ','
                  << event->step << ',' << image.turn << ',' << image.phase << ',' << image.decision << ','
                  << cards_priority_actor(state) << ',' << image.life[0] << ',' << image.life[1] << ','
                  << image.stack_size << ',' << image.lost_players << ',' << event->action.kind << ','
                  << std::quoted(trace_card_name(image, event->action.card)) << ','
                  << std::quoted(trace_card_name(image, event->action.target)) << ',' << event->value << '\n';
    };
    SampledSearchResult traced{};
    require(cards_priority_trace_greedy_playout(position.get(), &settings, visit, buffer.get(), &traced),
            "greedy playout trace failed");
    const auto& direct = untraced.result;
    require(traced.search.choice == direct.search.choice && traced.search.advances == direct.search.advances
            && traced.search.trajectories == direct.search.trajectories && traced.mean_value == direct.mean_value
            && cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == mark,
            "the trace altered the search result or the live root");
    for (const auto& trial : {&baseline, &untraced}) {
        std::cerr << (trial == &baseline ? "material" : "playout") << '\n';
        for (const auto& row : trial->rows) {
            std::cerr << (row.action == trial->result.search.choice ? "* " : "  ")
                      << (row.action == pass ? "pass" : trace_card_name(*point.image, row.action.card))
                      << " visits=" << row.visits << " mean=" << row.mean_value << '\n';
        }
    }
}

void belief_benchmark(const Suite& suite, bool print_results) {
    constexpr Mode current{"root-belief", SearchBackend::ismcts_current_belief, SearchSelection::heuristic_puct};
    constexpr Mode oracle{"oracle", SearchBackend::ismcts_oracle_hand, SearchSelection::heuristic_puct};
    constexpr Mode shuffled{"shuffled", SearchBackend::ismcts_shuffled_worlds, SearchSelection::heuristic_puct};
    const auto analyze = [](const Checkpoint& point, const Mode& mode, std::uint32_t seed, int worlds) {
        const auto position = load(*point.image);
        const SampledSearchConfig settings{seed, worlds, 128, 16, point.knowledge, mode.selection};
        const auto key = cards_priority_hash(position.get());
        SampledSearchResult result{};
        BeliefDiagnostics diagnostics{};
        require(cards_priority_belief_report(position.get(), &settings, mode.backend, code(CardKind::shock),
                                            &result, &diagnostics) != 0, "belief report search failed");
        require(result.worlds == worlds && result.search.trajectories == 128 && result.history_attempts == 0
                    && cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == 0,
                "belief report changed the search budget or position");
        return std::pair{result, diagnostics};
    };
    const auto& hidden_shock = find_checkpoint(suite, "bluff/hold-glint-hidden-shock");
    const auto& hidden_land = find_checkpoint(suite, "bluff/hold-glint-hidden-land");
    const auto reference = search(hidden_shock, current, 31, 128, 16, 16);
    const auto other = search(hidden_land, current, 31, 128, 16, 16);
    require(reference.result.search.choice == other.result.search.choice && same_root_statistics(reference, other),
            "direct-sampling control must ignore the live hidden assignment");
    const auto [sampled, sampled_pool] = analyze(hidden_shock, current, 31, 16);
    const auto [mixed, mixed_pool] = analyze(hidden_shock, shuffled, 31, 16);
    const auto [known, known_pool] = analyze(hidden_shock, oracle, 31, 16);
    const auto [absent, absent_pool] = analyze(hidden_land, oracle, 31, 16);
    require(sampled.search.choice == reference.result.search.choice
                && sampled.search.advances == reference.result.search.advances,
            "adding a belief report must not change the search");
    require(sampled_pool.actual_hand_matches == mixed_pool.actual_hand_matches
                && sampled_pool.distinct_hands == mixed_pool.distinct_hands
                && sampled_pool.distinct_library_orders == mixed_pool.distinct_library_orders
                && sampled.worlds == mixed.worlds,
            "shuffling trajectory order must preserve the admitted sample pool");
    require(known_pool.actual_hand_matches == known.worlds && known_pool.distinct_hands == 1
                && known_pool.tracked_card_worlds == known.worlds && known_pool.actual_hand_has_tracked_card
                && absent_pool.actual_hand_matches == absent.worlds && absent_pool.distinct_hands == 1
                && absent_pool.tracked_card_worlds == 0 && !absent_pool.actual_hand_has_tracked_card
                && absent_pool.distinct_library_orders > 1,
            "oracle must pin the current hand and continue sampling the hidden library");
    if (!print_results) return;

    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    std::cout << "Glint with 128 trajectories, depth 16, eight seeds, current-position sampling for this fixture.\n"
              << std::left << std::setw(24) << "Actual information" << std::setw(16) << "Mode" << std::right
              << std::setw(8) << "Worlds" << std::setw(8) << "Pass"
              << std::setw(13) << "Shock worlds" << std::setw(16) << "Exact hand"
              << std::setw(18) << "Pools w/o Shock" << '\n';
    const auto& revealed = find_checkpoint(suite, "bluff/hold-glint-revealed-shock");
    for (const auto& [label, point] : {std::pair{"revealed Shock", &revealed}, {"hidden Shock", &hidden_shock},
                                      {"Shock in library", &hidden_land}}) {
        for (const auto& mode : {current, shuffled, oracle}) {
            for (const int worlds : {4, 16, 32}) {
                int passes = 0, shock = 0, exact = 0, misses = 0;
                for (const auto seed : seeds) {
                    const auto [result, pool] = analyze(*point, mode, seed, worlds);
                    passes += result.search.choice == pass;
                    shock += pool.tracked_card_worlds;
                    exact += pool.actual_hand_matches;
                    misses += !pool.tracked_card_worlds;
                }
                const auto n = std::to_string(std::size(seeds) * worlds);
                std::cout << std::left << std::setw(24) << label << std::setw(16) << mode.name << std::right
                          << std::setw(8) << worlds << std::setw(8) << passes
                          << std::setw(13) << (std::to_string(shock) + '/' + n)
                          << std::setw(16) << (std::to_string(exact) + '/' + n)
                          << std::setw(18) << misses << '\n';
            }
        }
    }
}

void paired_glint(const Suite& suite, bool print_results) {
    constexpr Mode current{"root-belief", SearchBackend::ismcts_current_belief, SearchSelection::heuristic_puct};
    constexpr Mode oracle{"oracle", SearchBackend::ismcts_oracle_hand, SearchSelection::heuristic_puct};
    const auto& hidden = find_checkpoint(suite, "bluff/hold-glint-hidden-shock");
    const auto& absent = find_checkpoint(suite, "bluff/hold-glint-hidden-land");
    const std::array actions{pass, find_checkpoint(suite, "bluff/protect-in-response").expected};
    const auto run = [](const Checkpoint& point, const Mode& mode, std::uint32_t seed, int worlds, int iterations, int depth,
                         const std::array<PriorityAction, 2>& moves, CardKind tracked) {
        const auto position = load(*point.image);
        const auto key = cards_priority_hash(position.get());
        const SampledSearchConfig settings{seed, worlds, iterations, depth, point.knowledge, mode.selection};
        PairedRootResult result{};
        require(cards_priority_compare_root_pair(position.get(), &settings, mode.backend, moves.data(),
                    code(tracked), &result) && result.worlds == worlds
                    && cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == 0,
                "paired root evaluation failed or changed the position");
        for (const auto& world : std::span(result.samples).first(result.worlds)) {
            require(world.arms[0].visits == iterations / (2 * worlds) && world.arms[1].visits == world.arms[0].visits,
                    "the paired roots must get equal visits in every world");
        }
        return result;
    };
    const auto test = run(hidden, current, 47, 16, 128, 16, actions, CardKind::shock);
    const auto swapped = run(absent, current, 47, 16, 128, 16, actions, CardKind::shock);
    const auto pinned = run(hidden, oracle, 47, 16, 128, 16, actions, CardKind::shock);
    int with_shock = 0;
    for (int i = 0; i < test.worlds; ++i) {
        const auto& world = test.samples[i];
        const auto& other = swapped.samples[i];
        with_shock += world.opponent_has_tracked_card;
        require(pinned.samples[i].opponent_has_tracked_card
                    && world.opponent_has_tracked_card == other.opponent_has_tracked_card,
                "only oracle may read the opponent's actual hidden hand");
        for (int arm = 0; arm < 2; ++arm) {
            const auto& a = world.arms[arm];
            const auto& b = other.arms[arm];
            require(a.value_sum == b.value_sum && a.wins == b.wins && a.losses == b.losses && a.draws == b.draws,
                    "swapping unseen library and hand cards must preserve both paired results");
        }
    }
    require(with_shock > 0 && with_shock < test.worlds, "the paired fixture must exercise both types of world");
    const auto position = load(*hidden.image);
    SampledSearchConfig settings{47, 16, 128, 16, hidden.knowledge, current.selection};
    PairedRootResult invalid{};
    const std::array duplicate{pass, pass};
    require(!cards_priority_compare_root_pair(position.get(), &settings, current.backend, duplicate.data(), 0, &invalid),
            "duplicate root arms must be rejected");
    settings.iterations = 129;
    require(!cards_priority_compare_root_pair(position.get(), &settings, current.backend, actions.data(), 0, &invalid),
            "an odd budget must not give one arm an extra visit");
    const auto& raid = find_checkpoint(suite, "phases/raid-before-combat");
    const auto raid_pair = run(raid, current, 31, 4, 128, 16, {pass, raid.expected}, CardKind::shock);
    double raid_delta = 0;
    for (const auto& world : std::span(raid_pair.samples).first(raid_pair.worlds)) {
        raid_delta += (world.arms[1].value_sum - world.arms[0].value_sum) / world.arms[0].visits;
    }
    require(raid_delta > 0, "the matched combat control must prefer casting Raid before the attack");
    if (!print_results) return;

    struct Group {
        int worlds{};
        std::array<PairedRootArm, 2> total{};

        void add(const PairedRootWorld& world) {
            ++worlds;
            for (std::size_t arm = 0; arm < total.size(); ++arm) {
                total[arm].visits += world.arms[arm].visits;
                total[arm].value_sum += world.arms[arm].value_sum;
                total[arm].wins += world.arms[arm].wins;
                total[arm].losses += world.arms[arm].losses;
                total[arm].draws += world.arms[arm].draws;
            }
        }
    };
    struct Preference {
        int waits{}, casts{}, ties{};
        void add(double delta) {
            if (delta > 1e-9) ++waits;
            else if (delta < -1e-9) ++casts;
            else ++ties;
        }
    };
    const auto report = [&](std::string_view label, const Checkpoint& point, const Mode& mode,
                             int worlds, int iterations, int depth) {
        constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
        Group groups[2];
        int ordinary_pass = 0;
        Preference ordinary_by_value, paired_by_value;
        for (const auto seed : seeds) {
            const auto result = run(point, mode, seed, worlds, iterations, depth, actions, CardKind::shock);
            const auto ordinary = search(point, mode, seed, iterations, worlds, depth);
            ordinary_pass += ordinary.result.search.choice == pass;
            const auto mean = [&](PriorityAction action) {
                const auto row = std::ranges::find(ordinary.rows, action, &RootActionStatistics::action);
                require(row != ordinary.rows.end() && row->visits > 0, "Glint control did not explore one of the actions");
                return row->mean_value;
            };
            ordinary_by_value.add(mean(actions[0]) - mean(actions[1]));
            double delta = 0;
            for (const auto& row : std::span(result.samples).first(result.worlds)) {
                groups[row.opponent_has_tracked_card].add(row);
                delta += (row.arms[0].value_sum - row.arms[1].value_sum) / row.arms[0].visits;
            }
            paired_by_value.add(delta / result.worlds);
        }
        std::cout << label << ' ' << mode.name << " K=" << worlds << " n=" << iterations << " d=" << depth
                  << " ordinary pass=" << ordinary_pass << '/' << std::size(seeds) << '\n';
        for (const auto& [kind, preference] : {std::pair{"ordinary by value", ordinary_by_value}, {"paired by value", paired_by_value}}) {
            std::cout << "  " << kind << " pass/cast/tie=" << preference.waits << '/' << preference.casts
                      << '/' << preference.ties << '\n';
        }
        for (int shock = 0; shock < 2; ++shock) {
            const auto& group = groups[shock];
            if (!group.worlds) continue;
            std::cout << (shock ? "  Shock" : "  No Shock") << " worlds=" << group.worlds;
            for (const auto& arm : group.total) {
                std::cout << " | " << arm.value_sum / arm.visits << " (" << arm.wins << '/' << arm.losses
                          << '/' << arm.draws << '/' << arm.visits - arm.wins - arm.losses - arm.draws << ')';
            }
            std::cout << '\n';
        }
    };
    std::cout << "Eight seeds. Mean value (wins/losses/draws/unresolved) for pass and cast in the same worlds.\n"
              << std::fixed << std::setprecision(4);
    for (const int iterations : {128, 512}) {
        for (const int worlds : {4, 16, 32}) report("hidden-card", hidden, current, worlds, iterations, 16);
    }
    report("hidden-card", hidden, current, 32, 512, 24);
    report("Shock-in-hand", hidden, oracle, 4, 128, 16);
    report("Shock-in-library", absent, oracle, 4, 128, 16);
    std::cout << "Control: Raid Bombardment before combat, paired cast minus pass = "
              << raid_delta / raid_pair.worlds << '\n';
}

void root_value_study(const Suite& suite, int iterations, int worlds, int depth, bool print_results) {
    constexpr Mode baseline{"visits", SearchBackend::ismcts, SearchSelection::heuristic_puct};
    constexpr Mode alternate{"supported-value", SearchBackend::ismcts_root_value, SearchSelection::heuristic_puct};
    const auto compare = [&](const Checkpoint& point, std::uint32_t seed, int n, int k, int d) {
        const auto normal = search(point, baseline, seed, n, k, d);
        const auto supported = search(point, alternate, seed, n, k, d);
        require(same_root_statistics(normal, supported) && normal.result.search.advances == supported.result.search.advances
                    && normal.result.search.nodes == supported.result.search.nodes && normal.result.worlds == supported.result.worlds,
                "root-value selection must leave the tree and trajectory budget unchanged");
        return std::pair{normal, supported};
    };
    const auto& glint = find_checkpoint(suite, "bluff/hold-glint-hidden-shock");
    const auto [glint_visits, glint_value] = compare(glint, 7, 128, 32, 16);
    require(glint_visits.result.search.choice != pass && glint_value.result.search.choice == pass,
            "a supported advantage must let the Glint fixture pass");
    const auto [small_visits, small_value] = compare(glint, 7, 4, 4, 16);
    require(small_visits.result.search.choice == small_value.result.search.choice,
            "unsupported alternatives must leave the visit leader as fallback");
    if (!print_results) return;

    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    std::array<int, 5> totals{};
    std::cout << "Root-value study: " << worlds << " worlds, " << iterations << " trajectories, depth " << depth
              << ". Counts out of eight seeds per checkpoint.\n"
              << std::left << std::setw(51) << "Checkpoint" << std::right
              << std::setw(10) << "Visits" << std::setw(10) << "Mean" << std::setw(12) << "Supported"
              << std::setw(13) << "Diff mean" << std::setw(16) << "Diff supported" << '\n';
    for (const auto& point : suite) {
        std::array<int, totals.size()> counts{};
        for (const auto seed : seeds) {
            const auto [normal, supported] = compare(point, seed, iterations, worlds, depth);
            const auto raw = std::ranges::max_element(normal.rows, {}, [](const RootActionStatistics& row) {
                return std::pair{row.visits > 0 ? row.mean_value : -2.0, row.visits};
            })->action;
            const auto visits = normal.result.search.choice;
            const auto value = supported.result.search.choice;
            counts[0] += visits == point.expected;
            counts[1] += raw == point.expected;
            counts[2] += value == point.expected;
            counts[3] += visits != raw;
            counts[4] += visits != value;
        }
        std::cout << std::left << std::setw(51) << point.name << std::right;
        constexpr int widths[]{10, 10, 12, 13, 16};
        for (std::size_t col = 0; col < counts.size(); ++col) {
            totals[col] += counts[col];
            std::cout << std::setw(widths[col]) << counts[col];
        }
        std::cout << '\n';
    }
    std::cout << "Total (of " << suite.size() * std::size(seeds) << ")  ";
    for (const auto count : totals) std::cout << count << ' ';
    std::cout << '\n';
}

void verify_hidden_pair(const Suite& suite) {
    const auto first = std::ranges::find(suite, "bluff/hold-glint-hidden-shock", &Checkpoint::name);
    const auto second = std::ranges::find(suite, "bluff/hold-glint-hidden-land", &Checkpoint::name);
    require(first != suite.end() && second != suite.end(), "missing hidden-information checkpoints");
    for (const auto& mode : modes) {
        const auto a = search(*first, mode, 31, 32, 4, 8);
        const auto b = search(*second, mode, 31, 32, 4, 8);
        require(a.result.search.choice == b.result.search.choice && same_root_statistics(a, b),
                "the hidden hand/library assignment changed search statistics");
    }
}

void verify_delay_pairs(const Suite& suite) {
    constexpr Mode baseline{"", SearchBackend::ismcts, SearchSelection::heuristic_puct};
    constexpr Mode tiebreak{"", SearchBackend::ismcts_delay_tiebreak, SearchSelection::heuristic_puct};
    constexpr Mode prior{"", SearchBackend::ismcts_delay_prior, SearchSelection::heuristic_puct};
    const auto checkpoint = [&](std::string_view name) -> const Checkpoint& {
        const auto point = std::ranges::find(suite, name, &Checkpoint::name);
        require(point != suite.end(), "missing combat timing checkpoint");
        return *point;
    };
    for (const auto name : {"phases/raid-before-combat", "phases/guardian-before-combat"}) {
        const auto& point = checkpoint(name);
        const auto normal = search(point, baseline, 31, 128, 4, 8);
        for (const auto& mode : {tiebreak, prior}) {
            const auto changed = search(point, mode, 31, 128, 4, 8);
            require(changed.result.search.choice == point.expected && same_root_statistics(normal, changed),
                    "a permanent with a relevant attack trigger must keep its normal search");
        }
    }

    const auto& point = checkpoint("phases/raid-can-wait-tapped-attacker");
    const auto normal = search(point, baseline, 31, 128, 4, 8);
    const auto delayed = search(point, tiebreak, 31, 128, 4, 8);
    const auto reweighted = search(point, prior, 31, 128, 4, 8);
    require(delayed.result.search.choice == pass && same_root_statistics(normal, delayed),
            "giving pass precedence must only change the final root choice");
    require(reweighted.result.search.choice == pass && !same_root_statistics(normal, reweighted),
            "the delayed prior must change root exploration on an equivalent timing pair");
}

void verify_cast_scheduler(const Suite& suite, bool print_results) {
    constexpr Mode baseline{"", SearchBackend::ismcts, SearchSelection::heuristic_puct};
    constexpr Mode scheduler_mode{"", SearchBackend::ismcts_scheduled, SearchSelection::heuristic_puct};
    const auto checkpoint = [&](std::string_view name) -> const Checkpoint& {
        const auto point = std::ranges::find(suite, name, &Checkpoint::name);
        require(point != suite.end(), "missing scheduler checkpoint");
        return *point;
    };
    const auto reuse = [](CastScheduler& scheduler, const Position& position) {
        return scheduler.reuse(*snapshot(position), [&](auto emit) {
            std::vector<PriorityAction> legal(cards_priority_actions(position.get(), nullptr, 0));
            cards_priority_actions(position.get(), legal.data(), legal.size());
            for (const auto action : legal) emit(action);
        });
    };
    CastScheduler scheduler;
    const auto& ready = checkpoint("phases/raid-before-combat");
    auto positioned = load(*ready.image);
    const auto ready_cast = search(ready, baseline, 31, 128, 4, 8).result.search.choice;
    require(ready_cast == ready.expected
                && scheduler.schedule(positioned.get(), *ready.image, ready.knowledge, ready_cast) == ready_cast
                && !scheduler.has_commitment(), "the scheduler must keep a relevant attack trigger before combat");
    if (print_results) std::cout << "PASS  Raid Bombardment (untapped attacker): both cast in M1\n";

    const auto& tapped = checkpoint("phases/raid-can-wait-tapped-attacker");
    const auto normal = search(tapped, baseline, 31, 128, 4, 8);
    const auto scheduled = search(tapped, scheduler_mode, 31, 128, 4, 8);
    const auto chosen = scheduled.result.search.choice;
    require(chosen.kind == code(ActionKind::cast) && chosen == normal.result.search.choice
                && same_root_statistics(normal, scheduled), "the scheduled backend must use ordinary root selection");
    positioned = load(*tapped.image);
    require(scheduler.schedule(positioned.get(), *tapped.image, tapped.knowledge, chosen) == pass
                && scheduler.has_commitment() && reuse(scheduler, positioned) == pass,
            "the tapped attacker must allow a commitment that can reuse pass in M1");
    play(positioned, pass, &scheduler);
    finish_combat(positioned, &scheduler);
    const auto in_m2 = reuse(scheduler, positioned);
    require(in_m2 == chosen, "the scheduler must execute the same legal Raid in M2 without a search");
    play(positioned, *in_m2, &scheduler);
    settle_stack(positioned);
    require(!scheduler.has_commitment() && snapshot(positioned)->cards[chosen.card].zone == code(Zone::battlefield),
            "a completed cast must consume its commitment");
    if (print_results) std::cout << "PASS  Raid Bombardment (tapped attacker): baseline casts in M1, "
                                   "scheduler passes and casts in M2 without a search\n";

    const auto& main = checkpoint("phases/hold-creature-to-represent-trick");
    const auto& reaction = checkpoint("phases/spend-held-mana-on-trick-when-blocked");
    const auto creature = search(main, scheduler_mode, 31, 128, 4, 16).result.search.choice;
    positioned = load(*main.image);
    require(creature.kind == code(ActionKind::cast)
                && scheduler.schedule(positioned.get(), *main.image, main.knowledge, creature) == pass,
            "a creature cast must be deferrable while keeping mana open for the trick");
    declare_attack(positioned, reaction.expected.target, 1, &scheduler);
    require(scheduler.has_commitment() && !reuse(scheduler, positioned),
            "holding a commitment must leave own declarations to the usual chooser");
    await_blocks(positioned, &scheduler);
    const auto blocker = snapshot(positioned)->decision_card - 1;
    play(positioned, block(blocker, reaction.expected.target), &scheduler);
    await_damage_window(positioned, &scheduler);
    require(scheduler.has_commitment() && !reuse(scheduler, positioned),
            "a block must preserve the option to cast later and leave the reaction to the chooser");
    play(positioned, reaction.expected, &scheduler);
    require(!scheduler.has_commitment(), "spending the reserved mana on a combat trick must cancel the commitment");
    settle_stack(positioned);
    finish_combat(positioned);
    require(snapshot(positioned)->cards[reaction.expected.target].zone == code(Zone::battlefield),
            "the reaction must still be payable after the deferred creature cast");
    if (print_results) std::cout << "PASS  Charmed Stray: the combat trick is still payable and cancels the commitment\n";

    positioned = load(*main.image);
    require(scheduler.schedule(positioned.get(), *main.image, main.knowledge, creature) == pass,
            "the creature must be deferrable before combat");
    declare_attack(positioned, reaction.expected.target, 1, &scheduler);
    await_blocks(positioned, &scheduler);
    play(positioned, block(blocker, reaction.expected.target), &scheduler);
    finish_combat(positioned, &scheduler);
    require(!scheduler.has_commitment() && !reuse(scheduler, positioned)
                && snapshot(positioned)->cards[reaction.expected.target].zone == code(Zone::graveyard),
            "losing the attacker must hand M2 back to search even if the cast is still payable");
    if (print_results) std::cout << "PASS  A block that kills the attacker requires a new decision in M2\n";

    Board quiet(20);
    const int attacker = quiet.add(CardKind::sworn_guardian, 0, Zone::battlefield);
    const int defender = quiet.add(CardKind::sworn_guardian, 1, Zone::battlefield);
    const auto late_cast = cast(quiet.add(CardKind::charmed_stray, 0, Zone::hand), no_target);
    quiet.add(CardKind::plains, 0, Zone::battlefield);
    const auto only_cast = std::make_unique<PositionImage>(quiet.image);
    // A land still in hand supplies a second legal action in the M2 menu.
    quiet.add(CardKind::plains, 0, Zone::hand);
    for (const auto* root : {only_cast.get(), &quiet.image}) {
        positioned = load(*root);
        require(scheduler.schedule(positioned.get(), *root, {}, late_cast) == pass,
                "plain combat damage must allow deferring the creature");
        declare_attack(positioned, attacker, 1, &scheduler);
        await_blocks(positioned, &scheduler);
        play(positioned, block(defender, attacker), &scheduler);
        finish_combat(positioned, &scheduler);
        const auto settled = snapshot(positioned);
        require(settled->cards[attacker].damage == 1 && settled->cards[defender].damage == 1 && scheduler.has_commitment(),
                "marked damage alone must leave the commitment available in M2");
        const auto next = reuse(scheduler, positioned);
        if (root == &quiet.image) {
            require(!next && !scheduler.has_commitment(), "a competing M2 action must return control to search");
        } else {
            require(next == late_cast, "the only strategic action can reuse the commitment after a harmless block");
            play(positioned, *next, &scheduler);
            settle_stack(positioned);
            require(snapshot(positioned)->cards[late_cast.card].zone == code(Zone::battlefield),
                    "the retained M2 cast must resolve");
        }
    }
    if (print_results) std::cout << "PASS  Harmless blocks allow reuse in M2 unless another strategic action is legal\n";
}

void print_action(PriorityAction action) {
    std::cout << action.kind << '/' << action.card << '/' << action.target << '/'
              << action.ability << '/' << action.second_target << '/' << action.cost_card;
}

void benchmark(const Suite& suite, int iterations, int worlds, int depth, bool summary) {
    constexpr std::uint32_t seeds[]{7, 13, 31, 47, 101, 260, 1201, 2026};
    struct Stats { int hits{}; double milliseconds{}; };
    std::array<Stats, std::size(modes)> totals{};
    // Keep the five original stateless modes in the detailed CSV.
    const auto mode_count = summary ? std::size(modes) : std::size(modes) - 1;
    for (std::size_t i = 0; i < mode_count; ++i) search(suite.front(), modes[i], 0, iterations, worlds, depth);
    if (summary) {
        constexpr std::string_view headings[]{"UCT", "PUCT", "Widening", "Tie-break", "Prior", "Scheduler"};
        static_assert(std::size(headings) == std::size(modes));
        std::cout << "Tactical checkpoints: hits out of " << std::size(seeds) << " seeds, "
                  << iterations << " trajectories, " << worlds << " worlds, depth " << depth << '\n';
        std::cout << std::left << std::setw(51) << "Checkpoint" << std::right;
        for (const auto name : headings) std::cout << std::setw(11) << name;
        std::cout << '\n';
    } else std::cout << "checkpoint,mode,seed,iterations,depth,expected,chosen,hit,"
                 "expected_prior,chosen_prior,expected_visits,chosen_visits,expected_value,chosen_value,"
                 "root_actions,worlds,advances,ms\n";
    for (const auto& point : suite) {
        std::array<int, std::size(modes)> hits{};
        std::vector<ActionPrior> priors;
        if (!summary) {
            const auto position = load(*point.image);
            priors.resize(cards_priority_action_priors(position.get(), nullptr, 0));
            cards_priority_action_priors(position.get(), priors.data(), priors.size());
        }
        const auto print_prior = [&](PriorityAction action) {
            const auto prior = std::ranges::find(priors, action, &ActionPrior::action);
            if (prior != priors.end()) std::cout << prior->probability;
        };
        for (std::size_t run = 0; run < std::size(seeds); ++run) {
            for (std::size_t i = 0; i < mode_count; ++i) {
                const auto index = (i + run) % mode_count;
                const auto& mode = modes[index];
                const auto result = search(point, mode, seeds[run], iterations, worlds, depth);
                auto choice = result.result.search.choice;
                if (summary) {
                    if (mode.backend == SearchBackend::ismcts_scheduled && choice.kind == code(ActionKind::cast)
                            && point.image->phase == code(Phase::precombat_main)) {
                        const auto position = load(*point.image);
                        const auto start = std::chrono::steady_clock::now();
                        CastScheduler scheduler;
                        choice = scheduler.schedule(position.get(), *point.image, point.knowledge, choice);
                        totals[index].milliseconds +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    }
                    hits[index] += choice == point.expected;
                    totals[index].milliseconds += result.milliseconds;
                    continue;
                }
                const auto statistics = [&](PriorityAction action) {
                    const auto row = std::ranges::find(result.rows, action, &RootActionStatistics::action);
                    return row == result.rows.end() ? RootActionStatistics{} : *row;
                };
                const auto expected = statistics(point.expected), chosen = statistics(choice);
                std::cout << point.name << ',' << mode.name << ',' << seeds[run] << ',' << iterations << ',' << depth << ',';
                print_action(point.expected);
                std::cout << ',';
                print_action(choice);
                std::cout << ',' << (choice == point.expected) << ',';
                print_prior(point.expected);
                std::cout << ',';
                print_prior(choice);
                std::cout << ',' << expected.visits << ',' << chosen.visits << ',';
                if (expected.visits) std::cout << expected.mean_value;
                std::cout << ',' << chosen.mean_value << ',' << result.result.root_actions << ',' << result.result.worlds
                          << ',' << result.result.search.advances << ',' << result.milliseconds << '\n';
            }
        }
        if (summary) {
            std::cout << std::left << std::setw(51) << point.name << std::right;
            for (std::size_t i = 0; i < mode_count; ++i) {
                totals[i].hits += hits[i];
                std::cout << std::setw(11) << (std::to_string(hits[i]) + "/" + std::to_string(std::size(seeds)));
            }
            std::cout << '\n';
        }
    }
    if (summary) {
        const auto trials = suite.size() * std::size(seeds);
        std::cout << "\n" << std::left << std::fixed << std::setprecision(3);
        for (std::size_t i = 0; i < mode_count; ++i) {
            std::cout << std::setw(17) << modes[i].name << totals[i].hits << '/' << trials
                      << " hits, " << totals[i].milliseconds / trials << " ms/decision (mean)\n";
        }
    }
}

struct MatchTrial {
    NativeMatchReport report{};
    double milliseconds{};
    int reused_m1{}, reused_m2{};
};

MatchTrial match_trial(const GameConfig& game, int seat, SearchBackend backend,
                       SearchBackend opponent = SearchBackend::modular,
                       int worlds = 4, int opponent_worlds = 4) {
    std::array<MatchAgent, 2> agents{};
    agents[seat] = {backend, SearchSelection::heuristic_puct, worlds, 128, 16, 8};
    agents[1 - seat] = agents[seat];
    agents[1 - seat].backend = opponent;
    agents[1 - seat].worlds = opponent_worlds;
    if (opponent == SearchBackend::modular) agents[1 - seat].selection = SearchSelection::uct;
    struct Observation { MatchTrial& trial; int seat, searches{}; };
    MatchTrial result;
    Observation observation{result, seat};
    const auto observe = +[](void* context, const NativeDecisionEvent* event) {
        auto& observed = *static_cast<Observation*>(context);
        if (event->actor == observed.seat) {
            if (event->trajectories) {
                ++observed.searches;
            } else if (event->options > 1) {
                // In this staged matchup, the scheduler is the only way to skip
                // a search on a non-singleton menu for the measured seat.
                observed.trial.reused_m1 += event->phase == code(Phase::precombat_main)
                                          && event->action.kind == code(ActionKind::pass);
                observed.trial.reused_m2 += event->phase == code(Phase::postcombat_main)
                                          && event->action.kind == code(ActionKind::cast);
            }
        }
        return 1;
    };
    const auto start = std::chrono::steady_clock::now();
    const auto ok = cards_play_match(&game, agents.data(), 60, 4000, &result.report, observe, &observation, 0);
    result.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    require(ok && (result.report.status == MatchStatus::win || result.report.status == MatchStatus::draw
                   || result.report.status == MatchStatus::turn_limit || result.report.status == MatchStatus::decision_limit),
            "scheduler benchmark game failed");
    require(observation.searches == result.report.searches[seat], "inconsistent match search count");
    require(backend != SearchBackend::ismcts || !(result.reused_m1 || result.reused_m2), "unexpected baseline skip");
    return result;
}

std::string_view outcome(const NativeMatchReport& report, int seat) {
    if (report.status == MatchStatus::draw) return "draw";
    if (report.status != MatchStatus::win) return "limit";
    return report.lost_players & (1 << seat) ? "loss" : "win";
}

void scheduler_matches() {
    constexpr std::array<std::array<const char*, 3>, 3> pairings{{
        {"red/green", "goblins-everywhere.txt", "large-and-in-charge.txt"},
        {"blue/white", "aerial-domination.txt", "keep-the-peace.txt"},
        {"black/white", "cold-blooded-killers.txt", "keep-the-peace.txt"},
    }};
    const std::filesystem::path decks = "Cards/data/decks/arena_anb";
    constexpr std::uint32_t seeds[]{13, 31, 47, 2026};
    int baseline_searches = 0, scheduled_searches = 0, reused_m1 = 0, reused_m2 = 0;
    int baseline_wins = 0, scheduled_wins = 0, limits = 0;
    std::vector<double> time_ratios;
    std::cout << "IS-MCTS vs Modular: baseline / scheduler. Heuristic PUCT, 4 worlds, 128 trajectories, depth 16.\n"
              << std::left << std::setw(15) << "Decks P0/P1"
              << std::setw(8) << "Seed" << std::setw(8) << "AI seat" << std::setw(18) << "Outcome"
              << std::setw(16) << "Searches" << std::setw(22) << "Wall ms" << "Skipped M1/M2\n"
              << std::fixed << std::setprecision(2);
    for (const auto& [label, first, second] : pairings) {
        GameConfig game{0, 0, 20, 7, 60, 4, {}, {}, MenuFlag::offer_mana | MenuFlag::offer_concede};
        cards::load_deck(decks / first, game, 0);
        cards::load_deck(decks / second, game, 1);
        for (const auto seed : seeds) {
            game.seed = seed;
            for (int seat = 0; seat < 2; ++seat) {
                MatchTrial baseline, scheduled;
                if ((seed + seat) % 2) {
                    scheduled = match_trial(game, seat, SearchBackend::ismcts_scheduled);
                    baseline = match_trial(game, seat, SearchBackend::ismcts);
                } else {
                    baseline = match_trial(game, seat, SearchBackend::ismcts);
                    scheduled = match_trial(game, seat, SearchBackend::ismcts_scheduled);
                }
                const auto before = outcome(baseline.report, seat), after = outcome(scheduled.report, seat);
                const auto searches_before = baseline.report.searches[seat], searches_after = scheduled.report.searches[seat];
                baseline_wins += before == "win";
                scheduled_wins += after == "win";
                limits += (before == "limit") + (after == "limit");
                baseline_searches += searches_before;
                scheduled_searches += searches_after;
                reused_m1 += scheduled.reused_m1;
                reused_m2 += scheduled.reused_m2;
                time_ratios.push_back(scheduled.milliseconds / baseline.milliseconds);
                std::cout << std::setw(15) << label << std::setw(8) << seed << std::setw(8) << seat
                          << std::setw(18) << (std::string(before) + "/" + std::string(after))
                          << std::setw(16) << (std::to_string(searches_before) + "/" + std::to_string(searches_after))
                          << std::right << std::setw(8) << baseline.milliseconds << '/' << std::setw(8) << scheduled.milliseconds
                          << "     " << scheduled.reused_m1 << '/' << scheduled.reused_m2 << std::endl << std::left;
            }
        }
    }
    std::ranges::sort(time_ratios);
    const auto middle = time_ratios.size() / 2;
    const auto median_change = 100 * ((time_ratios[middle - 1] + time_ratios[middle]) / 2 - 1);
    std::cout << "\n" << time_ratios.size() << " pairs, " << limits << " games ended at a limit\n"
              << "Wins             " << baseline_wins << " / " << scheduled_wins << '\n'
              << "Total searches   " << baseline_searches << " / " << scheduled_searches << '\n'
              << "Skipped M1/M2    " << reused_m1 << " / " << reused_m2 << '\n'
              << "Median paired wall change  " << std::showpos << median_change << "%\n";
}

void head_to_head(int seeds, SearchBackend variant, SearchBackend reference,
                  std::string_view variant_name, std::string_view reference_name,
                  int variant_worlds = 4, int reference_worlds = 4) {
    constexpr std::array<std::array<std::string_view, 2>, 5> decks{{
        {"white", "keep-the-peace.txt"},
        {"blue", "aerial-domination.txt"},
        {"black", "cold-blooded-killers.txt"},
        {"red", "goblins-everywhere.txt"},
        {"green", "large-and-in-charge.txt"},
    }};
    const std::filesystem::path directory = "Cards/data/decks/arena_anb";
    struct Outcomes {
        int variant_wins{}, reference_wins{}, draws{}, limits{};

        void record(const NativeMatchReport& report, int seat) {
            const auto result = outcome(report, seat);
            variant_wins += result == "win";
            reference_wins += result == "loss";
            draws += result == "draw";
            limits += result == "limit";
        }
    };
    Outcomes total;
    std::int64_t variant_searches = 0, reference_searches = 0;
    int reused_m1 = 0, reused_m2 = 0;
    int variant_sweeps = 0, reference_sweeps = 0, split_pairs = 0, unresolved_pairs = 0;
    std::uint32_t pair_index = 0;
    const auto print = [](std::string_view label, const Outcomes& results) {
        std::cout << std::left << std::setw(18) << label << std::right
                  << std::setw(16) << results.variant_wins << std::setw(16) << results.reference_wins
                  << std::setw(8) << results.draws << std::setw(8) << results.limits << std::endl;
    };
    std::cout << variant_name << " vs " << reference_name
              << ": requested worlds " << variant_worlds << '/' << reference_worlds
              << ", 128 trajectories, depth 16, settlement 8.\n"
              << seeds << " seeds per pairing, with agent seats swapped on each seed.\n"
              << std::left << std::setw(18) << "Decks P0/P1" << std::right
              << std::setw(16) << variant_name << std::setw(16) << reference_name
              << std::setw(8) << "Draws" << std::setw(8) << "Limits" << std::endl;
    for (std::size_t first = 0; first < decks.size(); ++first) {
        for (std::size_t second = first + 1; second < decks.size(); ++second) {
            GameConfig game{0, 0, 20, 7, 60, 4, {}, {}, MenuFlag::offer_mana | MenuFlag::offer_concede};
            cards::load_deck(directory / decks[first][1], game, 0);
            cards::load_deck(directory / decks[second][1], game, 1);
            Outcomes results;
            for (int repeat = 0; repeat < seeds; ++repeat) {
                // Preserve the starting seat and deal between the two games in each pair.
                game.seed = variant == SearchBackend::ismcts_root_value
                    ? 20261402u + 10000u * pair_index + repeat
                    : 20261202u + 10000u * static_cast<std::uint32_t>(first * decks.size() + second) + repeat;
                game.starting_player = repeat % 2;
                Outcomes pair;
                for (int order = 0; order < 2; ++order) {
                    const int seat = (order + repeat) % 2;
                    const auto match = match_trial(game, seat, variant, reference, variant_worlds, reference_worlds);
                    pair.record(match.report, seat);
                    results.record(match.report, seat);
                    total.record(match.report, seat);
                    variant_searches += match.report.searches[seat];
                    reference_searches += match.report.searches[1 - seat];
                    reused_m1 += match.reused_m1;
                    reused_m2 += match.reused_m2;
                }
                variant_sweeps += pair.variant_wins == 2;
                reference_sweeps += pair.reference_wins == 2;
                split_pairs += pair.variant_wins == 1 && pair.reference_wins == 1;
                unresolved_pairs += pair.draws || pair.limits;
            }
            print(std::string(decks[first][0]) + '/' + std::string(decks[second][0]), results);
            ++pair_index;
        }
    }
    print("Total", total);
    std::cout << "Paired sweeps (" << variant_name << " / " << reference_name << ")  "
              << variant_sweeps << " / " << reference_sweeps << '\n'
              << "Split pairs                     " << split_pairs << '\n'
              << "Pairs with a draw or limit        " << unresolved_pairs << '\n'
              << "Searches (" << variant_name << " / " << reference_name << ")  "
              << variant_searches << " / " << reference_searches << '\n';
    if (variant == SearchBackend::ismcts_scheduled) {
        std::cout << "Scheduler skips (M1 / M2)        " << reused_m1 << " / " << reused_m2 << '\n';
    }
}

int read_count(std::string_view value, int minimum, int maximum) {
    int number = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
    require(error == std::errc{} && end == value.data() + value.size() && number >= minimum && number <= maximum,
            "invalid benchmark count");
    return number;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const bool verify = argc == 2 && std::string_view(argv[1]) == "--verify";
        const bool belief = argc == 2 && std::string_view(argv[1]) == "--belief";
        const bool compare_glint = argc == 2 && std::string_view(argv[1]) == "--paired-glint";
        const bool matches = argc == 2 && std::string_view(argv[1]) == "--matches";
        if (matches) {
            scheduler_matches();
            return 0;
        }
        const auto mode = argc > 1 ? std::string_view(argv[1]) : "";
        if (mode == "--export-stack-variants") {
            require(argc == 3, "--export-stack-variants PATH");
            Suite suite;
            counter_the_lethal_spell(suite);
            counter_the_lethal_spell(suite, "stack/swapped-card-slots", false, true);
            counter_the_lethal_spell(suite, "stack/lethal-below-bait", true);
            counter_the_lethal_spell(suite, "stack/lethal-below-bait-swapped-slots", true, true);
            counter_the_lethal_spell(suite, "stack/nonlethal-player-target", false, false, true);
            counter_the_lethal_spell(suite, "stack/nonlethal-player-target-on-top", true, true, true);
            export_fixtures(suite, argv[2]);
            return 0;
        }
        if (mode == "--request-study") {
            require(argc <= 6, "--request-study [ITERATIONS [WORLDS [DEPTH [RANDOM_CANDIDATES]]]]");
            const int iterations = argc >= 3 ? read_count(argv[2], 1, 1000000) : 32;
            const int worlds = argc >= 4 ? read_count(argv[3], 1, std::min(64, iterations)) : std::min(2, iterations);
            const int depth = argc >= 5 ? read_count(argv[4], 1, 128) : 16;
            Suite suite;
            removal(suite, true);
            removal(suite, true, true);
            const int random = argc >= 6 ? read_count(argv[5], 0, max_ranked_random_candidates)
                : default_ranked_random_candidates;
            request_study(suite, iterations, worlds, depth, random);
            return 0;
        }
        if (mode == "--rollout-kernel" || mode == "--t1-kernel") {
            require(argc == 2 || argc == 3, "--rollout-kernel | --t1-kernel [REPEATS]");
            rollout_kernel_study(argc == 3 ? read_count(argv[2], 1, 100000) : 40, mode == "--t1-kernel");
            return 0;
        }
        const bool compare_root_value = mode == "--root-value-study";
        const bool compare_leaf_value = mode == "--leaf-value-study";
        const bool murder_trace = mode == "--murder-trace";
        const bool compare_rollouts = mode == "--rollout-study";
        const bool compare_t1 = mode == "--t1-study";
        const bool compare_teacher_budgets = mode == "--teacher-budgets";
        const bool export_positions = mode == "--export-fixtures";
        if (export_positions) require(argc == 3, "--export-fixtures PATH");
        if (mode == "--head-to-head" || mode == "--oracle" || mode == "--oracle-vs-history"
                || mode == "--shuffle-worlds" || mode == "--larger-pool" || mode == "--root-value-matches") {
            require(argc == 2 || (argc == 4 && std::string_view(argv[2]) == "--seeds"),
                    "usage: cards_tactical_benchmark [--head-to-head | --oracle | --oracle-vs-history | "
                    "--shuffle-worlds | --larger-pool | --root-value-matches] [--seeds N]");
            const int default_seeds = mode == "--root-value-matches" ? 50 : mode == "--head-to-head" ? 10 : 5;
            const int seeds = argc == 4 ? read_count(argv[3], 1, 1000) : default_seeds;
            if (mode == "--head-to-head") {
                head_to_head(seeds, SearchBackend::ismcts_scheduled, SearchBackend::ismcts, "Scheduler", "PUCT");
            } else if (mode == "--oracle") {
                head_to_head(seeds, SearchBackend::ismcts_oracle_hand, SearchBackend::ismcts_current_belief,
                             "Oracle", "Root belief");
            } else if (mode == "--oracle-vs-history") {
                head_to_head(seeds, SearchBackend::ismcts_oracle_hand, SearchBackend::ismcts, "Oracle", "History belief");
            } else if (mode == "--shuffle-worlds") {
                head_to_head(seeds, SearchBackend::ismcts_shuffled_worlds, SearchBackend::ismcts, "Shuffled", "Cyclic");
            } else if (mode == "--larger-pool") {
                head_to_head(seeds, SearchBackend::ismcts, SearchBackend::ismcts, "16 worlds", "4 worlds", 16, 4);
            } else {
                head_to_head(seeds, SearchBackend::ismcts_root_value, SearchBackend::ismcts, "Supported value", "Visits");
            }
            return 0;
        }
        bool summary = false, bounded_leaf = false;
        const bool model_study = compare_leaf_value || murder_trace || compare_rollouts || compare_t1;
        int iterations = 128, worlds = 4, depth = model_study ? 16 : 8, reference_iterations = 12800, trace_seed = 7;
        if (model_study) require(argc >= 3, "the leaf benchmark requires a model path");
        if (compare_teacher_budgets) require(argc == 2, "--teacher-budgets takes no arguments");
        if (!verify && !belief && !compare_glint && !compare_teacher_budgets && !export_positions) {
            constexpr auto usage = "usage: cards_tactical_benchmark [--verify | --belief | --paired-glint | --matches | "
                                   "[--head-to-head | --oracle | --oracle-vs-history | --shuffle-worlds | --larger-pool | --root-value-matches] [--seeds N] | "
                                   "[--summary | --root-value-study | --leaf-value-study MODEL | --murder-trace MODEL | --rollout-study MODEL | --t1-study MODEL | --teacher-budgets] "
                                   "[--iterations N] [--worlds N] [--depth N] [--reference-iterations N] [--bounded-leaf] [--seed N]]";
            for (int i = model_study ? 3 : compare_root_value ? 2 : 1; i < argc; ++i) {
                const std::string_view option(argv[i]);
                if (option == "--summary") {
                    summary = true;
                    continue;
                }
                if (option == "--bounded-leaf" && compare_leaf_value) {
                    bounded_leaf = true;
                    continue;
                }
                require(i + 1 < argc, usage);
                if (option == "--iterations") iterations = read_count(argv[++i], 1, 1000000);
                else if (option == "--worlds") worlds = read_count(argv[++i], 1, 64);
                else if (option == "--depth") depth = read_count(argv[++i], 1, 128);
                else if (option == "--reference-iterations" && (compare_leaf_value || compare_t1)) {
                    reference_iterations = read_count(argv[++i], 1, 1000000);
                } else if (option == "--seed" && murder_trace) trace_seed = read_count(argv[++i], 1, 1000000000);
                else throw std::runtime_error(usage);
            }
            require(iterations >= worlds, "iterations must cover the number of worlds");
        }
        Suite suite;
        removal(suite);
        removal(suite, true);
        pump_before_removal(suite);
        battledriver_sequence(suite);
        attacking_with_trick(suite);
        hold_protection(suite);
        hold_counter_mana(suite);
        raid_before_combat(suite);
        guardian_before_combat(suite);
        pump_after_attack_trigger(suite);
        creature_after_combat(suite);
        removal_for_next_turn(suite);
        trick_to_open_next_attack(suite);
        instant_at_opponent_end_step(suite);
        removal_before_blocks(suite);
        counter_the_lethal_spell(suite);
        replay_entry_damage(suite);
        sweep_before_haste(suite);
        block_lifelink_for_return_lethal(suite);
        remove_the_goblin_lord(suite);
        scry_to_find_lethal(suite);
        pay_mana_to_play_around_shock(suite);
        verify_hidden_pair(suite);
        if (export_positions) {
            export_fixtures(suite, argv[2]);
            return 0;
        }
        if (compare_teacher_budgets) {
            teacher_budgets(suite);
            return 0;
        }
        if (model_study) {
            const std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(
                cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
            const auto schema = cards_native_model_schema(model.get());
            require(model && (schema == 2 || (compare_leaf_value && (schema == 4 || schema == 5))),
                    "expected a schema-2 model or a tactical model for --leaf-value-study");
            if (murder_trace) {
                trace_murder(suite, model.get(), trace_seed, iterations, worlds, depth);
            } else if (compare_rollouts) {
                rollout_length_study(suite, model.get(), iterations, worlds, depth);
            } else if (compare_t1) {
                require(reference_iterations >= iterations, "the reference must cover the measured budget");
                t1_study(suite, model.get(), iterations, worlds, depth, reference_iterations);
            } else {
                require(reference_iterations >= iterations, "the reference must cover the measured budget");
                leaf_value_study(suite, model.get(), iterations, worlds, depth, reference_iterations, bounded_leaf);
            }
            return 0;
        }
        if (verify || compare_root_value) root_value_study(suite, iterations, worlds, depth, compare_root_value);
        if (compare_root_value) return 0;
        if (verify || compare_glint) paired_glint(suite, compare_glint);
        if (compare_glint) return 0;
        belief_benchmark(suite, belief);
        if (belief) return 0;
        verify_delay_pairs(suite);
        verify_cast_scheduler(suite, verify);
        if (verify) std::cout << suite.size() << " verified tactical checkpoints\n";
        else benchmark(suite, iterations, worlds, depth, summary);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
