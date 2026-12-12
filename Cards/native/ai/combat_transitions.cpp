/*! @file combat_transitions.cpp
 * @brief Generate paired attack/skip labels for the auxiliary training head.
 */
#include "../engine/priority_state.hpp"

using namespace cards::detail;

namespace {
using CombatFeatures = std::array<double, combat_transition_width>;

CombatFeatures combat_features(const PriorityPosition& world, Word observer) {
    PositionImage image;
    world.export_image(image);
    CombatFeatures result{double(image.life[observer]), double(image.life[1 - observer])};
    for (Word slot = 0; slot < image.card_count; ++slot) {
        const auto& card = image.cards[slot];
        if (card.zone == code(Zone::hand)) {
            ++result[2 + (card.owner != observer)];
        } else if (card.zone == code(Zone::battlefield)) {
            TriggerFacts facts;
            if (!world.battlefield_facts(slot, facts) || !(facts.types & creature_type)) continue;
            const auto other = (card.owner ^ card.control_changed) != observer;
            ++result[4 + other];
            if (!facts.tapped && !(facts.keywords & cards::cant_block)) ++result[6 + other];
        }
    }
    return result;
}

bool end_of_combat(const PriorityPosition& world, Word root_turn) {
    return world.fields[closed] || world.fields[turn] != root_turn
        || world.fields[phase] >= code(Phase::postcombat_main);
}

bool complete_combat(PriorityPosition& world, Word root_turn, std::uint32_t seed) {
    constexpr int step_limit = 128;
    std::uint32_t cursor = 0;
    std::vector<PriorityAction> menu;
    for (int step = 0; step < step_limit && !end_of_combat(world, root_turn); ++step) {
        menu.clear();
        world.enumerate_sampled_search([&](PriorityAction action) { menu.push_back(action); });
        if (menu.empty()) return false;
        const auto index = bounded_random(seed, cursor, static_cast<Word>(menu.size()));
        world.apply_legal(menu[index]);
    }
    return end_of_combat(world, root_turn);
}
}

int cards_priority_combat_transitions(const PriorityPosition* position,
        const SampledSearchConfig* config, const PriorityAction* actions,
        CombatTransitionResult* output) noexcept {
    if (!position || !config || !actions || !output || config->worlds < 1 || config->worlds > 64
            || position->current_decision() != Decision::attackers || actions[0].card != actions[1].card
            || !position->legal(actions[0]) || !position->legal(actions[1])) return 0;
    auto kinds = std::minmax(actions[0].kind, actions[1].kind);
    if (kinds.first != code(ActionKind::skip_combat_card) || kinds.second != code(ActionKind::attack)) return 0;
    try {
        const auto actor = position->actor();
        const auto root_turn = position->fields[turn];
        PositionImage image;
        position->export_image(image);
        CombatTransitionResult result{};
        std::uint32_t cursor = 0;
        for (int sample = 0; sample < config->worlds; ++sample) {
            auto hidden = image;
            if (!sample_hidden_cards(hidden, actor, *config, cursor)) continue;
            PriorityPosition world(hidden);
            if (!world.legal(actions[0]) || !world.legal(actions[1])) continue;
            const auto before = combat_features(world, actor);
            const auto key = world.key;
            const auto mark = world.changes.size();
            const auto seed = config->seed ^ (0x9e3779b9U + static_cast<std::uint32_t>(sample));
            CombatFeatures after[2];
            bool complete = true;
            for (int arm = 0; arm < 2; ++arm) {
                world.apply_legal(actions[arm]);
                if (!complete_combat(world, root_turn, seed)) {
                    complete = false;
                    break;
                }
                after[arm] = combat_features(world, actor);
                world.restore(mark, key);
            }
            if (!complete) continue;
            ++result.matched_worlds;
            for (int arm = 0; arm < 2; ++arm) {
                for (std::size_t field = 0; field < before.size(); ++field) {
                    result.mean[arm][field] += after[arm][field] - before[field];
                }
            }
        }
        if (result.matched_worlds) {
            for (auto& arm : result.mean) {
                for (auto& field : arm) field /= result.matched_worlds;
            }
        }
        *output = result;
        return 1;
    } catch (...) {
        return 0;
    }
}
