/*!
 * @file projected_duel.cpp
 * @brief Import a limited external duel projection into the native simulator.
 */
#include "../engine/priority_state.hpp"

#include <bit>
#include <chrono>
#include <memory>

using namespace cards::detail;

PriorityPosition* cards_project_duel(const ProjectedDuel* duel, const ProjectedDuelCard* rows,
                                     std::size_t count) noexcept {
    return cards_project_duel_with_damage(duel, rows, count, nullptr);
}

PriorityPosition* cards_project_duel_with_damage(const ProjectedDuel* duel, const ProjectedDuelCard* rows,
                                                std::size_t count, const std::int32_t* damage) noexcept {
    if (!duel || !rows || !count || count > cards_capacity || duel->turn <= 0
            || (duel->active != 0 && duel->active != 1)) return nullptr;
    const auto step = static_cast<Phase>(duel->phase);
    const auto choice = static_cast<Decision>(duel->decision);
    if (!((choice == Decision::priority && (step == Phase::precombat_main || step == Phase::postcombat_main))
            || (choice == Decision::attackers && step == Phase::declare_attackers)
            || (choice == Decision::blockers && step == Phase::declare_blockers)
            || (choice == Decision::discard && step == Phase::cleanup))) return nullptr;

    try {
        // Build library chains from hypothetical hidden cards supplied by the adapter.
        // Only the native sampler picks the hidden hand and library used in each trajectory.
        auto image = std::make_unique<PositionImage>();
        std::copy_n(duel->life, 2, image->life);
        for (int color = 0; color < color_count; ++color) std::copy_n(duel->mana[color], 2, image->mana[color]);
        image->turn = duel->turn;
        image->active = image->priority = duel->active;
        image->phase = duel->phase;
        image->main_phase = step == Phase::precombat_main || step == Phase::postcombat_main;
        image->lands_played[duel->active] = duel->lands_played;
        image->random_seed = std::bit_cast<std::int32_t>(duel->seed);
        image->card_count = static_cast<int>(count);
        image->library_top[0] = image->library_top[1] = no_target;
        int discards = -7;
        int first_creature = no_target;
        const int declaring = choice == Decision::blockers ? 1 - duel->active : duel->active;
        for (int slot = 0; slot < image->card_count; ++slot) {
            const auto& input = rows[slot];
            const auto zone = static_cast<Zone>(input.zone);
            if (!cards::valid_definition(input.definition) || (input.owner != 0 && input.owner != 1)
                    || (zone != Zone::library && zone != Zone::hand && zone != Zone::battlefield
                        && zone != Zone::graveyard && zone != Zone::exile)) return nullptr;
            auto& row = image->cards[slot];
            row = {input.definition, input.owner, input.zone, input.tapped, int(zone != Zone::library),
                   0, no_target, no_target};
            if (damage) {
                if (damage[slot] < 0 || (damage[slot] && zone != Zone::battlefield)) return nullptr;
                row.damage = damage[slot];
            }
            if (zone == Zone::library) {
                row.next_in_library = image->library_top[input.owner];
                image->library_top[input.owner] = slot;
            }
            if (zone == Zone::hand && input.owner == duel->active) ++discards;
            if (input.attacking) {
                row.combat_flags = CombatFlag::attacking;
                image->had_attackers = 1;
            }
            if (zone != Zone::battlefield) continue;
            row.controlled_since = input.summoning_sick ? duel->turn : 0;
            const auto& def = cards::definition(input.definition);
            if (first_creature == no_target && input.owner == declaring && !input.tapped
                    && (cards::printed_permanent_types(def) & creature_type)) {
                first_creature = slot;
            }
        }
        image->decision = duel->decision;
        image->passes = choice == Decision::priority ? 0 : 3;
        if (choice == Decision::discard) {
            image->decision_remaining = discards;
        } else if (choice != Decision::priority) {
            if (first_creature == no_target) return nullptr;
            image->decision_card = first_creature + 1;
        }
        std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> position(
            cards_priority_create(image.get()), cards_priority_destroy);
        if (!position || position->actor() != declaring) return nullptr;
        if (choice == Decision::attackers || choice == Decision::blockers) {
            const auto first = position->next_declaration_card(choice, no_target);
            if (first == no_target) return nullptr;
            position->write(decision_card, first + 1);
            position->changes.clear();
        }
        return position.release();
    } catch (...) {
        return nullptr;
    }
}

static int choose_projected_duel(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedSearchWork* work) {
    if (!position || !agent || !plan || !capacity || !count) return 0;
    const auto initial = position->current_decision();
    const bool declaration = initial == Decision::attackers || initial == Decision::blockers;
    const bool discard_batch = budget_ns && initial == Decision::discard && capacity > 1;
    if (!declaration && initial != Decision::priority && initial != Decision::discard) return 0;
    std::unique_ptr<ModularPolicy, decltype(&cards_modular_destroy)> modular(nullptr, cards_modular_destroy);
    if (agent->backend == SearchBackend::modular) {
        modular.reset(cards_modular_create());
        if (!modular) return 0;
    }
    SampledSearchConfig config{seed, agent->worlds, agent->iterations, agent->depth, {},
                               agent->selection, agent->settlement_steps, agent->model};
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::nanoseconds(budget_ns);
    std::size_t remaining = 1;
    if (budget_ns) {
        if (!information_backend(agent->backend) || !valid_sampled_search_config(config)
                || (agent->model && !information_model_backend(agent->backend))) return 0;
        if (declaration) remaining = std::max<std::size_t>(1, position->remaining_declarations());
        if (discard_batch) remaining = capacity;
    }
    *count = 0;
    do {
        if (*count == capacity) return 0;
        auto& move = plan[*count];
        if (modular) {
            if (!cards_modular_choose(modular.get(), position, &move)) return 0;
        } else if (budget_ns) {
            const auto now = Clock::now();
            // External combat is one choice. Share its remaining time across the declarations.
            const auto slice = now + (deadline - now) / static_cast<std::int64_t>(remaining);
            if (remaining > 1) --remaining;
            InformationSearchResult result{};
            if (!information_search(*position, config, result, nullptr, agent->backend, nullptr, nullptr, 0,
                                    nullptr, nullptr, nullptr, &slice)) return 0;
            move = result.summary.search.choice;
            work->trajectories += result.summary.search.trajectories;
            work->neural_priors += result.summary.neural_priors;
            work->neural_values += result.summary.neural_values;
        } else {
            SampledSearchResult result{};
            if (!cards_priority_choose_search(position, &config, agent->backend, &result)) return 0;
            move = result.search.choice;
        }
        ++*count;
        if (!declaration && (!discard_batch || *count == capacity)) return 1;
        if (!cards_priority_apply(position, move)) return 0;
        cards_priority_clear_undo(position);
        ++config.seed;
    } while (position->current_decision() == initial);
    return 1;
}

int cards_choose_projected_duel(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count) noexcept {
    try {
        return choose_projected_duel(position, agent, seed, plan, capacity, count, 0, nullptr);
    } catch (...) {
        return 0;
    }
}

int cards_choose_projected_duel_timed(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedSearchWork* work) noexcept {
    if (!work || budget_ns <= 0 || budget_ns > 60'000'000'000LL) return 0;
    *work = {};
    try {
        return choose_projected_duel(position, agent, seed, plan, capacity, count, budget_ns, work);
    } catch (...) {
        return 0;
    }
}
