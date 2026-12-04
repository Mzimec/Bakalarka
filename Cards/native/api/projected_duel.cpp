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
        ProjectedSearchWork* work, bool combat_plans, TreeUpdateWork* tree_work = nullptr,
        SimulatorChoiceWork* choice_work = nullptr, std::int64_t choice_budget = 0, int frontier_expansions = 1) {
    if (!position || !agent || !plan || !capacity || !count) return 0;
    const auto initial = position->current_decision();
    const bool declaration = initial == Decision::attackers || initial == Decision::blockers;
    const bool discard_batch = work && initial == Decision::discard && capacity > 1;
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
    const bool use_plans = combat_plans && information_backend(agent->backend);
    if ((work || use_plans) && (!information_backend(agent->backend) || !valid_sampled_search_config(config)
                || (agent->model && !information_model_backend(agent->backend)))) return 0;
    const auto record_work = [work](const SampledSearchResult& report) {
        if (!work) return;
        work->trajectories += report.search.trajectories;
        work->neural_priors += report.neural_priors;
        work->neural_values += report.neural_values;
    };
    if (declaration && use_plans) {
        InformationSearchResult result{};
        std::vector<PriorityAction> moves;
        if (!information_search(*position, config, result, nullptr, agent->backend, &moves, nullptr, 0,
                                nullptr, nullptr, nullptr, budget_ns ? &deadline : nullptr, true, nullptr,
                                tree_work, choice_work, choice_budget, frontier_expansions)
                || moves.empty() || moves.size() > capacity || moves.size() != position->remaining_declarations()) return 0;
        const auto mark = position->changes.size();
        const auto key = position->key;
        for (const auto move : moves) {
            if (!cards_priority_apply(position, move)) {
                position->restore(mark, key);
                return 0;
            }
        }
        if (position->current_decision() == initial) {
            position->restore(mark, key);
            return 0;
        }
        cards_priority_clear_undo(position);
        std::ranges::copy(moves, plan);
        *count = moves.size();
        record_work(result.summary);
        return 1;
    }

    std::size_t remaining = 1;
    auto iterations_left = agent->iterations;
    auto choices_left = choice_budget;
    if (work) {
        if (declaration) remaining = std::max<std::size_t>(1, position->remaining_declarations());
        if (discard_batch) remaining = capacity;
    }
    *count = 0;
    do {
        if (*count == capacity) return 0;
        auto& move = plan[*count];
        if (modular) {
            if (!cards_modular_choose(modular.get(), position, &move)) return 0;
        } else if (work || use_plans) {
            const auto now = Clock::now();
            // External combat is one choice. Share the remaining budget across declarations.
            const auto slice = now + (deadline - now) / static_cast<std::int64_t>(remaining);
            if (!budget_ns && work) {
                config.iterations = std::max(1, iterations_left / static_cast<std::int32_t>(remaining));
                config.worlds = std::min(agent->worlds, config.iterations);
            }
            const auto used_before = choice_work
                ? choice_work->tree_choices + choice_work->forced_tree_choices + choice_work->rollout_choices : 0;
            const auto choice_slice = choice_budget
                ? std::max<std::int64_t>(1, choices_left / static_cast<std::int64_t>(remaining)) : 0;
            if (remaining > 1) --remaining;
            InformationSearchResult result{};
            if (!information_search(*position, config, result, nullptr, agent->backend, nullptr, nullptr, 0,
                                    nullptr, nullptr, nullptr, budget_ns ? &slice : nullptr, use_plans, nullptr,
                                    tree_work, choice_work, choice_slice, frontier_expansions)) return 0;
            if (choice_budget) {
                choices_left -= choice_work->tree_choices + choice_work->forced_tree_choices
                    + choice_work->rollout_choices - used_before;
            }
            move = result.summary.search.choice;
            iterations_left -= result.summary.search.trajectories;
            record_work(result.summary);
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
        return choose_projected_duel(position, agent, seed, plan, capacity, count, 0, nullptr, true);
    } catch (...) {
        return 0;
    }
}

static int choose_projected_duel_measured(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedSearchWork* work, bool combat_plans, TreeUpdateWork* tree_work = nullptr,
        SimulatorChoiceWork* choice_work = nullptr, std::int64_t choice_budget = 0, int frontier_expansions = 1) noexcept {
    if (!work || budget_ns < 0 || budget_ns > 60'000'000'000LL) return 0;
    *work = {};
    try {
        return choose_projected_duel(position, agent, seed, plan, capacity, count, budget_ns, work, combat_plans,
                                     tree_work, choice_work, choice_budget, frontier_expansions);
    } catch (...) {
        return 0;
    }
}

int cards_choose_projected_duel_timed(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedSearchWork* work) noexcept {
    return choose_projected_duel_measured(position, agent, seed, plan, capacity, count, budget_ns, work, true);
}

int cards_choose_projected_duel_tree_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedTreeSearchWork* work) noexcept {
    if (!work || !agent || agent->backend != SearchBackend::ismcts_terminal_uniform
            || agent->selection != SearchSelection::uct || agent->model) return 0;
    *work = {};
    return choose_projected_duel_measured(position, agent, seed, plan, capacity, count, budget_ns,
                                          &work->search, true, &work->tree);
}

int cards_choose_projected_duel_choice_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        std::int64_t choice_budget, ProjectedChoiceSearchWork* work) noexcept {
    return cards_choose_projected_duel_frontier_work(position, agent, seed, plan, capacity, count, budget_ns,
                                                     choice_budget, 1, work);
}

int cards_choose_projected_duel_frontier_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        std::int64_t choice_budget, std::int32_t frontier_expansions, ProjectedChoiceSearchWork* work) noexcept {
    if (!work || !agent || choice_budget < 0 || choice_budget > 10'000'000
            || frontier_expansions < 1 || frontier_expansions > search_depth_limit
            || !uniform_rollout_uct(agent->backend, SampledSearchConfig{0, agent->worlds, agent->iterations,
                agent->depth, {}, agent->selection, agent->settlement_steps, agent->model})
            || agent->backend == SearchBackend::ismcts_uct_reuse || agent->backend == SearchBackend::ismcts_uct_reuse_stats
            || agent->backend == SearchBackend::ismcts_uct_anchor_pool || agent->backend == SearchBackend::ismcts_uct_anchor_reuse) return 0;
    *work = {};
    return choose_projected_duel_measured(position, agent, seed, plan, capacity, count, budget_ns,
                                          &work->update.search, true, &work->update.tree, &work->choices, choice_budget, frontier_expansions);
}

int cards_choose_projected_duel_staged(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
        PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
        ProjectedSearchWork* work) noexcept {
    return choose_projected_duel_measured(position, agent, seed, plan, capacity, count, budget_ns, work, false);
}
