/*!
 * @file native_match.cpp
 * @brief Dispatch native agents and drive matches to a game or budget limit.
 */
#include "engine/priority_state.hpp"
#include "model/encoder.hpp"

#include <chrono>
#include <memory>
#include <string_view>

using namespace cards::detail;

namespace {
SampledSearchConfig search_config(const MatchAgent& agent) noexcept {
    return {0, agent.worlds, agent.iterations, agent.depth, {}, agent.selection, agent.settlement_steps, agent.model};
}

/*!
 * @brief Use heuristic priors for a pregame search when a model was requested.
 */
SampledSearchConfig pregame_config(SampledSearchConfig config) noexcept {
    if (config.model) {
        config.selection = SearchSelection::heuristic_puct;
        config.model = nullptr;
    }
    return config;
}

/*!
 * @brief Validate the backend, selection, model and budget combination.
 */
bool supported_agent(const MatchAgent& agent) noexcept {
    if (agent.backend == SearchBackend::modular) return !agent.model && agent.selection == SearchSelection::uct;
    if (agent.backend == SearchBackend::perfect_information) {
        return !agent.model && agent.selection == SearchSelection::uct && agent.iterations >= 1 && agent.iterations <= 1000000
            && agent.depth >= 1 && agent.depth <= search_depth_limit;
    }
    return (agent.backend == SearchBackend::ismcts || (agent.backend == SearchBackend::pimc && !agent.model))
        && valid_sampled_search_config(search_config(agent));
}
}

int cards_definition_id(const char* name, std::size_t size) noexcept {
    if (!name) return 0;
    const auto found = std::find(cards::names.begin(), cards::names.end(), std::string_view(name, size));
    return found == cards::names.end() ? 0 : static_cast<int>(found - cards::names.begin()) + 1;
}

/*!
 * @brief Dispatch the chosen search backend, using sampled search during pregame.
 */
int cards_priority_choose_search(PriorityPosition* position, const SampledSearchConfig* config,
                                SearchBackend backend, SampledSearchResult* output) noexcept {
    if (!position || !config || !output || (config->model && backend != SearchBackend::ismcts)) return 0;
    if (backend == SearchBackend::perfect_information) {
        if (config->selection != SearchSelection::uct) return 0;
        SampledSearchResult result{};
        if (!cards_priority_search(position, config->iterations, config->depth, &result.search)) return 0;
        *output = result;
        return 1;
    }
    if (backend == SearchBackend::pimc
            || (backend == SearchBackend::ismcts && position->fields[phase] == code(Phase::pregame))) {
        if (!valid_sampled_search_config(*config)) return 0;
        const auto sampled = pregame_config(*config);
        return cards_priority_sampled_search(position, &sampled, output);
    }
    if (backend != SearchBackend::ismcts) return 0;
    InformationSearchResult result{};
    if (!cards_priority_information_search(position, config, &result)) return 0;
    *output = result.summary;
    return 1;
}

/*!
 * @brief Run a search and return the root statistics supported by the selected backend.
 */
int cards_priority_search_report(const PriorityPosition* position, const SampledSearchConfig* config,
                                 SearchBackend backend, SampledSearchResult* output,
                                 RootActionStatistics* rows, std::size_t capacity, std::size_t* count) noexcept {
    if (!position || !config || !output || !count || !valid_sampled_search_config(*config)
            || (config->model && backend != SearchBackend::ismcts)) return 0;
    try {
        std::vector<RootActionStatistics> results;
        if (backend == SearchBackend::pimc
                || (backend == SearchBackend::ismcts && position->fields[phase] == code(Phase::pregame))) {
            const auto sampled = pregame_config(*config);
            if (!sampled_search(*position, sampled, *output, &results)) return 0;
        } else if (backend == SearchBackend::ismcts) {
            InformationSearchResult search{};
            if (!information_search(*position, *config, search, &results)) return 0;
            *output = search.summary;
        } else {
            return 0;
        }
        if (rows && capacity >= results.size()) std::copy(results.begin(), results.end(), rows);
        *count = results.size();
        return 1;
    } catch (...) {
        return 0;
    }
}

/*!
 * @brief Run a native match with configurable agents, recording timings and committing real moves.
 * When supplied, the callback receives each committed move.
 */
int cards_play_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
                     NativeMatchReport* output, NativeDecisionObserver observer, void* context, Word report_roots) noexcept {
    if (!game || !agents || !output || max_turns < 1 || max_decisions < 1
            || (report_roots != 0 && (report_roots != 1 || !observer))
            || !supported_agent(agents[0]) || !supported_agent(agents[1])) return 0;

    NativeMatchReport report{};
    report.status = MatchStatus::unsupported;
    for (int i = 0; i < 2; ++i) {
        if (agents[i].model && !cards_native_model_matches_game(agents[i].model, game)) {
            *output = report;
            return 1;
        }
    }
    const auto position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>(
        cards_start_game(game), &cards_priority_destroy);
    if (!position) {
        *output = report;
        return 1;
    }

    try {
        using Clock = std::chrono::steady_clock;
        SearchKnowledge knowledge{};
        std::array<SampledSearchConfig, 2> configs{search_config(agents[0]), search_config(agents[1])};
        using ModularHandle = std::unique_ptr<ModularPolicy, decltype(&cards_modular_destroy)>;
        std::array policies{ModularHandle(nullptr, cards_modular_destroy), ModularHandle(nullptr, cards_modular_destroy)};
        for (int i = 0; i < 2; ++i) {
            if (agents[i].backend != SearchBackend::modular) continue;
            policies[i].reset(cards_modular_create());
            if (!policies[i]) throw std::bad_alloc{};
        }
        const bool track_history = agents[0].backend == SearchBackend::ismcts || agents[1].backend == SearchBackend::ismcts;
        std::unique_ptr<SearchHistory, decltype(&cards_priority_history_destroy)> history(
            track_history ? cards_priority_history_create() : nullptr, &cards_priority_history_destroy);
        if (track_history && !history) throw std::bad_alloc{};
        for (auto& config : configs) config.history = history.get();
        configs[0].seed = game->seed ^ 0x243f6a88U;
        configs[1].seed = game->seed ^ 0x85a308d3U;
        std::array<PositionImage, 2> frames{};
        std::vector<RootActionStatistics> root_rows;
        auto* image = &frames[0];
        auto* next = &frames[1];
        position->export_image(*image);
        report.status = MatchStatus::error;
        while (!image->closed) {
            if (image->turn > max_turns) {
                report.status = MatchStatus::turn_limit;
                break;
            }
            const int actor = position->actor();
            const int decision_kind = code(position->current_decision());
            if (report.decisions[actor] >= max_decisions) {
                report.status = MatchStatus::decision_limit;
                break;
            }
            const auto started = observer ? Clock::now() : Clock::time_point{};
            int count = 0;
            PriorityAction action{};
            position->enumerate([&](PriorityAction candidate) {
                if (!count) action = candidate;
                ++count;
            });
            if (!count) break;
            SampledSearchResult search{};
            std::size_t root_count = 0;
            if (count > 1 && policies[actor]) {
                if (!cards_modular_choose(policies[actor].get(), position.get(), &action)) break;
            } else if (count > 1) {
                auto& config = configs[actor];
                config.knowledge = knowledge;
                const auto backend = agents[actor].backend;
                if (report_roots && backend != SearchBackend::perfect_information) {
                    root_rows.resize(count);
                    if (!cards_priority_search_report(position.get(), &config, backend, &search,
                                                      root_rows.data(), root_rows.size(), &root_count)
                            || root_count > root_rows.size()) break;
                } else if (!cards_priority_choose_search(position.get(), &config, backend, &search)) {
                    break;
                }
                ++config.seed;
                action = search.search.choice;
                ++report.searches[actor];
                report.advances[actor] += search.search.advances;
                report.trajectories[actor] += search.search.trajectories;
            }
            const auto elapsed = observer
                ? std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count() : 0;
            if (!cards_priority_apply_with_history(position.get(), action, history.get(), &knowledge, image, next)) break;
            cards_priority_clear_undo(position.get());
            ++report.decisions[actor];
            if (observer) {
                const NativeDecisionEvent event{image->turn, image->phase, decision_kind, actor, count, action, elapsed,
                    search.search.trajectories, search.search.advances, search.search.nodes,
                    search.covered_actions, search.root_actions, root_count ? root_rows.data() : nullptr, root_count,
                    search.neural_priors, search.heuristic_priors, search.neural_values, search.heuristic_values,
                    search.history_attempts, search.history_advances, search.history_worlds,
                    search.history_candidates, search.history_draws};
                if (!observer(context, &event)) {
                    report.status = MatchStatus::aborted;
                    break;
                }
            }
            std::swap(image, next);
        }
        report.turn = position->fields[turn];
        report.lost_players = position->fields[lost_players];
        if (image->closed == code(Stop::loss) && report.status != MatchStatus::aborted) {
            report.status = report.lost_players == 3 ? MatchStatus::draw : MatchStatus::win;
        }
        *output = report;
        return 1;
    } catch (...) {
        report.status = MatchStatus::error;
        *output = report;
        return 1;
    }
}
