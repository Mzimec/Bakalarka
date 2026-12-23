/*!
 * @file native_match.cpp
 * @brief Dispatch native agents and drive matches to a game or budget limit.
 *
 * Creates a game, dispatches each pending decision to the agent for that seat and records
 * moves into the search history. The caller supplies match limits and can observe decisions as they occur.
 */
#include "../engine/priority_state.hpp"
#include "../ai/cast_scheduler.hpp"
#include "../ai/root_gumbel.hpp"
#include "../model/encoder.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <string_view>

using namespace cards::detail;

#ifdef CARDS_P57_PROFILE
#include "../ai/frontier_profile.hpp"
// Borrowed roots live only for the synchronous callback. The probe uses its own model.
using FrontierProbe = void(*)(const PriorityPosition*, const SampledSearchConfig*, int, int, int, int, int, int);
static thread_local FrontierProbe frontier_probe{};
#ifdef CARDS_P58B_ALLOCATION_DIAGNOSTICS
extern "C" CARDS_API int cards_frontier_board_allocation_probe(
        p57::BoardAllocationWork* work, std::size_t bytes) noexcept {
    if (bytes != sizeof(p57::BoardAllocationWork)) return 0;
    p57::board_allocations = work;
    return 1;
}
#endif
extern "C" CARDS_API std::size_t cards_frontier_probe_size() { return sizeof(p57::Work); }
extern "C" CARDS_API void cards_frontier_probe_install(FrontierProbe fn) { frontier_probe=fn; }
extern "C" CARDS_API int cards_frontier_probe_run(const PriorityPosition* pos, const SampledSearchConfig* driver,
        const PooledModel* model, int iterations, int ms, int instrument, p57::Work* work,
        NativeTimedDepthWork* depth, std::uint64_t* elapsed, int* visits, int capacity) noexcept {
    if (!pos || !driver || !model || !work || !depth || !elapsed || !visits || capacity<1
        || iterations<driver->worlds || iterations>65536 || ms<0 || ms>5000 || driver->worlds>64) return 0;
    try {
        auto cfg=*driver;
        cfg.model=model; cfg.iterations=iterations;
        InformationSearchResult result{};
        std::vector<PriorityAction> sequence;
        std::vector<RootActionStatistics> rows;
        NativeRootWorldWork exposure{};
        *depth={}; *work={};
        const auto start=p57::Clock::now(), deadline=start+std::chrono::milliseconds(ms);
        p57::active=instrument ? work : nullptr;
        p57::cache_active=work;
        const bool ok=information_search(*pos,cfg,result,&rows,SearchBackend::ismcts_final_neural_bounded,
            &sequence,nullptr,0,nullptr,nullptr,nullptr,ms ? &deadline : nullptr,true,nullptr,nullptr,nullptr,0,1,
            nullptr,nullptr,nullptr,default_ranked_random_candidates,nullptr,nullptr,{0,0,1},nullptr,nullptr,
            neural_default_forward,1.,nullptr,nullptr,nullptr,-1,1.,1.,true,4,nullptr,nullptr,nullptr,nullptr,
            1,nullptr,nullptr,nullptr,&exposure,nullptr,0,nullptr,depth);
        p57::active=nullptr;
        p57::cache_active=nullptr;
        *elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(p57::Clock::now()-start).count();
        if (!ok || rows.empty() || rows.size()>static_cast<std::size_t>(capacity)) return 0;
        for (std::size_t i=0;i<rows.size();++i) visits[i]=rows[i].visits;
        return static_cast<int>(rows.size());
    } catch (...) { p57::active=nullptr; p57::cache_active=nullptr; return 0; }
}
#endif

namespace {
bool valid_candidate_options(const CandidateSearchOptions& options) noexcept {
    const auto valid_width = [](int width) { return !width || (width >= 2 && width <= 64); };
    return valid_width(options.root_random_width) && valid_width(options.internal_random_width)
        && (options.cache_menus == 0 || options.cache_menus == 1);
}

bool valid_mode_options(int mode, const CandidateSearchOptions& options) noexcept {
    return valid_root_mode(mode) && valid_candidate_options(options)
        && (!(mode == 1 || atomic_root_mode(mode)) || (!options.internal_random_width
            && (capped_atomic_root(mode) || !options.root_random_width)));
}

bool valid_calibration_options(const RootCalibrationOptions& options) noexcept {
    return options.top_k >= 0 && options.top_k <= 64
        && (options.world_aware == 0 || options.world_aware == 1)
        && options.q_scale >= 0 && options.q_scale <= 100
        && options.noise_scale >= 0 && options.noise_scale <= 10
        && (options.visit_offset == 0 || (options.visit_offset >= 1 && options.visit_offset <= 10000));
}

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

bool uses_sampled_search(const PriorityPosition& position, const SampledSearchConfig& config, SearchBackend backend) noexcept {
    return backend == SearchBackend::pimc
        || (information_backend(backend) && position.fields[phase] == code(Phase::pregame)
            && !terminal_rollout_uct(backend, config));
}

/*!
 * @brief Validate the backend, selection, model and budget combination.
 */
bool supported_agent(const MatchAgent& agent) noexcept {
    if (agent.backend == SearchBackend::modular) return !agent.model && agent.selection == SearchSelection::uct;
    if (agent.backend == SearchBackend::neural_policy) return agent.model && agent.model->schema >= 2;
    if (agent.backend == SearchBackend::perfect_information) {
        return !agent.model && agent.selection == SearchSelection::uct && agent.iterations >= 1 && agent.iterations <= 1000000
            && agent.depth >= 1 && agent.depth <= search_depth_limit;
    }
    return ((information_backend(agent.backend) && (!agent.model || information_model_backend(agent.backend)))
            || (agent.backend == SearchBackend::pimc && !agent.model))
        && valid_sampled_search_config(search_config(agent));
}

class BeliefTraining {
    static constexpr auto definitions = static_cast<std::size_t>(CardKind::count);
    using Counts = std::array<Word, definitions>;
    std::array<Counts, 2> decks{};
    std::vector<BeliefHistoryEvent> recent;
    Word initial_slots;

    static void available_mana(const PositionImage& image, Word actor, Word* available) {
        for (int color = 0; color < color_count; ++color) available[color] = image.mana[color][actor];
        for (const auto& card : std::span(image.cards).first(image.card_count)) {
            if (card.zone != code(Zone::battlefield) || card.tapped
                    || (card.owner ^ card.control_changed) != actor) continue;
            const auto& definition = cards::definition(card.copied_kind ? card.copied_kind : card.kind);
            if (definition.land()) ++available[static_cast<int>(definition.color)];
        }
    }

    static Word public_definition(const PositionImage& image, Word slot) {
        if (slot < 0 || slot >= image.card_count) return 0;
        const auto& card = image.cards[slot];
        return public_zone(static_cast<Zone>(card.zone)) ? card.kind : 0;
    }

public:
    explicit BeliefTraining(const GameConfig& game) : initial_slots(game.deck_size[0] + game.deck_size[1]) {
        int slot = 0;
        for (int seat = 0; seat < 2; ++seat) {
            for (int i = 0; i < game.deck_size[seat]; ++i) ++decks[seat][game.definitions[slot++]];
        }
        recent.reserve(belief_history_limit);
    }

    void record(const PositionImage& before, Word actor, PriorityAction action) {
        BeliefHistoryEvent event{actor, before.turn, before.phase, action.kind, 0,
                                public_definition(before, action.target), before.stack_size, {}};
        switch (static_cast<ActionKind>(action.kind)) {
        case ActionKind::cast: case ActionKind::play_land:
            event.definition = before.cards[action.card].kind;
            break;
        case ActionKind::activate: case ActionKind::attack: case ActionKind::block:
            event.definition = public_definition(before, action.card);
            if (!event.definition) return;
            break;
        case ActionKind::keep: case ActionKind::mulligan: case ActionKind::pass:
            break;
        default: return;
        }
        available_mana(before, actor, event.available_mana);
        if (action == pass_action && !before.stack_size
                && std::ranges::all_of(event.available_mana, [](Word amount) { return amount == 0; })) return;
        if (recent.size() == belief_history_limit) recent.erase(recent.begin());
        recent.push_back(event);
    }

    bool observe(NativeBeliefObserver observer, void* context, const PositionImage& image,
                 const SearchKnowledge& knowledge, const PublicHistorySummary* summary, Word actor) const {
        Counts own{}, revealed{}, hidden{};
        auto unseen = decks[1 - actor];
        BeliefObservation observation{actor, image.turn, image.phase, image.active, image.stack_size, {},
            summary, recent.data(), recent.size(), definitions, own.data(), revealed.data(), unseen.data()};
        for (int seat = 0; seat < 2; ++seat) {
            observation.players[seat][0] = image.life[seat];
            available_mana(image, seat, observation.players[seat] + 3);
        }
        for (Word slot = 0; slot < image.card_count; ++slot) {
            const auto& card = image.cards[slot];
            if (!cards::valid_definition(card.kind)) continue;
            const auto zone = static_cast<Zone>(card.zone);
            observation.players[card.owner][1] += zone == Zone::hand;
            observation.players[card.owner][2] += zone == Zone::library;
            if (card.owner == actor) {
                if (zone == Zone::hand) ++own[card.kind];
                continue;
            }
            const bool known = zone == Zone::hand && (knowledge.public_hand[block(slot)] & bit(slot));
            if (known) ++revealed[card.kind];
            if (known || public_zone(zone)) {
                // Tokens created after setup do not consume an original deck copy.
                if (slot < initial_slots) --unseen[card.kind];
            } else if (zone == Zone::hand) {
                ++hidden[card.kind];
            }
        }
        return observer(context, &observation, hidden.data()) != 0;
    }
};
}

int cards_definition_id(const char* name, std::size_t size) noexcept {
    if (!name) return 0;
    const auto found = std::find(cards::names.begin(), cards::names.end(), std::string_view(name, size));
    return found == cards::names.end() ? 0 : static_cast<int>(found - cards::names.begin()) + 1;
}

/*!
 * @brief Dispatch the chosen search backend, using sampled search during pregame.
 *
 * Dispatches to the requested search backend and reports the result at the live root.
 */
int cards_priority_choose_search(PriorityPosition* position, const SampledSearchConfig* config,
                                SearchBackend backend, SampledSearchResult* output) noexcept {
    if (!position || !config || !output
            || (config->model && !information_model_backend(backend))) return 0;
    if (backend == SearchBackend::perfect_information) {
        if (config->selection != SearchSelection::uct) return 0;
        SampledSearchResult result{};
        if (!cards_priority_search(position, config->iterations, config->depth, &result.search)) return 0;
        *output = result;
        return 1;
    }
    if (uses_sampled_search(*position, *config, backend)) {
        if (!valid_sampled_search_config(*config)) return 0;
        const auto sampled = pregame_config(*config);
        return cards_priority_sampled_search(position, &sampled, output);
    }
    if (!information_backend(backend) || !valid_sampled_search_config(*config)) return 0;
    try {
        InformationSearchResult result{};
        if (!information_search(*position, *config, result, nullptr, backend)) return 0;
        *output = result.summary;
        return 1;
    } catch (...) {
        return 0;
    }
}

static int choose_plan(PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count, int random_candidates) noexcept {
    if (!position || !config || !output || !plan || !count || !capacity) return 0;
    if (!information_backend(backend) || uses_sampled_search(*position, *config, backend)) {
        if (!cards_priority_choose_search(position, config, backend, output)) return 0;
        plan[0] = output->search.choice;
        *count = 1;
        return 1;
    }
    if ((config->model && !information_model_backend(backend)) || !valid_sampled_search_config(*config)) return 0;
    try {
        InformationSearchResult result{};
        std::vector<PriorityAction> sequence;
        if (!information_search(*position, *config, result, nullptr, backend, &sequence,
                                nullptr, 0, nullptr, nullptr, nullptr, nullptr, true,
                                nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr, random_candidates)) return 0;
        *count = sequence.size();
        if (sequence.size() > capacity) return 0;
        std::copy(sequence.begin(), sequence.end(), plan);
        *output = result.summary;
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_choose_plan(PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count) noexcept {
    return choose_plan(position, config, backend, output, plan, capacity, count, default_ranked_random_candidates);
}

static int candidate_search(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count, CandidateSearchWork* work, NeuralSearchWork* neural_work, int forward_options) noexcept {
    if (!position || !config || !options || !output || !plan || !capacity || !count
            || !valid_sampled_search_config(*config) || !valid_candidate_options(*options)) return 0;
    try {
        if (work) *work = {};
        InformationSearchResult result{};
        std::vector<PriorityAction> sequence;
        if (!information_search(*position, *config, result, nullptr, SearchBackend::ismcts_final_neural_bounded,
                                &sequence, nullptr, 0, nullptr, nullptr, nullptr, nullptr, true,
                                nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr,
                                default_ranked_random_candidates, nullptr, nullptr, *options, work,
                                neural_work, forward_options)
                || sequence.size() > capacity) return 0;
        *output = result.summary;
        *count = sequence.size();
        std::copy(sequence.begin(), sequence.end(), plan);
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_priority_candidate_search(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count, CandidateSearchWork* work) noexcept {
    return candidate_search(position, config, options, output, plan, capacity, count, work, nullptr, neural_default_forward);
}

int cards_priority_root_calibration(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, int mode, const RootCalibrationOptions* calibration,
        SampledSearchResult* output, PriorityAction* plan, std::size_t capacity, std::size_t* count,
        RootCalibrationRow* rows, std::size_t row_capacity, std::size_t* row_count,
        NativeNeuralFailure* failure) noexcept {
    if (!failure || !count || !row_count) return 0;
    *failure = {};
    *count = *row_count = 0;
    if (!position || !config || !options || !calibration || !output || !plan || !capacity || !rows || !row_capacity
            || !valid_sampled_search_config(*config) || !valid_candidate_options(*options)
            || (mode != 0 && mode != 1 && mode != 4 && mode != 5 && mode != 6 && !atomic_root_mode(mode))
            || !valid_mode_options(mode, *options)
            || !valid_calibration_options(*calibration)) return 0;
    try {
        InformationSearchResult result{};
        std::vector<PriorityAction> sequence;
        std::vector<RootCalibrationRow> diagnostics;
        if (!information_search(*position, *config, result, nullptr, SearchBackend::ismcts_final_neural_bounded,
                &sequence, nullptr, 0, nullptr, nullptr, nullptr, nullptr, true,
                nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr,
                default_ranked_random_candidates, nullptr, nullptr, *options, nullptr,
                nullptr, neural_default_forward, 1.0, nullptr, nullptr, nullptr, -1, 1.0, 1.0,
                true, mode, calibration, &diagnostics)
                || sequence.size() > capacity || diagnostics.size() > row_capacity) return 0;
        *output = result.summary;
        *count = sequence.size();
        *row_count = diagnostics.size();
        std::copy(sequence.begin(), sequence.end(), plan);
        std::copy(diagnostics.begin(), diagnostics.end(), rows);
        return 1;
    } catch (const NativeNeuralFailure& error) {
        *failure = error;
        return 0;
    } catch (...) {
        return 0;
    }
}

int cards_priority_fixed_teacher(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, SampledSearchResult* output, RootActionStatistics* rows,
        double* probabilities, std::size_t capacity, std::size_t* count,
        std::uint64_t* world_fingerprint, NativeNeuralFailure* failure) noexcept {
    if (!failure || !count || !world_fingerprint) return 0;
    *failure = {};
    *count = 0;
    *world_fingerprint = 0;
    if (!position || !config || !options || !output || !rows || !probabilities || !capacity
            || !valid_sampled_search_config(*config) || !valid_candidate_options(*options)) return 0;
    try {
        InformationSearchResult result{};
        std::vector<PriorityAction> sequence;
        std::vector<RootActionStatistics> statistics;
        std::vector<RootCalibrationRow> diagnostics;
        std::vector<double> policy;
        // Same compound slate and clean target construction as collection mode 11.
        if (!information_search(*position, *config, result, &statistics,
                SearchBackend::ismcts_final_neural_bounded,
                &sequence, nullptr, 0, nullptr, nullptr, nullptr, nullptr, true,
                nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr,
                default_ranked_random_candidates, nullptr, nullptr, *options, nullptr,
                nullptr, neural_default_forward, 1.0, nullptr, nullptr, nullptr, -1, 1.0, 1.0,
                true, 4, nullptr, &diagnostics, &policy)
                || statistics.empty() || statistics.size() > capacity || policy.size() != statistics.size()
                || diagnostics.empty() || sequence.empty()
                || result.summary.search.trajectories != config->iterations
                || result.summary.heuristic_priors || result.summary.heuristic_values) return 0;
        *output = result.summary;
        *world_fingerprint = diagnostics.front().world_fingerprint;
        std::copy(statistics.begin(), statistics.end(), rows);
        std::copy(policy.begin(), policy.end(), probabilities);
        *count = statistics.size();
        return 1;
    } catch (const NativeNeuralFailure& error) {
        *failure = error;
        return 0;
    } catch (...) {
        return 0;
    }
}

int cards_priority_neural_search_v2(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, int forward_options, SampledSearchResult* output, PriorityAction* plan,
        std::size_t capacity, std::size_t* count, NeuralSearchWork* work) noexcept {
    if (!config || !config->model || config->model->schema != 4
            || (forward_options & ~(neural_repeat_board | neural_default_forward | neural_detailed_profile
                                    | neural_cache_argument_subtrees))) return 0;
    if (work) *work = {};
    return candidate_search(position, config, options, output, plan, capacity, count, work ? &work->search : nullptr,
                            work, forward_options);
}

int cards_priority_neural_search(const PriorityPosition* position, const SampledSearchConfig* config,
        const CandidateSearchOptions* options, int forward_options, SampledSearchResult* output, PriorityAction* plan,
        std::size_t capacity, std::size_t* count, NeuralSearchWorkV1* work) noexcept {
    if (!work) return cards_priority_neural_search_v2(position, config, options, forward_options, output, plan, capacity, count, nullptr);
    NeuralSearchWork detail{};
    const auto status = cards_priority_neural_search_v2(position, config, options, forward_options, output, plan, capacity, count, &detail);
    static_assert(sizeof(work->forward) == offsetof(NeuralForwardWork, requirement_features));
    work->search = detail.search;
    std::memcpy(&work->forward, &detail.forward, sizeof(work->forward));
    work->leaf_predictions = detail.leaf_predictions;
    work->unique_leaf_inputs = detail.unique_leaf_inputs;
    work->policy_leaf_overlap = detail.policy_leaf_overlap;
    work->leaf_calls_with_prior_value = detail.leaf_calls_with_prior_value;
    work->trajectory_paths_fingerprint = detail.trajectory_paths_fingerprint;
    work->root_visits_fingerprint = detail.root_visits_fingerprint;
    return status;
}

int cards_priority_choose_ranked_plan(PriorityPosition* position, const SampledSearchConfig* config,
        int random_candidates, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count) noexcept {
    if (random_candidates < 0 || random_candidates > max_ranked_random_candidates) return 0;
    return choose_plan(position, config, SearchBackend::ismcts_uct_ranked_requests,
                       output, plan, capacity, count, random_candidates);
}

int cards_priority_choose_mana_plan(PriorityPosition* position, const SampledSearchConfig* config,
        int random_candidates, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
        std::size_t* count) noexcept {
    if (random_candidates < 0 || random_candidates > max_ranked_random_candidates) return 0;
    return choose_plan(position, config, SearchBackend::ismcts_uct_mana_requests,
                       output, plan, capacity, count, random_candidates);
}

/*!
 * @brief Run a search and return the root statistics supported by the selected backend.
 *
 * Collects the search result and, when supported, the statistics for root actions.
 */
static int search_report(const PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, SampledSearchResult* output, RootActionStatistics* rows,
        std::size_t capacity, std::size_t* count, int random_candidates,
        const SelfPlayExploration* exploration = nullptr) noexcept {
    if (!position || !config || !output || !count || !valid_sampled_search_config(*config)
            || (config->model && !information_model_backend(backend))) return 0;
    try {
        std::vector<RootActionStatistics> results;
        if (uses_sampled_search(*position, *config, backend)) {
            const auto sampled = pregame_config(*config);
            if (!sampled_search(*position, sampled, *output, &results)) return 0;
        } else if (information_backend(backend)) {
            InformationSearchResult search{};
            std::vector<PriorityAction> sequence;
            auto* plan = backend == SearchBackend::ismcts_uct_uniform_mana ? &sequence : nullptr;
            if (!information_search(*position, *config, search, &results, backend,
                                    plan, nullptr, 0, nullptr, nullptr, nullptr, nullptr, false,
                                    nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr, random_candidates, exploration)) return 0;
            *output = search.summary;
            if (plan && !sequence.empty()) output->search.choice = sequence.back();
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

int cards_priority_search_report(const PriorityPosition* position, const SampledSearchConfig* config,
        SearchBackend backend, SampledSearchResult* output, RootActionStatistics* rows, std::size_t capacity,
        std::size_t* count) noexcept {
    return search_report(position, config, backend, output, rows, capacity, count, default_ranked_random_candidates);
}

int cards_priority_ranked_search_report(const PriorityPosition* position, const SampledSearchConfig* config,
        int random_candidates, SampledSearchResult* output, RootActionStatistics* rows, std::size_t capacity,
        std::size_t* count) noexcept {
    if (random_candidates < 0 || random_candidates > max_ranked_random_candidates) return 0;
    return search_report(position, config, SearchBackend::ismcts_uct_ranked_requests,
                         output, rows, capacity, count, random_candidates);
}

PriorityAction cards::detail::sample_root_visits(std::span<const RootActionStatistics> rows, PriorityAction fallback,
        std::uint32_t seed, double temperature) {
    const auto maximum = std::ranges::max_element(rows, {}, &RootActionStatistics::visits);
    if (maximum == rows.end() || maximum->visits <= 0) return fallback;
    std::vector<double> weights;
    weights.reserve(rows.size());
    for (const auto& row : rows) {
        weights.push_back(row.visits > 0 ? std::pow(double(row.visits) / maximum->visits, 1.0 / temperature) : 0.0);
    }
    std::mt19937 move_rng(seed ^ 0x7be2711dU);
    std::discrete_distribution<std::size_t> draw(weights.begin(), weights.end());
    return rows[draw(move_rng)].action;
}

/*!
 * @brief Run a native match with configurable agents, recording timings and committing real moves.
 * When supplied, the callback receives each committed move.
 *
 * Each seat can use a different backend. IS-MCTS seats share the same record
 * of committed moves as evidence for sampling.
 */
// The labels borrow the exact pre-commit position and information set. All
// diagnostics have their own config, search tree and random stream. They do
// not contribute to match counters or supply the committed action.
struct UctTeacherSession {
    std::span<const UctTeacherWorldLane> lanes;
    std::span<const std::int32_t> root_indices;
    NativeUctTeacherObserver observer;
    int seen = 0;
    std::size_t sampled = 0;
    std::span<const NeuralRootLane> neural_lanes{};
    int cache_menus = 0;
    const PooledModel* neural_model = nullptr;
    NativeNeuralRootObserver neural_observer = nullptr;
    const RootCalibrationOptions* neural_settings = nullptr;
    NativeMenuCostObserver menu_observer = nullptr;
    NativePrefilterObserver prefilter_observer = nullptr;
    const std::int32_t* prefilter_caps = nullptr;

    bool observe(const PriorityPosition& position, const SampledSearchConfig& driver,
                 int id, int turn, int phase, int decision, int actor, void* context) {
        // Neural comparisons intentionally use only post-pregame searched roots,
        // even if the driver model supports a learned opening.
        if (!neural_lanes.empty() && phase == code(Phase::pregame)) return true;
        const auto index = seen++;
        if (sampled >= root_indices.size() || index != root_indices[sampled]) return true;
        ++sampled;
        // The driver seed advances per seat. Mix the full root id as well so
        // different seats/roots do not accidentally reuse the same stream.
        const auto base = static_cast<std::uint32_t>(random_word(driver.seed ^ 0xb951ad73U, id));
        const bool neural = !neural_lanes.empty();
        const auto count = neural ? neural_lanes.size() : lanes.size();
        for (std::size_t j = 0; j < count; ++j) {
            // Rotate the lane order across roots to distribute first-use costs.
            const auto i = (menu_observer || prefilter_observer) ? (j + static_cast<std::size_t>(index)) % count : j;
            auto config = driver;
            const auto iterations = neural ? neural_lanes[i].iterations : lanes[i].iterations;
            const auto worlds = neural ? neural_lanes[i].worlds : lanes[i].worlds;
            const auto stream = neural ? neural_lanes[i].stream : lanes[i].stream;
            const auto mode = neural ? neural_lanes[i].mode : 0;
            const CandidateSearchOptions options = neural
                ? CandidateSearchOptions{neural_lanes[i].root_width, 0, cache_menus} : CandidateSearchOptions{};
            config.iterations = iterations;
            if (neural) {
                config.model = neural_model;
                config.selection = SearchSelection::neural_puct;
            }
            if (worlds) config.worlds = worlds;
            config.seed = base ^ (0x9e3779b9U * (stream + 1U));
            InformationSearchResult result{};
            RolloutStatistics work{};
            std::vector<PriorityAction> plan;
            std::vector<RootCalibrationRow> rows, cost_rows;
            const bool cost_probe = menu_observer || prefilter_observer;
            const auto cap = prefilter_caps ? prefilter_caps[i] : 0;
            const auto run = [&](InformationSearchResult& target, std::vector<PriorityAction>& sequence,
                                 RolloutStatistics& rollout, CandidateSearchWork* profile,
                                 NativeMenuWidthWork* widths, NativePrefilterWork* reduction = nullptr) {
                return information_search(position, config, target, nullptr, neural
                        ? SearchBackend::ismcts_final_neural_bounded : SearchBackend::ismcts_uct_uniform_mana,
                        &sequence, nullptr, 0, nullptr, nullptr, &rollout, nullptr, true,
                        nullptr, nullptr, nullptr, 0, 1, nullptr, nullptr, nullptr,
                        default_ranked_random_candidates, nullptr, nullptr, options, profile, nullptr,
                        neural_default_forward, 1.0, nullptr, nullptr, nullptr,
                        neural ? id : -1, 1.0, 1.0, neural, mode,
                        neural_settings && gumbel_root_mode(mode) ? &neural_settings[i] : nullptr,
                        cost_probe ? (reduction ? &cost_rows : nullptr) : &rows,
                        nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                        nullptr, widths, cap, reduction);
            };
            const auto start = std::chrono::steady_clock::now();
            bool ok = false;
            NativeNeuralFailure failure{};
            try {
                ok = run(result, plan, work, nullptr, nullptr);
            } catch (const NativeNeuralFailure& error) {
                if (!neural) throw;
                failure = error;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            if (cost_probe) {
                NativeMenuCostProbe diagnostic{};
                NativePrefilterWork reduction{};
                diagnostic.probe.sample = {id, turn, phase, decision, actor, static_cast<int>(i),
                    config.iterations, config.seed, result.summary, work, elapsed, nullptr, 0};
                if (ok) {
                    InformationSearchResult profiled{};
                    RolloutStatistics profiled_rollout{};
                    std::vector<PriorityAction> profiled_plan;
                    const auto profiled_start = std::chrono::steady_clock::now();
                    try {
                        ok = run(profiled, profiled_plan, profiled_rollout, &diagnostic.work, &diagnostic.widths,
                                 prefilter_observer ? &reduction : nullptr);
                    } catch (const NativeNeuralFailure& error) {
                        failure = error;
                        ok = false;
                    }
                    diagnostic.profile_elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - profiled_start).count();
                    if (ok) {
                        const auto& a = result.summary;
                        const auto& b = profiled.summary;
                        const auto counters = [](const SampledSearchResult& r) {
                            return std::tuple{r.search.choice, r.search.trajectories, r.search.nodes,
                                r.search.advances, r.search.max_undo, r.worlds, r.root_actions,
                                r.covered_actions, r.mean_value, r.neural_priors, r.heuristic_priors,
                                r.neural_values, r.heuristic_values, r.history_attempts,
                                r.history_advances, r.history_worlds, r.history_candidates, r.history_draws};
                        };
                        if (counters(a) != counters(b) || plan != profiled_plan
                                || profiled_rollout.runs || work.runs) return false;
                        if (prefilter_observer) {
                            diagnostic.probe.sample.rows = cost_rows.data();
                            diagnostic.probe.sample.row_count = cost_rows.size();
                        }
                    }
                }
                diagnostic.probe.status = ok ? 0 : failure.kind ? 2 : 1;
                diagnostic.probe.failure = failure;
                // Do not publish partial counters on rejected lanes.
                if (!ok) {
                    diagnostic.probe.sample.result = {};
                    diagnostic.probe.sample.rollouts = {};
                    diagnostic.work = {};
                    diagnostic.widths = {};
                    reduction = {};
                }
                if (prefilter_observer) {
                    if (!prefilter_observer(context, &diagnostic, &reduction)) return false;
                } else if (!menu_observer(context, &diagnostic)) return false;
                continue;
            }
            if (!ok) {
                if (!neural) return false;
                // Preserve paired scheduling and the untouched driver, but
                // never publish partial rows or synthesize a replacement Q.
                const NeuralRootProbe rejected{{id, turn, phase, decision, actor, static_cast<int>(i),
                    config.iterations, config.seed, {}, {}, elapsed, nullptr, 0},
                    failure.kind ? 2 : 1, failure};
                if (!neural_observer(context, &rejected)) return false;
                continue;
            }
            const UctTeacherProbe sample{id, turn, phase, decision, actor, static_cast<int>(i),
                config.iterations, config.seed, result.summary, work, elapsed, rows.data(), rows.size()};
            if (neural) {
                const NeuralRootProbe accepted{sample, 0, {}};
                if (!neural_observer(context, &accepted)) return false;
            } else if (!observer(context, &sample)) return false;
        }
        return true;
    }
};

static int play_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
                      NativeMatchReport* output, NativeDecisionObserver observer, NativeTrainingObserver training,
                      void* context, Word report_roots, int external_seat = no_target,
                      NativeExternalChooser chooser = nullptr, std::int64_t budget_ns = 0,
                      NativeHistoryTrainingObserver history_training = nullptr, UctExperimentWork* experiment = nullptr,
                      UctReuseWork* reuse_work = nullptr, std::int64_t choice_budget = 0,
                      UctChoiceMatchWork* choice_match = nullptr, const UctMastBucket* mast_prior = nullptr,
                      UctMastBucket* mast_output = nullptr, int ranked_seat = no_target,
                      int random_candidates = default_ranked_random_candidates,
                      NativeBeliefObserver belief_observer = nullptr, const SelfPlayExploration* exploration = nullptr,
                      std::uint32_t exploration_seats = 0, bool tiered_budget = false,
                      const CandidateSearchOptions* candidate_options = nullptr,
                      const double* neural_leaf_weights = nullptr,
                      NativeLeafScoreObserver leaf_observer = nullptr,
                      NativeLeafEmbeddingObserver embedding_observer = nullptr,
                      const double* value_scales = nullptr, const double* puct_multipliers = nullptr,
                      bool scaling_roots = false, NativeNeuralFailure* strict_failure = nullptr,
                      const int* candidate_modes = nullptr,
                      NativeValuePathObserver path_observer = nullptr, int path_stride = 0,
                      const PooledModel* path_model = nullptr, const PooledModel* label_model = nullptr,
                      NativeValueDistillationObserver label_observer = nullptr,
                      UctTeacherSession* teacher_probe = nullptr,
                      const RootCalibrationOptions* match_calibration = nullptr,
                      int calibration_opening_iterations = 0,
                      int calibration_opening_worlds = 0,
                      NativeWorldAllocationWork* world_work = nullptr,
                      NativeTimedDepthWork* timed_depth = nullptr,
                      const PooledModel* const* opening_models = nullptr,
                      int fixed_opening_iterations = 0,
                      NativeTimedDepthWork* opening_depth = nullptr) noexcept {
    if (!game || !agents || !output || max_turns < 1 || max_decisions < 1
            || (report_roots != 0 && (report_roots != 1 || !(observer || training || history_training)))
            || (external_seat != 0 && !supported_agent(agents[0]))
            || (external_seat != 1 && !supported_agent(agents[1]))) return 0;

    NativeMatchReport report{};
    report.status = MatchStatus::unsupported;
    for (int i = 0; i < 2; ++i) {
        if (i != external_seat && agents[i].model && !cards_native_model_matches_game(agents[i].model, game)) {
            *output = report;
            return 1;
        }
    }
    const auto position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>(
        [&] {
            if (external_seat == no_target && (agents[0].backend == SearchBackend::ismcts_uct_uniform_mana
                    || agents[1].backend == SearchBackend::ismcts_uct_uniform_mana
                    || agents[0].backend == SearchBackend::ismcts_uct_mana_requests
                    || agents[1].backend == SearchBackend::ismcts_uct_mana_requests
                    || bounded_backend(agents[0].backend) || bounded_backend(agents[1].backend))) {
                auto settings = *game;
                settings.menu_flags |= MenuFlag::offer_mana;
                return cards_start_game(&settings);
            }
            return cards_start_game(game);
        }(), &cards_priority_destroy);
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
            if (i == external_seat || agents[i].backend != SearchBackend::modular) continue;
            policies[i].reset(cards_modular_create());
            if (!policies[i]) throw std::bad_alloc{};
        }
        const auto observes_history = [&](int seat) {
            return external_seat != seat && (information_backend(agents[seat].backend)
                || agents[seat].backend == SearchBackend::neural_policy);
        };
        const bool track_history = history_training || belief_observer || observes_history(0) || observes_history(1);
        std::unique_ptr<SearchHistory, decltype(&cards_priority_history_destroy)> history(
            track_history ? cards_priority_history_create() : nullptr, &cards_priority_history_destroy);
        if (track_history && !history) throw std::bad_alloc{};
        if (history_training || belief_observer || (teacher_probe && teacher_probe->neural_model
                && teacher_probe->neural_model->encode_history))
            cards_priority_history_enable_features(history.get());
        std::optional<BeliefTraining> belief;
        if (belief_observer) belief.emplace(*game);
        for (int seat = 0; seat < 2; ++seat) {
            if (seat != external_seat && agents[seat].model && agents[seat].model->encode_history) {
                cards_priority_history_enable_features(history.get());
            }
        }
        for (auto& config : configs) config.history = history.get();
        configs[0].seed = game->seed ^ 0x243f6a88U;
        configs[1].seed = game->seed ^ 0x85a308d3U;
        std::array<PositionImage, 2> frames{};
        std::vector<RootActionStatistics> root_rows;
        std::vector<double> improved_policy;
        std::vector<PriorityAction> plan;
        std::vector<PriorityAction> external_menu;
        std::unique_ptr<PooledInference> direct_policy;
        std::array<CastScheduler, 2> schedulers;
        std::size_t next_action = 0;
        int bounded_plan_actor = no_target;
        std::uint32_t budget_cursor = 0;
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
            if (bounded_plan_actor != no_target && next_action < plan.size()
                    && (actor != bounded_plan_actor || !position->legal(plan[next_action]))) {
                plan.clear();
            }
            if (report.decisions[actor] >= max_decisions) {
                report.status = MatchStatus::decision_limit;
                break;
            }
            if (belief && decision_kind == code(Decision::priority) && image->phase != code(Phase::pregame)
                    && !belief->observe(belief_observer, context, *image, knowledge,
                                        cards_priority_public_history(history.get(), position.get()), actor)) {
                report.status = MatchStatus::aborted;
                break;
            }
            const auto started = observer || budget_ns ? Clock::now() : Clock::time_point{};
            const bool policy_only = actor != external_seat && agents[actor].backend == SearchBackend::neural_policy;
            int count = 0;
            PriorityAction action{};
            external_menu.clear();
            bool mana_only = true, offers_mana = false;
            const bool neural_opening = strict_failure && image->phase == code(Phase::pregame)
                && agents[actor].model && agents[actor].model->pregame_features;
            // The calibrated arena shares precisely the same opening policy,
            // including the budget for asymmetric post-pregame comparisons.
            const bool calibrated_opening = match_calibration && image->phase == code(Phase::pregame);
            const int collection_mode = calibrated_opening ? 1 :
                candidate_modes && (image->phase != code(Phase::pregame) || neural_opening)
                ? candidate_modes[actor] : 0;
            const bool completed_target = collection_mode == 11 || collection_mode == 12;
            const int candidate_mode = collection_mode == 11 ? 4 : collection_mode == 12 ? 8 : collection_mode;
            // Every Gumbel preset must use exactly its matched PUCT enumeration.
            const int slate_mode = gumbel_root_mode(candidate_mode) || atomic_root_mode(candidate_mode)
                ? gumbel_base_mode(candidate_mode) : candidate_mode;
            const bool full_menu = slate_mode || actor == external_seat || (!policies[actor]
                && (agents[actor].backend == SearchBackend::ismcts_uct_legal
                    || agents[actor].backend == SearchBackend::ismcts_uct_solved
                    || agents[actor].backend == SearchBackend::ismcts_uct_staged_amaf_legal));
            if (full_menu) {
                position->enumerate([&](PriorityAction candidate) {
                    if (actor != external_seat && candidate.kind == code(ActionKind::concede)) return;
                    if (!count) action = candidate;
                    ++count;
                    if (actor == external_seat) external_menu.push_back(candidate);
                    if (tiered_budget && actor != external_seat) {
                        const bool mana_action = candidate.kind == code(ActionKind::tap_mana)
                            || (candidate.kind == code(ActionKind::activate)
                                && cards::definition(position->catalog_id(candidate.card)).activations[
                                    cards::activation_index(candidate.ability)].mana);
                        offers_mana |= mana_action;
                        mana_only &= mana_action || candidate.kind == code(ActionKind::pass);
                    }
                });
            } else {
                position->enumerate_sampled_search([&](PriorityAction candidate) {
                    if (!count) action = candidate;
                    ++count;
                    if (policy_only) external_menu.push_back(candidate);
                    if (tiered_budget) {
                        const bool mana_action = candidate.kind == code(ActionKind::tap_mana)
                            || (candidate.kind == code(ActionKind::activate)
                                && cards::definition(position->catalog_id(candidate.card)).activations[
                                    cards::activation_index(candidate.ability)].mana);
                        offers_mana |= mana_action;
                        mana_only &= mana_action || candidate.kind == code(ActionKind::pass);
                    }
                });
            }
            if (!count) break;
            SampledSearchResult search{};
            PriorityAction policy_choice{};
            std::size_t root_count = 0;
            std::uint32_t budget_flags = 0;
            // A singleton legal menu already gives the move. Ask an agent only when there is a choice.
            if (next_action < plan.size()) {
                action = plan[next_action++];
            } else if (actor == external_seat) {
                if (count > 1) {
                    const int index = chooser(context, position.get(), image, &knowledge, actor,
                                              external_menu.data(), external_menu.size());
                    if (index < 0 || index >= count) {
                        report.status = MatchStatus::aborted;
                        break;
                    }
                    action = external_menu[index];
                }
            } else if (const auto scheduled = schedulers[actor].reuse(*image, [&](auto emit) { position->enumerate(emit); })) {
                action = *scheduled;
            } else if (count > 1 && policies[actor]) {
                if (!cards_modular_choose(policies[actor].get(), position.get(), &action)) break;
            } else if (count > 1 && policy_only) {
                if (image->phase == code(Phase::pregame)) {
                    if (auto keep = std::ranges::find(external_menu, code(ActionKind::keep), &PriorityAction::kind);
                            keep != external_menu.end()) action = *keep;
                } else {
                    if (!direct_policy) direct_policy = std::make_unique<PooledInference>();
                    if (direct_policy->predict(*agents[actor].model, *position, actor, knowledge, external_menu,
                                               cards_priority_public_history(history.get(), position.get()))
                            && std::ranges::all_of(direct_policy->logits, [](double score) { return std::isfinite(score); })) {
                        action = external_menu[std::ranges::max_element(direct_policy->logits) - direct_policy->logits.begin()];
                        search.neural_priors = 1;
                    } else {
                        action = *std::ranges::max_element(external_menu, {}, [&](const auto& candidate) {
                            return position->prior_score(candidate);
                        });
                        search.heuristic_priors = 1;
                    }
                }
            } else if (count > 1) {
                auto& config = configs[actor];
                const bool fixed_opening = opening_models && image->phase == code(Phase::pregame);
                // Keep the search seed/history continuous; change only the
                // model and iteration budget, never mutate shared model state.
                if (opening_models) {
                    config.model = fixed_opening ? opening_models[actor] : agents[actor].model;
                    config.iterations = fixed_opening ? fixed_opening_iterations : agents[actor].iterations;
                }
                config.knowledge = knowledge;
                if (match_calibration) {
                    config.iterations = calibrated_opening ? calibration_opening_iterations : agents[actor].iterations;
                    config.worlds = calibrated_opening ? calibration_opening_worlds : agents[actor].worlds;
                }
                if (tiered_budget && image->phase != code(Phase::pregame)) {
                    int cheap = 24, expensive = 128;
                    if (mana_only && offers_mana) {
                        cheap = 8;
                        expensive = 32;
                        budget_flags = training_mana_budget;
                    } else if (decision_kind == code(Decision::attackers)) {
                        cheap = 48;
                        expensive = 256;
                        budget_flags = training_attacker_budget;
                    } else if (decision_kind == code(Decision::blockers)) {
                        budget_flags = training_blocker_budget;
                    } else if (decision_kind == code(Decision::choose_move)) {
                        // This request also covers effect-driven moves. Cleanup discard has its own request.
                        cheap = 16;
                        expensive = 64;
                        budget_flags = training_move_cost_budget;
                    } else if (decision_kind == code(Decision::priority) && actor == image->active && !image->stack_size
                            && (image->phase == code(Phase::precombat_main) || image->phase == code(Phase::postcombat_main))) {
                        cheap = 48;
                        expensive = 256;
                        budget_flags = training_main_budget;
                    }
                    // Use a stream separate from deck sampling and move exploration.
                    const bool full = bounded_random(game->seed ^ 0x7d36fbd1U, budget_cursor, 4) == 0;
                    config.iterations = full ? expensive : cheap;
                    if (!full) budget_flags |= training_cheap_search;
                }
                const auto backend = agents[actor].backend;
                const bool bounded = bounded_backend(backend);
                const auto* root_exploration = collection_mode != 12
                    && (image->phase != code(Phase::pregame) || neural_opening)
                    && (exploration_seats & (1u << actor)) && !(budget_flags & training_cheap_search)
                    ? exploration : nullptr;
                if (budget_ns && image->phase == code(Phase::pregame) && !neural_opening) {
                    auto opening = config;
                    opening.model = nullptr;
                    opening.selection = SearchSelection::uct;
                    opening.iterations = std::max(32, config.worlds);
                    const auto opening_backend = terminal_rollout_uct(backend, config) ? backend : SearchBackend::pimc;
                    if (!cards_priority_choose_search(position.get(), &opening, opening_backend, &search)) break;
                } else if (neural_opening
                           || (!report_roots && information_backend(backend) && !uses_sampled_search(*position, config, backend))
                           || backend == SearchBackend::ismcts_uct_uniform_mana
                           || ((flat_backend(backend) || bounded) && image->phase != code(Phase::pregame))) {
                    InformationSearchResult result{};
                    root_rows.clear();
                    improved_policy.clear();
                    const auto deadline = started + std::chrono::nanoseconds(budget_ns);
                    SimulatorChoiceWork choices{};
                    // Diagnostic rows do not switch the match's pregame dispatch to training mode.
                    const bool retain_rows = report_roots || (scaling_roots && bounded);
                    if (!information_search(*position, config, result, retain_rows ? &root_rows : nullptr,
                                            backend, &plan, nullptr, 0, nullptr, nullptr, nullptr,
                                            budget_ns && !fixed_opening ? &deadline : nullptr, !report_roots || bounded,
                                            reuse_work ? &reuse_work[actor].experiment : experiment ? &experiment[actor] : nullptr,
                                            nullptr, choice_match ? &choices : nullptr, choice_budget, 1,
                                            reuse_work ? &reuse_work[actor] : nullptr, mast_prior, mast_output,
                                            actor == ranked_seat ? random_candidates : default_ranked_random_candidates,
                                            bounded ? root_exploration : nullptr, bounded ? &policy_choice : nullptr,
                                            candidate_options ? candidate_options[actor] : CandidateSearchOptions{},
                                            nullptr, nullptr, neural_default_forward,
                                            neural_leaf_weights ? neural_leaf_weights[actor] : 1.0, leaf_observer, context,
                                            embedding_observer, report.decisions[0] + report.decisions[1],
                                            value_scales ? value_scales[actor] : 1.0,
                                            puct_multipliers ? puct_multipliers[actor] : 1.0,
                                            strict_failure != nullptr, candidate_mode,
                                            match_calibration && gumbel_root_mode(candidate_mode) && !calibrated_opening
                                                ? &match_calibration[actor] : nullptr, nullptr,
                                            completed_target ? &improved_policy : nullptr, path_observer, path_stride, path_model, label_model, label_observer,
                                            world_work ? &(image->phase == code(Phase::pregame)
                                                ? world_work->opening[actor] : world_work->postgame[actor]) : nullptr,
                                            nullptr, 0, nullptr, fixed_opening ? &opening_depth[actor]
                                                : timed_depth ? &timed_depth[actor] : nullptr)) break;
                    bounded_plan_actor = bounded ? actor : no_target;
                    search = result.summary;
                    if (choice_match) {
                        auto& row = choice_match[actor];
                        row.choices.tree_choices += choices.tree_choices;
                        row.choices.forced_tree_choices += choices.forced_tree_choices;
                        row.choices.rollout_choices += choices.rollout_choices;
                        row.reached_budget += choices.tree_choices + choices.forced_tree_choices + choices.rollout_choices >= choice_budget;
                        row.sampled_worlds += search.worlds;
                    }
                    root_count = root_rows.size();
                    next_action = 1;
                } else if (report_roots && backend != SearchBackend::perfect_information) {
                    root_rows.resize(count);
                    if (!search_report(position.get(), &config, backend, &search,
                                       root_rows.data(), root_rows.size(), &root_count,
                                       default_ranked_random_candidates, root_exploration)
                            || root_count > root_rows.size()) break;
                } else if (!cards_priority_choose_search(position.get(), &config, backend, &search)) {
                    break;
                }
                action = search.search.choice;
                if (!bounded && root_exploration && root_exploration->move_temperature > 0
                        && image->turn <= root_exploration->temperature_turns && root_count > 1) {
                    action = sample_root_visits(std::span(root_rows).first(root_count), action,
                                                config.seed, root_exploration->move_temperature);
                }
                if (teacher_probe && !teacher_probe->observe(*position, config,
                        report.decisions[0] + report.decisions[1], image->turn, image->phase,
                        decision_kind, actor, context)) {
                    report.status = MatchStatus::aborted;
                    break;
                }
#ifdef CARDS_P57_PROFILE
                if (frontier_probe && image->phase!=code(Phase::pregame) && search.search.trajectories) {
                    int battlefield=0;
                    for (int i=0;i<image->card_count;++i) battlefield+=image->cards[i].zone==code(Zone::battlefield);
                    frontier_probe(position.get(),&config,image->turn,image->phase,decision_kind,count,battlefield,image->stack_size);
                }
#endif
                ++config.seed;
                if (backend == SearchBackend::ismcts_scheduled) {
                    action = schedulers[actor].schedule(position.get(), *image, knowledge, action);
                }
                ++report.searches[actor];
                report.advances[actor] += search.search.advances;
                report.trajectories[actor] += search.search.trajectories;
            }
            const auto elapsed = observer
                ? std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count() : 0;
            const auto event = [&] {
                return NativeDecisionEvent{image->turn, image->phase, decision_kind, actor, count, action, elapsed,
                    search.search.trajectories, search.search.advances, search.search.nodes,
                    search.covered_actions, search.root_actions, root_count ? root_rows.data() : nullptr, root_count,
                    search.neural_priors, search.heuristic_priors, search.neural_values, search.heuristic_values,
                    search.history_attempts, search.history_advances, search.history_worlds,
                    search.history_candidates, search.history_draws};
            };
            if ((training || history_training) && root_count > 1
                    && (image->phase != code(Phase::pregame) || neural_opening)) {
                auto before_move = event();
                if (agents[actor].backend == SearchBackend::ismcts_uct_uniform_mana && plan.size() > 1) {
                    // The learner's action vocabulary has one row per cast or
                    // activation. The simulator still commits the payment plan.
                    before_move.action = plan.back();
                }
                if (agents[actor].backend == SearchBackend::ismcts_final_neural_bounded) before_move.action = policy_choice;
                const auto flags = (image->active == actor ? 0u : static_cast<unsigned>(training_opponent_turn))
                    | (image->stack_size ? static_cast<unsigned>(training_stack) : 0u) | budget_flags;
                if (completed_target && (!history_training || improved_policy.size() != root_count))
                    throw std::logic_error("missing completed-Q training policy");
                const NativeCompletedQEvent completed{before_move, improved_policy.data()};
                const auto* payload = completed_target ? &completed.event : &before_move;
                const int keep = history_training
                    ? history_training(context, position.get(), &knowledge, payload,
                                       cards_priority_public_history(history.get(), position.get()), flags)
                    : training(context, position.get(), &knowledge, &before_move);
                if (!keep) {
                    report.status = MatchStatus::aborted;
                    break;
                }
            }
            std::optional<SearchKnowledge> before_evidence;
            if (bounded_plan_actor != no_target && next_action < plan.size()) before_evidence = knowledge;
            if (!cards_priority_apply_with_history(position.get(), action, history.get(), &knowledge, image, next)) break;
            if (before_evidence) {
                bool new_evidence = next->random_cursor != image->random_cursor
                    || !std::ranges::equal(next->library_top, image->library_top)
                    || !std::ranges::equal(knowledge.library_top, before_evidence->library_top)
                    || !std::ranges::equal(knowledge.library_bottom, before_evidence->library_bottom);
                for (std::size_t block = 0; block < std::size(knowledge.public_hand); ++block) {
                    new_evidence |= (knowledge.public_hand[block] & ~before_evidence->public_hand[block]) != 0;
                }
                if (new_evidence) plan.clear();
            }
            if (belief) belief->record(*image, actor, action);
            for (auto& scheduler : schedulers) scheduler.observe(action, *image, *next);
            cards_priority_clear_undo(position.get());
            ++report.decisions[actor];
            if (observer) {
                const auto committed = event();
                if (!observer(context, &committed)) {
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
    } catch (const NativeNeuralFailure& failure) {
        // No move from the failed search was committed. Do not retry with a
        // heuristic, substitute a value, or emit a partial root target.
        if (strict_failure) *strict_failure = failure;
        report.turn = position->fields[turn];
        report.lost_players = position->fields[lost_players];
        report.status = MatchStatus::aborted;
        *output = report;
        return 1;
    } catch (...) {
        report.status = MatchStatus::error;
        *output = report;
        return 1;
    }
}

static int play_uct_teacher_world_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const UctTeacherWorldLane* lanes, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativeUctTeacherObserver labels) noexcept {
    if (!game || !agents || !lanes || !labels || !lane_count || lane_count > 32
            || !root_indices || !root_count || root_count > static_cast<std::size_t>(std::max(0, max_decisions))) return 0;
    for (std::size_t i = 0; i < root_count; ++i) {
        if (root_indices[i] < 0 || (i && root_indices[i] <= root_indices[i-1])) return 0;
    }
    for (int seat = 0; seat < 2; ++seat) {
        if (agents[seat].backend != SearchBackend::ismcts_uct_uniform_mana
                || agents[seat].selection != SearchSelection::uct || agents[seat].model) return 0;
        for (const auto& lane : std::span(lanes, lane_count)) {
            auto config = search_config(agents[seat]);
            config.iterations = lane.iterations;
            if (lane.worlds) config.worlds = lane.worlds;
            if (!valid_sampled_search_config(config)) return 0;
        }
    }
    UctTeacherSession probe{std::span(lanes, lane_count), std::span(root_indices, root_count), labels};
    const int ok = play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
        no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, no_target,
        default_ranked_random_candidates, nullptr, nullptr, 0, false, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, &probe);
    return ok && probe.sampled == root_count;
}

int cards_play_uct_teacher_world_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const UctTeacherWorldLane* lanes, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativeUctTeacherObserver labels) noexcept {
    if (!lanes || !lane_count || lane_count > 32) return 0;
    for (const auto& lane : std::span(lanes, lane_count)) {
        if (lane.worlds < 1) return 0;
    }
    return play_uct_teacher_world_probe(game, agents, max_turns, max_decisions, output, observer,
        context, lanes, lane_count, root_indices, root_count, labels);
}

int cards_play_uct_teacher_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const UctTeacherLane* lanes, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativeUctTeacherObserver labels) noexcept {
    if (!lanes || !lane_count || lane_count > 32) return 0;
    std::array<UctTeacherWorldLane, 32> extended{};
    for (std::size_t i = 0; i < lane_count; ++i) {
        // Zero is private to the compatibility path: retain the active seat's
        // original world count, exactly as P37 did.
        extended[i] = {lanes[i].iterations, lanes[i].stream, 0};
    }
    return play_uct_teacher_world_probe(game, agents, max_turns, max_decisions, output, observer,
        context, extended.data(), lane_count, root_indices, root_count, labels);
}

int cards_play_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
        NativeMatchReport* output, NativeDecisionObserver observer, void* context, Word report_roots) noexcept {
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, report_roots);
}

int cards_play_uct_experiment_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, UctExperimentWork* work) noexcept {
    if (!agents || !work || budget_ns < 0 || budget_ns > 60'000'000'000LL
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))) return 0;
    work[0] = work[1] = {};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, budget_ns, nullptr, work);
}

int cards_play_uct_reuse_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, UctReuseWork* work) noexcept {
    if (!agents || !work || budget_ns < 0 || budget_ns > 60'000'000'000LL
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))) return 0;
    work[0] = work[1] = {};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, budget_ns, nullptr, nullptr, work);
}

int cards_play_uct_choice_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t choice_budget, UctChoiceMatchWork* work) noexcept {
    if (!agents || !work || choice_budget < 1 || choice_budget > 10'000'000
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))) return 0;
    work[0] = work[1] = {};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, choice_budget, work);
}

int cards_play_ranked_choice_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t choice_budget, UctChoiceMatchWork* work, int ranked_seat, int random_candidates) noexcept {
    if (!agents || !work || choice_budget < 1 || choice_budget > 10'000'000
            || (ranked_seat != 0 && ranked_seat != 1)
            || (agents[ranked_seat].backend != SearchBackend::ismcts_uct_ranked_requests
                && agents[ranked_seat].backend != SearchBackend::ismcts_uct_mana_requests)
            || random_candidates < 0 || random_candidates > max_ranked_random_candidates
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))) return 0;
    work[0] = work[1] = {};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, choice_budget, work,
                      nullptr, nullptr, ranked_seat, random_candidates);
}

int cards_play_uct_choice_reuse_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t choice_budget, UctChoiceReuseWork* work) noexcept {
    if (!agents || !work || choice_budget < 1 || choice_budget > 10'000'000
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))) return 0;
    UctChoiceMatchWork choices[2]{};
    UctReuseWork reuse[2]{};
    const int ok = play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                              no_target, nullptr, 0, nullptr, nullptr, reuse, choice_budget, choices);
    for (int seat = 0; seat < 2; ++seat) work[seat] = {choices[seat], reuse[seat]};
    return ok;
}

int cards_play_uct_mast_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t choice_budget, UctChoiceMatchWork* work, const UctMastBucket* frozen,
        UctMastBucket* learned, std::size_t buckets) noexcept {
    if (!agents || !work || choice_budget < 1 || choice_budget > 10'000'000
            || (!frozen && !learned) || (frozen && learned) || buckets != cards_uct_mast_bucket_count()
            || !uniform_rollout_uct(agents[0].backend, search_config(agents[0]))
            || !uniform_rollout_uct(agents[1].backend, search_config(agents[1]))
            || (frozen && agents[0].backend != SearchBackend::ismcts_uct_mast_frozen
                && agents[1].backend != SearchBackend::ismcts_uct_mast_frozen)
            || (learned && agents[0].backend != SearchBackend::ismcts_uct_mast
                && agents[1].backend != SearchBackend::ismcts_uct_mast)) return 0;
    if (frozen && std::ranges::any_of(std::span(frozen, buckets), [](const auto& entry) {
        return !std::isfinite(entry.total) || std::abs(entry.total) > static_cast<double>(entry.count);
    })) return 0;
    work[0] = work[1] = {};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, choice_budget, work, frozen, learned);
}

int cards_play_timed_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
        NativeMatchReport* output, NativeDecisionObserver observer, void* context, std::int64_t budget_ns) noexcept {
    const auto supports_deadline = [](SearchBackend backend) {
        return backend == SearchBackend::ismcts || backend == SearchBackend::ismcts_neural_prior || final_leaf_backend(backend);
    };
    if (!agents || !supports_deadline(agents[0].backend) || !supports_deadline(agents[1].backend)
            || budget_ns < 1 || budget_ns > 60'000'000'000LL) return 0;
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, budget_ns);
}

int cards_play_candidate_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, const CandidateSearchOptions* seat_options) noexcept {
    constexpr double weights[]{1.0, 1.0};
    return cards_play_candidate_value_match(game, agents, max_turns, max_decisions, output, observer, context,
                                            budget_ns, seat_options, weights);
}

int cards_play_candidate_value_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, const CandidateSearchOptions* seat_options, const double* neural_leaf_weights) noexcept {
    if (!agents || !seat_options || !neural_leaf_weights || budget_ns < 0 || budget_ns > 60'000'000'000LL
            || !bounded_backend(agents[0].backend) || !bounded_backend(agents[1].backend)
            || !valid_candidate_options(seat_options[0]) || !valid_candidate_options(seat_options[1])) return 0;
    for (const int seat : {0, 1}) {
        const double weight = neural_leaf_weights[seat];
        if (!(weight >= 0.0 && weight <= 1.0)) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, budget_ns, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options, neural_leaf_weights);
}

int cards_play_candidate_scaling_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const CandidateSearchOptions* seat_options, const double* value_scales,
        const double* puct_multipliers, int report_roots) noexcept {
    if (!agents || !seat_options || !value_scales || !puct_multipliers || !observer
            || (report_roots != 0 && report_roots != 1)) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        if (agents[seat].backend != SearchBackend::ismcts_final_neural_bounded || !agents[seat].model
                || cards_native_model_schema(agents[seat].model) != 5
                || !valid_candidate_options(seat_options[seat])
                || !(value_scales[seat] > 0 && value_scales[seat] <= 1)
                || !(puct_multipliers[seat] > 0 && puct_multipliers[seat] <= 16)) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, value_scales, puct_multipliers, report_roots != 0);
}

static bool valid_strict_agents(const MatchAgent* agents) noexcept {
    return agents && std::ranges::all_of(std::span(agents, 2), [](const auto& agent) {
        return agent.backend == SearchBackend::ismcts_final_neural_bounded
            && agent.selection == SearchSelection::neural_puct && agent.model
            && cards_native_model_schema(agent.model) == 5;
    });
}


static int play_neural_root_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const PooledModel* model, int cache_menus, const NeuralRootLane* lanes, std::size_t lane_count,
        const std::int32_t* root_indices, std::size_t root_count, NativeNeuralRootObserver labels,
        const RootCalibrationOptions* settings, NativeMenuCostObserver menu_labels = nullptr,
        const std::int32_t* caps = nullptr, NativePrefilterObserver prefilter_labels = nullptr) noexcept {
    if (!game || !agents || !model || cards_native_model_schema(model) != 5
            || !cards_native_model_matches_game(model, game) || !observer || (!labels && !menu_labels && !prefilter_labels)
            || (cache_menus != 0 && cache_menus != 1)
            || !lanes || !lane_count || lane_count > (settings ? 128u : 32u) || !root_indices || !root_count
            || root_count > static_cast<std::size_t>(std::max(0, max_decisions))) return 0;
    for (std::size_t i = 0; i < root_count; ++i)
        if (root_indices[i] < 0 || (i && root_indices[i] <= root_indices[i-1])) return 0;
    if (settings) {
        for (std::size_t i = 0; i < lane_count; ++i)
            if (!valid_calibration_options(settings[i])) return 0;
    }
    for (int seat = 0; seat < 2; ++seat) {
        if (agents[seat].backend != SearchBackend::ismcts_uct_uniform_mana
                || agents[seat].selection != SearchSelection::uct || agents[seat].model) return 0;
        for (std::size_t i = 0; i < lane_count; ++i) {
            const auto& lane = lanes[i];
            if (prefilter_labels) {
                if (!settings || !caps || (lane.mode != 4 && lane.mode != 6)
                        || (caps[i] && (caps[i] < 2 || caps[i] > 64))) return 0;
            } else if (menu_labels) {
                if (!settings || (lane.mode != 1 && lane.mode != 4 && lane.mode != 6 && lane.mode != 14))
                    return 0;
            } else if (lane.mode != 1 && !atomic_root_mode(lane.mode)) return 0;
            if (!valid_mode_options(lane.mode, {lane.root_width, 0, cache_menus})) return 0;
            auto config = search_config(agents[seat]);
            config.model = model;
            config.selection = SearchSelection::neural_puct;
            config.iterations = lane.iterations;
            config.worlds = lane.worlds;
            if (lane.worlds < 1 || !valid_sampled_search_config(config)) return 0;
        }
    }
    UctTeacherSession probe{{}, std::span(root_indices, root_count), nullptr, 0, 0,
        std::span(lanes, lane_count), cache_menus, model, labels, settings, menu_labels, prefilter_labels, caps};
    const int ok = play_match(game, agents, max_turns, max_decisions, output, observer, nullptr,
        context, 0, no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr,
        nullptr, 0, nullptr, nullptr, nullptr, &probe);
    return ok && probe.sampled == root_count;
}

int cards_play_neural_root_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const PooledModel* model, int cache_menus, const NeuralRootLane* lanes, std::size_t lane_count,
        const std::int32_t* root_indices, std::size_t root_count, NativeNeuralRootObserver labels) noexcept {
    return play_neural_root_probe(game, agents, max_turns, max_decisions, output, observer, context,
        model, cache_menus, lanes, lane_count, root_indices, root_count, labels, nullptr);
}

int cards_play_neural_root_calibration_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
        const RootCalibrationOptions* settings, std::size_t lane_count, const std::int32_t* root_indices,
        std::size_t root_count, NativeNeuralRootObserver labels) noexcept {
    if (!settings) return 0;
    return play_neural_root_probe(game, agents, max_turns, max_decisions, output, observer, context,
        model, cache_menus, lanes, lane_count, root_indices, root_count, labels, settings);
}

int cards_play_menu_cost_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
        const RootCalibrationOptions* settings, std::size_t lane_count, const std::int32_t* root_indices,
        std::size_t root_count, NativeMenuCostObserver labels) noexcept {
    if (!settings || !labels) return 0;
    return play_neural_root_probe(game, agents, max_turns, max_decisions, output, observer, context,
        model, cache_menus, lanes, lane_count, root_indices, root_count, nullptr, settings, labels);
}

int cards_play_prefilter_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
        const RootCalibrationOptions* settings, const std::int32_t* caps, std::size_t lane_count,
        const std::int32_t* root_indices, std::size_t root_count, NativePrefilterObserver labels) noexcept {
    if (!settings || !caps || !labels) return 0;
    return play_neural_root_probe(game, agents, max_turns, max_decisions, output, observer, context,
        model, cache_menus, lanes, lane_count, root_indices, root_count, nullptr, settings, nullptr, caps, labels);
}

int cards_play_strict_neural_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const CandidateSearchOptions* seat_options, NativeNeuralFailure* failure) noexcept {
    if (!failure) return 0;
    *failure = {};
    if (!valid_strict_agents(agents) || !seat_options || !valid_candidate_options(seat_options[0])
            || !valid_candidate_options(seat_options[1])) return 0;
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, nullptr, nullptr, false, failure);
}

int cards_play_neutral_candidate_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        const CandidateSearchOptions* seat_options, const int* seat_modes, NativeNeuralFailure* failure) noexcept {
    if (!failure) return 0;
    *failure = {};
    if (!valid_strict_agents(agents) || !seat_options || !seat_modes || !observer) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        if (!valid_mode_options(seat_modes[seat], seat_options[seat])) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, nullptr, nullptr, false, failure, seat_modes);
}

int cards_play_timed_neutral_candidate_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, NativeWorldAllocationWork* world_work, NativeTimedDepthWork* seat_depth,
        NativeNeuralFailure* failure) noexcept {
    if (failure) *failure = {};
    if (world_work) *world_work = {};
    if (seat_depth) seat_depth[0] = seat_depth[1] = {};
    if (!game || !output || !observer || !failure || !world_work || !seat_depth || !valid_strict_agents(agents)
            || budget_ns < 0 || budget_ns > 60'000'000'000LL) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        // Never dispatch an unclocked non-neural mulligan in a timed lane.
        if (!agents[seat].model->pregame_features || !valid_sampled_search_config(search_config(agents[seat]))
                || !cards_native_model_matches_game(agents[seat].model, game)) return 0;
    }
    const int modes[]{4, 4};
    const CandidateSearchOptions options[]{{0, 0, 1}, {0, 0, 1}};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
        no_target, nullptr, budget_ns, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, options,
        nullptr, nullptr, nullptr, nullptr, nullptr, false, failure, modes, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, world_work, seat_depth);
}

int cards_play_timed_opening_control_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
        std::int64_t budget_ns, NativeWorldAllocationWork* world_work, NativeTimedDepthWork* postgame_depth,
        NativeNeuralFailure* failure, const PooledModel* const* opening_models, int opening_iterations,
        NativeTimedDepthWork* opening_depth) noexcept {
    if (failure) *failure = {};
    if (world_work) *world_work = {};
    if (postgame_depth) postgame_depth[0] = postgame_depth[1] = {};
    if (opening_depth) opening_depth[0] = opening_depth[1] = {};
    if (!game || !output || !observer || !failure || !world_work || !postgame_depth || !opening_depth
            || postgame_depth == opening_depth || !valid_strict_agents(agents) || !opening_models
            || opening_models[0] == opening_models[1] || budget_ns < 0 || budget_ns > 60'000'000'000LL
            || opening_iterations < 1 || opening_iterations > 4096
            || agents[0].worlds != agents[1].worlds || agents[0].depth != agents[1].depth
            || agents[0].settlement_steps != agents[1].settlement_steps) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        const auto* opening = opening_models[seat];
        auto config = search_config(agents[seat]);
        if (!agents[seat].model->pregame_features || !valid_sampled_search_config(config)
                || !cards_native_model_matches_game(agents[seat].model, game)
                || !opening || opening == agents[0].model || opening == agents[1].model
                || cards_native_model_schema(opening) != 5 || !opening->pregame_features
                || opening->expansion_leaf_mode || opening->policy_depth != -1 || opening->internal_policy_width
                || opening->value_memo_mode != 1 || !cards_native_model_matches_game(opening, game)) return 0;
        config.model = opening;
        config.iterations = opening_iterations;
        if (!valid_sampled_search_config(config)) return 0;
    }
    const int modes[]{4, 4};
    const CandidateSearchOptions options[]{{0, 0, 1}, {0, 0, 1}};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
        no_target, nullptr, budget_ns, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, options,
        nullptr, nullptr, nullptr, nullptr, nullptr, false, failure, modes, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, world_work, postgame_depth,
        opening_models, opening_iterations, opening_depth);
}

static int play_calibrated_world_match(const GameConfig* game, const MatchAgent* agents,
        int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
        void* context, const int* seat_modes, const RootCalibrationOptions* settings,
        int opening_iterations, int opening_worlds, int cache_menus,
        NativeWorldAllocationWork* world_work, NativeNeuralFailure* failure) noexcept {
    if (world_work) *world_work = {};
    if (!failure) return 0;
    *failure = {};
    if (!game || !output || !observer || !seat_modes || !settings || !valid_strict_agents(agents)
            || agents[0].model != agents[1].model || !agents[0].model->pregame_features
            || agents[0].worlds != agents[1].worlds || agents[0].depth != agents[1].depth
            || agents[0].settlement_steps != agents[1].settlement_steps
            || (cache_menus != 0 && cache_menus != 1)
            || !cards_native_model_matches_game(agents[0].model, game)) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        auto config = search_config(agents[seat]);
        if ((seat_modes[seat] != 1 && seat_modes[seat] != 14)
                || !valid_calibration_options(settings[seat]) || !valid_sampled_search_config(config)) return 0;
        config.iterations = opening_iterations;
        config.worlds = opening_worlds;
        if (!valid_sampled_search_config(config)) return 0;
    }
    const std::array<CandidateSearchOptions, 2> options{{
        {0, 0, cache_menus}, {0, 0, cache_menus}}};
    return play_match(game, agents, max_turns, max_decisions, output, observer, nullptr, context, 0,
        no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
        no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, options.data(),
        nullptr, nullptr, nullptr, nullptr, nullptr, false, failure, seat_modes, nullptr, 0,
        nullptr, nullptr, nullptr, nullptr, settings, opening_iterations, opening_worlds, world_work);
}

int cards_play_calibrated_root_match(const GameConfig* game, const MatchAgent* agents,
        int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
        void* context, const int* seat_modes, const RootCalibrationOptions* settings,
        int opening_iterations, int cache_menus, NativeNeuralFailure* failure) noexcept {
    // Preserve the original ABI and the original P38c opening-world rule.
    return play_calibrated_world_match(game, agents, max_turns, max_decisions, output, observer,
        context, seat_modes, settings, opening_iterations, agents ? agents[0].worlds : 0,
        cache_menus, nullptr, failure);
}

int cards_play_calibrated_world_match(const GameConfig* game, const MatchAgent* agents,
        int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
        void* context, const int* seat_modes, const RootCalibrationOptions* settings,
        int opening_iterations, int opening_worlds, int cache_menus,
        NativeWorldAllocationWork* world_work, NativeNeuralFailure* failure) noexcept {
    if (!world_work) return 0;
    return play_calibrated_world_match(game, agents, max_turns, max_decisions, output, observer,
        context, seat_modes, settings, opening_iterations, opening_worlds, cache_menus, world_work, failure);
}

int cards_priority_material_score(const PriorityPosition* position, int perspective, double* score) noexcept {
    if (!position || perspective < 0 || perspective > 1 || !score) return 0;
    *score = position->material_value(perspective);
    return 1;
}

int cards_play_candidate_leaf_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
        NativeLeafScoreObserver observer, void* context) noexcept {
    if (!agents || !seat_options || !observer || !valid_candidate_options(seat_options[0])
            || !valid_candidate_options(seat_options[1])) return 0;
    for (const int seat : {0, 1}) {
        if (agents[seat].backend != SearchBackend::ismcts_final_neural_bounded || !agents[seat].model) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options, nullptr, observer);
}

int cards_play_candidate_embedding_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
        NativeLeafEmbeddingObserver observer, void* context) noexcept {
    if (!agents || !seat_options || !observer || !valid_candidate_options(seat_options[0])
            || !valid_candidate_options(seat_options[1])) return 0;
    for (const int seat : {0, 1}) {
        if (agents[seat].backend != SearchBackend::ismcts_final_neural_bounded || !agents[seat].model
            || cards_native_model_schema(agents[seat].model) != 5) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, observer);
}

int cards_play_candidate_value_path_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
        NativeValuePathObserver observer, void* context, int sample_round_stride) noexcept {
    if (!agents || !seat_options || !observer || sample_round_stride < 1
            || !valid_candidate_options(seat_options[0]) || !valid_candidate_options(seat_options[1])) return 0;
    for (const int seat : {0, 1}) {
        if (agents[seat].backend != SearchBackend::ismcts_final_neural_bounded || !agents[seat].model
            || cards_native_model_schema(agents[seat].model) != 5) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, observer, sample_round_stride);
}

// A null path observer is the uninstrumented, action-traced control.
int cards_play_candidate_value_path_model_probe(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
        const PooledModel* diagnostic_model, NativeValuePathObserver observer,
        NativeDecisionObserver decision_observer, void* context, int sample_round_stride) noexcept {
    if (!game || !valid_strict_agents(agents) || !seat_options || !decision_observer
            || !valid_candidate_options(seat_options[0]) || !valid_candidate_options(seat_options[1])
            || sample_round_stride < 1) return 0;
    if (observer) {
        if (!diagnostic_model || cards_native_model_schema(diagnostic_model) != 5
                || !cards_native_model_matches_game(diagnostic_model, game)) return 0;
        // The behavior model controls whether simulated views retain public
        // history. Reject an incompatible diagnostic rather than change search.
        for (const int seat : {0, 1}) {
            if (diagnostic_model->encode_history && !agents[seat].model->encode_history) return 0;
        }
    }
    return play_match(game, agents, max_turns, max_decisions, output, decision_observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, observer,
                      sample_round_stride, diagnostic_model);
}

int cards_play_candidate_value_distillation_match(const GameConfig* game, const MatchAgent* agents,
        int max_turns, int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
        const PooledModel* student, const PooledModel* teacher, NativeValueDistillationObserver observer,
        NativeDecisionObserver decision_observer, void* context, int sample_round_stride) noexcept {
    if (!game || !agents || !seat_options || !observer || !decision_observer
            || !student || !teacher || sample_round_stride < 1
            || !valid_candidate_options(seat_options[0]) || !valid_candidate_options(seat_options[1])
            || cards_native_model_schema(student) != 5 || cards_native_model_schema(teacher) != 5
            || !cards_native_model_matches_game(student, game) || !cards_native_model_matches_game(teacher, game)) return 0;
    for (const int seat : {0, 1}) {
        if ((agents[seat].backend != SearchBackend::ismcts_final_neural_bounded
                && agents[seat].backend != SearchBackend::ismcts_bounded_value)
                || agents[seat].selection != SearchSelection::neural_puct || !agents[seat].model
                || cards_native_model_schema(agents[seat].model) != 5) return 0;
        if ((student->encode_history || teacher->encode_history) && !agents[seat].model->encode_history) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, decision_observer, nullptr, context, 0,
                      no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, nullptr, 0, false, seat_options,
                      nullptr, nullptr, nullptr, nullptr, nullptr, false, nullptr, nullptr, nullptr,
                      sample_round_stride, student, teacher, observer);
}

int cards_play_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
        NativeMatchReport* output, NativeTrainingObserver observer, void* context) noexcept {
    return observer && play_match(game, agents, max_turns, max_decisions, output, nullptr, observer, context, 1);
}

int cards_play_training_match_with_history(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context) noexcept {
    return observer && play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 1,
                                 no_target, nullptr, 0, observer);
}

static int play_exploratory_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, std::uint32_t seat_mask, bool tiered_budget,
        const CandidateSearchOptions* candidate_options = nullptr, NativeNeuralFailure* strict_failure = nullptr,
        const int* candidate_modes = nullptr) noexcept {
    if (!observer || !agents || !exploration || seat_mask < 1 || seat_mask > 3
            || !(exploration->noise_fraction >= 0 && exploration->noise_fraction <= 1)
            || !(exploration->total_concentration > 0 && std::isfinite(exploration->total_concentration))
            || !(exploration->move_temperature >= 0 && std::isfinite(exploration->move_temperature))
            || exploration->temperature_turns < 0) return 0;
    for (int seat = 0; seat < 2; ++seat) {
        const auto& agent = agents[seat];
        if ((seat_mask & (1u << seat)) && ((agent.backend != SearchBackend::ismcts
                && agent.backend != SearchBackend::ismcts_final_neural_value
                && agent.backend != SearchBackend::ismcts_final_neural_bounded)
                || agent.selection != SearchSelection::neural_puct || !agent.model)) return 0;
    }
    return play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 1,
                      no_target, nullptr, 0, observer, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                      no_target, default_ranked_random_candidates, nullptr, exploration, seat_mask, tiered_budget,
                      candidate_options, nullptr, nullptr, nullptr, nullptr, nullptr, false, strict_failure, candidate_modes);
}

int cards_play_exploratory_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, std::uint32_t seat_mask) noexcept {
    return play_exploratory_training_match(game, agents, max_turns, max_decisions, output, observer, context,
                                           exploration, seat_mask, false);
}

static bool valid_tiered_agents(const MatchAgent* agents, std::uint32_t seat_mask) noexcept {
    return agents && seat_mask == 3 && std::ranges::all_of(std::span(agents, 2), [](const auto& agent) {
        return agent.worlds >= 1 && agent.worlds <= 8 && agent.iterations == 256;
    });
}

int cards_play_tiered_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, std::uint32_t seat_mask) noexcept {
    if (!valid_tiered_agents(agents, seat_mask)) return 0;
    return play_exploratory_training_match(game, agents, max_turns, max_decisions, output, observer, context,
                                           exploration, seat_mask, true);
}

int cards_play_cached_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, std::uint32_t seat_mask, int tiered_budget) noexcept {
    if (!agents || (tiered_budget != 0 && tiered_budget != 1)
            || (tiered_budget && !valid_tiered_agents(agents, seat_mask))) return 0;
    std::array<CandidateSearchOptions, 2> options{};
    for (int seat = 0; seat < 2; ++seat) {
        if (!(seat_mask & (1u << seat))) continue;
        const auto& agent = agents[seat];
        if (agent.backend != SearchBackend::ismcts_final_neural_bounded || !agent.model || agent.model->schema != 4) return 0;
        options[seat].cache_menus = 1;
    }
    return play_exploratory_training_match(game, agents, max_turns, max_decisions, output, observer, context,
                                           exploration, seat_mask, tiered_budget != 0, options.data());
}

int cards_play_strict_neural_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, int tiered_budget, int cache_menus, NativeNeuralFailure* failure) noexcept {
    if (!failure) return 0;
    *failure = {};
    if (!valid_strict_agents(agents) || (tiered_budget != 0 && tiered_budget != 1)
            || (cache_menus != 0 && cache_menus != 1)
            || (tiered_budget && !valid_tiered_agents(agents, 3))) return 0;
    const std::array<CandidateSearchOptions, 2> options{{{0, 0, cache_menus}, {0, 0, cache_menus}}};
    return play_exploratory_training_match(game, agents, max_turns, max_decisions, output, observer, context,
                                            exploration, 3, tiered_budget != 0, options.data(), failure);
}

std::size_t cards_completed_q_policy_offset() noexcept {
    return offsetof(NativeCompletedQEvent, policy);
}

int cards_play_neutral_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
        const SelfPlayExploration* exploration, int tiered_budget, int cache_menus, int candidate_mode,
        NativeNeuralFailure* failure) noexcept {
    if (!failure) return 0;
    *failure = {};
    // 11: macro PUCT + completed-Q target; 12: Q20 macro + completed-Q target.
    const bool completed_target = candidate_mode == 11 || candidate_mode == 12;
    if (!valid_strict_agents(agents) || (tiered_budget != 0 && tiered_budget != 1)
            || (cache_menus != 0 && cache_menus != 1) || candidate_mode < 0
            || (candidate_mode > 4 && !completed_target)
            || (candidate_mode == 12 && (!exploration || exploration->noise_fraction != 0
                    || exploration->move_temperature != 0))
            || (tiered_budget && !valid_tiered_agents(agents, 3))) return 0;
    const int width = completed_target ? 64 : 0;
    const std::array<CandidateSearchOptions, 2> options{{{width, width, cache_menus}, {width, width, cache_menus}}};
    const std::array<int, 2> modes{candidate_mode, candidate_mode};
    return play_exploratory_training_match(game, agents, max_turns, max_decisions, output, observer, context,
                                            exploration, 3, tiered_budget != 0, options.data(), failure, modes.data());
}

int cards_play_belief_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
        int max_decisions, NativeMatchReport* output, NativeBeliefObserver observer, void* context) noexcept {
    return observer && play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 0,
                                 no_target, nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                                 no_target, default_ranked_random_candidates, observer);
}

int cards_play_external_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
        NativeMatchReport* output, int external_seat, NativeExternalChooser chooser, void* context) noexcept {
    if (!chooser || (external_seat != 0 && external_seat != 1)) return 0;
    return play_match(game, agents, max_turns, max_decisions, output, nullptr, nullptr, context, 0,
                      external_seat, chooser);
}
