/*!
 * @file priority.cpp
 * @brief Run native priority search and expose the position through the C ABI.
 *
 * Dispatches encoded actions and exposes the position lifecycle through the native API.
 * The full-information search traverses a reversible position. Sampled search also
 * supports evaluating independent trees across sampled worlds.
 */
#include "../engine/priority_state.hpp"

#include <cmath>
#include <memory>
#include <utility>

using namespace cards::detail;

namespace {
using Index = std::uint32_t;
using ActionId = std::uint64_t;
constexpr auto no_child = std::numeric_limits<Index>::max();
constexpr int choice_low_bits = 21;
constexpr ActionId extended_cast = 0x80;
constexpr ActionId choice_top_bit = 0x40;

/*!
 * @brief Pack a priority action into a compact edge identifier.
 */
constexpr ActionId encode(PriorityAction action) {
    if (action == pass_action) return 0;
    if (action.kind == code(ActionKind::cast) || action.kind == code(ActionKind::activate)) {
        const ActionId bindings = static_cast<ActionId>(action.target + 1)
            | (static_cast<ActionId>(action.second_target + 1) << target_bits)
            | (static_cast<ActionId>(action.cost_card + 1) << (2 * target_bits));
        constexpr int choice_high_shift = slot_bits + 3 * target_bits;
        const auto choice = static_cast<ActionId>(action.ability);
        if (choice >= (ActionId{1} << choice_low_bits)) {
            // Large cast keys use the otherwise empty discard-cost field.
            assert(action.kind == code(ActionKind::cast) && action.cost_card == no_target);
            const auto kind = extended_cast | ((choice >> 30) ? choice_top_bit : 0);
            return ((choice & 0xffff) << 48) | ((choice >> 16 & 31) << choice_high_shift)
                | (kind << 40) | ((choice >> choice_low_bits & target_mask) << (slot_bits + 2 * target_bits))
                | (bindings << slot_bits) | action.card;
        }
        return ((choice & 0xffff) << 48) | ((choice >> 16) << choice_high_shift)
            | (static_cast<ActionId>(action.kind) << 40) | (bindings << slot_bits) | action.card;
    }
    return static_cast<ActionId>(action.ability) << 48 | static_cast<ActionId>(action.kind) << 40
        | static_cast<ActionId>(static_cast<std::uint32_t>(action.target)) << slot_bits
        | static_cast<ActionId>(action.card);
}

constexpr PriorityAction decode(ActionId action) {
    if (!action) return pass_action;
    const auto kind = static_cast<Word>((action >> 40) & slot_mask);
    const auto card = static_cast<Word>(action & slot_mask);
    if (kind & extended_cast) {
        const auto bindings = action >> slot_bits;
        constexpr int choice_high_shift = slot_bits + 3 * target_bits;
        const auto choice = static_cast<Word>((action >> 48) | ((action >> choice_high_shift & 31) << 16)
            | ((bindings >> (2 * target_bits) & target_mask) << choice_low_bits)
            | (static_cast<ActionId>((kind & choice_top_bit) != 0) << 30));
        return {code(ActionKind::cast), card, static_cast<Word>(bindings & target_mask) - 1, choice,
                static_cast<Word>((bindings >> target_bits) & target_mask) - 1};
    }
    if (kind == code(ActionKind::cast) || kind == code(ActionKind::activate)) {
        const auto bindings = action >> slot_bits;
        constexpr int choice_high_shift = slot_bits + 3 * target_bits;
        const auto choice = static_cast<Word>(action >> 48) | (static_cast<Word>((action >> choice_high_shift) & 31) << 16);
        return {kind, card, static_cast<Word>(bindings & target_mask) - 1, choice,
                static_cast<Word>((bindings >> target_bits) & target_mask) - 1,
                static_cast<Word>((bindings >> (2 * target_bits)) & target_mask) - 1};
    }
    return {kind, card,
            std::bit_cast<Word>(static_cast<std::uint32_t>(action >> slot_bits)), static_cast<Word>(action >> 48)};
}

constexpr PriorityAction many_targets{code(ActionKind::cast), 17, no_target, cards::cast_key(41, cards::payment_key(0, 40))};
static_assert(decode(encode(many_targets)) == many_targets);

/*!
 * @brief Keep the compact action and search statistics for one outgoing tree edge.
 *
 * Stores the packed action and its accumulated search statistics. The child index
 * is assigned when search first expands the resulting position.
 */
struct Edge {
    explicit Edge(ActionId action) : action(action) {}

    double total = 0;
    Index child = no_child;
    int visits = 0;
    ActionId action;
};
static_assert(sizeof(Edge) <= 24);

/*!
 * @brief Refer to a contiguous slice of outgoing edges in the shared edge vector.
 *
 * The live position belongs to the traversal and is restored separately.
 */
struct Node {
    Index first_edge;
    Index end_edge;
    int visits = 0;
};

/*!
 * @brief Carry the root statistics used to combine results across sampled worlds.
 *
 * Combines estimates for the same root action across independently searched worlds.
 */
struct RootEstimate {
    ActionId action;
    double total = 0;
    int visits = 0;
    int covered_worlds = 0;
};

const auto frequent_exploration = [] {
    std::array<double, 257> values{};
    for (std::size_t visits = 1; visits < values.size(); ++visits) {
        values[visits] = 2 * std::log(static_cast<double>(visits));
    }
    return values;
}();

/*!
 * @brief Append the current legal actions and any heuristic priors for a tree node.
 *
 * Enumerates the current legal menu into the edge array and associates priors
 * when the selected search policy needs them.
 */
Node expand(const PriorityPosition& position, std::vector<Edge>& edges, bool sampled, std::vector<float>* priors) {
    const auto first = static_cast<Index>(edges.size());
    const auto append = [&](PriorityAction action) {
        edges.emplace_back(encode(action));
        if (priors) priors->push_back(static_cast<float>(position.prior_score(action)));
    };
    if (sampled) position.enumerate_sampled_search(append);
    else position.enumerate(append);
    if (priors) normalize_priors(std::span{*priors}.subspan(first));
    return {first, static_cast<Index>(edges.size())};
}

/*!
 * @brief Select the edge with the best UCT or PUCT score from the acting side's perspective.
 *
 * Scores the currently expanded edges. The actor determines how the search
 * interprets values accumulated from the root player's perspective.
 */
Index select(const Node& node, const std::vector<Edge>& edges, bool own_turn, SearchSelection selection,
             const std::vector<float>& priors) {
    if (node.end_edge == node.first_edge + 1) return node.first_edge;
    double best = -std::numeric_limits<double>::infinity();
    Index chosen = node.first_edge;
    const bool heuristic = selection == SearchSelection::heuristic_puct;
    const bool puct = selection != SearchSelection::uct;
    if (heuristic) {
        Index unexplored = no_child;
        for (Index i = node.first_edge; i < node.end_edge; ++i) {
            if (!edges[i].visits && (unexplored == no_child || priors[i] > priors[unexplored])) unexplored = i;
        }
        if (unexplored != no_child) return unexplored;
    }
    const double exploration = puct ? std::sqrt(2.0 * node.visits) / (heuristic ? 1 : node.end_edge - node.first_edge)
        : static_cast<std::size_t>(node.visits) < frequent_exploration.size() ? frequent_exploration[node.visits]
        : 2 * std::log(node.visits);
    for (Index i = node.first_edge; i < node.end_edge; ++i) {
        const auto& edge = edges[i];
        if (!edge.visits) return i;
        const double exploitation = (own_turn ? 1 : -1) * edge.total / edge.visits;
        const double bonus = puct ? exploration * (heuristic ? priors[i] : 1.0) / (1 + edge.visits)
            : std::sqrt(exploration / edge.visits);
        const double score = exploitation + bonus;
        if (score > best) {
            chosen = i;
            best = score;
        }
    }
    return chosen;
}

/*!
 * @brief Score a terminal outcome or the current life differential from the root player's perspective.
 */
double evaluate(const PriorityPosition& position, Word root_player) {
    const Word own = position.fields[life + root_player];
    const Word opponent = position.fields[life + 1 - root_player];
    const auto lost = position.fields[lost_players];
    if (lost & (1 << root_player)) return lost == 3 ? 0 : -1;
    if (lost) return 1;
    return std::clamp((own - opponent) / 40.0, -0.9, 0.9);
}

/*!
 * @brief Run a full-information tree on one mutable position.
 * Replay each selected path through real rules and restore the position to the root between iterations.
 *
 * Applies actions on the same position throughout a trajectory, backs up the
 * leaf value into the visited edges and restores the root before the next iteration.
 */
bool search(PriorityPosition& position, int iterations, int depth, PrioritySearchResult& output,
            const SampledSearchConfig* config = nullptr, std::vector<RootEstimate>* estimates = nullptr) {
    if (position.fields[closed]) return false;
    const Word root_player = position.actor();
    const auto root_mark = position.changes.size();
    const auto root_key = position.key;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<float> priors;
    const auto selection = config ? config->selection : SearchSelection::uct;
    auto* store_priors = selection == SearchSelection::heuristic_puct ? &priors : nullptr;
    std::array<std::pair<Index, Index>, search_depth_limit + search_settlement_limit> path;
    nodes.reserve(iterations + 1);
    edges.reserve(2 * iterations);
    nodes.push_back(expand(position, edges, estimates != nullptr, store_priors));
    if (edges.empty()) return false;
    const int limit = depth + (config ? config->settlement_steps : 0);
    output = {};
    for (int iteration = 0; iteration < iterations; ++iteration) {
        Index index = 0;
        int path_size = 0;
        bool frontier = false;
        double early_material = 0;
        bool evaluated_early = false;
        for (int step = 0; step < limit && !position.fields[closed]; ++step) {
            const auto chosen = select(nodes[index], edges, position.actor() == root_player, selection, priors);
            position.apply_legal(decode(edges[chosen].action));
            ++output.advances;
            path[path_size++] = {index, chosen};
            const bool settled = estimates && position.settled_for_search();
            if (settled && !evaluated_early) {
                early_material = position.material_value(root_player);
                evaluated_early = true;
            }
            if (edges[chosen].child == no_child) {
                frontier = true;
                if (!position.fields[closed] && step + 1 < limit) {
                    edges[chosen].child = static_cast<Index>(nodes.size());
                    nodes.push_back(expand(position, edges, estimates != nullptr, store_priors));
                }
            }
            if (position.fields[closed] || ((frontier || step + 1 >= depth)
                    && (!estimates || settled))) break;
            index = edges[chosen].child;
        }
        double score = estimates ? position.material_value(root_player) : evaluate(position, root_player);
        if (evaluated_early && !position.fields[lost_players]) score = 0.75 * score + 0.25 * early_material;
        for (int i = 0; i < path_size; ++i) {
            const auto [parent, chosen] = path[i];
            ++nodes[parent].visits;
            ++edges[chosen].visits;
            edges[chosen].total += score;
        }
        output.max_undo = std::max(output.max_undo, static_cast<Word>(position.changes.size() - root_mark));
        position.restore(root_mark, root_key);
    }
    const auto& root = nodes.front();
    if (estimates) {
        if (estimates->size() != root.end_edge - root.first_edge) return false;
        for (Index i = root.first_edge; i < root.end_edge; ++i) {
            const auto& edge = edges[i];
            auto& row = (*estimates)[i - root.first_edge];
            if (edge.action != row.action) return false;
            if (!edge.visits) continue;
            row.total += edge.total / edge.visits;
            row.visits += edge.visits;
            ++row.covered_worlds;
        }
    }
    const auto best = std::max_element(edges.begin() + root.first_edge, edges.begin() + root.end_edge,
        [](const Edge& a, const Edge& b) { return a.visits < b.visits; });
    output.choice = decode(best->action);
    output.trajectories = iterations;
    output.nodes = static_cast<Word>(nodes.size());
    return true;
}

}

/*!
 * @brief Search each sampled world independently and combine the root action estimates.
 *
 * Evaluates separate full-information searches from sampled positions, then
 * combines their estimates for actions in the original root menu.
 */
bool cards::detail::sampled_search(const PriorityPosition& position, const SampledSearchConfig& config,
                                  SampledSearchResult& output, std::vector<RootActionStatistics>* rows) {
    if (config.model || position.fields[closed] || position.fields[phase] == code(Phase::isolated)) return false;
    PositionImage original;
    position.export_image(original);
    const Word actor = position.actor();
    std::vector<RootEstimate> estimates;
    position.enumerate_sampled_search([&](PriorityAction action) { estimates.push_back({encode(action)}); });
    std::uint32_t cursor = 0;
    SampledSearchResult result{};
    result.worlds = config.worlds;
    result.root_actions = static_cast<Word>(estimates.size());
    for (int index = 0; index < config.worlds; ++index) {
        auto world_image = original;
        if (!sample_hidden_cards(world_image, actor, config, cursor)) return false;
        PriorityPosition world(world_image);
        PrioritySearchResult sample{};
        const int iterations = config.iterations / config.worlds + (index < config.iterations % config.worlds);
        if (!search(world, iterations, config.depth, sample, &config, &estimates)) return false;
        result.search.trajectories += sample.trajectories;
        result.search.nodes += sample.nodes;
        result.search.advances += sample.advances;
        result.search.max_undo = std::max(result.search.max_undo, sample.max_undo);
    }
    const RootEstimate* best = nullptr;
    for (const auto& row : estimates) {
        if (row.covered_worlds != config.worlds) continue;
        ++result.covered_actions;
        if (!best || row.total > best->total || (row.total == best->total && row.visits > best->visits)) best = &row;
    }
    if (!best) return false;
    result.search.choice = decode(best->action);
    result.mean_value = best->total / config.worlds;
    if (rows) {
        rows->reserve(estimates.size());
        for (const auto& row : estimates) {
            rows->push_back({decode(row.action), row.visits, row.covered_worlds ? row.total / row.covered_worlds : 0.0});
        }
    }
    output = result;
    return true;
}

/*!
 * @brief Check whether the position is at a quiet boundary for leaf evaluation.
 *
 * Requires priority with an empty stack and lets combat proceed to damage
 * if attackers are already committed.
 */
bool PriorityPosition::settled_for_search() const noexcept {
    if (current_decision() != Decision::priority || fields[stack_size]) return false;
    const auto step = static_cast<Phase>(fields[phase]);
    return !fields[had_attackers] || step < Phase::declare_attackers || step >= Phase::combat_damage;
}

/*!
 * @brief Evaluate the position from one player's perspective using terminal status and material.
 *
 * In a nonterminal position, combines life, mana and weighted card material
 * into a bounded score for the supplied seat.
 */
double PriorityPosition::material_value(Word perspective) const noexcept {
    const Word lost = fields[lost_players];
    if (lost) return lost == 3 ? 0 : (lost & (1 << perspective) ? -1 : 1);
    std::array<double, 2> score{0.1 * fields[life], 0.1 * fields[life + 1]};
    for (Word owner = 0; owner < 2; ++owner) {
        for (Word color = 0; color < color_count; ++color) score[owner] += 0.1 * fields[mana + 2 * color + owner];
        for (int b = 0; b < layout.blocks; ++b) {
            score[owner] += 0.8 * std::popcount(mask(layout.zone(Zone::hand) + b) & owner_mask(owner, b));
            Mask permanent = mask(layout.zone(Zone::battlefield) + b) & controller_mask(owner, b);
            for (; permanent; permanent &= permanent - 1) {
                const Word slot = b * block_bits + std::countr_zero(permanent);
                score[owner] += permanent_value(slot, true);
            }
        }
    }
    return std::tanh((score[perspective] - score[1 - perspective]) / 15.0);
}

extern "C" {
int cards_priority_abi_version() noexcept { return 36; }

PriorityPosition* cards_priority_create(const PositionImage* image) noexcept {
    if (!image || !valid(*image)) return nullptr;
    try {
        auto position = std::make_unique<PriorityPosition>(*image);
        return position->valid_board_snapshot() ? position.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

PriorityPosition* cards_start_game(const GameConfig* config) noexcept {
    try {
        return config ? PriorityPosition::start_game(*config) : nullptr;
    } catch (...) {
        return nullptr;
    }
}

void cards_priority_destroy(PriorityPosition* position) noexcept { delete position; }

std::int32_t cards_priority_permanent_types(const PriorityPosition* position, std::int32_t card) noexcept {
    return position ? position->battlefield_types(card) : 0;
}

bool cards_priority_permanent_facts(const PriorityPosition* position, std::int32_t card, TriggerFacts* output) noexcept {
    return position && output && position->battlefield_facts(card, *output);
}

void cards_priority_image(const PriorityPosition* position, PositionImage* output) noexcept {
    if (position && output) position->export_image(*output);
}

std::int32_t cards_priority_actor(const PriorityPosition* position) noexcept {
    return position && !position->fields[closed] ? position->actor() : no_target;
}

std::uint64_t cards_priority_hash(const PriorityPosition* position) noexcept {
    return position ? position->key : 0;
}

std::uint64_t cards_priority_recompute_hash(const PriorityPosition* position) noexcept {
    return position ? position->recompute() : 0;
}

std::size_t cards_priority_mark(const PriorityPosition* position) noexcept {
    return position ? position->changes.size() : 0;
}

int cards_priority_undo(PriorityPosition* position, std::size_t mark) noexcept {
    if (!position || mark > position->changes.size()) return 0;
    position->undo(mark);
    return 1;
}

void cards_priority_clear_undo(PriorityPosition* position) noexcept {
    if (position) position->changes.clear();
}

std::size_t cards_priority_actions(const PriorityPosition* position, PriorityAction* output,
                                  std::size_t capacity) noexcept {
    if (!position) return 0;
    std::size_t count = 0;
    position->enumerate([&](PriorityAction) { ++count; });
    if (output && capacity >= count) {
        position->enumerate([&](PriorityAction action) { *output++ = action; });
    }
    return count;
}

std::size_t cards_priority_action_priors(const PriorityPosition* position, ActionPrior* output,
                                        std::size_t capacity) noexcept {
    if (!position) return 0;
    std::size_t count = 0;
    position->enumerate_sampled_search([&](PriorityAction) { ++count; });
    if (!output || capacity < count) return count;
    try {
        std::vector<float> scores;
        scores.reserve(count);
        position->enumerate_sampled_search([&](PriorityAction action) {
            output[scores.size()].action = action;
            scores.push_back(static_cast<float>(position->prior_score(action)));
        });
        normalize_priors(scores);
        for (std::size_t i = 0; i < count; ++i) output[i].probability = scores[i];
        return count;
    } catch (...) {
        return 0;
    }
}

int cards_priority_apply(PriorityPosition* position, PriorityAction action) noexcept {
    if (!position || !position->legal(action)) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        position->apply_legal(action);
        return 1;
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_move_card(PriorityPosition* position, std::int32_t card, Zone destination) noexcept {
    if (!position) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return position->apply_zone_move(card, destination);
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_enter_battlefield(PriorityPosition* position, std::int32_t card, const BattlefieldEntry* entry) noexcept {
    if (!position || !entry) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return position->apply_zone_move(card, Zone::battlefield, *entry);
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_change_control(PriorityPosition* position, std::int32_t card, std::int32_t controller) noexcept {
    if (!position) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return position->apply_control_change(card, controller);
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_install_zone_replacement(PriorityPosition* position, const ZoneReplacement* rule) noexcept {
    return cards_priority_install_zone_program(position, rule, nullptr, 0);
}

int cards_priority_install_zone_program(PriorityPosition* position, const ZoneReplacement* rule,
                                        const EventInstruction* instructions, std::size_t count) noexcept {
    if (!position || !rule || (count && !instructions) || count > event_code_capacity) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return position->install_zone_replacement(*rule, {instructions, count});
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_install_player_replacement(PriorityPosition* position, const PlayerEventReplacement* rule) noexcept {
    return cards_priority_install_player_program(position, rule, nullptr, 0);
}

int cards_priority_install_player_program(PriorityPosition* position, const PlayerEventReplacement* rule,
                                          const EventInstruction* instructions, std::size_t count) noexcept {
    if (!position || !rule || (count && !instructions) || count > event_code_capacity) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return position->install_player_replacement(*rule, {instructions, count});
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_search(PriorityPosition* position, int iterations, int depth,
                         PrioritySearchResult* output) noexcept {
    if (!position || !output || iterations < 1 || iterations > 1000000 || depth < 1 || depth > search_depth_limit) return 0;
    const auto mark = position->changes.size();
    const auto key = position->key;
    try {
        return search(*position, iterations, depth, *output);
    } catch (...) {
        position->restore(mark, key);
        return 0;
    }
}

int cards_priority_sampled_search(const PriorityPosition* position, const SampledSearchConfig* config,
                                  SampledSearchResult* output) noexcept {
    if (!position || !config || !output || !valid_sampled_search_config(*config)) return 0;
    try {
        return sampled_search(*position, *config, *output, nullptr);
    } catch (...) {
        return 0;
    }
}
}
