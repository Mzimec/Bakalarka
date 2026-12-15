/*!
 * @file entity_encoder.cpp
 * @brief Encode visible cards, relationships and action arguments for the entity models.
 *
 * Combines generated card and action templates with live entities, tactical links
 * and action arguments. The resulting row groups carry ownership information for pooling.
 */
#include "entity_encoder.hpp"
#include "../engine/priority_state.hpp"

#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <unordered_map>

namespace cards::detail {
namespace {
constexpr int groups = entity_group_count, base_globals = 24, action_width = 36;
constexpr auto one = 0.69314718055994530942;  // log1p(1)

struct Range { int begin, end; };
struct SparseFeature { int index; double value; };
struct EntityWidths { std::size_t globals, entity, relation, argument; };
/*!
 * @brief Collect static semantic features and ability references for a card definition.
 *
 * Binds generated feature and ability ranges to a definition used by a visible entity.
 */
struct CardEntityTemplate {
    std::uint64_t subtypes;
    std::array<int, 5> semantics;
    int granted_trigger;
    std::array<int, 4> triggered_stack;
    int granted_stack;
};
/*!
 * @brief Describe the semantic group and arguments needed to encode an action.
 *
 * Describes static action features and the recipes used to construct arguments and tactical effects.
 */
struct EntityActionTemplate {
    bool supported;
    int semantics;
    Range bindings;
    std::array<int, 2> x_counts;
    int stack_semantics;
    std::array<int, 2> stack_targets;
    Range effects;
    bool has_mana;
};
struct ArgumentTemplate { int role, group, order, selector, semantics; };
enum SignalSubject { any_subject, source_subject, another_subject, controlled_subject,
                     another_controlled_subject, created_subject, controller_subject,
                     target_subject, unspecified_subject };
struct MechanicSignal {
    int event, subject, origin, destination, type, counter;
};
struct LiveAbility {
    Range produces, reacts;
    int zones;
    std::uint64_t printed, requirements;
    int rule;
    Range guards;
    bool tap;
    struct Trigger { int flags, origin, destination, type, counter, max_power; } trigger;
};
/*!
 * @brief Hold the effective ability features used to build the current tactical view.
 *
 * Groups the active mechanical signals and their related ability data for a visible card.
 */
struct LiveProfile {
    Range abilities;
    std::array<int, 12> roles;
    int unknowns;
    unsigned types;
};
/*!
 * @brief Describes a generated tactical prerequisite and the ranges used by its children.
 */
struct RequirementTemplate {
    int kind, phase, subject, semantics;
    Range features, children;
    int zone, color;
    double amount;
    bool has_amount, committed;
    int resource;
};
struct EventGuard { int event, requirement; };
enum TacticalEffectKind { unknown_effect, move_effect, tap_effect, sacrifice_effect, damage_effect,
                          destroy_effect, counter_effect, modify_effect, spell_event };
/*!
 * @brief Describes a generated effect recipe before an action binds its operands.
 */
struct TacticalEffect {
    int kind, role, recipient, destination, requirement;
    Range signals;
    unsigned bindings;
    bool protection;
};
#include "generated/entity_catalog.inc"
#include "generated/ability_bundles.inc"
static_assert(std::size(cards_v2) == static_cast<int>(CardKind::count));
static_assert(std::size(cards_v3) == std::size(cards_v2) && std::size(cards_v4) == std::size(cards_v2));
static_assert(std::size(ability_groups) == std::size(cards_v4));
constexpr auto legacy_bundle_count = std::size(semantic_bundles);

static_assert([] {
    for (const auto& recipe : req_templates) {
        for (int i = recipe.features.begin + 1; i < recipe.features.end; ++i) {
            if (req_features[i - 1].index >= req_features[i].index) return false;
        }
    }
    return true;
}());

constexpr std::size_t requirement_tree_size(int id) {
    std::size_t size = 1;
    const auto children = req_templates[id].children;
    for (int i = children.begin; i < children.end; ++i) size += requirement_tree_size(req_children[i]);
    return size;
}

constexpr auto requirement_tree_sizes = [] {
    std::array<std::size_t, std::size(req_templates)> sizes{};
    for (int i = 0; i < static_cast<int>(sizes.size()); ++i) sizes[i] = requirement_tree_size(i);
    return sizes;
}();

double norm(double n) { return n == 0 ? 0. : std::copysign(std::log1p(std::abs(n)), n); }

bool compatible(const MechanicSignal& signal, const MechanicSignal& required, bool same, bool tactical) {
    if (signal.event != required.event) return false;
    const auto matches = [&](int actual, int wanted) { return wanted < 0 || actual == wanted || (tactical && actual < 0); };
    if (!matches(signal.origin, required.origin) || !matches(signal.destination, required.destination)
            || !matches(signal.type, required.type) || !matches(signal.counter, required.counter)) return false;
    if (required.subject == source_subject && ((!same && signal.subject == source_subject)
            || (!tactical && signal.subject != source_subject))) return false;
    return !same || signal.subject != source_subject
        || (required.subject != another_subject && required.subject != another_controlled_subject);
}

/*!
 * @brief Connects a visible card slot to its current zone and the tactical data derived for it.
 */
struct LiveCard {
    int slot, entity, controller, zone;
    const LiveProfile* profile;
    std::array<int, 12> roles;
    std::uint64_t enablers = 0, payoffs = 0;
    int missing = 0;
};

/*!
 * @brief Associates a live ability with a mechanic and the checks that can enable it.
 */
struct LiveLink {
    int source, target, source_ability, target_ability, event, status, requirements;
    int check = -1;
    bool operator==(const LiveLink&) const = default;
};

enum Assessment { satisfied, unsatisfied, unknown };
constexpr int requirement_source = 0, requirement_controller = 1, requirement_target = 2;
constexpr int phase_cost = 0, phase_effect = 1;
/*!
 * @brief Records whether one tactical requirement holds on the visible board, including
 * the results of any nested checks.
 */
struct Check {
    int recipe;
    Assessment status = unknown;
    std::array<int, 3> subjects{-1, -1, -1};
    std::vector<int> children;
    int available = 0;
    bool has_available = false;
    int amount = -1;
};

/*!
 * @brief Carries a tactical effect with operands resolved for a particular action.
 */
struct BoundEffect {
    const TacticalEffect* recipe;
    int source;
    std::array<int, 3> targets{-1, -1, -1};
};

template<class T, class Modify>
void track_relation_growth(RequirementPredictionProfile* profile, std::vector<T>& buffer, Modify modify) {
    const auto old_capacity = profile ? buffer.capacity() : 0;
    modify();
    if (profile && buffer.capacity() != old_capacity) {
        ++profile->relation_allocations;
        profile->relation_allocated_bytes += buffer.capacity() * sizeof(T);
    }
}

/*!
 * @brief Own contiguous feature rows and their reference columns until inference or export.
 *
 * Owns feature values and parallel reference columns. A batch view borrows
 * their current storage until the rows change.
 */
struct Rows {
    std::size_t width;
    std::vector<double> values;
    std::vector<std::int64_t> owner, source, target, bundle, parent;
    RequirementPredictionProfile* profile = nullptr;

    explicit Rows(std::size_t width) : width(width) {}
    void append_references(int who, int from, int to, int semantics, int ancestor) {
        owner.push_back(who);
        source.push_back(from);
        target.push_back(to);
        bundle.push_back(semantics);
        parent.push_back(ancestor);
    }
    std::span<double> append(int who = 0, int from = -1, int to = -1, int semantics = 0, int ancestor = -1) {
        const auto offset = values.size();
        track_relation_growth(profile, values, [&] { values.resize(offset + width); });
        append_references(who, from, to, semantics, ancestor);
        return std::span(values).subspan(offset, width);
    }
    PolicyValueRows view() const {
        return {owner.size(), width, values.data(), owner.data(), source.data(), target.data(), bundle.data(), parent.data()};
    }
    void clear() {
        values.clear();
        owner.clear();
        source.clear();
        target.clear();
        bundle.clear();
        parent.clear();
    }
};

struct RequirementRelations {
    std::vector<SparseRelationRow> rows;
    std::vector<SparseRelationFeature> features;
    RequirementPredictionProfile* profile = nullptr;

    void clear() {
        rows.clear();
        features.clear();
    }

    SparseRelationView view() const { return {rows, features}; }

    void reserve(std::size_t row_count) {
        track_relation_growth(profile, rows, [&] { rows.reserve(row_count); });
        // The row count is exact. The nonzero count varies with each check.
        track_relation_growth(profile, features, [&] { features.reserve(row_count * 12); });
    }

    void append_feature(std::uint16_t column, double value) {
        if (value != 0.) track_relation_growth(profile, features, [&] { features.push_back({column, value}); });
    }

    void finish_row(std::size_t offset, int source, int target) {
        const auto count = static_cast<std::uint16_t>(features.size() - offset);
        track_relation_growth(profile, rows, [&] { rows.push_back({offset, source, target, count}); });
    }

    void append_dense(Rows& output) const {
        for (const auto& relation : rows) {
            auto row = output.append(0, relation.source, relation.target);
            for (const auto feature : std::span(features).subspan(relation.offset, relation.count)) {
                row[feature.column] = feature.value;
            }
        }
    }
};

void append_ability_entities(Rows& entities, Rows& relations, int from, int group, int definition, int location) {
    const auto range = ability_groups[definition][location];
    for (int item = range.begin; item < range.end; ++item) {
        const auto to = static_cast<int>(entities.owner.size());
        const auto bundle = legacy_bundle_count + ability_group_members[item];
        entities.append(group, -1, -1, static_cast<int>(bundle))[0] = -one;
        // Negative marks the intrinsic card-to-ability edge.
        relations.append(0, from, to)[7] = -one;
    }
}

std::array<double, 15> append_deck_rows(const PooledModel& model, const DeckModelProfile& deck, int group,
                                      Rows& entities, Rows& relations) {
    const int base = static_cast<int>(entities.owner.size());
    std::array<int, 15> summary{};
    for (const auto& card : deck.cards) {
        auto row = entities.append(group, -1, -1, printed_semantics[model.schema - 3][card.kind]);
        auto extra = row.subspan(entity_base_width);
        extra[1] = one;
        for (std::size_t role = 0; role < card.roles.size(); ++role) {
            extra[2 + role] = norm(card.roles[role]);
            summary[role] += card.copies * card.roles[role];
        }
        extra[14] = norm(card.copies);
        extra[15] = norm(card.unknowns);
        extra[16] = norm(card.missing);
        summary[12] += card.copies;
        summary[13] += card.copies * card.unknowns;
    }
    for (const auto& link : deck.links) {
        auto row = relations.append(0, base + link.source, base + link.target);
        if (link.mechanic >= 0 && link.mechanic < mechanic_width) row[8 + link.mechanic] = one;
        row[18] = norm(link.requirements);
        row[19] = one;
    }
    if (model.dynamic_decks) {
        for (int i = 0; i < static_cast<int>(deck.cards.size()); ++i) {
            append_ability_entities(entities, relations, base + i, group, deck.cards[i].kind, 6);
        }
    }
    summary[14] = 1;
    std::array<double, 15> result{};
    std::transform(summary.begin(), summary.end(), result.begin(), norm);
    return result;
}

std::shared_ptr<const DeckFeatureEmbeddings> cached_deck(const PooledModel& model,
                                                         const std::shared_ptr<const DeckModelProfile>& deck) {
    {
        std::scoped_lock lock(model.deck_cache_mutex);
        if (const auto found = model.deck_cache.find(deck); found != model.deck_cache.end()) return found->second;
    }
    auto encoded = std::make_shared<DeckFeatureEmbeddings>();
    const auto& widths = entity_widths[model.schema - 1];
    Rows entities(widths.entity), relations(widths.relation);
    // Layer inputs are independent of relative group. Only the merge assigns ownership.
    encoded->globals = append_deck_rows(model, *deck, 10, entities, relations);
    embed_deck_features(model.weights, entities.view(), relations.view(), model.semantic_embeddings, *encoded);
    std::scoped_lock lock(model.deck_cache_mutex);
    if (const auto found = model.deck_cache.find(deck); found != model.deck_cache.end()) return found->second;
    if (model.deck_cache.size() >= 128) model.deck_cache.erase(model.deck_cache.begin());
    return model.deck_cache.emplace(deck, std::move(encoded)).first->second;
}
}

} // namespace cards::detail

std::shared_ptr<const GameDeckProfiles> build_game_deck_profiles(const GameConfig& game) {
    using namespace cards::detail;
    using Roster = std::array<int, static_cast<int>(CardKind::count)>;
    static std::mutex mutex;
    static std::map<Roster, std::shared_ptr<const DeckModelProfile>> cache;
    auto result = std::make_shared<GameDeckProfiles>();
    result->public_lists = (game.menu_flags & MenuFlag::open_decklists) != 0;
    const int* next = game.definitions;
    for (int seat = 0; seat < 2; ++seat) {
        Roster counts{};
        for (int copy = 0; copy < game.deck_size[seat]; ++copy) ++counts[*next++];
        std::scoped_lock lock(mutex);
        if (const auto found = cache.find(counts); found != cache.end()) {
            result->decks[seat] = found->second;
            continue;
        }
        auto profile = std::make_shared<DeckModelProfile>();
        for (int kind = 1; kind < static_cast<int>(counts.size()); ++kind) {
            if (!counts[kind]) continue;
            const auto& printed = profiles_4[kind][0];
            profile->cards.push_back({kind, counts[kind], printed.unknowns, 0, printed.roles, {}});
        }
        const auto add_role = [](DeckModelProfile::Card& card, const LiveAbility& ability, int role) {
            for (auto mask = ability.printed; mask; mask &= mask - 1) {
                const auto addition = std::pair{std::countr_zero(mask), role};
                if (std::ranges::find(card.additions, addition) != card.additions.end()) continue;
                card.additions.push_back(addition);
                ++card.roles[role];
            }
        };
        for (int dst = 0; dst < static_cast<int>(profile->cards.size()); ++dst) {
            auto& target = profile->cards[dst];
            const auto consumers = profiles_4[target.kind][0].abilities;
            for (int d = consumers.begin; d < consumers.end; ++d) {
                const auto& consumer = live_abilities[d];
                for (int r = consumer.reacts.begin; r < consumer.reacts.end; ++r) {
                    const auto& required = mechanic_signals[r];
                    bool found = false;
                    for (int src = 0; src < static_cast<int>(profile->cards.size()); ++src) {
                        auto& source = profile->cards[src];
                        const auto producers = profiles_4[source.kind][0].abilities;
                        for (int s = producers.begin; s < producers.end; ++s) {
                            const auto& producer = live_abilities[s];
                            for (int q = producer.produces.begin; q < producer.produces.end; ++q) {
                                const auto& signal = mechanic_signals[q];
                                if (!compatible(signal, required, src == dst, true)
                                        && !(src == dst && source.copies > 1
                                             && compatible(signal, required, false, true))) continue;
                                found = true;
                                add_role(source, producer, role_enabler);
                                add_role(target, consumer, role_payoff);
                                const auto requirements = std::popcount(producer.requirements | consumer.requirements);
                                const auto duplicate = [&](const DeckModelProfile::Link& link) {
                                    return link.source == src && link.target == dst && link.mechanic == signal.event
                                        && link.requirements == requirements;
                                };
                                if (std::ranges::none_of(profile->links, duplicate)) {
                                    profile->links.push_back({src, dst, signal.event, requirements});
                                }
                            }
                        }
                    }
                    target.missing += !found;
                }
            }
        }
        if (cache.size() >= 128) cache.erase(cache.begin());
        result->decks[seat] = cache.emplace(counts, std::move(profile)).first->second;
    }
    return result;
}

namespace cards::detail {
std::array<std::size_t, 6> model_layer_widths(int schema, std::size_t hidden) {
    if (schema == 1) return {pooled_state_width, pooled_action_width, 0, 0, 0, 0};
    const auto& widths = entity_widths[schema - 1];
    return {widths.globals + groups * (hidden + 1) + hidden + 1, action_width + 3 * hidden,
        entity_semantic_width, widths.entity + hidden, widths.relation + 2 * hidden, widths.argument + 3 * hidden};
}

/*!
 * @brief Precompute the semantic embeddings for the model's shared feature bundles.
 */
void prepare_entity_model(PooledModel& model) {
    const auto hidden = model.weights.hidden;
    const auto append = [&](const auto& rows, const auto& entries, const auto& bundles, const auto& members) {
        std::vector<double> parts(std::size(rows) * hidden);
        for (std::size_t i = 0; i < std::size(rows); ++i) {
            std::array<double, entity_semantic_width> row{};
            for (int j = rows[i].begin; j < rows[i].end; ++j) {
                const auto feature = entries[j];
                row[feature.index] = feature.value;
            }
            semantic_embedding(model.weights, row, std::span(parts).subspan(i * hidden, hidden));
        }
        const auto offset = model.semantic_embeddings.size();
        model.semantic_embeddings.resize(offset + std::size(bundles) * hidden);
        for (std::size_t i = 0; i < std::size(bundles); ++i) {
            auto target = std::span(model.semantic_embeddings).subspan(offset + i * hidden, hidden);
            for (int j = bundles[i].begin; j < bundles[i].end; ++j) {
                const auto source = std::span(parts).subspan(members[j] * hidden, hidden);
                for (std::size_t k = 0; k < hidden; ++k) target[k] += source[k];
            }
        }
    };
    append(semantic_rows, semantic_entries, semantic_bundles, semantic_members);
    if (model.dynamic_decks) {
        append(ability_semantic_rows, ability_semantic_entries, ability_semantic_bundles, ability_semantic_members);
    }
    if (model.schema == 4) {
        prepare_argument_semantics(model.weights, entity_widths[model.schema - 1].argument,
                                   model.semantic_embeddings, model.argument_semantic_projections);
    }
}

/*!
 * @brief Keep feature buffers and inference scratch capacity for one search.
 * Each prediction clears the logical rows before reading a viewer's state.
 */
struct EntityWorkspace {
    Rows state{0}, entities{0}, relations{0}, actions{0}, arguments{0};
    LeafInferenceStatus failure = LeafInferenceStatus::projection_rejected;
    RequirementRelations requirements;
    std::vector<LiveCard> visible;
    std::vector<LiveLink> links;
    std::vector<Check> checks;
    PredictionWorkspace prediction;
    std::vector<std::size_t> argument_ends;
    std::vector<SparseRelationFeature> argument_features;

    void clear_arguments() {
        arguments.clear();
        argument_ends.clear();
        argument_features.clear();
    }

    void reset(const EntityWidths& widths) {
        failure = LeafInferenceStatus::projection_rejected;
        state.clear();
        state.width = widths.globals;
        entities.clear();
        entities.width = widths.entity;
        relations.clear();
        relations.width = widths.relation;
        actions.clear();
        actions.width = action_width;
        clear_arguments();
        arguments.width = widths.argument;
        requirements.clear();
        visible.clear();
        links.clear();
        checks.clear();
    }
};

PooledInference::PooledInference() = default;
PooledInference::~PooledInference() = default;

std::span<const double> PooledInference::state_embedding() const noexcept {
    if (!entity_workspace || entity_workspace->failure != LeafInferenceStatus::ok) return {};
    return entity_workspace->prediction.states;
}

LeafInferenceStatus PooledInference::failure_stage() const noexcept {
    return entity_workspace ? entity_workspace->failure : LeafInferenceStatus::unsupported_request;
}

// Relations and action arguments use the visible entity indices from this decision.
struct EntityEncoder {
    const PooledModel& model;
    const PriorityPosition& p;
    const int viewer;
    PooledEncoder view;
    EntityWorkspace& workspace;
    Rows &state, &entities, &relations, &actions, &arguments;
    RequirementRelations& relation_requirements;
    std::array<int, cards_capacity + 2> indices;
    std::array<int, cards_capacity> card_indices;
    std::array<int, cards_capacity> stack_spell_indices;
    std::vector<LiveCard>& visible;
    std::vector<LiveLink>& links;
    std::vector<Check>& checks;
    std::array<std::shared_ptr<const DeckFeatureEmbeddings>, 2> cached_decks;
    std::size_t deck_relation_offset = 0;
    std::size_t dense_requirement_count = 0;
    bool dense_requirements, sparse_arguments;
    NeuralForwardWork* detailed_work;

    EntityEncoder(const PooledModel& model, const PriorityPosition& position, int actor,
                  const SearchKnowledge& knowledge, EntityWorkspace& workspace, bool dense = false,
                  RequirementPredictionProfile* profile = nullptr, bool sparse = false, NeuralForwardWork* detail = nullptr)
        : model(model), p(position), viewer(actor), view(position, actor, knowledge, -1, false,
              model.extended_entities, model.skip_untap_features),
          workspace(workspace),
          state(workspace.state), entities(workspace.entities), relations(workspace.relations), actions(workspace.actions),
          arguments(workspace.arguments), relation_requirements(workspace.requirements), visible(workspace.visible),
          links(workspace.links), checks(workspace.checks), dense_requirements(dense), sparse_arguments(sparse),
          detailed_work(detail) {
        workspace.reset(entity_widths[model.schema - 1]);
        relations.profile = profile;
        relation_requirements.profile = profile;
        indices.fill(-1);
        card_indices.fill(-1);
        if (model.stack_context == StackContext::arguments) stack_spell_indices.fill(-1);
    }

    int entity(int slot) const {
        return slot >= 0 && slot < static_cast<int>(indices.size()) ? indices[slot] : -1;
    }

    void fill_entity(int slot, int group, int semantics) {
        indices[slot] = static_cast<int>(entities.owner.size());
        auto row = entities.append(group, -1, -1, semantics);
        const auto& node = view.node(slot);
        std::transform(node.begin(), node.end(), row.begin(), norm);
    }

    const DeckModelProfile* deck_for(int seat) const {
        if (!model.deck_features) return nullptr;
        if (!model.dynamic_decks) return &model.decks[seat];
        const auto& context = p.deck_profiles;
        return context && (seat == viewer || context->public_lists) ? context->decks[seat].get() : nullptr;
    }

    void relation(int kind, int from, int to, int order = 0) {
        if (from < 0 || to < 0) return;
        auto row = relations.append(0, from, to);
        row[kind] = row[6] = row[7] = one;
        row[5] = norm(order);
    }

    void ability_entities(int from, int group, int definition, int location) {
        if (model.dynamic_decks) append_ability_entities(entities, relations, from, group, definition, location);
    }

    /*!
     * @brief Encode the visible board and its relationships for this decision.
     *
     * Build state features and index visible entities before adding any action rows.
     */
    bool board(const PublicHistorySummary* history, bool reuse_decks = false) {
        if (!view.supported) {
            workspace.failure = view.failure;
            return false;
        }
        const auto boundary = p.current_decision();
        const bool opening = model.pregame_features && p.fields[phase] == code(Phase::pregame);
        const bool effect_move = boundary == Decision::choose_move;
        const bool partial_discard = boundary == Decision::discard
            && (p.fields[decision_remaining] != 1 || p.next_in_mask(p.layout.discarded, no_target) >= 0);
        // Preserve the original feature contract on ordinary single-card cleanup.
        const bool compound_move = model.compound_move_features && (effect_move || partial_discard);
        const bool sacrifice = effect_move && !p.fields[program_counter];
        const int move_actor = compound_move ? p.actor() : -1;
        int request = -1;
        switch (boundary) {
        case Decision::starter: if (opening) request = 13; break;
        case Decision::mulligan: if (opening) request = 4; break;
        case Decision::bottom: if (opening) request = 5; break;
        case Decision::priority: request = 0; break;
        case Decision::attackers: case Decision::blockers: request = 17; break; // CombatNextRequest
        case Decision::scry: request = 7; break;
        case Decision::optional_effect: request = 11; break;
        case Decision::combat_damage: if (model.extended_entities) request = 12; break;
        case Decision::trigger_order: if (model.extended_entities) request = 14; break;
        case Decision::trigger_target: if (model.extended_entities) request = 16; break;
        case Decision::discard:
            if (partial_discard && !compound_move) {
                workspace.failure = LeafInferenceStatus::partial_discard;
                return false;
            }
            request = 6;
            break;
        case Decision::choose_move:
            // Same selection request family, distinguished by typed player context below.
            if (compound_move) request = 6;
            break;
        default:
            workspace.failure = LeafInferenceStatus::unsupported_request;
            return false;
        }
        if (request < 0) {
            workspace.failure = LeafInferenceStatus::unsupported_request;
            return false;
        }
        auto globals = state.append();
        std::copy_n(view.state.begin(), base_globals, globals.begin());
        globals[base_globals + request] = one;
        const auto& f = p.fields;
        if (opening) {
            // Setup has its own actor; ordinary priority is not meaningful here.
            globals[2] = p.actor() == viewer ? one : 0.;
            if (boundary == Decision::starter) globals[1] = 0.;
        }
        for (int slot = 0; slot < f[card_count]; ++slot) {
            const auto& node = view.node(slot);
            if (!node[0]) continue;
            const auto zone = code(p.zone_of(slot)) - code(Zone::hand);
            const auto definition = p.definition_id(slot);
            const auto& entry = card_entities[model.schema - 2][definition];
            bool granted = false;
            if (zone == 1 && (model.schema >= 3 || entry.granted_trigger != entry.semantics[zone])) {
                for (int attachment = 0; attachment < f[card_count] && !granted; ++attachment) {
                    granted = f[p.layout.attached + attachment] == slot + 1
                              && p.definition(attachment).aura.grant != GrantedTrigger::none;
                }
            }
            const auto group = (p.controller_of(slot) == viewer ? 0 : 5) + zone;
            fill_entity(slot, group, granted ? entry.granted_trigger : entry.semantics[zone]);
            auto row = std::span(entities.values).last(entities.width);
            for (auto flags = entry.subtypes; flags; flags &= flags - 1) {
                row[node.size() + std::countr_zero(flags)] = one;
            }
            row[entity_base_width - 6] = norm(f[p.layout.counters + slot]);
            // Type-dependent base column: unused on physical cards, "resolves next"
            // on stack-item entities. Card identity/type and stack markers distinguish them.
            if (model.skip_untap_features && p.zone_of(slot) == Zone::battlefield
                    && p.layout.untap_storage && p.has_bit(p.layout.skip_untap, slot)) {
                if (row[entity_base_width - 1] != 0.) return false;
                row[entity_base_width - 1] = one;
            }
            if (opening && boundary == Decision::bottom && p.owner_of(slot) == viewer
                    && p.zone_of(slot) == Zone::hand) {
                // The ordered draft remains in the hand until every bottom choice
                // in the round is committed. Never reveal the opponent's draft.
                const auto start = p.layout.bottom + viewer * f[opening_hand_size];
                for (int i = 0; i < f[mulligans + viewer]; ++i) {
                    if (f[start + i] == slot + 1) row[54] = norm(i + 1);
                }
            }
            if (compound_move) {
                // Physical card rows do not use player-stat columns 54–67.
                // Do not expose the other player's uncommitted selections to a value viewer.
                row[54] = viewer == move_actor && p.has_bit(p.layout.discarded, slot) ? one : 0.;
                // A suspended source is encoded only if already visible in this view.
                row[56] = effect_move && f[resolving_card] == slot + 1 ? one : 0.;
            }
            if (model.schema >= 3 && model.live_features) insert_live(slot, zone + code(Zone::hand), granted);
            ability_entities(entity(slot), group, definition, granted ? 5 : zone);
        }
        if (compound_move && viewer == move_actor) {
            // The simulator's exact staged menu captures both the cursor and the
            // requirement to leave enough later cards. Never encode a raw slot ID.
            p.enumerate([&](PriorityAction move) {
                if (move.kind != code(ActionKind::discard) && move.kind != code(ActionKind::sacrifice)) return;
                const int index = entity(move.card);
                if (index >= 0) entities.values[static_cast<std::size_t>(index) * entities.width + 55] = one;
            });
        }
        for (int relative = 0; relative < 2; ++relative) {
            const int seat = relative == 0 ? viewer : 1 - viewer;
            fill_entity(first_player_target + seat, 10 + relative, 0);
            if (opening) {
                // These player-row columns belong to card stats and are unused
                // on player entities. All counts and setup flags are public.
                auto row = std::span(entities.values).last(entities.width);
                row[8] = norm(f[mulligans + seat]);
                row[9] = (f[setup_pending] & (1 << seat)) ? one : 0.;
                row[10] = (f[setup_redraw] & (1 << seat)) ? one : 0.;
                row[11] = norm(f[opening_hand_size]);
                row[12] = boundary == Decision::bottom && p.actor() == seat
                    ? norm(f[decision_remaining]) : 0.;
                row[13] = p.actor() == seat ? one : 0.;
            }
            if (compound_move) {
                // Player rows do not use the card-stat columns 2–53.
                auto row = std::span(entities.values).last(entities.width);
                if (seat == move_actor) {
                    row[2] = norm(f[decision_remaining]);
                    row[effect_move ? (sacrifice ? 5 : 4) : 3] = one;
                    if (effect_move && !sacrifice) row[6] = norm(f[program_counter]);
                }
                if (effect_move && (f[failed_draw_players] & (1 << seat))) row[7] = one;
            }
            // Card subtype columns are unused for player entities.
            if (model.encode_history && history) {
                constexpr auto history_column = std::tuple_size_v<PooledEncoder::Node>;
                constexpr auto opponent_column = history_column + public_history_width;
                static_assert(opponent_column + 12 <= entity_base_width);
                auto row = std::span(entities.values).last(entities.width);
                const auto& counts = history->player[seat];
                std::transform(std::begin(counts), std::end(counts), row.begin() + history_column, norm);
                if (relative == 1 && model.opponent_features) {
                    // Counts describe observed actions, not the opponent's legal options.
                    const double main_actions = double(counts[0]) + counts[1] + counts[2];
                    const double combat_actions = double(counts[3]) + counts[4];
                    const double open_mana_passes = double(counts[6]) + counts[7] + counts[8] + counts[9];
                    const std::array profile{
                        counts[0] / (main_actions + 4), counts[1] / (main_actions + 4),
                        counts[2] / (main_actions + 4), main_actions / (main_actions + 8),
                        counts[3] / (combat_actions + 4), combat_actions / (combat_actions + 8),
                        counts[6] / (open_mana_passes + 4), counts[7] / (open_mana_passes + 4),
                        counts[8] / (open_mana_passes + 4), counts[9] / (open_mana_passes + 4),
                        open_mana_passes / (open_mana_passes + 8), counts[5] / (double(counts[5]) + 8),
                    };
                    std::copy(profile.begin(), profile.end(), row.begin() + opponent_column);
                }
            }
        }
        for (int slot = 0; slot < f[card_count]; ++slot) {
            if (const int from = entity(slot); from >= 0) {
                relation(0, from, entity(f[p.layout.attached + slot] - 1));
                if (boundary != Decision::blockers) relation(1, from, entity(f[p.layout.blocking + slot] - 1));
                if (boundary != Decision::attackers && p.has_bit(p.layout.attackers, slot)) {
                    relation(2, from, entity(first_player_target + 1 - f[active]));
                }
            }
        }
        for (int i = 0; i < f[stack_size]; ++i) {
            const int packed = f[p.layout.stack + i], source = p.stack_card(i);
            const auto kind = stack_kind(packed);
            const int definition = p.definition_id(source);
            int bundle = unknown_semantics;
            if (definition && entity(source) >= 0) {
                if (kind == StackKind::spell) bundle = spell_entities[model.schema - 2][definition].stack_semantics;
                else if (kind == StackKind::activated) bundle = activation_entities[model.schema - 2][definition].stack_semantics;
                else {
                    const auto& entry = card_entities[model.schema - 2][definition];
                    const auto ability = stack_ability(packed);
                    if (ability < static_cast<int>(entry.triggered_stack.size())) bundle = entry.triggered_stack[ability];
                    else if (cards::granted_ability(ability)) bundle = entry.granted_stack;
                }
            }
            const int from = static_cast<int>(entities.owner.size());
            auto row = entities.append(p.stack_controller(packed) == viewer ? 2 : 7, -1, -1, bundle ? bundle : unknown_semantics);
            row[entity_base_width - 3] = one;
            row[entity_base_width - 2] = norm(i);
            row[entity_base_width - 1] = i + 1 == f[stack_size] ? one : 0.;
            relation(stack_source_column, from, entity(source), i);
            if (model.stack_context == StackContext::arguments && kind == StackKind::spell && entity(source) >= 0) {
                stack_spell_indices[source] = i;
            }
            const int second = p.layout.stores_second_targets() ? (f[p.layout.stack_second + i] & target_mask) - 1 : -1;
            const std::array targets{unpack_target(packed), second};
            const auto order = kind == StackKind::spell && definition ? spell_entities[model.schema - 2][definition].stack_targets
                                                                     : std::array{0, 1};
            int ordinal = 0;
            for (const int selector : order) {
                if (selector >= 0 && entity(targets[selector]) >= 0) relation(stack_target_column, from, entity(targets[selector]), ordinal++);
            }
        }
        if (model.schema >= 3) encode_profiles(globals, reuse_decks);
        return true;
    }

    void insert_live(int slot, int zone, bool granted) {
        const int kind = p.definition_id(slot), controller = p.controller_of(slot);
        const auto& profile = (model.schema == 4 ? profiles_4 : profiles_3)[kind][granted];
        card_indices[slot] = static_cast<int>(visible.size());
        auto& card = visible.emplace_back(LiveCard{slot, entity(slot), controller, zone, &profile, profile.roles});
        if ((profile.types & (1U << live_creature_type)) && view.node(slot)[11] > 0) ++card.roles[role_threat];
        const auto* deck = deck_for(controller);
        if (!deck) return;
        for (const auto& entry : deck->cards) {
            if (entry.kind != kind) continue;
            for (const auto& [printed, role] : entry.additions) {
                for (int i = profile.abilities.begin; i < profile.abilities.end; ++i) {
                    if (!(live_abilities[i].printed & (std::uint64_t{1} << printed))) continue;
                    ++card.roles[role];
                    const auto bit = std::uint64_t{1} << (i - profile.abilities.begin);
                    if (role == role_enabler) card.enablers |= bit;
                    if (role == role_payoff) card.payoffs |= bit;
                }
            }
            break;
        }
    }

    /*!
     * @brief Encode deck-conditioned features and derive tactical links used by action scoring.
     */
    void encode_profiles(std::span<double> globals, bool reuse_decks) {
        const bool tactical = model.schema == 4;
        const auto encode_link = [&](int source, int target, int event, int status, int requirements) {
            auto row = relations.append(0, source, target);
            if (event >= 0 && event < mechanic_width) row[8 + event] = one;
            if (status >= 0) row[8 + mechanic_width + status] = one;
            row[18] = norm(requirements);
        };
        deck_relation_offset = relations.owner.size();
        for (int seat : {viewer, 1-viewer}) {
            const auto* deck = deck_for(seat);
            if (!deck) continue;
            const int relative = seat == viewer ? 0 : 1;
            auto destination = globals.subspan(42 + 15 * relative, 15);
            if (reuse_decks && model.dynamic_decks) {
                auto& encoded = cached_decks[relative];
                encoded = cached_deck(model, p.deck_profiles->decks[seat]);
                std::ranges::copy(encoded->globals, destination.begin());
            } else {
                std::ranges::copy(append_deck_rows(model, *deck, 10 + relative, entities, relations), destination.begin());
            }
        }
        if (!model.live_features) return;

        struct Producer { int card, ability, signal; };
        std::array<std::vector<Producer>, live_event_count> producers;
        for (int card = 0; card < static_cast<int>(visible.size()); ++card) {
            const auto range = visible[card].profile->abilities;
            if (detailed_work) detailed_work->graph_abilities += range.end - range.begin;
            for (int ability = range.begin; ability < range.end; ++ability) {
                const auto signals = live_abilities[ability].produces;
                for (int signal = signals.begin; signal < signals.end; ++signal) {
                    producers[mechanic_signals[signal].event].push_back({card, ability, signal});
                }
            }
        }
        for (int dst = 0; dst < static_cast<int>(visible.size()); ++dst) {
            auto& receiver = visible[dst];
            for (int d = receiver.profile->abilities.begin; d < receiver.profile->abilities.end; ++d) {
                const auto& target_ability = live_abilities[d];
                for (int r = target_ability.reacts.begin; r < target_ability.reacts.end; ++r) {
                    const auto& required = mechanic_signals[r];
                    bool found = false;
                    for (const auto [src, s, q] : producers[required.event]) {
                        auto& producer = visible[src];
                        const auto& source_ability = live_abilities[s];
                        const auto& signal = mechanic_signals[q];
                        if (producer.controller != receiver.controller
                                && (required.subject == controlled_subject || required.subject == another_controlled_subject)
                                && (signal.subject == source_subject || signal.subject == created_subject
                                    || signal.subject == controller_subject)) continue;
                        if (!compatible(signal, required, src == dst, tactical)) continue;
                        const bool source_on = source_ability.zones & (1 << producer.zone);
                        const bool target_on = target_ability.zones & (1 << receiver.zone);
                        const bool preparable = (source_on || producer.zone == code(Zone::hand))
                            && (target_on || receiver.zone == code(Zone::hand));
                        const int status = source_on && target_on ? 0 : preparable ? 1 : 2;
                        const auto& node = view.node(producer.slot);
                        const int requirements = std::popcount(source_ability.requirements | target_ability.requirements | must_match_event)
                            + (node[5] != 0) + (node[9] != 0)
                            + (signal.subject == target_subject || signal.subject == unspecified_subject)
                            + (producer.controller != viewer || receiver.controller != viewer);
                        const LiveLink link{src, dst, s, d, signal.event, status, requirements};
                        if (std::find(links.begin(), links.end(), link) == links.end()) {
                            links.push_back(link);
                            encode_link(producer.entity, receiver.entity, signal.event, status, requirements);
                        }
                        if (status != 2) {
                            found = true;
                            const auto enable = std::uint64_t{1} << (s - producer.profile->abilities.begin);
                            const auto payoff = std::uint64_t{1} << (d - receiver.profile->abilities.begin);
                            producer.roles[role_enabler] += !(producer.enablers & enable);
                            receiver.roles[role_payoff] += !(receiver.payoffs & payoff);
                            producer.enablers |= enable;
                            receiver.payoffs |= payoff;
                        }
                    }
                    receiver.missing += !found;
                }
            }
        }
        for (const auto& card : visible) {
            auto extra = std::span(entities.values).subspan(card.entity * entities.width + entity_base_width, 17);
            extra[0] = one;
            std::transform(card.roles.begin(), card.roles.end(), extra.begin() + 2, norm);
            extra[15] = norm(card.profile->unknowns);
            extra[16] = norm(card.missing);
        }
        if (tactical) add_opportunities();
    }

    const LiveCard* live(int slot) const {
        return slot >= 0 && slot < cards_capacity && card_indices[slot] >= 0 ? &visible[card_indices[slot]] : nullptr;
    }

    int pool(int who, int color) const {
        return color >= 0 ? p.fields[mana + 2 * color + who] : 0;
    }

    int pool_total(int who) const {
        int total = 0;
        for (int color = 0; color < color_count; ++color) total += pool(who, color);
        return total;
    }

    Assessment conjunction(const Check& node) const {
        bool undecided = false;
        for (const auto child : node.children) {
            if (checks[child].status == unsatisfied) return unsatisfied;
            undecided |= checks[child].status == unknown;
        }
        return undecided ? unknown : satisfied;
    }

    void account(Check& node) const {
        const int kind = req_templates[node.recipe].kind;
        if (node.status != satisfied || (kind != req_all_of && kind != req_sequence)) return;
        std::vector<std::pair<int, int>> spent;
        std::array<double, 2> life_paid{};
        std::array<double, 2> life_available{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        int mana_pools = 0;
        bool alternatives = false, order_dependent = false, collision = false;
        const auto visit = [&](auto&& self, const Check& child) -> void {
            const auto& recipe = req_templates[child.recipe];
            if (recipe.kind == req_any_of) {
                int viable = 0, selected = 0;
                bool optional_payment = false;
                for (const int child_id : child.children) {
                    if (checks[child_id].status == unsatisfied) continue;
                    selected = child_id;
                    ++viable;
                    optional_payment |= req_templates[checks[child_id].recipe].phase == phase_cost;
                }
                if (viable == 1) self(self, checks[selected]);
                else if (optional_payment) alternatives = true;
                return;
            }
            if (recipe.kind == req_mana) {
                mana_pools += !recipe.committed;
                return;
            }
            if (recipe.phase == phase_cost && (recipe.kind == req_tap || recipe.kind == req_sacrifice)) {
                for (const int subject : child.subjects) {
                    if (subject < 0) continue;
                    const std::pair key{recipe.kind, subject};
                    collision |= std::find(spent.begin(), spent.end(), key) != spent.end();
                    const std::pair opposite{recipe.kind == req_tap ? req_sacrifice : req_tap, subject};
                    if (std::find(spent.begin(), spent.end(), opposite) != spent.end()) {
                        if (kind == req_all_of) order_dependent = true;
                        else if (recipe.kind == req_tap) collision = true;
                    }
                    spent.push_back(key);
                }
            } else if (recipe.phase == phase_cost && recipe.kind == req_life && recipe.has_amount) {
                for (const int seat : child.subjects) {
                    if (!player_target(seat)) continue;
                    const int index = seat - first_player_target;
                    life_paid[index] += recipe.amount;
                    if (child.has_available) life_available[index] = child.available;
                }
            }
            for (const auto child_id : child.children) self(self, checks[child_id]);
        };
        for (const auto child : node.children) visit(visit, checks[child]);
        if (alternatives) node.status = unknown;
        else if (collision || life_paid[0] > life_available[0] || life_paid[1] > life_available[1]) node.status = unsatisfied;
        else if (order_dependent || mana_pools > 1) node.status = unknown;
    }

    int assess(int id, int source, int controller, std::array<int, 3> targets = {-1, -1, -1}, int paid_amount = -1) {
        const auto& recipe = req_templates[id];
        Check check{id};
        if (recipe.subject == requirement_controller) check.subjects[0] = first_player_target + controller;
        else if (recipe.subject == requirement_target) check.subjects = targets;
        else check.subjects[0] = source;
        check.amount = paid_amount;
        for (int index = recipe.children.begin; index < recipe.children.end; ++index) {
            check.children.push_back(assess(req_children[index], source, controller, targets));
        }
        switch (recipe.kind) {
        case req_all_of: case req_sequence: case req_slot:
            check.status = conjunction(check);
            break;
        case req_any_of: {
            bool pending = check.children.empty();
            for (const int child : check.children) {
                if (checks[child].status == satisfied) check.status = satisfied;
                pending |= checks[child].status == unknown;
            }
            if (check.status != satisfied && !pending) check.status = unsatisfied;
            break;
        }
        case req_zone:
            if (const auto* card = live(source)) check.status = card->zone == recipe.zone ? satisfied : unsatisfied;
            break;
        case req_tap: case req_sacrifice: {
            bool known = true, allowed = true;
            int count = 0;
            for (const int subject : check.subjects) {
                if (subject < 0) continue;
                ++count;
                const auto* card = live(subject);
                if (!card) { known = false; continue; }
                const auto& node = view.node(subject);
                allowed &= card->zone == code(Zone::battlefield)
                    && (recipe.kind == req_tap ? !node[5] && !node[9] : card->controller == controller);
            }
            if (count && known) {
                check.status = allowed ? satisfied : unsatisfied;
                check.has_available = recipe.kind == req_sacrifice;
                check.available = count;
            }
            break;
        }
        case req_life:
            check.available = p.fields[life + controller];
            check.has_available = true;
            check.status = check.available >= recipe.amount ? satisfied : unsatisfied;
            break;
        case req_mana_unit:
            check.available = recipe.resource == 1 ? pool_total(controller) : pool(controller, recipe.color);
            check.has_available = true;
            if (recipe.committed || (recipe.has_amount && recipe.resource
                    && check.available >= (paid_amount < 0 ? recipe.amount : paid_amount))) check.status = satisfied;
            break;
        case req_mana: {
            std::array<double, color_count> required{};
            double generic = 0, sum = 0;
            bool fixed = true;
            for (const int child : check.children) {
                const auto& unit = req_templates[checks[child].recipe];
                if (!unit.has_amount) fixed = false;
                else if (unit.resource == 1) generic += unit.amount;
                else if (unit.resource == 2 && unit.color >= 0) required[unit.color] += unit.amount;
                else fixed = false;
            }
            for (int color = 0; color < color_count; ++color) {
                sum += required[color];
                fixed &= pool(controller, color) >= required[color];
            }
            if (recipe.committed || (fixed && pool_total(controller) >= generic + sum)) check.status = satisfied;
            break;
        }
        case req_color: check.status = satisfied; break;
        }
        account(check);
        const int result = static_cast<int>(checks.size());
        checks.push_back(std::move(check));
        return result;
    }

    static void context_features(const auto& write, int kind, int event, int status) {
        write(kind, one);
        if (event >= 0 && event < tactical_event_width) write(context_kind_width + event, one);
        if (status >= 0) write(context_kind_width + tactical_event_width + status, one);
    }

    static void context(std::span<double> row, int kind, int event = -1, int status = -1) {
        context_features([row](int column, double value) { row[column] = value; }, kind, event, status);
    }

    static std::array<SparseFeature, 8> requirement_overrides(const Check& check, int parent, int depth, int index) {
        return {{{req_kind_width + (parent < 0 ? req_kind_width - 1 : parent), one},
                 {req_status_index + check.status, one},
                 {check.amount >= 0 ? req_fact_index : -1, check.amount >= 0 ? norm(check.amount) : 0.},
                 {requirement_width - 5, norm(depth)},
                 {requirement_width - 4, parent == req_sequence ? norm(index) : 0.},
                 {requirement_width - 3, norm(static_cast<double>(check.children.size()))},
                 {requirement_width - 2, check.has_available ? norm(check.available) : 0.},
                 {requirement_width - 1, check.has_available ? one : 0.}}};
    }

    static void requirement_features(const auto& write, const Check& check, int parent, int depth, int index) {
        const auto& recipe = req_templates[check.recipe];
        for (int i = recipe.features.begin; i < recipe.features.end; ++i) {
            write(tactical_prefix + req_features[i].index, req_features[i].value);
        }
        for (const auto feature : requirement_overrides(check, parent, depth, index)) {
            if (feature.index >= 0) write(tactical_prefix + feature.index, feature.value);
        }
    }

    static void ordered_requirement_features(const auto& write, const Check& check, int parent, int depth, int index) {
        const auto& recipe = req_templates[check.recipe];
        int i = recipe.features.begin;
        const auto emit = [&](SparseFeature feature) { write(tactical_prefix + feature.index, feature.value); };
        for (const auto feature : requirement_overrides(check, parent, depth, index)) {
            if (feature.index < 0) continue;
            while (i < recipe.features.end && req_features[i].index < feature.index) emit(req_features[i++]);
            // Runtime assessment can replace a printed feature with zero.
            if (i < recipe.features.end && req_features[i].index == feature.index) ++i;
            emit(feature);
        }
        while (i < recipe.features.end) emit(req_features[i++]);
    }

    struct RequirementContext {
        int source, target, event, status;
        int role = 0; // +1 producer, -1 consumer, zero for the original pair tree.
        std::array<int, 3> compatible{};
    };

    void relation_tree(const RequirementContext& context, int id, int parent = -1, int depth = 0, int index = 0) {
        const auto& check = checks[id];
        if (detailed_work) {
            static_assert(live_event_count <= 32);
            ++detailed_work->requirement_rows_by_mechanic[context.event];
            detailed_work->graph_unsatisfied_rows += check.status == unsatisfied;
            detailed_work->graph_inactive_rows += context.status == 2;
        }
        constexpr int prefix = 20;
        static_assert(prefix + tactical_prefix + requirement_width <= std::numeric_limits<std::uint16_t>::max());
        const auto write_context = [&](const auto& write) {
            if (context.role) {
                write(0, context.role * one);
                if (!depth) {
                    for (int i = 0; i < 3; ++i) write(1 + i, norm(context.compatible[i]));
                }
            }
            context_features([&](int column, double value) { write(prefix + column, value); },
                             context_opportunity, context.event, context.status);
        };
        if (dense_requirements) {
            auto row = relations.append(0, context.source, context.target);
            write_context([&](int column, double value) { row[column] = value; });
            requirement_features([&](int column, double value) { row[prefix + column] = value; }, check, parent, depth, index);
            ++dense_requirement_count;
        } else {
            const auto offset = relation_requirements.features.size();
            const auto write = [&](int column, double value) {
                relation_requirements.append_feature(static_cast<std::uint16_t>(column), value);
            };
            write_context(write);
            ordered_requirement_features([&](int column, double value) { write(prefix + column, value); },
                                         check, parent, depth, index);
            relation_requirements.finish_row(offset, context.source, context.target);
        }
        int order = 0;
        for (const int child : check.children) relation_tree(context, child, req_templates[check.recipe].kind, depth + 1, order++);
    }

    /*!
     * @brief Emit relations for the tactical opportunities found on the current board.
     *
     * Encode tactical links and their requirement results as relations between visible entities.
     */
    void add_opportunities() {
        std::unordered_map<std::uint64_t, int> assessments;
        std::size_t row_count = 0;
        struct BoundRequirement {
            int check;
            std::map<int, int> counterpart_status;
        };
        // The indices distinguish runtime ability instances. They are never emitted as features.
        std::map<std::tuple<int, int, int, int, int>, BoundRequirement> bound_requirements;
        const auto assess_once = [&](int recipe, const LiveCard& card) {
            const auto key = (static_cast<std::uint64_t>(recipe) << 32) | static_cast<std::uint32_t>(card.slot);
            auto [entry, inserted] = assessments.try_emplace(key);
            if (inserted) entry->second = assess(recipe, card.slot, card.controller);
            return entry->second;
        };
        const auto relate_requirement = [&](int card, int ability, int recipe, int role, int counterpart,
                                             int event, int status, int check) {
            auto [entry, added] = bound_requirements.try_emplace({card, ability, recipe, event, role}, BoundRequirement{check});
            if (added) row_count += requirement_tree_sizes[recipe];
            // Count each compatible counterpart card once at its best available connection.
            auto [partner, inserted] = entry->second.counterpart_status.try_emplace(counterpart, status);
            if (!inserted) partner->second = std::min(partner->second, status);
        };
        for (auto& link : links) {
            const auto& producer = visible[link.source];
            const auto& receiver = visible[link.target];
            const auto& ability = live_abilities[link.source_ability];
            int recipe = ability.rule;
            for (int i = ability.guards.begin; i < ability.guards.end; ++i) {
                if (event_guards[i].event == link.event) { recipe = event_guards[i].requirement; break; }
            }
            const int src = assess_once(recipe, producer);
            const int payoff = live_abilities[link.target_ability].rule;
            const int dst = assess_once(payoff, receiver);
            Check combined{combined_requirement};
            combined.subjects = checks[src].subjects;
            combined.children = {src, dst};
            combined.status = checks[src].status == unsatisfied || checks[dst].status == unsatisfied ? unsatisfied : unknown;
            link.check = static_cast<int>(checks.size());
            checks.push_back(std::move(combined));
            if (model.factorized_requirements) {
                relate_requirement(link.source, link.source_ability, recipe, 1, link.target, link.event, link.status, src);
                relate_requirement(link.target, link.target_ability, payoff, -1, link.source, link.event, link.status, dst);
            } else {
                row_count += 1 + requirement_tree_sizes[recipe] + requirement_tree_sizes[payoff];
            }
        }
        if (!dense_requirements) relation_requirements.reserve(row_count);
        if (detailed_work) {
            std::set<std::pair<int, int>> pairs;
            for (const auto& link : links) {
                pairs.emplace(link.source, link.target);
                detailed_work->graph_inactive_links += link.status == 2;
            }
            detailed_work->graph_visible_cards += visible.size();
            detailed_work->graph_links += links.size();
            detailed_work->graph_entity_pairs += pairs.size();
            detailed_work->graph_unique_assessments += assessments.size();
        }
        if (model.factorized_requirements) {
            for (const auto& [key, assessment] : bound_requirements) {
                const auto [card, ability, recipe, event, role] = key;
                const auto& binding = visible[card];
                const bool ability_active = (live_abilities[ability].zones & (1 << binding.zone)) != 0;
                const int status = ability_active ? 0 : binding.zone == code(Zone::hand) ? 1 : 2;
                RequirementContext context{binding.entity, binding.entity, event, status, role};
                for (const auto& [counterpart, available] : assessment.counterpart_status) ++context.compatible[available];
                relation_tree(context, assessment.check);
            }
        } else {
            for (const auto& link : links) {
                relation_tree({visible[link.source].entity, visible[link.target].entity, link.event, link.status}, link.check);
            }
        }
    }

    // Both destinations receive the same column-ordered features. Dense rows
    // remain the training export, sparse rows go directly to native inference.
    void emit_argument(int owner, int from, int to, int bundle, int parent, const auto& fill) {
        if (sparse_arguments) {
            arguments.append_references(owner, from, to, bundle, parent);
            fill([&](int column, double value) {
                if (value != 0.) workspace.argument_features.push_back({static_cast<std::uint16_t>(column), value});
            });
            workspace.argument_ends.push_back(workspace.argument_features.size());
        } else {
            auto row = arguments.append(owner, from, to, bundle, parent);
            fill([row](int column, double value) { row[column] = value; });
        }
    }

    void argument(int owner, int kind, int role, int group, int order, int to = -1, int bundle = 0) {
        emit_argument(owner, -1, to, bundle, -1, [&](const auto& write) {
            write(kind, one);
            write(4 + role, one);
            write(7, norm(group));
            write(8, norm(order));
            write(9, one);
        });
    }

    void argument_context(int owner, int from, int to, int kind, int event = -1, int status = -1) {
        emit_argument(owner, from, to, 0, -1, [&](const auto& write) {
            context_features([&](int column, double value) { write(11 + column, value); }, kind, event, status);
        });
    }

    void stack_target_arguments(int owner, int slot, const ArgumentTemplate& binding, int parent) {
        if (model.stack_context != StackContext::arguments || !p.valid_card(slot)) return;
        const auto i = stack_spell_indices[slot];
        if (i < 0) return;
        const auto& fields = p.fields;
        const auto packed = fields[p.layout.stack + i];
        const auto second = p.layout.stores_second_targets() ? fields[p.layout.stack_second + i] : 0;
        const auto emit = [&](int target, int revision, int ordinal) {
            const auto to = entity(target);
            // A re-entered or no longer visible permanent is a different object.
            if (to < 0 || (p.valid_card(target) && fields[p.layout.revisions + target] != revision)) return;
            emit_argument(owner, entity(slot), to, 0, parent, [&](const auto& write) {
                write(7, norm(binding.group));
                write(8, norm(ordinal));
                context_features([&](int column, double value) { write(11 + column, value); }, context_affects_source, -1, -1);
            });
        };
        emit(unpack_target(packed), fields[p.layout.stack_revisions + i], 0);
        emit(event_subject(second), event_revision(second), 1);
        if (p.layout.extra_bindings) {
            const auto payment = p.layout.stores_sources() ? fields[p.layout.stack_sources + i] : 0;
            const auto count = p.definition(slot).spell_binding_count(payment);
            for (int ordinal = 2; ordinal < count; ++ordinal) {
                const int target = fields[p.layout.bindings(i) + ordinal - 2];
                emit(event_subject(target), event_revision(target), ordinal);
            }
        }
    }

    void argument_tree(int owner, int id, int ancestor, int source, int target,
                       int parent = -1, int depth = 0, int index = 0) {
        const auto& check = checks[id];
        int bound = entity(source);
        for (const int subject : check.subjects) {
            if (entity(subject) >= 0) { bound = entity(subject); break; }
        }
        const int current = static_cast<int>(arguments.owner.size());
        const auto& recipe = req_templates[check.recipe];
        emit_argument(owner, bound, entity(target), recipe.semantics, ancestor, [&](const auto& write) {
            const auto shifted = [&](int column, double value) { write(11 + column, value); };
            context_features(shifted, context_requirement, -1, -1);
            if (sparse_arguments) ordered_requirement_features(shifted, check, parent, depth, index);
            else requirement_features(shifted, check, parent, depth, index);
        });
        int order = 0;
        for (const int child : check.children) {
            argument_tree(owner, child, current, source, target, recipe.kind, depth + 1, order++);
        }
    }

    BoundEffect bind_effect(const TacticalEffect& recipe, PriorityAction move) const {
        BoundEffect bound{&recipe, move.card};
        if (recipe.recipient == source_subject) bound.targets[0] = move.card;
        else if (recipe.recipient == controller_subject) bound.targets[0] = first_player_target + viewer;
        else {
            const std::array slots{move.target, move.second_target, move.cost_card};
            int count = 0;
            for (auto flags = recipe.bindings; flags; flags &= flags - 1) {
                const int slot = slots[std::countr_zero(flags)];
                if (entity(slot) >= 0 && std::find(bound.targets.begin(), bound.targets.end(), slot) == bound.targets.end()) {
                    bound.targets[count++] = slot;
                }
            }
        }
        return bound;
    }

    bool produces_event(const BoundEffect& effect, const LiveLink& link) const {
        const auto& target = visible[link.target];
        const auto& trigger = live_abilities[link.target_ability].trigger;
        if (trigger.flags & 8) return false;  // Combat events are not spell effects.
        const bool has_targets = effect.targets[0] >= 0;
        for (int index = effect.recipe->signals.begin; index < effect.recipe->signals.end; ++index) {
            const auto& signal = mechanic_signals[index];
            if (signal.event != link.event) continue;
            for (const int ref : effect.targets) {
                if (ref < 0 && has_targets) continue;
                const auto* affected = live(ref);
                const int source = signal.event == event_card_moved || signal.event == event_card_tapped
                    ? ref : visible[link.source].slot;
                if ((trigger.flags & 1) && source >= 0 && source != target.slot) continue;
                if ((trigger.flags & 2) && source == target.slot) continue;
                const bool to_player = player_target(ref);
                const int controller = to_player && signal.event == event_life_gained ? ref - first_player_target
                    : affected ? affected->controller : viewer;
                if ((trigger.flags & 4) && controller != target.controller) continue;
                if ((trigger.flags & 16) && !to_player) continue;
                if (trigger.origin >= 0 && affected && affected->zone != trigger.origin) continue;
                if (trigger.destination >= 0 && signal.destination != trigger.destination) continue;
                if (trigger.counter >= 0 && signal.counter != trigger.counter) continue;
                if (trigger.type >= 0 && affected && !(affected->profile->types & (1U << trigger.type))) continue;
                if (trigger.max_power >= 0 && signal.event != event_card_moved && affected
                        && view.node(ref)[12] && view.node(ref)[11] > trigger.max_power) continue;
                return true;
            }
        }
        return false;
    }

    /*!
     * @brief Attach prospective tactical effects and requirements to the encoded action.
     */
    void action_tactics(int owner, PriorityAction move, const EntityActionTemplate* recipe,
                        std::span<const double> numeric = {}, std::span<const int> mana_sources = {}) {
        const int source = recipe || move.kind == code(ActionKind::play_land) ? move.card : -1;
        std::vector<BoundEffect> effects;
        Check costs{sequence_requirement};
        costs.subjects[0] = source;
        for (const int mana_source : mana_sources) {
            const std::array refs{mana_source, -1, -1};
            costs.children.push_back(assess(mana_tap.requirement, mana_source, viewer, refs));
        }
        if (recipe && recipe->has_mana) {
            Check payment{paid_requirement};
            payment.status = satisfied;
            payment.subjects[0] = source;
            for (const int color : {2, 1, 4, 3, 0}) {
                if (const auto amount = static_cast<int>(numeric[24 + color])) {
                    payment.children.push_back(assess(paid_units[color], source, viewer, {}, amount));
                }
            }
            costs.children.push_back(static_cast<int>(checks.size()));
            checks.push_back(std::move(payment));
        }
        if (recipe) {
            for (int i = recipe->effects.begin; i < recipe->effects.end; ++i) {
                const auto& action = tactical_effects[i];
                const auto& effect = effects.emplace_back(bind_effect(action, move));
                if (action.role == phase_cost) costs.children.push_back(assess(action.requirement, source, viewer, effect.targets));
            }
        }
        for (const int mana_source : mana_sources) effects.push_back({&mana_tap, mana_source, {mana_source, -1, -1}});
        costs.status = conjunction(costs);
        account(costs);
        const int costs_id = static_cast<int>(checks.size());
        checks.push_back(std::move(costs));
        const int root = static_cast<int>(arguments.owner.size());
        argument_context(owner, entity(source), -1, context_costs);
        argument_tree(owner, costs_id, root, source, -1);

        if (effects.empty() || links.empty()) return;
        const auto removed = [](const TacticalEffect& effect) {
            return effect.role == phase_cost && (effect.kind == sacrifice_effect || (effect.kind == move_effect
                && (effect.destination == code(Zone::graveyard) || effect.destination == code(Zone::exile))));
        };
        std::array<bool, cards_capacity> spent{};
        const auto* played = live(source);
        bool develops = false;
        for (const auto& effect : effects) {
            for (const int target : effect.targets) {
                if (target >= 0 && target < cards_capacity && removed(*effect.recipe)) spent[target] = true;
            }
            develops |= played && played->zone == code(Zone::hand) && (played->profile->types & live_permanent_types)
                && effect.recipe->kind == move_effect && (effect.recipe->destination == code(Zone::stack)
                    || effect.recipe->destination == code(Zone::battlefield))
                && std::find(effect.targets.begin(), effect.targets.end(), source) != effect.targets.end();
        }
        struct ActionLink {
            int kind, from, to, event, status, check;
            bool operator==(const ActionLink&) const = default;
        };
        std::vector<ActionLink> emitted;
        for (const auto& link : links) {
            const auto& producer = visible[link.source];
            const auto& receiver = visible[link.target];
            const auto emit = [&](int kind, int from, int to, int status) {
                const ActionLink row{kind, from, to, link.event, status, link.check};
                if (std::find(emitted.begin(), emitted.end(), row) != emitted.end()) return;
                emitted.push_back(row);
                const int index = static_cast<int>(arguments.owner.size());
                argument_context(owner, entity(from), entity(to), kind, link.event, status);
                argument_tree(owner, link.check, index, from, to);
            };
            const auto zones = live_abilities[link.target_ability].zones;
            const bool loses_receiver = spent[receiver.slot] && (zones & (1 << code(Zone::battlefield)))
                && !(zones & ((1 << code(Zone::graveyard)) | (1 << code(Zone::exile))));
            for (const auto& effect : effects) {
                if (effect.source == producer.slot && (!loses_receiver || effect.recipe->role == phase_cost)
                        && produces_event(effect, link)) {
                    emit(context_produces_event, producer.slot, receiver.slot, link.status);
                    break;
                }
            }
            if (develops && (source == producer.slot || source == receiver.slot) && link.status != 2) {
                emit(context_develops_source, producer.slot, receiver.slot, 1);
            }
            for (const auto& effect : effects) {
                const auto& info = *effect.recipe;
                for (const int ref : effect.targets) {
                    if (ref != producer.slot && ref != receiver.slot) continue;
                    const auto& ability = live_abilities[ref == producer.slot ? link.source_ability : link.target_ability];
                    if (removed(info) || (info.role == phase_cost && info.kind == tap_effect && ability.tap)) {
                        emit(context_spends_source, ref, ref == producer.slot ? receiver.slot : producer.slot, link.status);
                    }
                    if (info.role != phase_effect) continue;
                    if (info.kind == damage_effect || info.kind == destroy_effect || info.kind == counter_effect) {
                        emit(context_affects_source, source, ref, link.status);
                    }
                    if (info.kind == modify_effect && info.protection) emit(context_protects_source, source, ref, link.status);
                }
            }
        }
    }

    /*!
     * @brief Append one supported action and its argument rows.
     *
     * Append the action and its argument rows with references to the shared board.
     */
    bool action(PriorityAction move) {
        const int owner = static_cast<int>(actions.owner.size());
        const auto kind = static_cast<ActionKind>(move.kind);
        if (model.pregame_features && p.fields[phase] == code(Phase::pregame)) {
            if (kind == ActionKind::choose_starter && p.current_decision() == Decision::starter) {
                if (entity(move.target) < 0) return false;
                auto row = actions.append();
                row[11] = row[33] = one;
                row[32] = move.target == first_player_target + viewer ? one : 0.;
                argument(owner, 0, 2, 0, 0, entity(move.target));
                return true;
            }
            if ((kind == ActionKind::keep || kind == ActionKind::mulligan)
                    && p.current_decision() == Decision::mulligan) {
                auto row = actions.append();
                row[7] = row[35] = one;
                row[34] = kind == ActionKind::mulligan ? one : 0.;
                return true;
            }
            if (kind == ActionKind::put_on_bottom && p.current_decision() == Decision::bottom) {
                if (entity(move.card) < 0) return false;
                actions.append()[8] = one;
                argument(owner, 0, 2, 0, 0, entity(move.card));
                argument(owner, 3, 2, 0, 0, entity(move.card));
                return true;
            }
            return false;
        }
        if (kind == ActionKind::attack || kind == ActionKind::block || kind == ActionKind::skip_combat_card) {
            actions.append(0, model.extended_entities ? entity(move.card) : -1)[20] = one;
            if (kind != ActionKind::skip_combat_card) argument(owner, 0, 2, 0, 0, entity(move.target));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (model.extended_entities && kind == ActionKind::assign_damage) {
            auto row = actions.append(0, entity(p.fields[damage_source] - 1));
            row[10] = one;
            row[32] = norm(move.target);
            row[33] = norm(p.fields[decision_remaining]);
            argument(owner, 0, 2, 0, 0, entity(move.card));
            return true;
        }
        if (model.extended_entities && kind == ActionKind::order_trigger) {
            const auto trigger = p.pending_trigger(move.target);
            auto row = actions.append(0, entity(trigger.card));
            row[11] = one;
            row[32] = norm(trigger.ability + 1);
            argument(owner, 0, 2, 0, 0, entity(trigger.event_subject));
            return true;
        }
        if (model.extended_entities && kind == ActionKind::target_trigger) {
            actions.append(0, entity(move.card))[12] = one;
            argument(owner, 0, 2, 0, 0, entity(move.target));
            return true;
        }
        if (kind == ActionKind::accept_effect || kind == ActionKind::decline_effect) {
            auto row = actions.append();
            row[13] = row[33] = one;
            row[32] = kind == ActionKind::accept_effect ? one : 0.;
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::scry_keep || kind == ActionKind::scry_bottom || kind == ActionKind::scry_order) {
            actions.append()[15] = one;
            const int count = p.fields[decision_remaining];
            const int top = kind == ActionKind::scry_keep ? 1 : kind == ActionKind::scry_bottom ? 0 : move.target % (count + 1);
            for (int i = 0; i < top; ++i) argument(owner, 3, 2, 1, i);
            for (int i = 0; i < count - top; ++i) argument(owner, 3, 2, 2, i);
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (model.compound_move_features && p.current_decision() == Decision::choose_move
                && (kind == ActionKind::discard || kind == ActionKind::sacrifice)) {
            const bool sacrifice = !p.fields[program_counter];
            if (sacrifice != (kind == ActionKind::sacrifice) || entity(move.card) < 0) return false;
            auto row = actions.append(0, entity(p.fields[resolving_card] - 1));
            row[9] = one;  // Card selection; typed request context distinguishes the operation.
            row[32] = norm(p.fields[decision_remaining]);
            row[33] = sacrifice ? one : 0.;
            argument(owner, 0, 2, 0, 0, entity(move.card));
            argument(owner, 3, 2, 0, 0, entity(move.card));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::discard && p.current_decision() == Decision::discard) {
            actions.append()[9] = one;
            argument(owner, 0, 2, 0, 0, entity(move.card));
            argument(owner, 3, 2, 0, 0, entity(move.card));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::pass || kind == ActionKind::concede) {
            actions.append()[kind == ActionKind::pass ? 3 : 4] = one;
            argument(owner, 0, 2, 0, 0, entity(first_player_target + viewer));
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind == ActionKind::play_land) {
            actions.append(0, entity(move.card))[2] = one;
            if (model.schema == 4 && model.live_features) action_tactics(owner, move, nullptr);
            return true;
        }
        if (kind != ActionKind::cast && kind != ActionKind::activate && kind != ActionKind::tap_mana) return false;
        const int schema_index = model.schema - 2;
        const int card_kind = p.definition_id(move.card);
        const bool mana_move = kind == ActionKind::tap_mana || (kind == ActionKind::activate
            && p.definition(move.card).activations[cards::activation_index(move.ability)].mana);
        const auto& recipe = mana_move ? mana_entities[schema_index][card_kind][cards::activation_index(move.ability)]
            : (kind == ActionKind::cast ? spell_entities : activation_entities)[schema_index][card_kind];
        if (!recipe.supported || (!mana_move && move.ability != 0)) return false;
        auto row = actions.append(0, entity(move.card), -1, recipe.semantics);
        row[mana_move ? 1 : 0] = 1.;
        row[21] = mana_move ? 0. : 1.;
        std::array<int, cards_capacity> sources;
        if (!mana_move && !view.payment(move, row.data(), nullptr, sources.data())) return false;
        const std::array targets{move.target, move.second_target, move.cost_card};
        for (int i = recipe.bindings.begin; i < recipe.bindings.end; ++i) {
            const auto& ref = argument_templates[i];
            if (const int target = entity(targets[ref.selector]); target >= 0) {
                const auto parent = static_cast<int>(arguments.owner.size());
                argument(owner, 0, ref.role, ref.group, ref.order, target, ref.semantics);
                stack_target_arguments(owner, targets[ref.selector], ref, parent);
            }
        }
        for (int i = 0; i < static_cast<int>(row[23]); ++i) argument(owner, 1, 0, 0, i, entity(sources[i]));
        for (int role = 0; role < 2; ++role) {
            for (int i = 0; i < recipe.x_counts[role]; ++i) argument(owner, 2, role, i, 0);
        }
        if (model.schema == 4 && model.live_features) action_tactics(owner, move, &recipe, row,
            std::span(sources).first(static_cast<std::size_t>(row[23])));
        std::transform(row.begin(), row.end(), row.begin(), norm);
        return true;
    }

    PolicyValueBatch batch() const {
        const auto bundles = legacy_bundle_count + (model.dynamic_decks ? std::size(ability_semantic_bundles) : 0);
        return {state.view(), actions.view(), {}, entities.view(), relations.view(),
                arguments.view(), groups, bundles};
    }
};

/*!
 * @brief Run inference in action chunks to bound temporary argument rows.
 * Reuse the encoded board and its tactical assessments for every chunk.
 *
 * Reuses the board for every chunk of the menu. Chunking bounds argument storage
 * while output offsets preserve the original order of the logits.
 */
static bool predict_entities_impl(const PooledModel& model, const PriorityPosition& position, int viewer,
        const SearchKnowledge& knowledge, std::span<const PriorityAction> menu, std::vector<double>& logits,
        double& value, const PublicHistorySummary* history, std::unique_ptr<EntityWorkspace>& workspace,
        bool dense, RequirementPredictionProfile* profile, bool track_growth, CandidateSearchWork* search_work = nullptr,
        NeuralForwardWork* forward_work = nullptr, int forward_options = neural_default_forward) {
    using Clock = std::chrono::steady_clock;
    auto started = profile || search_work ? Clock::now() : Clock::time_point{};
    const auto finish = [&]() {
        if (!profile && !search_work) return std::uint64_t{0};
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count();
        started = now;
        return static_cast<std::uint64_t>(elapsed);
    };
    if (!workspace) workspace = std::make_unique<EntityWorkspace>();
    // Schema 4 uses the measured workspace path. Raw batches and older models keep their original arithmetic.
    const int projection_options = model.schema == 4 ? forward_options : 0;
    EntityEncoder encoder(model, position, viewer, knowledge, *workspace, dense, track_growth ? profile : nullptr,
                          (projection_options & neural_sparse_arguments) != 0,
                          (forward_options & neural_detailed_profile) ? forward_work : nullptr);
    if (!encoder.board(history, true)) return false;
    workspace->failure = LeafInferenceStatus::forward_rejected;
    if (search_work) search_work->state_encoding_ns += finish();
    const std::array decks{encoder.cached_decks[0].get(), encoder.cached_decks[1].get()};
    const auto requirements = encoder.relation_requirements.view();
    if (profile) {
        profile->requirement_rows = dense ? encoder.dense_requirement_count : requirements.rows.size();
        profile->requirement_bytes = dense ? encoder.dense_requirement_count * encoder.relations.width * sizeof(double)
            : requirements.rows.size_bytes() + requirements.features.size_bytes();
    }
    logits.resize(menu.size());
    const auto argument_semantics = projection_options & neural_argument_semantics
        ? std::span<const double>(model.argument_semantic_projections) : std::span<const double>{};
    const auto predict_chunk = [&](double* scores, bool reuse_state) {
        const auto encoding = finish();
        if (profile) profile->feature_ns += encoding;
        if (search_work) search_work->action_encoding_ns += encoding;
        const bool ok = predict_embedded(model.weights, encoder.batch(), model.semantic_embeddings, scores, &value,
                                        workspace->prediction, decks, encoder.deck_relation_offset, requirements,
                                        reuse_state, forward_work, projection_options, argument_semantics,
                                        {workspace->argument_ends, workspace->argument_features}, model.relation_pooling,
                                        model.mean_entity_groups, model.stack_context);
        const auto forward = finish();
        if (profile) profile->forward_ns += forward;
        if (search_work) search_work->forward_ns += forward;
        return ok;
    };
    if (menu.empty()) {
        const bool ok = predict_chunk(nullptr, false);
        if (ok) workspace->failure = LeafInferenceStatus::ok;
        return ok;
    }
    // Bound argument rows while sharing the board projection and value across action chunks.
    constexpr std::size_t action_chunk = 32;
    const auto board_checks = encoder.checks.size();
    for (std::size_t start = 0; start < menu.size(); start += action_chunk) {
        encoder.actions.clear();
        workspace->clear_arguments();
        encoder.checks.resize(board_checks);
        for (const auto move : menu.subspan(start, std::min(action_chunk, menu.size() - start))) {
            if (!encoder.action(move)) return false;
            if (search_work) ++search_work->encoded_actions;
        }
        if (!predict_chunk(logits.data() + start, start != 0 && !(forward_options & neural_repeat_board))) return false;
    }
    workspace->failure = LeafInferenceStatus::ok;
    return true;
}

bool predict_entities(const PooledModel& model, const PriorityPosition& position, int viewer,
                      const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                      std::vector<double>& logits, double& value, const PublicHistorySummary* history,
                      std::unique_ptr<EntityWorkspace>& workspace, CandidateSearchWork* search_work,
                      NeuralForwardWork* forward_work, int forward_options) {
    return predict_entities_impl(model, position, viewer, knowledge, menu, logits, value, history, workspace,
                                 false, nullptr, false, search_work, forward_work, forward_options);
}
}

int cards_predict_neural_menu(const PooledModel* model, const PriorityPosition* position, int viewer,
        const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
        std::size_t count, int forward_options, double* logits, double* value) noexcept {
    if (!model || model->schema != 4 || !position || viewer < 0 || viewer > 1 || !value
            || (count && (!actions || !logits || viewer != position->actor()))
            || (forward_options & ~(neural_repeat_board | neural_default_forward | neural_cache_argument_subtrees))) return 0;
    try {
        std::unique_ptr<cards::detail::EntityWorkspace> workspace;
        const auto visible = knowledge ? *knowledge : SearchKnowledge{};
        std::vector<double> scores;
        for (std::size_t i = 0; i < count; ++i) if (!position->legal(actions[i])) return 0;
        if (!cards::detail::predict_entities(*model, *position, viewer, visible, {actions, count}, scores,
                                             *value, history, workspace, nullptr, nullptr, forward_options)) return 0;
        if (count) std::copy(scores.begin(), scores.end(), logits);
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_profile_requirement_relations(const PooledModel* model, const PriorityPosition* position,
        const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
        std::size_t count, std::size_t repeats, int dense, RequirementPredictionProfile* profile) noexcept {
    if (!model || model->schema != 4 || !position || (!actions && count) || !repeats || repeats > 4096
            || (dense != 0 && dense != 1) || !profile) return 0;
    try {
        using namespace cards::detail;
        std::unique_ptr<EntityWorkspace> workspace;
        std::vector<double> logits;
        double value = 0;
        RequirementPredictionProfile sample{};
        const auto visible = knowledge ? *knowledge : SearchKnowledge{};
        const auto evaluate = [&](bool track_growth) {
            return predict_entities_impl(*model, *position, position->actor(), visible, {actions, count}, logits, value,
                                         history, workspace, dense != 0, &sample, track_growth);
        };
        for (std::size_t i = 0; i < count; ++i) if (!position->legal(actions[i])) return 0;
        if (!evaluate(true)) return 0;
        sample.feature_ns = sample.forward_ns = 0;
        for (std::size_t i = 0; i < repeats; ++i) if (!evaluate(false)) return 0;
        *profile = sample;
        return 1;
    } catch (...) {
        return 0;
    }
}

/*!
 * @brief Build and lend the action and board features for the duration of a visitor call.
 */
int cards_visit_entity_features(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PriorityAction* actions, std::size_t count,
    EntityFeatureVisitor visit, void* context) noexcept {
    return cards_visit_entity_features_with_history(model, position, knowledge, nullptr, actions, count, visit, context);
}

int cards_visit_entity_features_with_history(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, EntityFeatureVisitor visit, void* context) noexcept {
    if (!model || model->schema < 2 || !position || (!actions && count) || !visit) return 0;
    try {
        using namespace cards::detail;
        EntityWorkspace workspace;
        EntityEncoder encoder(*model, *position, position->actor(), knowledge ? *knowledge : SearchKnowledge{}, workspace);
        if (!encoder.board(history)) return 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (!position->legal(actions[i]) || !encoder.action(actions[i])) return 0;
        }
        encoder.relation_requirements.append_dense(encoder.relations);
        const auto batch = encoder.batch();
        visit(context, &batch, model->semantic_embeddings.data(), model->weights.hidden);
        return 1;
    } catch (...) {
        return 0;
    }
}

int cards_entity_semantic_bundle(std::size_t bundle, double* output, std::size_t rows, std::size_t* count) noexcept {
    using namespace cards::detail;
    if (!count || bundle >= legacy_bundle_count + std::size(ability_semantic_bundles)) return 0;
    const bool ability = bundle >= legacy_bundle_count;
    const auto range = ability ? ability_semantic_bundles[bundle - legacy_bundle_count] : semantic_bundles[bundle];
    const auto* members = ability ? ability_semantic_members : semantic_members;
    const auto* descriptions = ability ? ability_semantic_rows : semantic_rows;
    const auto* entries = ability ? ability_semantic_entries : semantic_entries;
    *count = range.end - range.begin;
    if (!output) return 1;
    if (rows < *count) return 0;
    for (int i = range.begin; i < range.end; ++i) {
        auto* row = output + (i - range.begin) * entity_semantic_width;
        std::fill_n(row, entity_semantic_width, 0.0);
        const auto features = descriptions[members[i]];
        for (int j = features.begin; j < features.end; ++j) {
            const auto feature = entries[j];
            row[feature.index] = feature.value;
        }
    }
    return 1;
}
