/*!
 * @file encoder.cpp
 * @brief Encode pooled state and action features and load native policy-value models.
 *
 * Builds actor-relative state, board and action features from catalog templates and live rules data.
 * It prepares feature batches and maps model output back to the supplied legal actions.
 */
#include "encoder.hpp"
#include "../engine/priority_state.hpp"
#include "entity_encoder.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>

namespace cards::detail {
namespace {
constexpr int card_width = 52, player_width = 14, globals_width = 24, effects_width = 18;
constexpr int node_width = static_cast<int>(PooledEncoder::Node{}.size()), action_base_width = 36;
constexpr int relation_width = 1 + 2 * node_width, selection_width = 1 + node_width;
constexpr int state_players = globals_width, state_cards = state_players + 2 * player_width;
constexpr int state_edges = state_cards + 2 * (1 + card_width), state_effects = state_edges + 3 * relation_width;
constexpr int action_source = action_base_width, action_effects = action_source + node_width;
constexpr int action_bindings = action_effects + 2 * effects_width;
constexpr int action_selected = action_bindings + 3 * relation_width + 2;
constexpr int action_mana_sources = action_selected + 3 * selection_width;
constexpr int action_interactions = action_mana_sources + node_width;
static_assert(state_effects + effects_width == pooled_state_width);
static_assert(action_interactions + 2 * effects_width * node_width == pooled_action_width);

enum CardField {
    own_controller = 1, own_owner, card_tapped, face_down, is_token, legendary, summoning_sick, marked,
    card_power, power_known, card_toughness, toughness_known, mana_value, chosen_x, counter_total,
    abilities, triggers, statics, unknown_keywords, first_zone, first_keyword = 38
};
enum ActionField {
    ability_action, mana_action, land_action, pass_priority, concede_feature,
    uses_stack = 21, mana_activations = 23, first_paid_color
};

/*!
 * @brief Describe reusable card features associated with a definition.
 *
 * Maps a catalog definition to generated static features used by the pooled encoder.
 */
struct CardTemplate {
    std::array<std::int8_t, card_width> fields;
    std::array<std::int8_t, effects_width> effects;
    std::array<std::int8_t, 5> continuous, replacements;
};
/*!
 * @brief Describe the static feature recipe for a supported action.
 *
 * Holds the static features for an action recipe. The encoder adds the operands
 * and current payment context from the live action.
 */
struct ActionTemplate {
    bool supported;
    // For target, second target and cost card: zero or one plus the role.
    std::array<std::int8_t, 3> roles;
    std::int8_t effects[5][effects_width];
};
struct ExtraPooledActivation { int definition, index; ActionTemplate recipe; };
#include "generated/encoder_catalog.inc"
const ActionTemplate* activation_recipe(int definition, int index) noexcept {
    if (!index) return &activation_templates[definition];
#ifdef CARDS_EXTRA_POOLED_ACTIVATIONS
    const auto key=std::pair{definition,index};
    const auto it=std::lower_bound(std::begin(extra_activation_pooled),std::end(extra_activation_pooled),key,
        [](const auto& row,const auto& k){ return std::pair{row.definition,row.index}<k; });
    if (it!=std::end(extra_activation_pooled) && it->definition==definition && it->index==index) return &it->recipe;
#endif
    return nullptr;
}
static_assert(std::size(card_templates) == static_cast<std::size_t>(CardKind::count));
static_assert(std::size(spell_templates) == std::size(card_templates));
static_assert(std::size(activation_templates) == std::size(card_templates));
static_assert(std::ranges::equal(template_names, cards::names));

template<class Range>
void add(double* row, const Range& values, int factor = 1) {
    for (const auto value : values) *row++ += factor * value;
}

template<class Range>
void normalize(Range&& row) {
    for (auto& value : row) {
        if (value != 0) value = std::copysign(std::log1p(std::abs(value)), value);
    }
}

void edge(double* relation, const PooledEncoder::Node& from, const PooledEncoder::Node& to) {
    ++relation[0];
    add(relation + 1, from);
    add(relation + 1 + node_width, to);
}
}

/*!
 * @brief Collect visible card features and optionally pool them into the schema-1 state row.
 *
 * Reads position facts relative to the viewer and prepares rows used by action encoding.
 */
PooledEncoder::PooledEncoder(const PriorityPosition& p, int actor, const SearchKnowledge& knowledge,
                             int known_locations, bool pool, bool allow_temporary, bool allow_skip_untap)
    : position(p), viewer(actor) {
    const auto& f = p.fields;
    bool extended_stack = false;
    for (int i = 0; p.layout.extra_bindings && i < f[stack_size]; ++i) {
        extended_stack |= f[p.layout.bindings(i)] != 0;
    }
    if (f[layer_change_count] || f[draft_spell] || extended_stack) {
        supported = false;
        failure = f[layer_change_count] ? LeafInferenceStatus::layer_change
            : f[draft_spell] ? LeafInferenceStatus::draft_spell : LeafInferenceStatus::extended_stack;
        return;
    }
    const auto stage = f[phase];
    const bool playing = stage >= 1 && stage <= 15;
    state[0] = f[turn];
    state[1] = f[active] == actor;
    state[2] = f[priority] == actor;
    state[3] = stage >= code(Phase::begin_combat) && stage <= code(Phase::end_combat);
    state[4] = f[stack_size];
    state[6] = f[zone_replacement_count] + f[player_replacement_count];
    state[playing ? 7 + stage : 23] = 1;

    for (int player = 0; player < 2; ++player) {
        auto& row = nodes[first_player_target + player];
        row[1] = 1;
        auto* stats = row.data() + 2 + card_width;
        stats[0] = player == actor;
        stats[1] = f[life + player];
        stats[5] = (f[lost_players] & (1 << player)) != 0;
        stats[6] = f[lands_played + player];
        stats[7] = 1;
        for (int color = 0; color < color_count; ++color) stats[8 + color] = f[mana + 2 * color + player];
    }

    int observed = 0;
    std::array<bool, cards_capacity> grants{}, restricted{};
    for (int card = 0; card < f[card_count]; ++card) {
        const int host = f[p.layout.attached + card] - 1;
        if (host < 0 || !p.definition_id(card)) continue;
        const auto& rule = p.definition(card).aura;
        grants[host] = grants[host] || rule.grant != GrantedTrigger::none;
        restricted[host] = restricted[host] || rule.restrict_combat;
    }
    for (int card = 0; card < f[card_count]; ++card) {
        const int kind = p.definition_id(card);
        if (!kind) continue;
        const auto zone = p.zone_of(card);
        const int owner = p.owner_of(card);
        auto& player = nodes[first_player_target + owner];
        if (zone == Zone::library) {
            ++player[2 + card_width + 4];
            // Only the searching actor receives eligible card identities; never the order.
            if (!pool && owner == actor && p.current_decision() == Decision::library_search && p.actor() == actor
                    && (p.current_library_search()->look_count
                        ? p.library_search_visible(card, *p.current_library_search())
                        : matches_library_search(*p.current_library_search(), kind))) {
                auto& row = nodes[card];
                row[0] = 1;
                const auto& entry = card_templates[kind];
                std::copy(entry.fields.begin(), entry.fields.end(), row.begin() + 2);
                row[2 + own_controller] = row[2 + own_owner] = 1;
            }
            continue;
        }
        if (zone == Zone::hand) {
            ++player[2 + card_width + 3];
            if (owner != actor) {
                observed += (knowledge.public_hand[block(card)] & bit(card)) != 0;
                continue;
            }
        }
        if (zone == Zone::absent) continue;
        ++observed;
        const auto& entry = card_templates[kind];
        auto& row = nodes[card];
        row[0] = 1;
        auto* stats = row.data() + 2;
        std::copy(entry.fields.begin(), entry.fields.end(), stats);
        const int controller = p.controller_of(card);
        stats[own_controller] = controller == actor;
        stats[own_owner] = owner == actor;
        stats[card_tapped] = p.has_bit(p.layout.tapped, card);
        stats[marked] = f[p.layout.damage + card];
        stats[counter_total] = f[p.layout.counters + card];
        const int zone_index = code(zone) - code(Zone::hand);
        stats[first_zone + zone_index] = 1;
        state[5] += entry.continuous[zone_index];
        state[6] += entry.replacements[zone_index];
        if (zone == Zone::battlefield) {
            // Only the opt-in entity encoder can represent a pending skipped untap.
            const bool rejected_untap = !allow_skip_untap && p.layout.untap_storage
                && p.has_bit(p.layout.skip_untap, card);
            // The flat state combines temporary stats and cannot recover effect-instance counts.
            if ((!allow_temporary && (f[p.layout.temporary + card] || p.temporary_toughness(card)
                    || p.temporary_keywords(card))) || rejected_untap) {
                supported = false;
                failure = rejected_untap ? LeafInferenceStatus::skipped_untap : LeafInferenceStatus::temporary_effect;
                return;
            }
            if (stats[power_known] && stats[toughness_known]) {
                stats[card_power] = p.power(card);
                stats[card_toughness] = p.toughness(card);
                const auto keywords = p.keywords(card);
                constexpr int flags[] = {flying, reach, first_strike, double_strike, deathtouch, lifelink,
                                         trample, vigilance, haste, defender, indestructible, hexproof, 0, cant_block};
                for (std::size_t index = 0; index < std::size(flags); ++index) {
                    stats[first_keyword + index] |= (keywords & flags[index]) != 0;
                }
                stats[summoning_sick] = !(keywords & haste)
                    && f[p.layout.controlled + card] >= std::max(0, f[turn] - (f[active] != controller));
                stats[triggers] += grants[card];
                if (p.layout.keyword_trigger_storage) {
                    for (const auto& entry : cards::keyword_triggers) {
                        const int printed = (p.definition(card).keywords & entry.keyword) != 0;
                        const int live = (keywords & entry.keyword) ? p.keyword_instances(card, entry.keyword) : 0;
                        stats[triggers] += live - printed;
                        stats[unknown_keywords] += (live != 0) - printed;
                    }
                }
                if (restricted[card]) stats[first_keyword + 12] = stats[first_keyword + 13] = 1;
            }
        } else if (kind == static_cast<int>(CardKind::nightmare)) {
            stats[card_power] = stats[card_toughness] = p.land_count(controller, Color::black);
        }
        if (pool) {
            auto* group = state.data() + state_cards + (controller == actor ? 0 : 1 + card_width);
            ++group[0];
            add(group + 1, std::span(stats, card_width));
            add(state.data() + state_effects, entry.effects);
        }
    }
    state[7] = known_locations >= 0 ? known_locations : observed;
    if (!pool) {
        normalize(std::span(state).first<globals_width>());
        return;
    }

    for (int player : {actor, 1 - actor}) {
        const auto offset = state_players + (player == actor ? 0 : player_width);
        add(state.data() + offset, std::span(nodes[first_player_target + player]).last<player_width>());
    }
    for (int card = 0; card < f[card_count]; ++card) {
        if (!nodes[card][0]) continue;
        for (const auto& [slab, kind] : {std::pair{p.layout.attached, 0}, std::pair{p.layout.blocking, 1}}) {
            const int target = f[slab + card] - 1;
            if (target >= 0 && nodes[target][0]) edge(state.data() + state_edges + kind * relation_width, nodes[card], nodes[target]);
        }
        if (p.has_bit(p.layout.attackers, card)) {
            edge(state.data() + state_edges + 2 * relation_width, nodes[card], node(first_player_target + 1 - f[active]));
        }
    }
    normalize(state);
}

const PooledEncoder::Node& PooledEncoder::node(int reference) const noexcept {
    static constexpr Node absent{};
    return reference >= 0 && reference < static_cast<int>(nodes.size()) ? nodes[reference] : absent;
}

/*!
 * @brief Encode the mana payment and its source features for an action.
 *
 * Produces features from the payment plan, including mana source slots when requested.
 */
bool PooledEncoder::payment(PriorityAction action, double* row, double* sources, int* source_indices, int* source_abilities) const {
    const auto& p = position;
    const auto& definition = p.definition(action.card);
    const bool casting = action.kind == code(ActionKind::cast);
    const auto index = cards::activation_index(action.ability);
    const auto cost = casting ? p.spell_cost(viewer, definition, action.ability)
        : cards::payment_cost(definition.activations[index].cost, definition.activations[index].payments,
                              cards::activation_payment(action.ability));
    const auto reserved = !casting && definition.activations[index].tap ? action.card : no_target;
    const auto record = [&](int source, int ability = -1) {
        if (source_abilities) source_abilities[static_cast<std::size_t>(row[mana_activations])] = ability;
        if (source_indices) source_indices[static_cast<std::size_t>(row[mana_activations])] = source;
        ++row[mana_activations];
        if (sources) add(sources, node(source));
    };
    if (p.has_mana_creatures) {
        PriorityPosition::ManaPayment plan;
        if (p.plan_mana(viewer, cost, reserved, plan, casting ? no_target : action.cost_card)) {
            for (int color = 0; color < color_count; ++color) {
                row[first_paid_color + color] = p.fields[mana + 2 * color + viewer] - plan.pool[color];
            }
            for (int slot = 0; slot < plan.size; ++slot) {
                row[first_paid_color + plan.colors[slot]] += plan.amounts[slot];
                record(plan.sources[slot], plan.abilities[slot]);
            }
            return true;
        }
    }
    // Mirror basic-land payment without modifying the board.
    int generic = cost.generic;
    std::array<int, color_count> deficit{}, remaining_pool{};
    for (int color = 0; color < color_count; ++color) {
        const int pool = p.fields[mana + 2 * color + viewer];
        const int used = std::min(pool, cost.required(color));
        deficit[color] = cost.required(color) - used;
        remaining_pool[color] = pool - used;
        row[first_paid_color + color] = cost.required(color);
    }
    for (int color = 0; color < color_count; ++color) {
        const int used = std::min(remaining_pool[color], generic);
        row[first_paid_color + color] += used;
        generic -= used;
    }
    PriorityPosition::Masks used{};
    for (int color = 0; color < color_count; ++color) {
        for (int b = 0; deficit[color] && b < p.layout.blocks; ++b) {
            for (Mask lands = p.untapped_lands(viewer, color, b); lands && deficit[color]; lands &= lands - 1) {
                const int slot = std::countr_zero(lands);
                used[b] |= bit(slot);
                record(b * block_bits + slot);
                --deficit[color];
            }
        }
        if (deficit[color]) return false;
    }
    for (int b = 0; generic && b < p.layout.blocks; ++b) {
        Mask lands = 0;
        for (int color = 0; color < color_count; ++color) lands |= p.untapped_lands(viewer, color, b);
        for (lands &= ~used[b]; lands && generic; lands &= lands - 1) {
            const int source = b * block_bits + std::countr_zero(lands);
            ++row[first_paid_color + static_cast<int>(p.definition(source).color)];
            record(source);
            --generic;
        }
    }
    return generic == 0;
}

/*!
 * @brief Fill the pooled action row with semantics, arguments and payment features.
 *
 * Combines the shared template, source and target context, and payment into one action row.
 */
bool PooledEncoder::encode_action(PriorityAction action, std::span<double, pooled_action_width> output) const {
    if (viewer != position.actor()) return false;
    std::fill(output.begin(), output.end(), 0.);
    auto* row = output.data();
    static constexpr Node absent{};
    switch (static_cast<ActionKind>(action.kind)) {
    case ActionKind::pass:
    case ActionKind::concede:
        row[action.kind == code(ActionKind::pass) ? pass_priority : concede_feature] = 1;
        edge(row + action_bindings + 2 * relation_width, absent, node(first_player_target + viewer));
        break;
    case ActionKind::play_land:
        row[land_action] = 1;
        add(row + action_source, node(action.card));
        break;
    case ActionKind::cast:
    case ActionKind::activate: {
        const auto kind = position.definition_id(action.card);
        const bool casting = action.kind == code(ActionKind::cast);
        if (casting && (position.definition(action.card).has_target_range()
                || position.definition(action.card).spell_binding_count(action.ability) > 2)) return false;
        const auto* selected = casting ? &spell_templates[kind] : activation_recipe(kind,cards::activation_index(action.ability));
        if (!selected || !selected->supported || (!casting && action.ability != 0 && !position.definition(action.card).activations[cards::activation_index(action.ability)].fixed_payment_recipe(action.ability))) return false;
        const auto& recipe=*selected;
        row[ability_action] = row[uses_stack] = 1;
        add(row + action_source, node(action.card));
        add(row + action_effects, recipe.effects[0]);
        add(row + action_effects + effects_width, recipe.effects[1]);
        const std::array targets{action.target, action.second_target, action.cost_card};
        for (std::size_t index = 0; index < targets.size(); ++index) {
            if (!recipe.roles[index]) continue;
            const auto& target = node(targets[index]);
            if (!target[0] && !target[1]) continue;
            const int role = recipe.roles[index] - 1;
            edge(row + action_bindings + role * relation_width, absent, target);
            auto* interactions = row + action_interactions + role * effects_width * node_width;
            for (int effect = 0; effect < effects_width; ++effect) {
                if (const int amount = recipe.effects[2 + index][effect]) add(interactions + effect * node_width, target, amount);
            }
        }
        if (!payment(action, row, row + action_mana_sources)) return false;
        break;
    }
    // Native draft moves can represent only part of a Python complete option.
    default: return false;
    }
    normalize(output);
    return true;
}

/*!
 * @brief Select the encoder for the loaded model and evaluate the position and action menu.
 *
 * Selects the encoder for the model schema. The pooled path computes the state
 * embedding once and uses it to score every supplied action.
 */
bool PooledInference::predict(const PooledModel& model, const PriorityPosition& position, int viewer,
                              const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                              const PublicHistorySummary* history, CandidateSearchWork* search_work,
                              NeuralForwardWork* forward_work, int forward_options) {
    if (model.schema != 1) return predict_entities(model, position, viewer, knowledge, menu, logits, value, history,
                                                   entity_workspace, search_work, forward_work, forward_options);
    const PooledEncoder encoder(position, viewer, knowledge);
    if (!encoder.supported) return false;
    const auto& weights = model.weights;
    hidden.resize(2 * weights.hidden);
    const auto state_hidden = std::span(hidden).first(weights.hidden);
    const auto action_hidden = std::span(hidden).last(weights.hidden);
    const double scale = std::sqrt(static_cast<double>(weights.hidden));
    value = pooled_value(weights, encoder.state, state_hidden);
    logits.resize(menu.size());
    for (std::size_t i = 0; i < menu.size(); ++i) {
        if (!encoder.encode_action(menu[i], action_row)) return false;
        logits[i] = pooled_logit(weights, action_row, state_hidden, action_hidden, scale);
    }
    return true;
}

}

int cards_catalog_legacy_projection_available() noexcept {
#if defined(CARDS_RUNTIME_ONLY_CATALOG) || defined(CARDS_R1_LINKED_CATALOG)
    return 0;
#else
    return 1;
#endif
}

int cards_encode_pooled_v1(const PriorityPosition* position, const SearchKnowledge* knowledge, int known_locations,
                           const PriorityAction* actions, std::size_t count, double* state, double* action_rows) noexcept {
    if (!cards_catalog_legacy_projection_available()) return 0;
    if (!position || (!actions && count) || (!action_rows && count) || !state || known_locations < -1) return 0;
    const cards::detail::PooledEncoder encoder(*position, position->actor(), knowledge ? *knowledge : SearchKnowledge{}, known_locations);
    if (!encoder.supported) return 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!position->legal(actions[i]) || !encoder.encode_action(actions[i], std::span<double, pooled_action_width>(
                action_rows + i * pooled_action_width, pooled_action_width))) return 0;
    }
    std::copy(encoder.state.begin(), encoder.state.end(), state);
    return 1;
}

/*!
 * @brief Validate the model file and bind inference views to the loaded storage.
 *
 * Reads the model file, validates the schema and constructs layer views into owned weight storage.
 */
PooledModel* cards_pooled_model_load(const char* path) noexcept {
#if defined(CARDS_R1_LINKED_CATALOG) || defined(CARDS_RUNTIME_ONLY_CATALOG)
    // An experimental semantic or runtime-only catalog must not load legacy models.
    (void)path;
    return nullptr;
#endif

    if (!path) return nullptr;
    try {
        static_assert(std::endian::native == std::endian::little && sizeof(double) == 8
                      && std::numeric_limits<double>::is_iec559);
        std::ifstream file(std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(path))), std::ios::binary);
        std::uint32_t hidden = 0;
        char magic[8]{};
        if (!file.read(magic, sizeof(magic))) return nullptr;
        const auto header = std::string_view(magic, sizeof(magic));
        const bool contextual = header == "CARDPV10";
        if ((!contextual && (header.substr(0, 7) != "CARDPV0" || magic[7] < '1' || magic[7] > '9'))
                || !file.read(reinterpret_cast<char*>(&hidden), sizeof(hidden)) || !hidden || hidden > 1024) return nullptr;
        auto model = std::make_unique<PooledModel>();
        model->schema = contextual ? 10 : magic[7] - '0';
        if (model->schema >= 5) {
            std::uint32_t flags = 0;
            model->dynamic_decks = model->schema >= 6;
            model->factorized_requirements = model->schema == 7;
            if (!file.read(reinterpret_cast<char*>(&flags), sizeof(flags)) || flags > (model->dynamic_decks ? 255u : 1u)
                    || ((flags & 8u) && !(flags & 1u))) return nullptr;
            if (model->schema >= 8) {
                std::uint32_t schema = 0, pooling = 0;
                if (!file.read(reinterpret_cast<char*>(&schema), sizeof(schema)) || (schema != 4 && schema != 5)
                        || !file.read(reinterpret_cast<char*>(&pooling), sizeof(pooling)) || (model->schema == 8 && pooling < 1)
                        || pooling > static_cast<std::uint32_t>(cards::detail::RelationPooling::log_mean)) return nullptr;
                model->factorized_requirements = schema == 5;
                model->relation_pooling = static_cast<cards::detail::RelationPooling>(pooling);
                model->mean_entity_groups = model->schema == 9;
                if (contextual) {
                    std::uint32_t context = 0;
                    if (schema != 5 || model->relation_pooling != cards::detail::RelationPooling::mean
                            || !file.read(reinterpret_cast<char*>(&context), sizeof(context)) || context < 1
                            || context > static_cast<std::uint32_t>(cards::detail::StackContext::entity_mean)) return nullptr;
                    model->stack_context = static_cast<cards::detail::StackContext>(context);
                    model->mean_entity_groups = true;
                }
            }
            if ((flags & 240u) && !model->factorized_requirements) return nullptr;
            // Keep the ID control free of derived deck/live mechanical semantics.
            if ((flags & 128u) && (flags & 6u) != 6u) return nullptr;
            model->identity_semantics = (flags & 128u) != 0;
            if (model->identity_semantics && !cards_entity_identity_supported()) return nullptr;
            model->skip_untap_features = (flags & 16u) != 0;
            model->compound_move_features = (flags & 32u) != 0;
            model->pregame_features = (flags & 64u) != 0;
            model->schema = model->dynamic_decks ? 4 : 2;
            model->extended_entities = true;
            model->encode_history = (flags & 1u) != 0;
            model->deck_features = (flags & 2u) == 0;
            model->live_features = (flags & 4u) == 0;
            model->opponent_features = (flags & 8u) != 0;
        }
        const auto widths = cards::detail::model_layer_widths(model->schema, hidden);
        auto& data = model->storage;
        std::size_t count = 2 * hidden + 1;
        for (const auto width : widths) if (width) count += (width + 1) * hidden;
        if (model->schema == 4) count += hidden * hidden;
        data.resize(count);
        if (!file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(double))
                || !std::all_of(data.begin(), data.end(), [](double value) { return std::isfinite(value); })) return nullptr;
        if (model->schema >= 3 && !model->dynamic_decks) {
            const auto integer = [&]() {
                std::int32_t word = 0;
                if (!file.read(reinterpret_cast<char*>(&word), sizeof(word))) throw std::runtime_error("deck features");
                return word;
            };
            for (auto& deck : model->decks) {
                const int entries = integer(), links = integer();
                if (entries <= 0 || entries >= static_cast<int>(CardKind::count) || links < 0 || links > 65536) return nullptr;
                std::array<bool, static_cast<int>(CardKind::count)> seen{};
                int total = 0;
                for (int i = 0; i < entries; ++i) {
                    const int bytes = integer();
                    std::array<char, 256> name;
                    if (bytes <= 0 || bytes > static_cast<int>(name.size()) || !file.read(name.data(), bytes)) return nullptr;
                    const int kind = cards_definition_id(name.data(), bytes);
                    if (!kind || seen[kind]) return nullptr;
                    seen[kind] = true;
                    auto& card = deck.cards.emplace_back();
                    card.kind = kind;
                    card.copies = integer();
                    card.unknowns = integer();
                    card.missing = integer();
                    const int additions = integer();
                    if (card.copies < 1 || card.copies > cards_capacity
                            || card.unknowns < 0 || card.unknowns > 65536
                            || card.missing < 0 || card.missing > 65536 || additions < 0 || additions > 4096) return nullptr;
                    total += card.copies;
                    for (auto& role : card.roles) {
                        role = integer();
                        if (role < 0 || role > 4096) return nullptr;
                    }
                    for (int j = 0; j < additions; ++j) {
                        const int ability = integer(), role = integer();
                        if (ability < 0 || ability >= 64 || role < 0 || role >= static_cast<int>(card.roles.size())) return nullptr;
                        card.additions.emplace_back(ability, role);
                    }
                }
                if (total > cards_capacity) return nullptr;
                for (int i = 0; i < links; ++i) {
                    DeckModelProfile::Link link{integer(), integer(), integer(), integer()};
                    if (link.source < 0 || link.source >= entries || link.target < 0 || link.target >= entries
                            || link.mechanic < -1 || link.mechanic >= 7 || link.requirements < 0 || link.requirements > 65536) return nullptr;
                    deck.links.push_back(link);
                }
            }
        }
        if (file.peek() != std::istream::traits_type::eof()) return nullptr;
        auto& w = model->weights;
        w.hidden = hidden;
        const double* next = data.data();
        const auto consume = [&](std::size_t count) {
            const double* start = next;
            next += count;
            return start;
        };
        const auto layer = [&](std::size_t width) -> PolicyValueLayer {
            return width ? PolicyValueLayer{consume(width * hidden), consume(hidden)} : PolicyValueLayer{};
        };
        w.state = layer(widths[0]);
        w.action = layer(widths[1]);
        w.semantic = layer(widths[2]);
        w.entity = layer(widths[3]);
        w.relation = layer(widths[4]);
        w.argument = layer(widths[5]);
        w.policy_head = consume(hidden);
        w.value_head = consume(hidden);
        w.value_bias = *consume(1);
        if (model->schema == 4) w.argument_tree = consume(hidden * hidden);
        if (model->schema != 1) cards::detail::prepare_entity_model(*model);
#if defined(CARDS_INFERENCE_MIXED_MODE) && CARDS_INFERENCE_MIXED_MODE != 0
        if (cards_native_model_schema(model.get()) == 5 && hidden == 32
                && !cards_native_model_set_mixed_projection(model.get(), CARDS_INFERENCE_MIXED_MODE)) return nullptr;
#endif
#if defined(CARDS_INFERENCE_REUSE) && CARDS_INFERENCE_REUSE
        if (cards_native_model_schema(model.get()) == 5
                && !cards_native_model_configure_reuse(model.get(),CARDS_INFERENCE_REUSE,0,0)) return nullptr;
#endif
        return model.release();
    } catch (...) {
        return nullptr;
    }
}

void cards_pooled_model_destroy(PooledModel* model) noexcept { delete model; }

int cards_pooled_predict_v1(const PooledModel* model, const PriorityPosition* position, const SearchKnowledge* knowledge,
                            const PriorityAction* actions, std::size_t count, double* logits, double* value) noexcept {
    return model && model->schema == 1 && cards_native_predict(model, position, knowledge, actions, count, logits, value);
}

int cards_native_model_schema(const PooledModel* model) noexcept {
    return model ? (model->factorized_requirements ? 5 : model->schema) : 0;
}

bool cards_native_model_predict_features(const PooledModel* model, const PolicyValueBatch* batch,
                                         double* logits, double* values) noexcept {
    if (!model || model->schema != 4 || !batch || batch->groups != entity_group_count) return false;
    const auto hidden = model->weights.hidden;
    const auto widths = cards::detail::model_layer_widths(4, hidden);
    if (batch->states.width != widths[0] - batch->groups * (hidden + 1) - hidden - 1
            || batch->actions.width != widths[1] - 3 * hidden || batch->semantics.width != widths[2]
            || batch->entities.width != widths[3] - hidden || batch->relations.width != widths[4] - 2 * hidden
            || batch->arguments.width != widths[5] - 3 * hidden) return false;
    return cards::detail::predict_rows(&model->weights, batch, logits, values, model->relation_pooling,
                                       model->mean_entity_groups, model->stack_context);
}

/*!
 * @brief Compare the configured decks with the model's deck profiles when required.
 */
int cards_native_model_matches_game(const PooledModel* model, const GameConfig* config) noexcept {
    if (!model || !config) return 0;
    if (model->schema < 3 || model->dynamic_decks) return 1;
    const auto total = static_cast<std::int64_t>(config->deck_size[0]) + config->deck_size[1];
    if (config->deck_size[0] < 1 || config->deck_size[1] < 1 || total > cards_capacity) return 0;
    constexpr int definitions = static_cast<int>(CardKind::count);
    int offset = 0;
    for (int seat = 0; seat < 2; ++seat) {
        std::array<int, definitions> counts{};
        for (int i = 0; i < config->deck_size[seat]; ++i) {
            const int kind = config->definitions[offset++];
            if (kind <= 0 || kind >= definitions) return 0;
            ++counts[kind];
        }
        for (const auto& card : model->decks[seat].cards) counts[card.kind] -= card.copies;
        if (std::any_of(counts.begin(), counts.end(), [](int count) { return count != 0; })) return 0;
    }
    return 1;
}

/*!
 * @brief Validate the call and predict for the current actor.
 */
int cards_native_predict(const PooledModel* model, const PriorityPosition* position, const SearchKnowledge* knowledge,
                         const PriorityAction* actions, std::size_t count, double* logits, double* value) noexcept {
    return cards_native_predict_with_history(model, position, knowledge, nullptr, actions, count, logits, value);
}

int cards_native_predict_with_history(const PooledModel* model, const PriorityPosition* position,
        const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
        std::size_t count, double* logits, double* value) noexcept {
    if (!model || !position || !value || (count && (!actions || !logits))) return 0;
    try {
        for (std::size_t i = 0; i < count; ++i) {
            if (!position->legal(actions[i])) return 0;
        }
        cards::detail::PooledInference inference;
        if (!inference.predict(*model, *position, position->actor(), knowledge ? *knowledge : SearchKnowledge{},
                               {actions, count}, history)) return 0;
        if (count) std::copy(inference.logits.begin(), inference.logits.end(), logits);
        *value = inference.value;
        return 1;
    } catch (...) {
        return 0;
    }
}
