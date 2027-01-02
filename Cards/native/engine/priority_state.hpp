/*!
 * @file priority_state.hpp
 * @brief Compact, reversible runtime shared by the native rules and search.
 * Defines field offsets, a full-state Zobrist key, action generation and
 * the helpers used by each rule implementation file.
 *
 * A layout assigns offsets into a flat word buffer for the selected game features.
 * Slots and revisions identify cards and their incarnations. Journaled writes update
 * the position key so a search can revisit the same root after exploring a branch.
 */
#pragma once

#include "../rules/card_rules.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

namespace cards::detail {
using Word = std::int32_t;
using Mask = std::uint32_t;

constexpr int block_bits = sizeof(Mask) * CHAR_BIT;
constexpr int block_count = cards_capacity / block_bits;
constexpr int slot_bits = 8;
constexpr Word slot_mask = (1 << slot_bits) - 1;
constexpr int target_bits = slot_bits + 1;
constexpr Word target_mask = (1 << target_bits) - 1;
constexpr int action_shift = slot_bits + target_bits;
constexpr int ability_shift = action_shift + 2;
constexpr int controller_shift = ability_shift + 5;
constexpr Word pending_deferred_bit = 1 << slot_bits; // pending rows have no packed target
static_assert(cards_capacity == (1 << slot_bits) && cards_capacity % block_bits == 0);

static_assert(std::is_trivially_copyable_v<PositionImage>);
static_assert(sizeof(ReplacementSource) == 3 * sizeof(Word));
static_assert(sizeof(EntryCondition) == 6 * sizeof(Word));
constexpr std::size_t event_instruction_words = 3;
static_assert(sizeof(EventInstruction) == event_instruction_words * sizeof(Word));
static_assert(sizeof(ZoneReplacement) == 12 * sizeof(Word) + sizeof(EntryCondition) + sizeof(EventProgram));
static_assert(sizeof(DamageCondition) == 4 * sizeof(Word));
static_assert(sizeof(PlayerEventReplacement) == 18 * sizeof(Word) + sizeof(EventProgram));
static_assert(sizeof(ReplacementFrame) == (22 + block_count + replacement_choice_capacity / 4) * sizeof(Word));
constexpr std::size_t trigger_fact_words = 9;
static_assert(sizeof(TriggerFacts) == trigger_fact_words * sizeof(Word));
constexpr std::size_t layer_change_words = 15;
static_assert(sizeof(BoundLayerChange) == layer_change_words * sizeof(Word));
constexpr std::size_t delayed_batch_words = 7 + delayed_member_capacity;
static_assert(sizeof(DelayedBatchRow) == delayed_batch_words * sizeof(Word));
constexpr std::size_t semantic_words = 15 + semantic_local_capacity + trigger_fact_words;
static_assert(sizeof(SemanticContinuation) == semantic_words * sizeof(Word));
static_assert(sizeof(PositionImage) == (73 + semantic_words + spell_binding_capacity + trigger_fact_words + layer_change_capacity * layer_change_words
                  + event_code_capacity * event_instruction_words + delayed_batch_capacity * delayed_batch_words
                  + (42 + 2 * trigger_fact_words + block_count) * cards_capacity) * sizeof(Word)
              + zone_replacement_capacity * sizeof(ZoneReplacement)
              + player_replacement_capacity * sizeof(PlayerEventReplacement) + sizeof(ReplacementFrame));
static_assert(std::is_trivially_copyable_v<GameConfig> && sizeof(GameConfig) == (11 + cards_capacity) * sizeof(Word));
static_assert(sizeof(PriorityAction) == 6 * sizeof(Word));
static_assert(sizeof(PrioritySearchResult) == 10 * sizeof(Word));

constexpr std::size_t header_words = offsetof(PositionImage, cards) / sizeof(Word);
constexpr std::size_t life = offsetof(PositionImage, life) / sizeof(Word);
constexpr std::size_t mana = offsetof(PositionImage, mana) / sizeof(Word);
constexpr std::size_t active = offsetof(PositionImage, active) / sizeof(Word);
constexpr std::size_t priority = offsetof(PositionImage, priority) / sizeof(Word);
constexpr std::size_t passes = offsetof(PositionImage, passes) / sizeof(Word);
constexpr std::size_t closed = offsetof(PositionImage, closed) / sizeof(Word);
constexpr std::size_t card_count = offsetof(PositionImage, card_count) / sizeof(Word);
constexpr std::size_t stack_size = offsetof(PositionImage, stack_size) / sizeof(Word);
constexpr std::size_t main_phase = offsetof(PositionImage, main_phase) / sizeof(Word);
constexpr std::size_t lands_played = offsetof(PositionImage, lands_played) / sizeof(Word);
constexpr std::size_t phase = offsetof(PositionImage, phase) / sizeof(Word);
constexpr std::size_t turn = offsetof(PositionImage, turn) / sizeof(Word);
constexpr std::size_t skip_first_draw = offsetof(PositionImage, skip_first_draw) / sizeof(Word);
constexpr std::size_t lost_players = offsetof(PositionImage, lost_players) / sizeof(Word);
constexpr std::size_t library_top = offsetof(PositionImage, library_top) / sizeof(Word);
constexpr std::size_t decision = offsetof(PositionImage, decision) / sizeof(Word);
constexpr std::size_t decision_card = offsetof(PositionImage, decision_card) / sizeof(Word);
constexpr std::size_t damage_source = offsetof(PositionImage, damage_source) / sizeof(Word);
constexpr std::size_t decision_remaining = offsetof(PositionImage, decision_remaining) / sizeof(Word);
constexpr std::size_t had_attackers = offsetof(PositionImage, had_attackers) / sizeof(Word);
constexpr std::size_t opening_hand_size = offsetof(PositionImage, opening_hand_size) / sizeof(Word);
constexpr std::size_t setup_actor = offsetof(PositionImage, setup_actor) / sizeof(Word);
constexpr std::size_t setup_pending = offsetof(PositionImage, setup_pending) / sizeof(Word);
constexpr std::size_t setup_redraw = offsetof(PositionImage, setup_redraw) / sizeof(Word);
constexpr std::size_t mulligans = offsetof(PositionImage, mulligans) / sizeof(Word);
constexpr std::size_t random_seed = offsetof(PositionImage, random_seed) / sizeof(Word);
constexpr std::size_t random_cursor = offsetof(PositionImage, random_cursor) / sizeof(Word);
constexpr std::size_t menu_flags = offsetof(PositionImage, menu_flags) / sizeof(Word);
constexpr std::size_t trigger_player = offsetof(PositionImage, trigger_player) / sizeof(Word);
constexpr std::size_t resolving_card = offsetof(PositionImage, resolving_card) / sizeof(Word);
constexpr std::size_t program_counter = offsetof(PositionImage, program_counter) / sizeof(Word);
constexpr std::size_t resolving_target = offsetof(PositionImage, resolving_target) / sizeof(Word);
constexpr std::size_t resolving_source_revision = offsetof(PositionImage, resolving_source_revision) / sizeof(Word);
constexpr std::size_t resolving_target_revision = offsetof(PositionImage, resolving_target_revision) / sizeof(Word);
constexpr std::size_t failed_draw_players = offsetof(PositionImage, failed_draw_players) / sizeof(Word);
constexpr std::size_t resolving_controller_override = offsetof(PositionImage, resolving_controller_override) / sizeof(Word);
constexpr std::size_t zone_replacement_count = offsetof(PositionImage, zone_replacement_count) / sizeof(Word);
constexpr std::size_t zone_replacement_rules = offsetof(PositionImage, zone_replacements) / sizeof(Word);
constexpr std::size_t zone_replacement_words = sizeof(ZoneReplacement) / sizeof(Word);
constexpr std::size_t replacement_uses = offsetof(ZoneReplacement, uses) / sizeof(Word);
constexpr std::size_t player_replacement_count = offsetof(PositionImage, player_replacement_count) / sizeof(Word);
constexpr std::size_t player_replacement_rules = offsetof(PositionImage, player_replacements) / sizeof(Word);
constexpr std::size_t player_replacement_words = sizeof(PlayerEventReplacement) / sizeof(Word);
constexpr std::size_t player_replacement_uses = offsetof(PlayerEventReplacement, uses) / sizeof(Word);
constexpr std::size_t player_replacement_budget = offsetof(PlayerEventReplacement, budget) / sizeof(Word);
constexpr std::size_t replacement_frame = offsetof(PositionImage, replacement) / sizeof(Word);
constexpr std::size_t replacement_decision = replacement_frame + offsetof(ReplacementFrame, decision) / sizeof(Word);
constexpr std::size_t replacement_actor = replacement_frame + offsetof(ReplacementFrame, actor) / sizeof(Word);
constexpr std::size_t replacement_card = replacement_frame + offsetof(ReplacementFrame, card) / sizeof(Word);
constexpr std::size_t replacement_zone = replacement_frame + offsetof(ReplacementFrame, requested_zone) / sizeof(Word);
constexpr std::size_t replacement_origin = replacement_frame + offsetof(ReplacementFrame, origin) / sizeof(Word);
constexpr std::size_t replacement_count = replacement_frame + offsetof(ReplacementFrame, choice_count) / sizeof(Word);
constexpr std::size_t replacement_rule = replacement_frame + offsetof(ReplacementFrame, selected_rule) / sizeof(Word);
constexpr std::size_t replacement_player_event = replacement_frame + offsetof(ReplacementFrame, player_event) / sizeof(Word);
constexpr std::size_t replacement_event_amount = replacement_frame + offsetof(ReplacementFrame, event_amount) / sizeof(Word);
constexpr std::size_t replacement_damage_target = replacement_frame + offsetof(ReplacementFrame, damage_target) / sizeof(Word);
constexpr std::size_t replacement_other_damage_source = replacement_frame
    + offsetof(ReplacementFrame, other_damage_source) / sizeof(Word);
constexpr std::size_t replacement_action = replacement_frame + offsetof(ReplacementFrame, action) / sizeof(Word);
constexpr std::size_t replacement_entry = replacement_frame + offsetof(ReplacementFrame, entry) / sizeof(Word);
constexpr std::size_t replacement_options = replacement_frame + offsetof(ReplacementFrame, options) / sizeof(Word);
constexpr std::size_t replacement_choices = replacement_frame + offsetof(ReplacementFrame, choices) / sizeof(Word);
enum class ReplacementOrigin : Word { action = 1, move, control };
constexpr std::size_t resolving_facts = offsetof(PositionImage, resolving_facts) / sizeof(Word);
constexpr std::size_t semantic_frame = offsetof(PositionImage, semantic) / sizeof(Word);
enum class SemanticRole : Word { spell=1, trigger, activation };
// Only complete owning bodies may suspend. A legacy continuation or modal
// wrapper has its own program counter and cannot nest an R1 continuation.
inline const cards::r1::Program* semantic_spec(Word kind, Word role, Word ability) noexcept {
    if (!cards::valid_definition(kind) || ability < 0) return nullptr;
    const auto& def=cards::definition(kind);
    const cards::Command* command=nullptr;
    cards::TargetSpec target{},second{};
    auto event=cards::EventBinding::none;
    bool range=false;
    if (role==static_cast<Word>(SemanticRole::spell) && ability==0 && def.effect==cards::Effect::command) {
        command=&def.immediate; target=def.target;second=def.second_target;range=def.has_target_range();
    }
    if (role==static_cast<Word>(SemanticRole::trigger) && static_cast<std::size_t>(ability)<def.triggers.size()) {
        const auto& a=def.triggers[ability];
        if (!a.optional && a.continuation.empty()) {
            command=&a.command; target=a.target; event=a.binding;
        }
    }
    if (role==static_cast<Word>(SemanticRole::activation) && static_cast<std::size_t>(ability)<def.activations.size()) {
        const auto& a=def.activations[ability];
        if (a.continuation.empty()) {
            command=&a.command; target=a.target;
        }
    }
    if (!command || command->op!=cards::Op::semantic_program || !command->semantic
            || command->condition || command->amount_expr || command->toughness_expr) return nullptr;
    using B=cards::r1::Binding;
    const auto* program=command->semantic;
    if (program->event != (event==cards::EventBinding::player?B::player:event==cards::EventBinding::creature?B::object:B::none)) return nullptr;
    if (program->reads_payment && role==static_cast<Word>(SemanticRole::trigger)) return nullptr;
    if (range) {
        if (target.type!=cards::Target::creature || program->target!=B::object_range || program->can_suspend
                || program->second_target!=B::none) return nullptr;
        return program;
    }
    const auto binding=[](cards::Target t) {
        return t==cards::Target::none?B::none:t==cards::Target::player?B::player:
            t==cards::Target::player_or_creature?B::damageable:t==cards::Target::spell?B::spell:B::object;
    };
    const auto first=binding(target.type);
    if (target.optional && first!=B::object) return nullptr;
    if (program->target!=(target.optional?B::optional_object:first)
            || program->second_target!=(second.optional?B::optional_object:binding(second.type))) return nullptr;
    return program;
}
inline const cards::LibrarySearch* semantic_search_spec(const SemanticContinuation& frame) noexcept {
    const auto* program=semantic_spec(frame.definition,frame.role,frame.ability);
    if (!program || frame.pc<1 || static_cast<std::size_t>(frame.pc)>=program->code.size()) return nullptr;
    const auto instruction=program->code[frame.pc-1];
    if (instruction.op!=cards::r1::Opcode::choice || instruction.a!=static_cast<int>(cards::r1::Choice::library_search)
            || instruction.b<0 || static_cast<std::size_t>(instruction.b)>=program->searches.size()) return nullptr;
    return program->searches[instruction.b];
}
constexpr std::size_t layer_change_count = offsetof(PositionImage, layer_change_count) / sizeof(Word);
constexpr std::size_t layer_changes = offsetof(PositionImage, layer_changes) / sizeof(Word);
constexpr std::size_t type_layer_count = offsetof(PositionImage, type_layer_count) / sizeof(Word);
constexpr std::size_t dynamic_type_count = offsetof(PositionImage, dynamic_type_count) / sizeof(Word);
constexpr std::size_t copy_entries = offsetof(PositionImage, copy_entries) / sizeof(Word);
constexpr std::size_t draft_spell = offsetof(PositionImage, draft_spell) / sizeof(Word);
constexpr std::size_t draft_mode = offsetof(PositionImage, draft_mode) / sizeof(Word);
constexpr std::size_t draft_count = offsetof(PositionImage, draft_count) / sizeof(Word);
constexpr std::size_t event_code_count = offsetof(PositionImage, event_code_count) / sizeof(Word);
constexpr std::size_t pending_size = offsetof(PositionImage, pending_size) / sizeof(Word);
constexpr std::size_t cast_resume_player = offsetof(PositionImage, cast_resume_player) / sizeof(Word);
constexpr std::size_t turn_history = offsetof(PositionImage, history) / sizeof(Word);
constexpr std::size_t history_words = sizeof(TurnHistory) / sizeof(Word);
static_assert(sizeof(TurnHistory) == 11 * sizeof(Word));
constexpr std::size_t history_life_lost = turn_history + offsetof(TurnHistory, life_lost) / sizeof(Word);
constexpr std::size_t history_life_gained = turn_history + offsetof(TurnHistory, life_gained) / sizeof(Word);
constexpr std::size_t history_attack_groups = turn_history + offsetof(TurnHistory, attack_groups) / sizeof(Word);
constexpr std::size_t history_spells_cast = turn_history + offsetof(TurnHistory, spells_cast) / sizeof(Word);
constexpr std::size_t history_cards_drawn = turn_history + offsetof(TurnHistory, cards_drawn) / sizeof(Word);
constexpr std::size_t history_creatures_died = turn_history + offsetof(TurnHistory, creatures_died) / sizeof(Word);
constexpr Word history_limit = std::numeric_limits<Word>::max();
constexpr Word pool_limit = 1000000;
constexpr Word stat_limit = 1000000;
constexpr Word max_scry_cards = 4;
constexpr Word scry_choices(Word count) noexcept {
    Word choices = count + 1;
    for (Word n = 2; n <= count; ++n) choices *= n;
    return choices;
}
constexpr Word stack_slots_for(Word cards) { return std::max(cards, Word{32}); }
constexpr bool valid_menu(Word flags) {
    return (flags & ~(MenuFlag::offer_mana | MenuFlag::offer_concede | MenuFlag::open_decklists)) == 0;
}

constexpr Word code(Zone zone) { return static_cast<Word>(zone); }
constexpr bool public_zone(Zone zone) noexcept {
    return zone == Zone::battlefield || zone == Zone::stack || zone == Zone::graveyard || zone == Zone::exile;
}
constexpr Word code(ActionKind action) { return static_cast<Word>(action); }
constexpr Word code(Phase step) { return static_cast<Word>(step); }
constexpr Word code(Stop stop) { return static_cast<Word>(stop); }
constexpr Word code(Decision type) { return static_cast<Word>(type); }

void order_layer_changes(std::span<BoundLayerChange> changes) noexcept;
Word apply_type_changes(Word printed, std::span<BoundLayerChange> changes) noexcept;
void resolve_type_changes(std::span<Word> types, std::span<const Word> controllers,
                          std::span<const BoundLayerChange> changes) noexcept;
constexpr Word code(PlayerEvent event) { return static_cast<Word>(event); }
constexpr Word code(StackKind kind) { return static_cast<Word>(kind); }
constexpr bool player(Word id) { return id == 0 || id == 1; }
constexpr Mask public_replacement_zones = (Mask{1} << code(Zone::battlefield)) | (Mask{1} << code(Zone::stack))
    | (Mask{1} << code(Zone::graveyard)) | (Mask{1} << code(Zone::exile));
constexpr bool valid_replacement_source(const ReplacementSource& source, Word controller) noexcept {
    if (!player(controller) && controller != no_target && controller != replacement_provider_controller) return false;
    if (!source.slot) return source == ReplacementSource{} && controller != replacement_provider_controller;
    return source.slot > 0 && source.slot <= cards_capacity && source.revision >= 0 && source.revision <= stat_limit
        && source.active_zones != 0 && (source.active_zones & ~public_replacement_zones) == 0;
}
constexpr bool matches_source_zone(const ZoneReplacement& rule, Zone zone) noexcept {
    return rule.source_zone == no_target
        || zone == (rule.source_zone ? static_cast<Zone>(rule.source_zone) : Zone::battlefield);
}

constexpr bool replaceable_zone(Zone zone) noexcept {
    return zone == Zone::library || zone == Zone::hand || zone == Zone::battlefield
        || zone == Zone::graveyard || zone == Zone::exile;
}

bool valid_event_program(std::span<const EventInstruction> program, PlayerEvent type, bool battlefield_entry) noexcept;

inline bool valid_zone_replacement(const ZoneReplacement& rule) {
    if (!replaceable_zone(rule.requested) || rule.source_zone < no_target || rule.source_zone > code(Zone::exile)
            || !valid_replacement_source(rule.provider, rule.controller) || rule.uses < -1 || rule.priority < 0
            || (rule.optional != 0 && rule.optional != 1)) return false;
    const auto& entry = rule.entry_condition;
    if (entry != EntryCondition{} && (rule.requested != Zone::battlefield
            || ((entry.required_types | entry.excluded_types) & ~permanent_type_mask)
            || (entry.required_types & entry.excluded_types)
            || entry.minimum_counters < 0 || entry.minimum_counters > stat_limit
            || entry.maximum_counters_plus_one < 0 || entry.maximum_counters_plus_one > stat_limit + 1
            || (entry.maximum_counters_plus_one && entry.maximum_counters_plus_one <= entry.minimum_counters)
            || entry.tap < EntryTap::any || entry.tap > EntryTap::tapped
            || (entry.self_only != 0 && (entry.self_only != 1 || !rule.provider.slot)))) return false;
    if (rule.transform == ZoneMoveTransform::redirect) {
        return replaceable_zone(rule.destination) && rule.requested != rule.destination && !rule.amount;
    }
    if (rule.requested != Zone::battlefield || rule.destination != Zone::absent) return false;
    switch (rule.transform) {
    case ZoneMoveTransform::tap_on_entry: return !rule.amount;
    case ZoneMoveTransform::add_entry_counters: return rule.amount > 0 && rule.amount <= stat_limit;
    case ZoneMoveTransform::change_entry_controller: return rule.amount == 0 || rule.amount == 1;
    case ZoneMoveTransform::copy_entry: return rule.amount >= 0 && rule.amount <= cards_capacity;
    default: return false;
    }
}
constexpr PlayerEvent player_event(PlayerEventTransform transform) noexcept {
    switch (transform) {
    case PlayerEventTransform::prevent_damage:
    case PlayerEventTransform::multiply_damage:
        return PlayerEvent::damage;
    case PlayerEventTransform::exile_draw:
    case PlayerEventTransform::skip_draw:
        return PlayerEvent::draw;
    }
    return PlayerEvent::none;
}
inline bool valid_player_replacement(const PlayerEventReplacement& rule) {
    if (!valid_replacement_source(rule.provider, rule.player) || rule.uses < -1 || rule.budget < -1
            || rule.priority < 0 || rule.optional < 0 || rule.optional > 1
            || rule.expires_turn < 0 || rule.expires_turn > stat_limit) return false;
    if (rule.creature < 0 || rule.creature > cards_capacity || rule.creature_revision < 0
            || (rule.creature ? player_event(rule.transform) != PlayerEvent::damage
                              : rule.creature_revision != 0)) return false;
    const auto& condition = rule.condition;
    if (rule.damage_targets < DamageTargets::bound || rule.damage_targets > DamageTargets::players_and_creatures
            || (rule.damage_targets != DamageTargets::bound
                && (rule.creature || player_event(rule.transform) != PlayerEvent::damage))) return false;
    if (condition.minimum < 0 || condition.minimum > stat_limit || condition.maximum < 0
            || condition.maximum > stat_limit || (condition.maximum && condition.maximum < condition.minimum)
            || condition.origin < DamageOrigin::any || condition.origin > DamageOrigin::noncombat
            || condition.controller < DamageController::any || condition.controller > DamageController::opposing
            || (player_event(rule.transform) != PlayerEvent::damage && condition != DamageCondition{})) return false;
    if (rule.transform == PlayerEventTransform::prevent_damage) {
        return rule.amount > 0 && rule.amount <= stat_limit && (rule.budget < 0 || rule.budget <= rule.amount);
    }
    if (rule.budget != -1) return false;
    if (rule.transform == PlayerEventTransform::multiply_damage) return rule.amount > 0 && rule.amount <= stat_limit;
    return player_event(rule.transform) == PlayerEvent::draw && rule.amount == 0;
}
constexpr bool matches_damage_amount(const DamageCondition& condition, Word amount) noexcept {
    return amount >= condition.minimum && (!condition.maximum || amount <= condition.maximum);
}
/*!
 * @brief Describes the origin and controller of a damage event for replacement conditions.
 */
struct DamageContext {
    DamageOrigin origin{};
    Word controller = no_target;
    // Captured definition of an old incarnation, if any.
    Word source_definition = 0;
};
constexpr bool matches_damage_context(const DamageCondition& condition, DamageContext source, Word affected) noexcept {
    if (condition.origin != DamageOrigin::any && condition.origin != source.origin) return false;
    return condition.controller == DamageController::any || (player(source.controller)
        && (condition.controller == DamageController::affected) == (source.controller == affected));
}
constexpr bool player_target(Word target) {
    return target == first_player_target || target == first_player_target + 1;
}
constexpr Mask bit(Word card) { return Mask{1} << (card % block_bits); }
constexpr int block(Word card) { return card / block_bits; }
Word bounded_random(std::uint32_t seed, std::uint32_t& cursor, Word bound) noexcept;
CARDS_API bool sample_hidden_cards(PositionImage& image, Word observer, const SampledSearchConfig& config,
                         std::uint32_t& cursor, std::span<const Word> observed_draws = {}) noexcept;
void normalize_priors(std::span<float> scores) noexcept;
bool sampled_search(const PriorityPosition& position, const SampledSearchConfig& config, SampledSearchResult& output,
                    std::vector<RootActionStatistics>* rows);
constexpr bool symmetric_target_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts_target_symmetry || backend == SearchBackend::ismcts_widening_target_symmetry;
}
constexpr bool delay_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts_delay_tiebreak || backend == SearchBackend::ismcts_delay_prior;
}
constexpr bool current_belief_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts_current_belief || backend == SearchBackend::ismcts_oracle_hand;
}
constexpr bool experimental_uct_backend(SearchBackend backend) noexcept {
    return backend >= SearchBackend::ismcts_uct_c04 && backend <= SearchBackend::ismcts_uct_uniform_mana;
}
constexpr bool bounded_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts_final_neural_bounded || backend == SearchBackend::ismcts_bounded_prior
        || backend == SearchBackend::ismcts_bounded_value;
}
constexpr bool final_leaf_backend(SearchBackend backend) noexcept {
    return (backend >= SearchBackend::ismcts_final_material && backend <= SearchBackend::ismcts_terminal_uniform)
        || experimental_uct_backend(backend) || backend == SearchBackend::ismcts_uct_terminal_greedy
        || backend == SearchBackend::ismcts_final_neural_value
        || bounded_backend(backend);
}
constexpr bool uniform_rollout_uct(SearchBackend backend, const SampledSearchConfig& config) noexcept {
    return (backend == SearchBackend::ismcts_terminal_uniform || experimental_uct_backend(backend))
        && config.selection == SearchSelection::uct && !config.model;
}
constexpr bool terminal_rollout_uct(SearchBackend backend, const SampledSearchConfig& config) noexcept {
    return uniform_rollout_uct(backend, config)
        || (backend == SearchBackend::ismcts_uct_terminal_greedy && config.selection == SearchSelection::uct && !config.model);
}
constexpr bool information_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts || backend == SearchBackend::ismcts_flat
        || backend == SearchBackend::ismcts_widening || backend == SearchBackend::ismcts_flat_widening
        || symmetric_target_backend(backend) || delay_backend(backend) || backend == SearchBackend::ismcts_scheduled
        || current_belief_backend(backend) || backend == SearchBackend::ismcts_shuffled_worlds
        || backend == SearchBackend::ismcts_root_value || backend == SearchBackend::ismcts_neural_prior
        || backend == SearchBackend::ismcts_greedy_playout || backend == SearchBackend::ismcts_neural_playout
        || final_leaf_backend(backend);
}
constexpr bool flat_backend(SearchBackend backend) noexcept {
    return backend == SearchBackend::ismcts_flat || backend == SearchBackend::ismcts_flat_widening;
}
constexpr bool information_model_backend(SearchBackend backend) noexcept {
    return information_backend(backend) && !flat_backend(backend) && !symmetric_target_backend(backend)
        && !delay_backend(backend) && backend != SearchBackend::ismcts_scheduled
        && !current_belief_backend(backend) && backend != SearchBackend::ismcts_shuffled_worlds
        && backend != SearchBackend::ismcts_root_value && !experimental_uct_backend(backend)
        && backend != SearchBackend::ismcts_uct_terminal_greedy;
}
PriorityAction sample_root_visits(std::span<const RootActionStatistics> rows, PriorityAction fallback,
                                  std::uint32_t seed, double temperature);

struct PairedRootProbe {
    std::span<const PriorityAction, 2> actions;
    PairedRootResult& report;
};
struct GreedyPlayoutTrace;
constexpr bool combat_declaration(Decision choice) noexcept {
    return choice == Decision::attackers || choice == Decision::blockers;
}
bool information_search(const PriorityPosition& position, const SampledSearchConfig& config, InformationSearchResult& output,
                        std::vector<RootActionStatistics>* rows, SearchBackend backend = SearchBackend::ismcts,
                        std::vector<PriorityAction>* plan = nullptr, BeliefDiagnostics* diagnostics = nullptr,
                        Word tracked_definition = 0, PairedRootProbe* paired = nullptr, GreedyPlayoutTrace* trace = nullptr,
                        RolloutStatistics* rollout_work = nullptr,
                        const std::chrono::steady_clock::time_point* deadline = nullptr, bool combat_plans = false,
                        UctExperimentWork* experiment = nullptr, TreeUpdateWork* tree_work = nullptr,
                        SimulatorChoiceWork* choice_work = nullptr, std::int64_t choice_budget = 0, int frontier_expansions = 1,
                        UctReuseWork* reuse_work = nullptr, const UctMastBucket* mast_prior = nullptr,
                        UctMastBucket* mast_output = nullptr,
                        int random_candidates = default_ranked_random_candidates,
                        const SelfPlayExploration* exploration = nullptr, PriorityAction* policy_choice = nullptr,
                        CandidateSearchOptions candidate_options = {}, CandidateSearchWork* candidate_work = nullptr,
                        NeuralSearchWork* neural_work = nullptr, int forward_options = neural_default_forward,
                        double neural_leaf_weight = 1.0, NativeLeafScoreObserver leaf_observer = nullptr,
                        void* leaf_context = nullptr, NativeLeafEmbeddingObserver embedding_observer = nullptr,
                        int diagnostic_root_id = -1, double value_scale = 1.0, double puct_multiplier = 1.0,
                        bool strict_neural = false, int candidate_mode = 0,
                        const RootCalibrationOptions* calibration = nullptr,
                        std::vector<RootCalibrationRow>* calibration_rows = nullptr,
                        std::vector<double>* improved_policy = nullptr,
                        NativeValuePathObserver path_observer = nullptr, int path_stride = 0,
                        const PooledModel* path_model = nullptr,
                        const PooledModel* label_model = nullptr,
                        NativeValueDistillationObserver label_observer = nullptr,
                        NativeRootWorldWork* world_work = nullptr,
                        NativeMenuWidthWork* menu_width_work = nullptr,
                        int prefilter_cap = 0, NativePrefilterWork* prefilter_work = nullptr,
                        NativeTimedDepthWork* timed_depth = nullptr);
struct InformationView;
class CombatOrdering;
struct PooledEncoder;
struct EntityEncoder;
constexpr int search_depth_limit = 128, search_settlement_limit = 64;
inline bool valid_sampled_search_config(const SampledSearchConfig& config) noexcept {
    return config.worlds >= 1 && config.worlds <= 64 && config.iterations >= config.worlds
        && (config.history_options & ~default_history_options) == 0
        && config.iterations <= 1000000 && config.depth >= 1 && config.depth <= search_depth_limit
        && config.settlement_steps >= 0 && config.settlement_steps <= search_settlement_limit
        && (config.model ? config.selection == SearchSelection::neural_puct
            : (config.selection == SearchSelection::uct || config.selection == SearchSelection::uniform_puct
               || config.selection == SearchSelection::heuristic_puct));
}
constexpr Word pack(Word card, Word target) { return card | ((target + 1) << slot_bits); }
constexpr Word unpack_target(Word packed) { return ((packed >> slot_bits) & target_mask) - 1; }
constexpr Word pack_event(Word subject, Word revision) { return (subject + 1) | (revision << target_bits); }
constexpr Word event_subject(Word packed) { return (packed & target_mask) - 1; }
constexpr Word event_revision(Word packed) { return packed >> target_bits; }
constexpr Word stack_ability(Word packed) { return (packed >> ability_shift) & 31; }
constexpr Word controller_override(Word packed) { return packed >> controller_shift; }
constexpr Word override_controller(Word owner, Word override) { return override ? override - 1 : owner; }
constexpr Word controller_code(Word owner, Word controller) { return owner == controller ? 0 : controller + 1; }
inline const cards::LibrarySearch* library_search_spec_for_image(const PositionImage& image) noexcept {
    if (image.decision != code(Decision::library_search) || image.resolving_card < 1
            || image.resolving_card > image.card_count) return nullptr;
    if (image.semantic.definition) return semantic_search_spec(image.semantic);
    const auto& source = image.cards[image.resolving_card - 1];
    const auto kind = image.resolving_facts.kind ? image.resolving_facts.kind : source.kind;
    return cards::valid_definition(kind) ? cards::library_search_spec(cards::definition(kind), image.program_counter) : nullptr;
}
constexpr Word controller_of(const CardRow& card) { return card.owner ^ card.control_changed; }
constexpr Word effective_definition(const CardRow& row) { return row.copied_kind ? row.copied_kind : row.kind; }
constexpr bool copyable_permanent(Word kind) {
    if (!cards::valid_definition(kind)) return false;
    const auto& def = cards::definition(kind);
    return def.land() || def.effect == cards::Effect::creature || def.effect == cards::Effect::permanent
        || def.effect == cards::Effect::aura;
}
constexpr StackKind stack_kind(Word packed) { return static_cast<StackKind>((packed >> action_shift) & 3); }
constexpr PriorityAction pass_action{code(ActionKind::pass), -1, no_target};
constexpr PriorityAction concede_action{code(ActionKind::concede), 0, no_target};

constexpr bool main(Phase step) {
    return step == Phase::precombat_main || step == Phase::postcombat_main;
}

constexpr bool supported_phase(Phase step) {
    switch (step) {
    case Phase::isolated:
    case Phase::upkeep:
    case Phase::draw:
    case Phase::precombat_main:
    case Phase::begin_combat:
    case Phase::declare_attackers:
    case Phase::declare_blockers:
    case Phase::first_combat_damage:
    case Phase::combat_damage:
    case Phase::end_combat:
    case Phase::postcombat_main:
    case Phase::end_step:
    case Phase::cleanup:
    case Phase::pregame:
        return true;
    }
    return false;
}

/*!
 * @brief Storage requirements derived from card definitions and position options.
 *
 * Select optional storage from the position's roster and imported rule records.
 */
struct LayoutFeatures {
    bool tokens = false, triggers = false, keywords = false, toughness = false;
    bool abilities = false, untap = false, attack_group = false, second_targets = false, activation_payments = false;
    Word damage_sources = 0;
    bool trigger_facts = false;
    bool copies = false;
    Word extra_bindings = 0, draft_capacity = 0;
    bool event_programs = false;
    bool keyword_triggers = false;
    bool trigger_limits = false;
    bool delayed_batches = false;
    bool semantic_source_facts = false;
};

// Field offsets stay fixed through play. Games with tokens reserve reusable slots after the deck cards.
/*!
 * @brief Offsets of live fields and optional slabs in the position's flat buffer.
 * Offsets remain fixed for the lifetime of a position, so undo records can
 * refer to words by index across all simulated actions.
 *
 * Translates slot and bitset indexes into word offsets. Disabled feature ranges
 * consume no space in the position buffer.
 */
struct Layout {
    explicit constexpr Layout(Word cards, Word opening_hand = 0, LayoutFeatures features = {})
        : roster(cards), capacity(features.tokens ? cards_capacity : cards), token_storage(features.tokens),
          modifier_storage(features.keywords), toughness_storage(features.toughness), untap_storage(features.untap),
          attack_group_storage(features.attack_group), damage_sources(features.damage_sources),
          keyword_trigger_storage(features.keyword_triggers), semantic_source_storage(features.semantic_source_facts),
          blocks((capacity + block_bits - 1) / block_bits), stack_slots(stack_slots_for(capacity)),
          extra_bindings(features.extra_bindings), draft_capacity(features.draft_capacity),
          damage(revisions + capacity), attached(damage + capacity), library_next(attached + capacity),
          controlled(library_next + capacity), blocking(controlled + capacity), assignment(blocking + capacity),
          counters(assignment + capacity), temporary(counters + capacity), zones(temporary + capacity),
          tapped(zones + code(Zone::exile) * blocks), controlled_by_other(tapped + blocks),
          stack(controlled_by_other + blocks), stack_revisions(stack + stack_slots),
          stack_sources(stack_revisions + stack_slots), stack_events(stack_sources + (features.abilities ? stack_slots : 0)),
          stack_second(stack_events + (features.triggers ? stack_slots : 0)),
          stack_payments(stack_second + (features.second_targets ? stack_slots : 0)),
          attackers(stack_payments + (features.activation_payments ? stack_slots : 0)),
          blocked(attackers + blocks), blockers(blocked + blocks), discarded(blockers + blocks),
          early_damage(discarded + blocks), bottom(early_damage + blocks), library_tail(bottom + 2 * opening_hand),
          token_meta(library_tail + 2), token_owners(token_meta + capacity - roster),
          pending(token_owners + (features.tokens ? 2 * blocks : 0)),
          pending_revisions(pending + (features.triggers ? stack_slots : 0)),
          pending_events(pending_revisions + (features.triggers ? stack_slots : 0)),
          temporary_keywords(pending_events + (features.triggers ? stack_slots : 0)),
          temporary_toughness(temporary_keywords + (features.keywords ? capacity : 0)),
          skip_untap(temporary_toughness + (features.toughness ? capacity : 0)),
          declared_attackers(skip_untap + (features.untap ? blocks : 0)),
          damage_history(declared_attackers + (features.attack_group ? blocks : 0)),
          stack_facts(damage_history + damage_sources * blocks),
          pending_facts(stack_facts + (features.trigger_facts ? stack_slots * trigger_fact_words : 0)),
          stack_bindings(pending_facts + (features.trigger_facts ? stack_slots * trigger_fact_words : 0)),
          draft_bindings(stack_bindings + stack_slots * extra_bindings),
          event_code(draft_bindings + draft_capacity),
          triggered_this_turn(event_code + (features.event_programs ? event_code_capacity * event_instruction_words : 0)),
          copies(triggered_this_turn + (features.trigger_limits ? capacity : 0)),
          delayed_batches(copies + (features.copies ? capacity : 0)),
          words(delayed_batches + (features.delayed_batches ? delayed_batch_words * delayed_batch_capacity : 0)) {}

    constexpr bool stores_copies() const noexcept { return copies != delayed_batches; }
    constexpr bool stores_delayed_batches() const noexcept { return delayed_batches != words; }
    constexpr bool stores_event_programs() const noexcept { return event_code != triggered_this_turn; }
    constexpr bool stores_trigger_limits() const noexcept { return triggered_this_turn != copies; }

    constexpr bool stores_trigger_facts() const noexcept { return pending_facts != stack_facts; }

    constexpr bool stores_sources() const noexcept { return stack_events != stack_sources; }
    constexpr bool stores_second_targets() const noexcept { return stack_payments != stack_second; }
    constexpr bool stores_activation_payments() const noexcept { return attackers != stack_payments; }

    constexpr std::size_t zone(Zone value) const { return zones + (code(value) - 1) * blocks; }

    Word roster, capacity;
    bool token_storage, modifier_storage, toughness_storage, untap_storage, attack_group_storage;
    Word damage_sources;
    bool keyword_trigger_storage, semantic_source_storage;
    int blocks, stack_slots, extra_bindings, draft_capacity;
    static constexpr std::size_t revisions = header_words;
    std::size_t damage, attached, library_next, controlled, blocking, assignment, counters, temporary;
    std::size_t zones, tapped, controlled_by_other, stack, stack_revisions, stack_sources, stack_events, stack_second, stack_payments;
    std::size_t attackers, blocked, blockers, discarded, early_damage, bottom;
    std::size_t library_tail, token_meta, token_owners, pending, pending_revisions, pending_events;
    std::size_t temporary_keywords, temporary_toughness, skip_untap, declared_attackers, damage_history;
    std::size_t stack_facts, pending_facts, stack_bindings, draft_bindings, event_code, triggered_this_turn, copies, delayed_batches, words;
    constexpr auto bindings(Word index) const noexcept { return stack_bindings + index * extra_bindings; }
};
static_assert(Layout(cards_capacity, cards_capacity / 2, {true, true, true, true, true, true, true, true, true, cards_capacity}).words
              <= UINT32_MAX);

constexpr std::uint64_t random_word(std::size_t field, Word content) noexcept {
    auto bits = (static_cast<std::uint64_t>(field) << 32) | static_cast<std::uint32_t>(content);
    bits += 0x9e3779b97f4a7c15ULL;
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    return bits ^ (bits >> 31);
}

constexpr Word common_values = 8;
constexpr auto zobrist_table = [] {
    std::array<std::array<std::uint64_t, common_values>, 128> table{};
    for (std::size_t field = 0; field < table.size(); ++field) {
        for (Word content = 0; content < common_values; ++content) {
            table[field][content] = random_word(field, content);
        }
    }
    return table;
}();

inline std::uint64_t zobrist(std::size_t field, Word content) noexcept {
    if (field < zobrist_table.size() && static_cast<std::uint32_t>(content) < common_values) {
        return zobrist_table[field][content];
    }
    return random_word(field, content);
}

bool valid(const PositionImage& image);

/*!
 * @brief Undo record for one changed word in the live position.
 *
 * The old value is sufficient because undo walks entries in reverse write order.
 */
struct Change {
    Word old_value;
    std::uint32_t field;
};
// Wider indices use the former alignment padding, so journal entries stay 8 bytes.
static_assert(sizeof(Change) == 8);
}

/*!
 * @brief Mutable rules state for one concrete world.
 * The simulator owns the flat storage and undo journal. Card definitions
 * are shared catalog data and different positions own independent mutable fields.
 *
 * Public methods operate at decision boundaries. The rule helpers share one
 * journal so a failed action can reverse changes made across several modules.
 */
struct GameDeckProfiles;
struct PriorityPosition {
    std::shared_ptr<const GameDeckProfiles> deck_profiles;
    cards::detail::Word catalog_id(cards::detail::Word card) const noexcept {
        return valid_card(card) ? definition_id(card) : 0;
    }
    friend struct ModularPolicy;
    friend struct GroupFilterRegressionAccess; // Internal regression fixture; no exported API.
    friend struct cards::detail::InformationView;
    friend class cards::detail::CombatOrdering;
    friend struct cards::detail::PooledEncoder;
    friend struct cards::detail::EntityEncoder;
    using Word = cards::detail::Word;
    using Mask = cards::detail::Mask;
    using Masks = std::array<Mask, cards::detail::block_count>;

    explicit PriorityPosition(const PositionImage& image);
    void export_image(PositionImage& output) const noexcept;
    static PriorityPosition* start_game(const GameConfig& config);
    /*!
     * @brief Check loaded board relationships against the current rules and derived indexes.
     */
    bool valid_board_snapshot() const noexcept;
    /*!
     * @brief Request a zone move using the given entry options, including any required replacement choices.
     */
    bool apply_zone_move(Word card, Zone destination, BattlefieldEntry entry = {});
    bool apply_control_change(Word card, Word controller);
    Word battlefield_types(Word card) const noexcept {
        return valid_card(card) && in_zone(card, Zone::battlefield) ? permanent_types(card) : 0;
    }
    bool battlefield_facts(Word card, TriggerFacts& result) const noexcept {
        if (!valid_card(card) || !in_zone(card, Zone::battlefield)) return false;
        result = source_facts(card);
        return true;
    }
    bool install_zone_replacement(ZoneReplacement rule, std::span<const EventInstruction> code = {});
    bool install_player_replacement(PlayerEventReplacement rule, std::span<const EventInstruction> code = {});
    double material_value(Word perspective) const noexcept;
    double prior_score(PriorityAction action) const noexcept;
    bool settled_for_search() const noexcept;
    /*! @brief Check whether an ordinary permanent cast fits the combat timing probe. */
    bool can_probe_delayed_cast(PriorityAction action) const noexcept;
    /*!
     * @brief Resolve the current decision, giving a suspended replacement choice precedence.
     */
    Decision current_decision() const noexcept {
        using namespace cards::detail;
        return static_cast<Decision>(fields[replacement_decision] ? fields[replacement_decision] : fields[decision]);
    }

    /*!
     * @brief Stream the AI menu, preserving mana responses from threatened sources.
     * Ordinary mana payment remains implicit and duplicate land plays share an entry.
     */
    template<class Consumer, class Bindings = std::nullptr_t>
    void enumerate_sampled_search(Consumer consume, Bindings bindings = nullptr) const {
        using namespace cards::detail;
        std::array<bool, cards::catalog.size()> offered_lands{};
        enumerate([&](PriorityAction action) {
            const auto type = static_cast<ActionKind>(action.kind);
            if (type == ActionKind::concede) return;
            if ((type == ActionKind::tap_mana
                    || (type == ActionKind::activate
                        && definition(action.card).activations[cards::activation_index(action.ability)].mana))
                    && !mana_source_threatened(action.card)) return;
            if (type == ActionKind::play_land) {
                auto& seen = offered_lands[definition_id(action.card) - 1];
                if (seen) return;
                seen = true;
            }
            consume(action);
        }, bindings);
    }

    // These describe prefixes of a single actor's decision. A plan ends before a new decision.
    bool may_extend_search_request(PriorityAction action) const noexcept;
    bool may_try_search_payment(PriorityAction action) const noexcept;
    std::vector<PriorityAction> search_payment_prefixes(PriorityAction action);
    struct SearchManaPayment {
        std::vector<PriorityAction> sources;
        double score;
    };
    bool search_payment_request(PriorityAction action, cards::ManaCost& cost, Word& reserved) const noexcept;
    std::vector<SearchManaPayment> search_mana_payments(PriorityAction action, std::uint32_t seed,
                                                     bool score_sources = true);
    double search_request_score(PriorityAction action) const noexcept;
    std::pair<cards::detail::Word, cards::detail::Word> search_damage_range() const noexcept;
    cards::detail::Word search_damage_lethal(PriorityAction action) const noexcept;

    /*! @brief Test whether the next stack item can make a mana source unavailable. */
    bool mana_source_threatened(Word card) const noexcept;

    /*! @brief Identify the damage spells that can use interchangeable target choices. */
    bool can_merge_spell_targets(PriorityAction action, bool paired) const noexcept;
    /*! @brief Collect interchangeable battlefield slots in a settled priority window. */
    bool equivalent_target_groups(std::array<Word, cards_capacity>& groups) const noexcept;

    /*! @brief Check the size of the remaining combat declaration before building its combinations. */
    bool declaration_fits(std::size_t maximum) const noexcept;
    std::size_t remaining_declarations() const noexcept;
    template<class Consumer> void enumerate_declaration(Consumer consume) const;

    /*! @brief Report the next construction decision when one player's action still needs input. */
    Decision composition_after(PriorityAction action) const noexcept {
        using namespace cards::detail;
        const auto choice = current_decision();
        if (choice == Decision::attackers || choice == Decision::blockers) {
            return next_declaration_card(choice, action.card) == no_target ? Decision::priority : choice;
        }
        if (choice == Decision::spell_target) {
            return fields[draft_count] + 1 < definition(action.card).spell_binding_count(fields[draft_mode])
                ? choice : Decision::priority;
        }
        if (choice == Decision::priority && action.kind == code(ActionKind::cast)
                && definition(action.card).uses_target_draft(action.ability)) return Decision::spell_target;
        return Decision::priority;
    }

    /*!
     * @brief Recompute the full-state Zobrist key without using the incremental value.
     */
    std::uint64_t recompute() const noexcept {
        using namespace cards::detail;
        static const std::uint64_t empty_choices = [] {
            std::uint64_t value = 0;
            for (auto i = replacement_choices; i < resolving_facts; ++i) value ^= zobrist(i, 0);
            return value;
        }();
        std::uint64_t result = immutable_key ^ empty_choices;
        const auto end = replacement_choices + (fields[replacement_count] + 3) / 4;
        for (std::size_t i = 0; i < replacement_choices; ++i) result ^= zobrist(i, fields[i]);
        for (auto i = replacement_choices; i < end; ++i) result ^= zobrist(i, 0) ^ zobrist(i, fields[i]);
        for (auto i = resolving_facts; i < fields.size(); ++i) result ^= zobrist(i, fields[i]);
        return result;
    }

    /*!
     * @brief Restore a journal mark by reversing changes to fields and the Zobrist key.
     */
    void undo(std::size_t mark) noexcept {
        if (layout.stores_copies() || layout.token_storage) rollback<true, true>(mark);
        else rollback<true, false>(mark);
    }

    /*!
     * @brief Restore a journal mark and reinstall a key captured with it.
     * Search and transactional replay use this path when both values are available.
     */
    void restore(std::size_t mark, std::uint64_t saved_key) noexcept {
        if (layout.stores_copies() || layout.token_storage) rollback<false, true>(mark);
        else rollback<false, false>(mark);
        key = saved_key;
    }

    /*!
     * @brief Replay the undo journal backwards and invalidate derived type caches.
     * Copy-dependent masks are restored when definition overrides can change.
     */
    template<bool HashChanges, bool TrackCopies>
    /*!
     * @brief The template controls whether to reverse the hash contributions per write and
     * whether to rebuild classification after restoring a copied definition.
     */
    void rollback(std::size_t mark) noexcept {
        dynamic_type_cached = false;
        for (auto index = changes.size(); index > mark; --index) {
            const auto [old_value, field] = changes[index - 1];
            if constexpr (HashChanges) {
                key ^= cards::detail::zobrist(field, fields[field]) ^ cards::detail::zobrist(field, old_value);
            }
            fields[field] = old_value;
            if constexpr (TrackCopies) {
                if (field >= layout.copies) rebuild_copy_classification(static_cast<Word>(field - layout.copies));
                else if (field >= layout.token_meta && field < layout.token_owners)
                    rebuild_copy_classification(static_cast<Word>(layout.roster + field - layout.token_meta));
            }
        }
        changes.resize(mark);
    }

    /*!
     * @brief Stream legal actions for the current native decision.
     * Replacement, setup and compound decisions dispatch before ordinary priority.
     */
    template<class Consumer, class Bindings = std::nullptr_t>
    void enumerate(Consumer consume, Bindings bindings = nullptr) const {
        using namespace cards::detail;
        if (fields[closed]) return;
        if (fields[replacement_decision]) {
            for (int b = 0; b < block_count; ++b) {
                for (Mask options = mask(replacement_options + b); options; options &= options - 1) {
                    const Word option = b * block_bits + std::countr_zero(options);
                    consume(replacement_option(option));
                }
            }
            return;
        }
        if (fields[phase] == code(Phase::pregame)) {
            enumerate_setup(consume);
            return;
        }
        if (fields[decision] == code(Decision::spell_target)) {
            const Word card = fields[draft_spell] - 1;
            const auto spec = definition(card).spell_binding(fields[draft_mode], fields[draft_count]);
            for_each_target(spec, fields[priority], [&](Word target) {
                if (legal_spell_binding(card, target)) consume(PriorityAction{code(ActionKind::bind_spell_target), card, target});
            });
            return;
        }
        if (fields[decision] == code(Decision::trigger_order)) {
            const Word who = fields[trigger_player];
            for (Word i = 0; i < fields[pending_size]; ++i) {
                const auto trigger = pending_trigger(i);
                if (!trigger.deferred && trigger_controller(trigger) == who && (i == 0 || trigger != pending_trigger(i - 1))) {
                    consume(PriorityAction{code(ActionKind::order_trigger), trigger.card, i});
                }
            }
            return;
        }
        if (fields[decision] == code(Decision::trigger_target)) {
            const Word index = fields[decision_card] - 1;
            const Word source = stack_card(index);
            const Word ability = stack_ability(fields[layout.stack + index]);
            for_each_target(trigger_rule(source, ability, stack_source_kind(index)).target, fields[trigger_player],
                            [&](Word target) { consume(PriorityAction{code(ActionKind::target_trigger), source, target}); },
                            live_target_source(source,fields[layout.stack_sources+index]));
            return;
        }
        if (fields[decision] == code(Decision::library_search)) {
            enumerate_library_search(consume);
            return;
        }
        if ((fields[decision] == code(Decision::scry) || fields[decision] == code(Decision::surveil))) {
            const Word top = fields[library_top + actor()];
            const Word count = fields[decision_remaining];
            const bool surveil = fields[decision] == code(Decision::surveil);
            if (count == 1) {
                consume(PriorityAction{code(surveil ? ActionKind::surveil_keep : ActionKind::scry_keep), top, no_target});
                consume(PriorityAction{code(surveil ? ActionKind::surveil_graveyard : ActionKind::scry_bottom), top, no_target});
            } else {
                for (Word option = 0; option < scry_choices(count); ++option) {
                    consume(PriorityAction{code(surveil ? ActionKind::surveil_order : ActionKind::scry_order), top, option});
                }
            }
            return;
        }
        if (fields[decision] == code(Decision::discard) || fields[decision] == code(Decision::choose_move)) {
            enumerate_discard(consume);
            return;
        }
        if (fields[decision] == code(Decision::optional_effect)) {
            const Word source = fields[resolving_card] - 1;
            consume(PriorityAction{code(ActionKind::accept_effect), source, no_target});
            consume(PriorityAction{code(ActionKind::decline_effect), source, no_target});
            return;
        }
        if (fields[decision]) {
            enumerate_combat(consume);
            return;
        }
        consume(pass_action);
        const Word actor = fields[priority];
        if (has_activations) {
            for (int b = 0; b < layout.blocks; ++b) {
                Mask sources = (activation_masks[b] & mask(layout.zone(Zone::battlefield) + b) & controller_mask(actor, b));
                if (has_nonbattlefield_activations) {
                    for (const auto zone : cards::permission_zones) {
                        sources |= zone_activations[code(zone)][b] & mask(layout.zone(zone) + b) & owners[actor][b];
                    }
                }
                for (; sources; sources &= sources - 1) {
                    const Word card = b * block_bits + std::countr_zero(sources);
                    const auto abilities = definition(card).activations;
                    for (Word i = 0; i < static_cast<Word>(abilities.size()); ++i) {
                        const auto& ability = abilities[i];
                        if (ability.mana ? !(fields[menu_flags] & MenuFlag::offer_mana)
                                         : fields[stack_size] >= layout.stack_slots) continue;
                        if (!can_use_activation(card, actor, ability)) continue;
                        const Word reserved = ability.tap ? card : no_target;
                        if (ability.payments.empty()) {
                            if (ability.mana || mana_available(actor, ability.cost, reserved)) {
                                enumerate_activation_bindings(card, actor, ability, i, consume);
                            }
                        } else {
                            for_each_payment(actor, ability.payments, reserved,
                                [&](Word payment) { return cards::payment_cost(ability.cost, ability.payments, payment); },
                                [&](Word payment) {
                                    enumerate_activation_bindings(card, actor, ability, cards::activation_key(i, payment), consume);
                                });
                        }
                    }
                }
            }
        }
        if (fields[menu_flags] & MenuFlag::offer_concede) consume(concede_action);
        if (fields[menu_flags] & MenuFlag::offer_mana) {
            for (int color = 0; color < color_count; ++color) {
                if (fields[mana + 2 * color + actor] == pool_limit) continue;
                for (int b = 0; b < layout.blocks; ++b) {
                    for (Mask land = untapped_lands(actor, color, b); land; land &= land - 1) {
                        consume(PriorityAction{code(ActionKind::tap_mana), b * block_bits + std::countr_zero(land), no_target});
                    }
                }
            }
        }
        const bool sorcery = sorcery_window(actor);
        const bool can_play_land = sorcery && !fields[lands_played + actor];
        // Affordability is the same for copies of a definition at this decision.
        std::array<std::int8_t, cards::catalog.size()> costs{};
        const auto offer_spell = [&](Word card, Zone zone) {
            const auto& def = definition(card);
            if (def.land()) {
                if (can_play_land) consume(PriorityAction{code(ActionKind::play_land), card, no_target});
                return;
            }
            if (!(def.cast_zones & cards::zone_bit(zone)) || !can_cast(def, actor, sorcery)) return;
            if (!def.payments.empty()) {
                for_each_payment(actor, def.payments, no_target,
                    [&](Word payment) { return spell_cost(actor, def, payment); },
                    [&](Word key) { enumerate_spell_modes(card, actor, def, key, consume, bindings); });
                return;
            }
            auto& cost = costs[definitions[card] - 1];
            if (!cost) cost = mana_available(actor, spell_cost(actor, def)) ? 1 : -1;
            if (cost > 0) enumerate_spell_modes(card, actor, def, 0, consume, bindings);
        };
        for (int b = 0; b < layout.blocks; ++b) {
            for (Mask hand = mask(layout.zone(Zone::hand) + b) & owners[actor][b]; hand; hand &= hand - 1) {
                offer_spell(b * block_bits + std::countr_zero(hand), Zone::hand);
            }
            if (!has_alternative_cast_zones) continue;
            for (const auto zone : {Zone::graveyard, Zone::exile}) {
                Mask candidates = zone_casts[code(zone)][b] & mask(layout.zone(zone) + b) & owners[actor][b];
                for (; candidates; candidates &= candidates - 1) {
                    offer_spell(b * block_bits + std::countr_zero(candidates), zone);
                }
            }
        }
    }

    /*!
     * @brief Validate a caller-supplied descriptor against the current decision.
     * An action legal at an earlier snapshot must be checked again after a move.
     *
     * Checks the action against the active decision, including applicable targets and costs.
     */
    bool legal(PriorityAction action) const noexcept {
        using namespace cards::detail;
        if (fields[replacement_decision]) {
            const Word option = replacement_selection(action);
            return option >= 0 && option < cards_capacity && has_bit(replacement_options, option)
                && action == replacement_option(option);
        }
        if (action.ability && action.kind != code(ActionKind::cast) && action.kind != code(ActionKind::activate)) return false;
        if (action.kind != code(ActionKind::cast) && action.second_target != no_target) return false;
        if (action.kind != code(ActionKind::cast) && action.kind != code(ActionKind::activate) && action.cost_card != no_target) return false;
        if (fields[closed]) return false;
        if (fields[phase] == code(Phase::pregame)) return legal_setup(action);
        if (fields[decision] == code(Decision::trigger_order)) {
            if (action.kind != code(ActionKind::order_trigger) || action.target < 0
                    || action.target >= fields[pending_size]) return false;
            const auto trigger = pending_trigger(action.target);
            return !trigger.deferred && action.card == trigger.card && trigger_controller(trigger) == fields[trigger_player]
                && (action.target == 0 || trigger != pending_trigger(action.target - 1));
        }
        if (fields[decision] == code(Decision::library_search)) {
            bool found = false;
            enumerate_library_search([&](PriorityAction candidate) { found |= candidate == action; });
            return found;
        }
        if ((fields[decision] == code(Decision::scry) || fields[decision] == code(Decision::surveil))) {
            if (action.card != fields[library_top + actor()]) return false;
            const Word count = fields[decision_remaining];
            const bool surveil = fields[decision] == code(Decision::surveil);
            if (count == 1) {
                return action.target == no_target
                    && (action.kind == code(surveil ? ActionKind::surveil_keep : ActionKind::scry_keep)
                     || action.kind == code(surveil ? ActionKind::surveil_graveyard : ActionKind::scry_bottom));
            }
            return action.kind == code(surveil ? ActionKind::surveil_order : ActionKind::scry_order)
                && action.target >= 0 && action.target < scry_choices(count);
        }
        if (fields[decision] == code(Decision::discard) || fields[decision] == code(Decision::choose_move)) {
            bool found = false;
            enumerate_discard([&](PriorityAction candidate) { found |= candidate == action; });
            return found;
        }
        if (fields[decision] == code(Decision::optional_effect)) {
            return action.card == fields[resolving_card] - 1 && action.target == no_target && !action.ability
                && (action.kind == code(ActionKind::accept_effect) || action.kind == code(ActionKind::decline_effect));
        }
        if (fields[decision] == code(Decision::trigger_target)) {
            const Word index = fields[decision_card] - 1;
            const Word source = stack_card(index);
            const Word ability = stack_ability(fields[layout.stack + index]);
            return action.kind == code(ActionKind::target_trigger) && action.card == source && !action.ability
                && valid_target(trigger_rule(source, ability, stack_source_kind(index)).target, action.target, fields[trigger_player], live_target_source(source,fields[layout.stack_sources+index]));
        }
        if (fields[decision] == code(Decision::spell_target)) {
            const Word card = fields[draft_spell] - 1;
            return action.kind == code(ActionKind::bind_spell_target) && action.card == card && action.target != card
                && !action.ability && action.second_target == no_target && action.cost_card == no_target
                && valid_target(definition(card).spell_binding(fields[draft_mode], fields[draft_count]), action.target, fields[priority])
                && legal_spell_binding(card, action.target);
        }
        if (fields[decision]) return legal_combat(action);
        if (action == pass_action) return true;
        if (action == concede_action) return (fields[menu_flags] & MenuFlag::offer_concede) != 0;
        const Word actor = fields[priority];
        if (!valid_card(action.card) || !definition_id(action.card) || controller_of(action.card) != actor) return false;
        const auto& def = definition(action.card);
        if (action.kind == code(ActionKind::activate)) {
            const Word index = cards::activation_index(action.ability);
            const Word payment = cards::activation_payment(action.ability);
            if (action.ability < 0 || static_cast<std::size_t>(index) >= def.activations.size()) return false;
            const auto& ability = def.activations[index];
            const bool capacity = ability.mana ? (fields[menu_flags] & MenuFlag::offer_mana) != 0
                                               : fields[stack_size] < layout.stack_slots;
            return capacity && can_use_activation(action.card, actor, ability) && valid_target(ability.target, action.target, actor, action.card)
                && valid_activation_cost(action.card, ability, action.cost_card, actor)
                && cards::accepts_payment(ability.payments, payment)
                && (ability.mana || (cards::payment_life(ability.payments, payment) <= fields[life + actor]
                    && mana_available(actor, cards::payment_cost(ability.cost, ability.payments, payment),
                                      ability.tap ? action.card : no_target, action.cost_card)));
        }
        if (action.kind == code(ActionKind::tap_mana)) {
            const int color = static_cast<int>(def.color);
            return (fields[menu_flags] & MenuFlag::offer_mana) && def.intrinsic_land_mana() && action.target == no_target
                && (untapped_lands(actor, color, block(action.card)) & bit(action.card))
                && fields[mana + 2 * color + actor] < pool_limit;
        }
        if (action.kind == code(ActionKind::play_land)) {
            return in_zone(action.card, Zone::hand) && def.land() && action.target == no_target
                && sorcery_window(actor) && !fields[lands_played + actor];
        }
        if (action.kind != code(ActionKind::cast) || def.land() || !def.accepts_cast(action.ability)
                || !(def.cast_zones & cards::zone_bit(cast_origin(action.card, def)))
                || !can_cast(def, actor, sorcery_window(actor))) return false;
        if (!def.modes.empty() && !mode_conditions(def, action.ability, actor)) return false;
        if (def.uses_target_draft(action.ability)) {
            return action.target == no_target && action.second_target == no_target && action.cost_card == no_target
                && available_spell_bindings(def, action.ability, actor, action.card)
                && can_pay_spell(actor, def, cards::cast_payment(action.ability));
        }
        const auto targets = def.spell_targets(action.ability);
        return (def.has_target_range() && targets.distinct ? action.target < action.second_target
                : !targets.distinct || action.target != action.second_target)
            && valid_target(targets.first, action.target, actor) && valid_target(targets.second, action.second_target, actor)
            && valid_discard_cost(def, action, actor) && can_pay_spell(actor, def, cards::cast_payment(action.ability));
    }

    /*!
     * @brief Execute a validated action through the replacement replay boundary when required.
     */
    void apply_legal(PriorityAction action) {
        using namespace cards::detail;
        assert(legal(action));
        if (has_rule_choices()) {
            apply_with_replacements(ReplacementOrigin::action, action, {});
        } else {
            apply_action(action);
        }
    }

    /*!
     * @brief Return the player responsible for the current decision. A replacement, trigger
     * or combat choice can belong to a player other than the one with priority.
     */
    Word actor() const noexcept {
        using namespace cards::detail;
        if (fields[replacement_decision]) return fields[replacement_actor];
        if (fields[semantic_frame]) return fields[semantic_frame + 9];
        if (fields[phase] == code(Phase::pregame)) return fields[setup_actor];
        if (fields[decision] == code(Decision::trigger_order) || fields[decision] == code(Decision::trigger_target)) {
            return fields[trigger_player];
        }
        if ((fields[decision] == code(Decision::scry) || fields[decision] == code(Decision::surveil)) || fields[decision] == code(Decision::optional_effect) || fields[decision] == code(Decision::library_search)) {
            return resolving_controller();
        }
        if (fields[decision] == code(Decision::choose_move)) return fields[resolving_target] - first_player_target - 1;
        if (fields[decision] == code(Decision::blockers)) return 1 - fields[active];
        return fields[decision] && fields[decision] != code(Decision::spell_target) ? fields[active] : fields[priority];
    }

private:
    /*!
     * @brief Advance one rule continuation for an action whose legality has been checked.
     */
    void apply_action(PriorityAction action) {
        using namespace cards::detail;
        if (fields[phase] == code(Phase::pregame)) {
            apply_setup(action);
            return;
        }
        if (fields[decision] == code(Decision::trigger_order)) {
            place_trigger(action.target);
            finish_resolution();
            return;
        }
        if (fields[decision] == code(Decision::trigger_target)) {
            apply_trigger_target(action.target);
            return;
        }
        if (fields[decision] == code(Decision::library_search)) {
            apply_library_search(action);
            return;
        }
        if ((fields[decision] == code(Decision::scry) || fields[decision] == code(Decision::surveil))) {
            apply_scry(action);
            return;
        }
        if (fields[decision] == code(Decision::optional_effect)) {
            apply_optional_effect(action);
            return;
        }
        if (fields[decision] == code(Decision::discard) || fields[decision] == code(Decision::choose_move)) {
            apply_discard(action.card);
            return;
        }
        if (fields[decision] == code(Decision::spell_target)) {
            bind_spell_target(action.target);
            return;
        }
        if (fields[decision]) {
            apply_combat(action);
            return;
        }
        const Word actor = fields[priority];
        if (action == pass_action) {
            const Word passed = fields[passes] | (1 << actor);
            write(priority, 1 - actor);
            write(passes, passed);
            if (passed == 3) {
                if (!fields[stack_size]) {
                    advance_window();
                } else {
                    resolve_top();
                    if (fields[decision] == code(Decision::priority)) finish_resolution();
                }
            }
            return;
        }
        if (action == concede_action) {
            write(life + actor, 0);
            lose(1 << actor);
        } else if (action.kind == code(ActionKind::tap_mana)) {
            const auto slot = mana + 2 * static_cast<int>(definition(action.card).color) + actor;
            tap_permanent(action.card);
            write(slot, fields[slot] + 1);
            if (fields[pending_size]) { write(cast_resume_player, actor + 1); finish_resolution(); return; }
        } else if (action.kind == code(ActionKind::play_land)) {
            move_card(action.card, Zone::hand, Zone::battlefield);
            write(lands_played + actor, 1);
            // Land plays do not use the stack, but entry triggers do. Open
            // the same APNAP trigger boundary used after spell resolution.
            if (fields[pending_size]) {
                write(passes, 3);
                finish_resolution();
                return;
            }
        } else if (action.kind == code(ActionKind::activate)) {
            const auto& ability = definition(action.card).activations[cards::activation_index(action.ability)];
            const Word payment = cards::activation_payment(action.ability);
            pay_selected_cost(actor, cards::payment_cost(ability.cost, ability.payments, payment),
                cards::payment_life(ability.payments, payment), ability.tap ? action.card : no_target, action.cost_card);
            if (ability.tap) tap_permanent(action.card);
            if (ability.mana) {
                // Capture output before removing its source; the compiler allows
                // only unconditional fixed output for a consumable source.
                const auto slot = mana + 2 * static_cast<Word>(ability.mana.color) + actor;
                const Word amount = produced_mana(actor, ability.mana);
                if (ability.requires_sacrifice()) sacrifice_permanent(action.cost_card);
                write(slot, fields[slot] + amount);
                if (fields[pending_size] || ability.requires_sacrifice()) {
                    write(cast_resume_player, actor + 1); finish_resolution(); return;
                }
            } else {
                push_stack(action.card, action.target, StackKind::activated, no_target, action.ability);
                capture_targeted(action.target, actor);
                if (action.cost_card != no_target) sacrifice_permanent(action.cost_card);
                if (ability.exile_self) move_card(action.card, Zone::graveyard, Zone::exile);
                if (fields[pending_size] || action.cost_card != no_target || ability.exile_self || fields[life + actor] <= 0) {
                    write(cast_resume_player, actor + 1);
                    finish_resolution();
                    return;
                }
            }
        } else {
            if (definition(action.card).uses_target_draft(action.ability)) {
                write(draft_spell, action.card + 1);
                write(draft_mode, action.ability);
                write(decision, code(Decision::spell_target));
            } else {
                finish_cast(action);
            }
            return;
        }
        write(passes, 0);
    }

    /*!
     * @brief Local replay state for one attempt at a potentially interruptible action.
     *
     * Keeps the ordered answers for the current attempt and a cursor for consumption.
     * The persisted position carries the data needed to rebuild it on a later call.
     */
    struct ReplacementReplay {
        std::array<std::uint8_t, replacement_choice_capacity> choices;
        Word count = 0, consumed = 0;
        Decision pending_kind = Decision::priority;
    };
    ReplacementReplay* replacement_replay = nullptr;
    bool has_replacements() const noexcept;
    // Rule choices share the reversible replay boundary, but are not replacements.
    bool has_rule_choices() const noexcept { return has_replacements() || has_legendary || fields[cards::detail::replacement_decision]; }
    bool apply_with_replacements(cards::detail::ReplacementOrigin origin, PriorityAction action, BattlefieldEntry entry);
    bool apply_zone_move_body(Word card, Zone destination, BattlefieldEntry entry);
    bool apply_control_change_body(Word card, Word controller);
    PriorityAction replacement_option(Word option) const noexcept;
    Word replacement_selection(PriorityAction action) const noexcept;
    Word resolve_replacement_choice(Decision decision, Word actor, Word card, Zone destination, const Masks& options,
                                    Word selected_rule = 0, PlayerEvent event = PlayerEvent::none, Word amount = 0,
                                    Word damage_target = no_target, Word other_damage_source = no_target);
    bool competing_zone_uses(Word controller, Zone source, Zone destination) const noexcept;
    PlayerEventReplacement player_replacement(Word index) const noexcept;
    void set_player_replacement(Word index, const PlayerEventReplacement& rule);
    bool can_bind_provider(const ReplacementSource& source) const noexcept;
    bool matches_controller(Word selector, const ReplacementSource& provider, Word who) const noexcept;
    bool matches_recipient(const PlayerEventReplacement& rule, Word who, Word creature) const noexcept;
    /*!
     * @brief Carries a proposed zone transition and entry details before commit.
     */
    struct ZoneMove {
        Word card;
        Zone source, destination;
        BattlefieldEntry entry{};
        Word attached_to = no_target;
    };
    /*!
     * @brief Carries draw follow-up instructions and the mask of rules already considered.
     */
    struct DrawReplacement {
        std::vector<EventInstruction> operations;
        Mask considered = 0;
    };

    /*!
     * @brief Represents the proposed damage, draw or zone event while providers can still rewrite it.
     */
    struct ReplacementEvent {
        PlayerEvent type;
        Word actor, subject;
        Zone destination = Zone::absent;
        Word amount = 0, target = no_target;
        cards::detail::DamageContext damage{};
        Zone source = Zone::absent;
        BattlefieldEntry entry{};
        Word attached_to = no_target;
        Word incoming_token_kind = 0;
        Word incoming_token_owner = no_target;
        DrawReplacement* draw_replacement = nullptr;
    };
    Word projected_entry_types(Word card, Word controller, Word printed) const noexcept;
    Word event_entry_types(const ReplacementEvent& event, Word& projected_types) const noexcept;
    EventInstruction event_instruction(Word index) const noexcept;
    void write_event_instruction(Word index, EventInstruction instruction);
    EventProgram store_event_program(std::span<const EventInstruction> code);
    void compact_event_programs();
    Word entry_copy_options(Word entering_card, Masks* output = nullptr) const noexcept;
    void apply_copy_entry(ReplacementEvent& event, Word source_code);
    void prepare_aura_entry(ReplacementEvent& event);
    void update_zone_actor(ReplacementEvent& event) const noexcept;
    bool event_predicate(const EventProgram& program, const ReplacementEvent& event, Word& projected_types) const noexcept;
    bool run_event_program(const EventProgram& program, ReplacementEvent& event, Word rule_index);
    bool matches_zone_move(const ReplacementEvent& event, const ZoneReplacement& rule, Word& projected_types) const noexcept;
    bool intrinsic_entry_applies(const ReplacementEvent& event) const noexcept;
    const cards::Definition* intrinsic_entry_definition(const ReplacementEvent& event) const noexcept;
    void apply_intrinsic_entry(ReplacementEvent& event) const;
    Word choose_replacement(const ReplacementEvent& event, Mask& considered);
    ReplacementEvent rewrite_event(ReplacementEvent event);
    bool competing_damage(Word target) const noexcept;
    bool has_shared_damage(cards::detail::DamageContext damage) const noexcept;
    /*!
     * @brief Identifies one source's damage to one target with its current amount.
     */
    struct DamagePacket {
        Word source, target, amount;
    };
    /*!
     * @brief Packets waiting for shared replacements and simultaneous damage application.
     *
     * Per-player masks identify occupied packet rows. Amounts can be updated while
     * applying a shared replacement before the damage is committed.
     */
    struct DamageBatch {
        explicit DamageBatch(Word source = no_target, Word other_source = no_target) noexcept
            : source(source), other_source(other_source) {}
        Word source, other_source;
        std::array<std::array<Word, cards_capacity>, 2> amounts;
        std::array<Masks, 2> queued{};
        void add(Word who, Word option, Word amount) noexcept {
            if (amount <= 0) return;
            amounts[who][option] = amount;
            queued[who][cards::detail::block(option)] |= cards::detail::bit(option);
        }
    };
    DamagePacket decode_damage_packet(Word who, Word option, Word source, Word other_source, Word amount) const noexcept;
    template<class Apply>
    void visit_damage_batch(const DamageBatch& batch, Apply apply) const {
        for (Word who = 0; who < 2; ++who) {
            for (int b = 0; b < cards::detail::block_count; ++b) {
                for (Mask ids = batch.queued[who][b]; ids; ids &= ids - 1) {
                    const Word option = b * cards::detail::block_bits + std::countr_zero(ids);
                    apply(decode_damage_packet(who, option, batch.source, batch.other_source, batch.amounts[who][option]));
                }
            }
        }
    }
    void rewrite_damage_batch(DamageBatch& batch, cards::detail::DamageContext damage);
    Word replace_player_damage(Word source, Word who, Word amount, Word damage_controller);
    Word replace_damage(Word source, Word target, Word amount, cards::detail::DamageContext damage);
    Word creature_damage_amount(Word source, Word target, Word amount, Word damage_controller) {
        if (amount > 0 && fields[cards::detail::player_replacement_count]) {
            amount = replace_damage(source, target, amount, {DamageOrigin::noncombat, damage_controller});
        }
        if (layout.damage_sources) record_damage(source, target, amount);
        return amount;
    }
    bool draw_with_replacements(Word who, Mask considered = 0, Word* drawn = nullptr);
    void expire_player_replacements();
    void retire_bound_replacements(Word card, Zone source);
    void apply_zone_operation(ZoneMove move, bool replace);
    /*!
     * @brief Move a card through the rules path or a compact uncontested zone update.
     * Battlefield changes route through entry, departure and trigger handling.
     */
    void move_card(Word card, Zone source, Zone destination, BattlefieldEntry entry = {},
                   Word attached_to = no_target, bool replace = true) {
        using namespace cards::detail;
        if (source == destination) return;
        if (source != Zone::battlefield && destination != Zone::battlefield
                && !(source == Zone::graveyard && has_graveyard_leave_observers)
                && (!replace || !fields[zone_replacement_count] || !replaceable_zone(destination))) {
            refresh_semantic_source(card);
            if (source == Zone::library || destination == Zone::library) {
                commit_zone_move({card, source, destination, entry, attached_to});
            } else {
                write_zone_move(card, source, destination);
            }
            return;
        }
        apply_zone_operation({card, source, destination, entry, attached_to}, replace);
    }
    void arrive_on_battlefield(Word card);
    double permanent_value(Word card, bool on_board) const noexcept;
    bool open_rule_boundary() const noexcept;
    void change_control(Word card, Word controller);
    void set_effective_controller(Word card, Word controller);
    void remove_from_combat(Word card);
    void leave_creature_type(Word card);
    Word layered_controller(Word card, Word base) const noexcept;
    void capture_creature_entered(Word source);
    void gain_life(Word who, Word amount);
    void change_life(Word who, Word amount);
    void settle_continuous(bool force = false);
    void finish_resolution(bool opens_on_loss = true);
    void place_trigger(Word card);
    bool open_trigger_target(Word who);
    void apply_trigger_target(Word target);
    void resolve_targeted_trigger(Word source, Word revision, Word target, const cards::Trigger& ability, Word controller, TriggerFacts facts = {}, Word subject = no_target, Word subject_revision = 0);
    Word resolve_player_command(cards::Command command, Word target, Word controller, Word source = no_target, Word source_keywords = 0);
    struct SemanticHost;
    void resolve_semantic_program(const cards::r1::Program&, Word who, Word source, Word revision, Word target = no_target,
                                  Word kind = 0, Word role = 0, Word ability = 0, TriggerFacts facts = {},
                                  Word subject = no_target, Word subject_revision = 0, Word second = no_target, Word payment = 0,
                                  std::span<const Word> selected = {});
    void resume_semantic_program();
    void execute_semantic(const cards::r1::Program&, Word source, SemanticContinuation, std::span<const Word> selected = {});
    TriggerFacts semantic_source_facts(Word card) const noexcept;
    void refresh_semantic_source(Word card);
    TriggerFacts* executing_source_facts = nullptr;
    Word executing_source = no_target, executing_revision = 0;
    void fight_creatures(Word source, Word target);
    void counter_spell(Word target);
    SemanticContinuation semantic_state() const {
        std::array<Word, cards::detail::semantic_words> words{};
        std::copy_n(fields.begin()+cards::detail::semantic_frame, words.size(), words.begin());
        return std::bit_cast<SemanticContinuation>(words);
    }
    void write_semantic(SemanticContinuation frame) {
        auto words=std::bit_cast<std::array<Word,cards::detail::semantic_words>>(frame);
        for (std::size_t i=0;i<words.size();++i) write(cards::detail::semantic_frame+i, words[i]);
    }
    using ScalarFrame = std::array<Word,8>;
    void resolve_command(Word source, Word revision, cards::Command command, Word subject, Word subject_revision, Word controller, TriggerFacts facts = {}, ScalarFrame* frame = nullptr);
    void resolve_creature_group(Word source, Word subject, const cards::Command& command, Word controller);
    void add_plus_counters(Word card, Word amount);
    void modify_creature(Word card, const cards::Command& command, Word multiplier = 1, bool check_survival = true);
    Mask matching_creatures(Word owner, int block, cards::CreatureFilter filter) const noexcept;
    const cards::LibrarySearch* current_library_search() const noexcept {
        using namespace cards::detail;
        if (fields[semantic_frame]) return semantic_search_spec(semantic_state());
        const Word source = fields[resolving_card] - 1;
        const Word saved = fields[resolving_facts];
        const Word kind = saved ? saved : physical_definition_id(source);
        return cards::library_search_spec(cards::definition(kind), fields[program_counter]);
    }
    // A prefix choice exposes looked-at objects only; a full search exposes its eligible multiset.
    bool library_search_visible(Word card, const cards::LibrarySearch& query) const noexcept {
        if (!query.look_count) return true;
        Word slot = fields[cards::detail::library_top + actor()];
        for (Word i = 0; i < query.look_count && slot != no_target; ++i) {
            if (slot == card) return true;
            slot = fields[layout.library_next + slot] - 1;
        }
        return false;
    }
    template<class Consumer> void enumerate_library_search(Consumer&& consume) const {
        using namespace cards::detail;
        const auto* query = current_library_search();
        assert(query);
        std::array<bool, cards::catalog.size()+1> seen{};
        bool any = false;
        for (Word card = 0; card < layout.roster; ++card) {
            if (!in_zone(card, Zone::library) || owner_of(card) != actor()
                    || has_bit(layout.discarded, card) || !library_search_visible(card, *query)) continue;
            const auto id = physical_definition_id(card);
            if (seen[id] || !cards::matches_library_search(*query, id)) continue;
            seen[id] = true;
            any = true;
            consume(PriorityAction{code(ActionKind::search_select), card, no_target});
        }
        const auto selected = query->maximum - fields[decision_remaining];
        if (selected >= query->minimum || !any)
            consume(PriorityAction{code(ActionKind::search_finish), no_target, no_target});
        if (query->optional && !selected)
            consume(PriorityAction{code(ActionKind::search_decline), no_target, no_target});
    }
    void begin_library_search(Word source, Word pc, Word controller, const cards::LibrarySearch& query);
    void apply_library_search(PriorityAction action);
    bool begin_scry(Word source, Word next, Word amount, Word controller, Word target = no_target, bool surveil = false);
    bool begin_move_choice(Word source, Word player, Word amount, Word next, Word controller);
    void run_spell_program(Word card, Word next, Word target, Word paid_x = 0);
    void apply_scry(PriorityAction action);
    void apply_optional_effect(PriorityAction action);
    const cards::Command* current_counter_choice() const noexcept {
        if (fields[cards::detail::decision] != cards::detail::code(Decision::optional_effect) || fields[cards::detail::semantic_frame]) return nullptr;
        return trigger_rule(fields[cards::detail::resolving_card]-1,
            fields[cards::detail::program_counter]-1, fields[cards::detail::resolving_facts]).counter_choice();
    }
    void move_top_to_bottom(Word actor);
    void reorder_library_prefix(Word actor, Word count, Word choice, bool surveil = false);
    Word land_count(Word actor, Color color = Color::count) const noexcept;
    Word power(Word card) const noexcept;
    Word toughness(Word card) const noexcept;
    void destroy_creature(Word card);
    void check_creature_survival(Word card);
    bool apply_creature_damage(Word card, Word amount, bool deathtouch = false);
    void record_damage(Word source, Word target, Word amount);
    void forget_damage(Word card);
    void creatures_die(const Masks& victims);
    bool has_lethal_damage(Word card, bool deathtouch) const noexcept;
    void settle_lethal_moves(Masks victims, const Masks& deathtouch_victims);
    void one_creature_dies(Word victim, bool lethal = false, bool deathtouch = false);
    void sacrifice_permanent(Word card) {
        if (is_creature(card)) one_creature_dies(card);
        else move_card(card, Zone::battlefield, Zone::graveyard);
    }
    bool player_controls_power(Word player, Word minimum) const noexcept;
    void capture_deaths(const Masks& deaths);
    void detach_auras(Word card);
    bool valid_aura_host(Word aura, Word host) const noexcept;
    bool collect_illegal_auras(Masks& victims) const noexcept;
    void apply_zone_batch(std::span<ZoneMove> moves);
    void move_batch(const Masks& selected, Zone source, Zone destination);
    void mill_cards(Word who, Word count);
    void return_lands(Word who);
    void commit_zone_move(const ZoneMove& move);
    void set_zone_replacement(Word index, const ZoneReplacement& rule);
    void notify_zone_move(const ZoneMove& move);
    ZoneMove prepare_zone_move(ZoneMove move);
    bool can_enter_battlefield(Word card, Word attached_to) const noexcept;
    ZoneReplacement zone_replacement(Word index) const noexcept;
    Word count_query(const cards::CountSelector& query, Word who, Word source = no_target, bool sum_power = false, bool distinct_mana = false) const noexcept;
    Word scalar_value(const cards::ScalarExpr&, Word who, Word source, Word target, const ScalarFrame* frame = nullptr, Word paid_x = 0) const noexcept;
    bool evaluate_scalars(cards::Command&, Word who, Word source, Word target, ScalarFrame* frame = nullptr, Word paid_x = 0) const noexcept;
    bool predicate(const cards::RulePredicate* condition, Word who, Word target = no_target, Word source = no_target, const ScalarFrame* frame = nullptr) const noexcept;
    bool mode_conditions(const cards::Definition& def, Word choice, Word who) const noexcept;
    Word free_spell_binding_slots() const noexcept;
    bool available_spell_bindings(const cards::Definition& def, Word choice, Word who, Word source) const noexcept;
    bool legal_spell_binding(Word card, Word target) const noexcept;
    void bind_spell_target(Word target);
    void finish_cast(PriorityAction action, std::span<const Word> extra = {});
    void resolve_modes(const cards::Definition& def, Word choice, Word card, Word who,
                       Word first, Word second, bool first_valid, bool second_valid, std::span<const Word> extra);
    void resolve_spell_command(Word source, Word target, cards::Command command, Word controller, Word second_target = no_target, ScalarFrame* frame = nullptr, Word paid_x = 0);
    struct DelayOrigin { Word source, revision, kind; };
    void create_tokens(Word owner, cards::Command command, Word count, Word defender = no_target,
                       DelayOrigin origin = {no_target,0,0});
    Word next_token_slot(Word first) const noexcept;
    void create_tokens_with_replacements(Word owner, cards::Command command, Word count, Word defender, DelayOrigin origin);
    void commit_token_batch(Word owner, cards::Command command, Word count, Word defender,
                            std::span<const BattlefieldEntry> entries = {}, DelayOrigin origin = {no_target,0,0});
    DelayedBatchRow delayed_batch(Word index) const noexcept;
    void write_delayed_batch(Word index, const DelayedBatchRow& row);
    void schedule_delayed_batch(Word who, DelayedAction action, DelayOrigin origin, const Masks& members);
    void capture_delayed_batches();
    void resolve_delayed_batch(Word index);
    TriggerRow pending_trigger(Word index) const noexcept;
    Word trigger_controller(TriggerRow trigger) const noexcept {
        return cards::granted_ability(trigger.ability) ? trigger.ability & 1
            : cards::detail::override_controller(owner_of(trigger.card), trigger.controller_override);
    }
    const cards::Trigger& trigger_rule(Word source, Word ability, Word saved_kind = 0) const noexcept {
        if (ability == cards::delayed_batch_ability) return cards::delayed_batch_trigger;
        if (const auto* grant = cards::granted_ability(ability)) return *grant;
        if (const auto* keyword = cards::keyword_ability(ability)) return keyword->trigger;
        return cards::definition(saved_kind ? saved_kind : physical_definition_id(source)).triggers[ability];
    }
    void queue_trigger(TriggerRow trigger);
    TriggerFacts source_facts(Word card) const noexcept;
    TriggerFacts read_trigger_facts(std::size_t base, Word index = 0) const noexcept;
    Word stack_source_kind(Word index) const noexcept {
        return layout.stores_trigger_facts() ? read_trigger_facts(layout.stack_facts, index).kind : 0;
    }
    void write_trigger_facts(std::size_t base, Word index, TriggerFacts facts);
    void remember_suspended_definition(TriggerFacts facts);
    cards::Command sourced_command(Word source, Word revision, cards::Command command, TriggerFacts facts) const noexcept;
    void capture_triggers(Word source, cards::Event event, Word subject = no_target,
                          Word subject_revision = 0, Word event_power = 0, Word event_keywords = 0, Word event_actor = no_target, bool deferred = false, Word observed_card = no_target);
    void capture_targeted(Word target, Word actor, bool deferred = false);
    void capture_object_event(Word object, Word actor, cards::Event event, const Masks& subscribers, Word occurrence=0);
    void capture_declared_attacker(Word attacker);
    void capture_player_event(Word actor, cards::Event event, const Masks& definitions, Word event_count = 0);
    void tap_permanent(Word card);
    void capture_keyword_triggers(Word actor, cards::Event event);
    bool trigger_condition(Word controller, const cards::Trigger& ability, Word source) const noexcept;
    template<class Consumer> void enumerate_setup(Consumer consume) const;
    bool legal_setup(PriorityAction action) const noexcept;
    void apply_setup(PriorityAction action);
    void start_opening_hands();
    void start_mulligan_round(Word players);
    void redraw_hands();
    void start_bottom_choice();
    void commit_bottom_choices();
    Word first_in_turn_order(Word players) const noexcept;
    Word next_random(Word bound);
    bool drafted_bottom(Word actor, Word card) const noexcept;
    void shuffle_library(Word actor);
    void deal_opening_hand(Word actor);
    bool draw_top(Word actor);
    bool move_library_top(Word actor, Zone destination, bool replace_move = true);
    void draw_cards(Word actor, Word count, Word* drawn = nullptr);
    template<class Consumer> void enumerate_discard(Consumer consume) const;
    void apply_discard(Word card);
    Mask move_choices(Word who, bool sacrifice, int block) const noexcept;
    void begin_cleanup();
    void finish_cleanup();
    template<class Consumer> void enumerate_combat(Consumer consume) const;
    template<class Consumer> void enumerate_declaration_card(Decision type, Word card, Consumer& consume) const;
    bool legal_combat(PriorityAction action) const noexcept;
    void apply_combat(PriorityAction action);
    void begin_declaration(Decision type);
    void finish_declaration(Decision type);
    friend PriorityPosition* ::cards_project_duel_with_damage(const ProjectedDuel*, const ProjectedDuelCard*,
                                                            std::size_t, const std::int32_t*) noexcept;
    Word next_declaration_card(Decision type, Word after) const noexcept;
    bool attached_restricts(Word card, bool cards::AuraRule::*restriction) const noexcept;
    bool can_block(Word blocker, Word attacker) const noexcept;
    bool must_block(Word blocker) const noexcept;
    Word next_in_mask(std::size_t slab, Word after) const noexcept;
    Word next_blocker(Word attacker, Word after) const noexcept;
    Word minimum_damage_to_current_blocker() const noexcept;
    bool needs_first_damage() const noexcept;
    void record_first_damage();
    bool deals_in_current_step(Word creature) const noexcept;
    void begin_damage(Word previous);
    void deal_combat_damage();
    void reset_combat();

    void open_priority() {
        using namespace cards::detail;
        write(priority, fields[active]);
        write(passes, 0);
    }

    bool has_bit(std::size_t slab, Word card) const noexcept {
        using namespace cards::detail;
        return (mask(slab + block(card)) & bit(card)) != 0;
    }

    void init_bit(std::size_t slab, Word card, bool yes) noexcept {
        using namespace cards::detail;
        if (yes) {
            const auto field = slab + block(card);
            fields[field] = std::bit_cast<Word>(mask(field) | bit(card));
        }
    }

    void set_bit(std::size_t slab, Word card) {
        using namespace cards::detail;
        const auto field = slab + block(card);
        write(field, std::bit_cast<Word>(mask(field) | bit(card)));
    }

    /*!
     * @brief Record the previous word and replace its contribution to the incremental key.
     * Equal values leave both the journal and the key untouched.
     */
    Word add_history(std::size_t field, std::int64_t amount) {
        using namespace cards::detail;
        assert(field >= turn_history && field < turn_history + history_words && amount >= 0);
        const auto next = static_cast<Word>(std::min<std::int64_t>(
            history_limit, static_cast<std::int64_t>(fields[field]) + amount));
        write(field, next);
        return next;
    }
    void write(std::size_t field, Word next) {
        if (fields[field] == next) return;
        changes.push_back({fields[field], static_cast<std::uint32_t>(field)});
        key ^= cards::detail::zobrist(field, fields[field]) ^ cards::detail::zobrist(field, next);
        fields[field] = next;
    }

    // Token slots, like copy overrides, can change their indexed definition.
    void write_token_meta(Word card, Word meta) {
        write(layout.token_meta + card - layout.roster, meta);
        rebuild_copy_classification(card);
    }

    Mask mask(std::size_t field) const noexcept { return std::bit_cast<Mask>(fields[field]); }
    bool valid_card(Word card) const noexcept { return card >= 0 && card < fields[cards::detail::card_count]; }
    /*!
     * @brief Look up the original catalog entry, using roster metadata for cards or slot metadata for tokens.
     */
    Word physical_definition_id(Word card) const noexcept {
        return card < layout.roster ? definitions[card] : fields[layout.token_meta + card - layout.roster] >> 1;
    }
    Word copied_kind(Word card) const noexcept {
        return layout.stores_copies() ? fields[layout.copies + card] : 0;
    }
    /*!
     * @brief Look up the effective catalog entry, honoring an active copy override.
     */
    Word definition_id(Word card) const noexcept {
        const auto copied = copied_kind(card);
        return copied ? copied : physical_definition_id(card);
    }
    void classify_card(Word card, const cards::Definition& def) noexcept;
    void rebuild_copy_classification(Word card) noexcept;
    void set_copied_kind(Word card, Word kind);
    const cards::Definition& definition(Word card) const noexcept { return cards::definition(definition_id(card)); }
    Word temporary_keywords(Word card) const noexcept {
        return layout.modifier_storage ? fields[layout.temporary_keywords + card] : 0;
    }
    Word temporary_toughness(Word card) const noexcept {
        return layout.toughness_storage ? fields[layout.temporary_toughness + card] : 0;
    }
    /*!
     * @brief Carry evaluated power, toughness and keyword contributions between layer helpers.
     */
    struct AuraStats { Word power = 0, toughness = 0, keywords = 0; };
    AuraStats aura_stats(Word card) const noexcept;
    AuraStats continuous_stats(Word card, bool include_cda = true) const noexcept;
    Word static_keywords(Word card) const noexcept;
    bool static_recipient_matches(Word source, Word card, const cards::StaticRule& rule) const noexcept;
    AuraStats layered_stats(Word card) const noexcept;
    Word layered_keywords(Word card, Word base) const noexcept;
    Word keyword_instances(Word card, cards::Keyword keyword) const noexcept;
    bool abilities_suppressed(Word card) const noexcept {
        return fields[cards::detail::layer_change_count] && has_ability_suppression(card);
    }
    bool has_ability_suppression(Word card) const noexcept;
    Word layered_types(Word card, Word printed) const noexcept;
    Mask changed_type_mask(Word type, int block, Mask printed) const noexcept;
    void read_type_board(std::span<Word> types, std::span<Word> controllers) const noexcept;
    std::size_t read_type_layers(std::span<BoundLayerChange> rows) const noexcept;
    void refresh_dynamic_types() const noexcept;
    void settle_type_membership();

    Word permanent_types(Word card) const noexcept {
        const Word printed = cards::printed_permanent_types(definition(card));
        return fields[cards::detail::type_layer_count] ? layered_types(card, printed) : printed;
    }

    /*!
     * @brief Check evaluated creature membership, including supported type changes.
     */
    bool is_creature(Word card) const noexcept {
        return fields[cards::detail::type_layer_count] ? (permanent_types(card) & creature_type) != 0
            : definition(card).effect == cards::Effect::creature;
    }

    Mask creatures_in_block(int block) const noexcept {
        const Mask printed = creature_masks[block] | (tokens_in_block(block) & ~noncreature_tokens[block]);
        return fields[cards::detail::type_layer_count] ? changed_type_mask(creature_type, block, printed) : printed;
    }

    Mask targets_of_type(Word type, int block, Mask printed) const noexcept {
        return fields[cards::detail::type_layer_count] ? changed_type_mask(type, block, printed) : printed;
    }
    BoundLayerChange layer_change(Word index) const noexcept;
    void apply_layers(Word target, const cards::Command& command, Word controller);
    void retire_layer_changes(Word target, bool cleanup = false);
    void set_layer_change(Word index, const BoundLayerChange& layer);
    Word keywords(Word card) const noexcept {
        const Word base = definition(card).keywords | temporary_keywords(card) | aura_stats(card).keywords
            | (has_static_keywords ? static_keywords(card) : 0);
        return fields[cards::detail::layer_change_count] && in_zone(card, Zone::battlefield)
            ? layered_keywords(card, base) : base;
    }
    Word owner_of(Word card) const noexcept {
        if (card >= layout.roster) return fields[layout.token_meta + card - layout.roster] & 1;
        return (owners[1][cards::detail::block(card)] & cards::detail::bit(card)) != 0;
    }
    std::size_t token_owner_slab(Word owner) const noexcept { return layout.token_owners + owner * layout.blocks; }
    Mask tokens_in_block(int block) const noexcept {
        return layout.token_storage ? mask(token_owner_slab(0) + block) | mask(token_owner_slab(1) + block) : 0;
    }
    Mask owner_mask(Word owner, int block) const noexcept {
        return owners[owner][block] | (layout.token_storage ? mask(token_owner_slab(owner) + block) : 0);
    }
    Word controller_of(Word card) const noexcept {
        return owner_of(card) ^ static_cast<Word>(has_bit(layout.controlled_by_other, card));
    }
    Mask controller_mask(Word controller, int block) const noexcept {
        return owner_mask(controller, block) ^ mask(layout.controlled_by_other + block);
    }
    Word resolving_controller() const noexcept {
        return cards::detail::override_controller(owner_of(fields[cards::detail::resolving_card] - 1),
            fields[cards::detail::resolving_controller_override]);
    }

    bool in_zone(Word card, Zone zone) const noexcept {
        return (mask(layout.zone(zone) + cards::detail::block(card)) & cards::detail::bit(card)) != 0;
    }

    Zone zone_of(Word card) const noexcept {
        using namespace cards::detail;
        for (Word id = code(Zone::library); id <= code(Zone::exile); ++id) {
            const auto zone = static_cast<Zone>(id);
            if (in_zone(card, zone)) return zone;
        }
        return Zone::absent;
    }

    bool sorcery_window(Word actor) const noexcept {
        using namespace cards::detail;
        return fields[main_phase] && fields[active] == actor && !fields[stack_size];
    }

    Zone cast_origin(Word card, const cards::Definition& def) const noexcept {
        if (in_zone(card, Zone::hand)) return Zone::hand;
        return def.cast_zones == cards::hand_zone ? Zone::absent : zone_of(card);
    }

    bool can_cast(const cards::Definition& def, Word actor, bool sorcery) const noexcept {
        using namespace cards::detail;
        // An isolated diagnostic window omits library order.
        return fields[stack_size] < layout.stack_slots && (def.instant || sorcery)
            && (fields[phase] != code(Phase::isolated) || !def.requires_library())
            && (!def.requires_attacker || (actor != fields[active] && next_in_mask(layout.attackers, no_target) != no_target));
    }

    bool can_pay_tap_cost(Word card) const noexcept {
        using namespace cards::detail;
        // The active player changes each turn. A creature entering on
        // our turn stays sick through the opponent's following turn.
        const Word last_own_turn = fields[turn] - (fields[active] != controller_of(card));
        return !has_bit(layout.tapped, card)
            && (!is_creature(card) || fields[phase] == code(Phase::isolated)
                || fields[layout.controlled + card] < last_own_turn || (keywords(card) & cards::haste));
    }

    bool can_use_activation(Word card, Word actor, const cards::Activation& ability) const noexcept {
        using namespace cards::detail;
        if (abilities_suppressed(card) || (ability.sorcery && !sorcery_window(actor))) return false;
        if (ability.zones == cards::battlefield_zone) {
            if (!in_zone(card, Zone::battlefield) || (ability.tap && !can_pay_tap_cost(card))) return false;
        } else if (!(ability.zones & cards::zone_bit(zone_of(card)))) {
            return false;
        }
        if (ability.mana) {
            return fields[mana + 2 * static_cast<Word>(ability.mana.color) + actor] <= pool_limit - produced_mana(actor, ability.mana);
        }
        return true;
    }

    bool valid_activation_cost(Word source, const cards::Activation& ability, Word cost, Word actor) const noexcept {
        using cards::SacrificeKind;
        if (!ability.requires_sacrifice()) return cost == no_target;
        if (!valid_card(cost) || !definition_id(cost) || !in_zone(cost, Zone::battlefield)
                || controller_of(cost) != actor) return false;
        if (ability.sacrifice_kind == SacrificeKind::self) return cost == source;
        return is_creature(cost)
            && (ability.sacrifice_kind != SacrificeKind::other_creature || cost != source)
            && (ability.sacrifice_subtype == cards::Subtype::none || definition(cost).has_subtype(ability.sacrifice_subtype));
    }

    /*!
     * @brief Carries a proposed set of mana activations and the pool left after the cost.
     */
    struct ManaPayment {
        std::array<Word, color_count> pool{};
        std::array<Word, cards_capacity> sources{};
        Word size = 0;
        std::array<std::uint8_t, cards_capacity> colors{}, amounts{}, abilities{}, sacrifices{};
    };
    Word produced_mana(Word actor, cards::ManaProduction production) const noexcept;
    bool plan_mana(Word actor, cards::ManaCost cost, Word reserved, ManaPayment& result, Word protected_cost = no_target) const noexcept;

    bool mana_available(Word actor, cards::ManaCost cost, Word reserved = no_target, Word protected_cost = no_target) const noexcept {
        // The basic-land shortcut is safe unless it could spend the reserved source.
        const bool reserved_land = reserved != no_target && definition(reserved).intrinsic_land_mana();
        if (!reserved_land && land_mana_available(actor, cost)) return true;
        if (!has_mana_creatures && !reserved_land) return false;
        ManaPayment result;
        return plan_mana(actor, cost, reserved, result, protected_cost);
    }

    bool can_pay_spell(Word actor, const cards::Definition& def, Word payment) const noexcept {
        if (cards::payment_life(def.payments, payment) > fields[cards::detail::life + actor]) return false;
        return mana_available(actor, spell_cost(actor, def, payment));
    }

    template<class Cost, class Consumer>
    void for_each_payment(Word actor, std::span<const cards::PaymentForm> forms, Word reserved, Cost cost, Consumer consume) const {
        for (Word form = 0; form < static_cast<Word>(forms.size()); ++form) {
            const auto& payment = forms[form];
            if (payment.life > fields[cards::detail::life + actor]) continue;
            const Word max_x = payment.generic_per_x ? cards::payment_x_limit : 0;
            for (Word x = 0; x <= max_x; ++x) {
                const auto choice = cards::payment_key(form, x);
                if (!mana_available(actor, cost(choice), reserved)) break;
                consume(choice);
            }
        }
    }

    cards::ManaCost spell_cost(Word actor, const cards::Definition& def, Word choice = 0) const noexcept {
        using namespace cards::detail;
        auto cost = cards::payment_cost(def.cost(), def.payments, choice);
        for (const auto& discount : def.cast_discounts) {
            if (!cost.generic) break;
            if (!predicate(discount.condition, actor)) continue;
            std::int64_t units = discount.selectors.empty() ? 1 : 0;
            for (const auto& query : discount.selectors)
                units += count_query(query, actor, no_target, discount.sum_power);
            const auto reduction = std::max<std::int64_t>(0, units) * discount.amount;
            cost.generic -= static_cast<std::uint16_t>(std::min<std::int64_t>(cost.generic, reduction));
        }
        if (has_reducers && cost.generic) {
            for (int b = 0; cost.generic && b < layout.blocks; ++b) {
                Mask reducers = cost_reducers[b] & controller_mask(actor, b) & mask(layout.zone(Zone::battlefield) + b);
                for (; reducers && cost.generic; reducers &= reducers - 1) {
                    const Word source = b * block_bits + std::countr_zero(reducers);
                    if (abilities_suppressed(source)) continue;
                    for (const auto& rule : definition(source).continuous) {
                        using R = cards::StaticRecipient;
                        using E = cards::Effect;
                        const bool eligible =
                            (rule.recipient == R::own_spells && !def.land()) ||
                            (rule.recipient == R::own_creature_spells && def.effect == E::creature) ||
                            (rule.recipient == R::own_artifact_spells && def.artifact) ||
                            (rule.recipient == R::own_instant_sorcery_spells &&
                                (def.effect == E::command || def.effect == E::counter ||
                                 def.effect == E::program || def.effect == E::modal));
                        if (eligible && rule.generic_discount
                                && (rule.required_subtype == cards::Subtype::none || def.has_subtype(rule.required_subtype))
                                && (def.keywords & rule.required_keywords) == rule.required_keywords) {
                            cost.generic -= std::min(cost.generic, static_cast<std::uint16_t>(rule.generic_discount));
                        }
                    }
                }
            }
        }
        if (!def.own_flying_discount || !cost.generic) return cost;
        for (int b = 0; b < layout.blocks; ++b) {
            Mask owned = creatures_in_block(b)
                & mask(layout.zone(Zone::battlefield) + b) & controller_mask(actor, b);
            for (; owned; owned &= owned - 1) {
                if (!(keywords(b * block_bits + std::countr_zero(owned)) & cards::flying)) continue;
                cost.generic -= std::min(cost.generic, static_cast<std::uint16_t>(def.own_flying_discount));
                return cost;
            }
        }
        return cost;
    }

    Mask untapped_lands(Word actor, int color, int b) const noexcept {
        using namespace cards::detail;
        Mask available = mask(layout.zone(Zone::battlefield) + b) & ~mask(layout.tapped + b)
            & controller_mask(actor, b) & land_masks[color][b];
        if (has_mana_creatures) available &= ~mana_creatures[b];
        if (fields[layer_change_count]) {
            for (Mask candidates = available; candidates; candidates &= candidates - 1) {
                const auto card = b * block_bits + std::countr_zero(candidates);
                if (has_ability_suppression(card)) {
                    available &= ~bit(card);
                } else if (fields[type_layer_count]) {
                    const Word types = permanent_types(card);
                    if (!(types & land_type) || ((types & creature_type) && !can_pay_tap_cost(card))) available &= ~bit(card);
                }
            }
        }
        return available;
    }

    bool land_mana_available(Word actor, cards::ManaCost cost) const noexcept {
        using namespace cards::detail;
        if (cost.multicolored()) {
            Word rest = cost.generic;
            for (int c = 0; c < color_count; ++c) {
                Word available = fields[mana + 2 * c + actor];
                const Word requirement = cost.required(c);
                for (int b = 0; b < layout.blocks && available < requirement + std::max(0, rest); ++b) {
                    available += std::popcount(untapped_lands(actor, c, b));
                }
                if (available < requirement) return false;
                rest -= available - requirement;
            }
            return rest <= 0;
        }
        const int color = static_cast<int>(cost.color);
        Word specific = fields[mana + 2 * color + actor];
        for (int b = 0; b < layout.blocks && specific < cost.colored + cost.generic; ++b) {
            specific += std::popcount(untapped_lands(actor, color, b));
        }
        if (specific < cost.colored) return false;
        Word rest = cost.colored + cost.generic - specific;
        for (int c = 0; rest > 0 && c < color_count; ++c) {
            if (c == color) continue;
            rest -= fields[mana + 2 * c + actor];
            for (int b = 0; rest > 0 && b < layout.blocks; ++b) {
                rest -= std::popcount(untapped_lands(actor, c, b));
            }
        }
        return rest <= 0;
    }

    Word spend_pool(Word actor, int color, Word amount) {
        const auto slot = cards::detail::mana + 2 * color + actor;
        const Word used = std::min(fields[slot], amount);
        write(slot, fields[slot] - used);
        return amount - used;
    }

    void pay_selected_cost(Word actor, cards::ManaCost cost, Word life_payment, Word reserved = no_target,
                           Word protected_cost = no_target) {
        pay_mana(actor, cost, reserved, protected_cost);
        if (life_payment) change_life(actor, -life_payment);
    }

    void pay_mana(Word actor, cards::ManaCost cost, Word reserved = no_target, Word protected_cost = no_target) {
        using namespace cards::detail;
        if (has_mana_creatures || (reserved != no_target && definition(reserved).intrinsic_land_mana())) {
            ManaPayment result;
            if (plan_mana(actor, cost, reserved, result, protected_cost)) {
                // All reusable producers operate before consumable sources leave.
                // Settle the fixed payment atomically; death/move triggers are
                // captured here and admitted by the enclosing cast/activation.
                for (Word index = 0; index < result.size; ++index) tap_permanent(result.sources[index]);
                for (Word index = 0; index < result.size; ++index)
                    if (result.sacrifices[index]) sacrifice_permanent(result.sources[index]);
                for (int c = 0; c < color_count; ++c) write(mana + 2 * c + actor, result.pool[c]);
                return;
            }
        }
        std::array<Word, color_count> specific{};
        for (int c = 0; c < color_count; ++c) specific[c] = spend_pool(actor, c, cost.required(c));
        Word generic = cost.generic;
        for (int c = 0; generic && c < color_count; ++c) generic = spend_pool(actor, c, generic);
        for (int c = 0; c < color_count; ++c) {
            for (int b = 0; specific[c] && b < layout.blocks; ++b) {
                const auto tap = layout.tapped + b;
                Mask paid = 0;
                for (Mask lands = untapped_lands(actor, c, b); lands && specific[c]; lands &= lands - 1) {
                    paid |= bit(std::countr_zero(lands));
                    --specific[c];
                }
                if (paid) {
                    if (!has_tap_observers) write(tap, std::bit_cast<Word>(mask(tap) | paid));
                    else for (Mask slots=paid; slots; slots &= slots-1) tap_permanent(b*block_bits+std::countr_zero(slots));
                }
            }
            assert(!specific[c]);
        }
        for (int b = 0; generic && b < layout.blocks; ++b) {
            const auto tap = layout.tapped + b;
            Mask paid = 0;
            Mask available = 0;
            for (int c = 0; c < color_count; ++c) available |= untapped_lands(actor, c, b);
            for (; available && generic; available &= available - 1) {
                paid |= bit(std::countr_zero(available));
                --generic;
            }
            if (paid) {
                    if (!has_tap_observers) write(tap, std::bit_cast<Word>(mask(tap) | paid));
                    else for (Mask slots=paid; slots; slots &= slots-1) tap_permanent(b*block_bits+std::countr_zero(slots));
                }
        }
        assert(!generic);
    }

    Word stack_card(Word index) const noexcept {
        return fields[layout.stack + index] & cards::detail::slot_mask;
    }

    Word stack_controller(Word packed) const noexcept {
        using namespace cards::detail;
        if (stack_kind(packed) == StackKind::triggered && cards::granted_ability(stack_ability(packed))) {
            return stack_ability(packed) & 1;
        }
        return override_controller(owner_of(packed & slot_mask), controller_override(packed));
    }

    bool is_spell(Word index) const noexcept {
        return cards::detail::stack_kind(fields[layout.stack + index]) == StackKind::spell;
    }

    void push_stack(Word card, Word target, StackKind kind, Word source_revision = no_target,
                    Word ability = 0, Word event_subject = no_target, Word event_revision = 0,
                    Word second_target = no_target, Word controller = no_target, TriggerFacts facts = {});

    Word stack_index(Word card) const noexcept {
        for (Word i = 0; i < fields[cards::detail::stack_size]; ++i) {
            if (is_spell(i) && stack_card(i) == card) return i;
        }
        return -1;
    }

    Word object_types(Word card, Zone zone) const noexcept {
        if (zone == Zone::battlefield) return permanent_types(card);
        const auto& def = definition(card);
        const Word types = cards::printed_permanent_types(def);
        return types ? types : def.instant ? cards::event_instant : cards::event_sorcery;
    }
    bool target_types_match(cards::TargetSpec spec, Word card) const noexcept {
        if (!(spec.any_types | spec.excluded_types)) return true;
        const Word types = object_types(card, spec.type == cards::Target::spell ? Zone::stack : spec.zone);
        return (!spec.any_types || (types & spec.any_types)) && !(types & spec.excluded_types);
    }

    Word live_target_source(Word source, Word revision) const noexcept {
        return valid_card(source) && fields[layout.revisions + source] == revision ? source : no_target;
    }

    bool card_target_matches(cards::TargetSpec spec, Word target, Word source) const noexcept {
        if (!spec.card_filter) return true;
        const auto& filter = *spec.card_filter;
        if (filter.exclude_source && source == target) return false;
        if (filter.attacking_or_blocking && !has_bit(layout.attackers,target) && !has_bit(layout.blockers,target)) return false;
        const auto& def=definition(target);
        if (filter.any_colors && !(def.colors() & filter.any_colors)) return false;
        if (!filter.alternatives.empty()) {
            const Word types=object_types(target, spec.zone);
            if (std::none_of(filter.alternatives.begin(),filter.alternatives.end(),[&](const cards::TargetAlternative& a) {
                return (types & a.any_types) && (!a.creature_filter || (is_creature(target)
                    && matches_target_creature_filter(*a.creature_filter,target)));
            })) return false;
        }
        if (!filter.any_subtypes.empty() && std::none_of(filter.any_subtypes.begin(),filter.any_subtypes.end(),
                [&](cards::Subtype subtype){return def.has_subtype(subtype);})) return false;
        if (std::any_of(filter.excluded_subtypes.begin(),filter.excluded_subtypes.end(),
                [&](cards::Subtype subtype){return def.has_subtype(subtype);})) return false;
        if (filter.minimum_mana_value >= 0 || filter.maximum_mana_value >= 0) {
            const auto cost=def.cost();
            Word value=cost.generic;
            for (int c=0;c<color_count;++c) value+=cost.required(c);
            if (spec.type==cards::Target::spell) {
                const Word i=stack_index(target);
                if (i<0) return false;
                if (layout.stores_sources()) value+=cards::payment_x(fields[layout.stack_sources+i]);
            }
            if (filter.minimum_mana_value>=0 && value<filter.minimum_mana_value) return false;
            if (filter.maximum_mana_value>=0 && value>filter.maximum_mana_value) return false;
        }
        return true;
    }

    bool valid_target(cards::TargetSpec spec, Word target, Word actor, Word source = no_target) const noexcept {
        using namespace cards;
        if (spec.creature_filter && (spec.type != Target::creature || spec.zone != Zone::battlefield)) return false;
        if (target == no_target && spec.optional) return spec.type != Target::none;
        switch (spec.type) {
        case Target::none: return target == no_target;
        case Target::player: return eligible_player_target(spec, target, actor);
        case Target::player_or_creature:
            if (detail::player_target(target)) return eligible_player_target(spec, target, actor);
            [[fallthrough]];
        case Target::creature:
            return valid_card(target) && in_zone(target, spec.zone) && is_creature(target)
                && creature_target_eligible(spec, target, actor, source);
        case Target::spell: return valid_card(target) && in_zone(target, Zone::stack) && stack_index(target)>=0 && target_types_match(spec,target) && card_target_matches(spec,target,source);
        case Target::artifact:
            return valid_card(target) && in_zone(target, spec.zone) && (permanent_types(target) & artifact_type)
                && creature_target_eligible(spec, target, actor, source);
        case Target::enchantment:
            return valid_card(target) && in_zone(target, spec.zone) && (permanent_types(target) & enchantment_type)
                && creature_target_eligible(spec, target, actor, source);
        case Target::card:
            return valid_card(target) && in_zone(target, spec.zone) && creature_target_eligible(spec, target, actor, source);
        }
        return false;
    }

    static bool eligible_player_target(cards::TargetSpec spec, Word target, Word actor) noexcept {
        if (!cards::detail::player_target(target)) return false;
        const bool own = target == first_player_target + actor;
        return (spec.relation != cards::Relation::own || own) && (spec.relation != cards::Relation::opposing || !own);
    }

    bool creature_target_eligible(cards::TargetSpec spec, Word target, Word actor, Word source) const noexcept {
        const bool own = (spec.zone == Zone::battlefield ? controller_of(target) : owner_of(target)) == actor;
        return card_target_matches(spec,target,source) && target_types_match(spec,target) && (spec.relation != cards::Relation::own || own) && (spec.relation != cards::Relation::opposing || !own)
            && (spec.zone != Zone::battlefield || own || !(keywords(target) & cards::hexproof))
            && (spec.maximum_power < 0 || power(target) <= spec.maximum_power)
            && (!spec.blocking_or_blocked || has_bit(layout.blocked, target) || has_bit(layout.blockers, target))
            && (!spec.creature_filter || matches_target_creature_filter(*spec.creature_filter, target));
    }

    bool matches_target_creature_filter(const cards::CreatureFilter& filter, Word target) const noexcept {
        return (filter.subtype == cards::Subtype::none || definition(target).has_subtype(filter.subtype))
            && (!(filter.required_keywords || filter.excluded_keywords) || filter.matches_keywords(keywords(target)))
            && (!filter.filters_power() || filter.matches_power(power(target)))
            && (!filter.filters_toughness() || filter.matches_toughness(toughness(target)));
    }

    /*!
     * @brief Visit legal targets for a rule specification from the acting player's perspective.
     */
    template<class Consumer>
    void for_each_target(cards::TargetSpec spec, Word actor, Consumer consume, Word source = no_target) const {
        using namespace cards::detail;
        using cards::Target;
        if (spec.creature_filter && (spec.type != Target::creature || spec.zone != Zone::battlefield)) return;
        if (spec.optional && spec.type != Target::none) consume(no_target);
        if (spec.type == Target::none) {
            consume(no_target);
            return;
        }
        if (spec.type == Target::spell) {
            for (Word i = 0; i < fields[stack_size]; ++i) {
                if (is_spell(i) && target_types_match(spec,stack_card(i)) && card_target_matches(spec,stack_card(i),source)) consume(stack_card(i));
            }
            return;
        }
        if (spec.type == Target::player || spec.type == Target::player_or_creature) {
            for (Word target = first_player_target; target <= first_player_target + 1; ++target) {
                if (eligible_player_target(spec, target, actor)) consume(target);
            }
            if (spec.type == Target::player) return;
        }
        for (int b = 0; b < layout.blocks; ++b) {
            Mask candidates = mask(layout.zone(spec.zone) + b);
            if (spec.type == Target::artifact) candidates &= targets_of_type(artifact_type, b, artifact_masks[b]);
            else if (spec.type == Target::enchantment) candidates &= targets_of_type(enchantment_type, b, enchantment_masks[b]);
            else if (spec.type != Target::card) candidates &= creatures_in_block(b);
            for (; candidates; candidates &= candidates - 1) {
                const Word target = b * block_bits + std::countr_zero(candidates);
                if (creature_target_eligible(spec, target, actor, source)) consume(target);
            }
        }
    }

    bool valid_discard_cost(const cards::Definition& def, PriorityAction action, Word actor) const noexcept {
        if (!def.discard_cost) return action.cost_card == no_target;
        return valid_card(action.cost_card) && action.cost_card != action.card
            && in_zone(action.cost_card, Zone::hand) && owner_of(action.cost_card) == actor;
    }

    template<class Consumer>
    void enumerate_activation_bindings(Word card, Word actor, const cards::Activation& ability, Word choice, Consumer consume) const {
        using namespace cards::detail;
        const auto cost_available = [&](Word cost) {
            return ability.mana || !has_consumable_mana
                || mana_available(actor, cards::payment_cost(ability.cost, ability.payments, cards::activation_payment(choice)),
                                  ability.tap ? card : no_target, cost);
        };
        for_each_target(ability.target, actor, [&](Word target) {
            if (!ability.requires_sacrifice()) {
                consume(PriorityAction{code(ActionKind::activate), card, target, choice});
                return;
            }
            if (ability.sacrifice_kind == cards::SacrificeKind::self) {
                if (cost_available(card)) consume(PriorityAction{code(ActionKind::activate), card, target, choice, no_target, card});
                return;
            }
            for (int group = 0; group < layout.blocks; ++group) {
                Mask choices = matching_creatures(actor, group, {ability.sacrifice_subtype});
                if (ability.sacrifice_kind == cards::SacrificeKind::other_creature && group == block(card))
                    choices &= ~bit(card);
                for (; choices; choices &= choices - 1) {
                    const Word cost = group * block_bits + std::countr_zero(choices);
                    if (cost_available(cost)) consume(PriorityAction{code(ActionKind::activate), card, target, choice, no_target, cost});
                }
            }
        }, card);
    }

    /*!
     * @brief Build available mode or target-count choices for one legal mana payment.
     */
    template<class Consumer, class Bindings>
    void enumerate_spell_modes(Word card, Word actor, const cards::Definition& def, Word payment,
                               Consumer consume, Bindings bindings) const {
        if (def.has_target_range()) {
            Word count = 0;
            for_each_target(def.target, actor, [&](Word target) { count += target != card; });
            const Word maximum = std::min({def.target_limit(payment), count, free_spell_binding_slots() + 2});
            for (Word n = def.minimum_targets; n <= maximum; ++n) {
                const auto choice = cards::cast_key(n - def.minimum_targets + 1, payment);
                consume(PriorityAction{cards::detail::code(ActionKind::cast), card, no_target, choice});
            }
            return;
        }
        if (def.modes.empty()) {
            enumerate_spell_bindings(card, actor, def, payment, consume, bindings);
            return;
        }
        for (Word mode = 1; mode <= def.mode_count(); ++mode) {
            const auto choice = cards::cast_key(mode, payment);
            if (mode_conditions(def, choice, actor)) enumerate_spell_bindings(card, actor, def, choice, consume, bindings);
        }
    }

    /*!
     * @brief Emit concrete small bindings or the opening action of a staged cast.
     */
    template<class Consumer, class Bindings>
    void enumerate_spell_bindings(Word card, Word actor, const cards::Definition& def, Word choice,
                                  Consumer consume, Bindings bindings) const {
        using namespace cards::detail;
        if (layout.extra_bindings && def.spell_binding_count(choice) > 2) {
            if (available_spell_bindings(def, choice, actor, card)) consume(PriorityAction{code(ActionKind::cast), card, no_target, choice});
            return;
        }
        const auto targets = def.spell_targets(choice);
        if constexpr (!std::is_same_v<Bindings, std::nullptr_t>) {
            // These slots are independent, publicly addressable, and have one
            // heuristic score per first target under the non-modal scoring rules.
            const auto groupable = [](cards::TargetSpec spec) {
                return spec.type != cards::Target::none && spec.type != cards::Target::spell
                    && spec.zone == Zone::battlefield;
            };
            if (def.modes.empty() && def.effect != cards::Effect::modal && !def.discard_cost
                    && !targets.distinct && groupable(targets.first) && groupable(targets.second)) {
                std::array<Word, cards_capacity + 2> first, second;
                std::size_t first_count = 0, second_count = 0;
                for_each_target(targets.first, actor, [&](Word target) { first[first_count++] = target; });
                if (!first_count) return;
                for_each_target(targets.second, actor, [&](Word target) { second[second_count++] = target; });
                if (second_count) {
                    bindings(PriorityAction{code(ActionKind::cast), card, no_target, choice},
                             std::span{first}.first(first_count), std::span{second}.first(second_count));
                }
                return;
            }
        }
        for_each_target(targets.first, actor, [&](Word target) {
            for_each_target(targets.second, actor, [&](Word second) {
                if (targets.distinct && (def.has_target_range() ? target >= second : target == second)) return;
                PriorityAction action{code(ActionKind::cast), card, target, choice, second};
                if (!def.discard_cost) {
                    consume(action);
                    return;
                }
                for (int b = 0; b < layout.blocks; ++b) {
                    for (Mask hand = mask(layout.zone(Zone::hand) + b) & owners[actor][b]; hand; hand &= hand - 1) {
                        action.cost_card = b * block_bits + std::countr_zero(hand);
                        if (action.cost_card != card) consume(action);
                    }
                }
            });
        });
    }

    void clear_bit(std::size_t slab, Word card) {
        const auto field = slab + cards::detail::block(card);
        write(field, std::bit_cast<Word>(mask(field) & ~cards::detail::bit(card)));
    }

    // Primitive storage mutation. Rule operations use move_card; setup owns its pregame library order.
    /*!
     * @brief Update native zone membership and incarnation-dependent storage.
     * Higher-level callers prepare replacements and publish the resulting rule events.
     */
    void write_zone_move(Word card, Zone source, Zone destination) {
        using namespace cards::detail;
        dynamic_type_cached = false;
        if (fields[zone_replacement_count] || fields[player_replacement_count]) {
            retire_bound_replacements(card, source);
        }
        clear_bit(layout.zone(source), card);
        if (card >= layout.roster) {
            assert(source == Zone::battlefield && destination != Zone::battlefield);
            clear_bit(token_owner_slab(owner_of(card)), card);
            write_token_meta(card, 0);
        } else {
            set_bit(layout.zone(destination), card);
        }
        write(layout.revisions + card, fields[layout.revisions + card] + 1);
        if (layout.stores_trigger_limits()) write(layout.triggered_this_turn + card, 0);
        if (source == Zone::battlefield) {
            if (fields[layer_change_count]) retire_layer_changes(card);
            if (layout.damage_sources) forget_damage(card);
            if (copied_kind(card)) set_copied_kind(card, 0);
            clear_bit(layout.tapped, card);
            clear_bit(layout.controlled_by_other, card);
            write(layout.damage + card, 0);
            write(layout.attached + card, 0);
            write(layout.controlled + card, 0);
            clear_bit(layout.attackers, card);
            clear_bit(layout.blocked, card);
            clear_bit(layout.blockers, card);
            clear_bit(layout.early_damage, card);
            if (layout.attack_group_storage) clear_bit(layout.declared_attackers, card);
            write(layout.blocking + card, 0);
            write(layout.counters + card, 0);
            write(layout.temporary + card, 0);
            if (layout.modifier_storage) write(layout.temporary_keywords + card, 0);
            if (layout.toughness_storage) write(layout.temporary_toughness + card, 0);
            if (layout.untap_storage) clear_bit(layout.skip_untap, card);
        }
        if (destination == Zone::battlefield) {
            write(layout.controlled + card, fields[turn]);
        }
    }

    void lose(Word players) {
        using namespace cards::detail;
        write(lost_players, players);
        write(closed, code(Stop::loss));
    }

    void advance_window();

    /*!
     * @brief Remove a stack slot and move its optional context and target bindings with it.
     */
    void remove_stack(Word index) {
        const Word last = fields[cards::detail::stack_size] - 1;
        for (Word i = index; i < last; ++i) {
            write(layout.stack + i, fields[layout.stack + i + 1]);
            write(layout.stack_revisions + i, fields[layout.stack_revisions + i + 1]);
            if (layout.stores_sources()) write(layout.stack_sources + i, fields[layout.stack_sources + i + 1]);
            if (has_triggers) write(layout.stack_events + i, fields[layout.stack_events + i + 1]);
            if (layout.stores_trigger_facts()) write_trigger_facts(layout.stack_facts, i, read_trigger_facts(layout.stack_facts, i + 1));
            if (layout.stores_second_targets()) write(layout.stack_second + i, fields[layout.stack_second + i + 1]);
            if (layout.stores_activation_payments()) write(layout.stack_payments + i, fields[layout.stack_payments + i + 1]);
            for (Word slot = 0; slot < layout.extra_bindings; ++slot) {
                write(layout.bindings(i) + slot, fields[layout.bindings(i + 1) + slot]);
            }
        }
        write(layout.stack + last, 0);
        write(layout.stack_revisions + last, 0);
        if (layout.stores_sources()) write(layout.stack_sources + last, 0);
        if (has_triggers) write(layout.stack_events + last, 0);
        if (layout.stores_trigger_facts()) write_trigger_facts(layout.stack_facts, last, {});
        if (layout.stores_second_targets()) write(layout.stack_second + last, 0);
        if (layout.stores_activation_payments()) write(layout.stack_payments + last, 0);
        for (Word slot = 0; slot < layout.extra_bindings; ++slot) write(layout.bindings(last) + slot, 0);
        write(cards::detail::stack_size, last);
    }

    void mark_damage(Word card, Word amount, bool deathtouch = false);
    void resolve_top();

    const cards::detail::Layout layout;

public:
    std::vector<Word> fields;

private:
    // Card slots are 8-bit, but catalog definition IDs are independent of slots.
    // Keep the roster compact without narrowing expanded catalog identities.
    static_assert(static_cast<std::uint64_t>(CardKind::count)
                  <= static_cast<std::uint64_t>(std::numeric_limits<std::uint16_t>::max()) + 1,
                  "catalog exceeds immutable roster definition ID storage");
    std::array<std::uint16_t, cards_capacity> definitions{};
    std::array<std::uint16_t, cards_capacity> damage_rows{};
    std::array<Masks, 2> owners{};
    std::array<Masks, color_count> land_masks{};
    Masks creature_masks{}, noncreature_tokens{}, aura_masks{}, artifact_masks{}, enchantment_masks{}, aura_grant_masks{};
    Masks enter_masks{}, life_trigger_masks{}, life_changed_sources{}, graveyard_leave_sources{}, attack_observers{}, activation_masks{};
    bool has_target_observers = false, has_life_changed_observers = false, has_graveyard_leave_observers = false, has_counter_observers = false, has_tap_observers = false;
    std::array<Masks, cards::detail::code(Zone::exile) + 1> zone_activations{}, zone_casts{};
    bool has_nonbattlefield_activations = false, has_alternative_cast_zones = false;
    Masks death_observers{}, upkeep_sources{}, end_sources{}, cast_sources{}, attack_group_sources{}, land_enter_sources{}, combat_start_sources{}, spell_cast_sources{};
    Masks other_death_observers{};
    Masks global_attack_observers{};
    Masks damage_observers{};
    Masks mana_creatures{};
    Masks gain_modifier_masks{}, continuous_masks{}, shared_modifiers{}, cost_reducers{};
    mutable bool dynamic_type_cached = false;
    mutable std::array<Word, cards_capacity> dynamic_types;
    bool has_activations = false, has_triggers = false, has_continuous = false;
    bool has_legendary = false;
    bool has_static_keywords = false;
    bool has_auras = false;
    bool has_stat_auras = false, has_combat_auras = false, has_untap_auras = false;
    bool has_mana_creatures = false, has_consumable_mana = false;
    bool has_shared_modifiers = false, has_reducers = false;
    bool has_shared_toughness = false, has_cross_controller_modifiers = false;
    bool has_forced_blocks = false;
    bool has_global_attack_observers = false;
    bool has_targeted_triggers = false;
    bool has_combat_damage_triggers = false;
    bool has_aura_grants = false;
    bool has_death_triggers = false, has_upkeep_triggers = false, has_end_triggers = false, has_cast_triggers = false;
    bool has_spell_cast_observers = false, has_land_enter_observers = false, has_combat_start_observers = false;
    bool global_creature_entry_observers = false;
    bool tracks_life_loss = false, tracks_turn_history = false, has_draw_observers = false;
    Masks draw_observers{};
    void record_draw(Word who);
    std::uint64_t immutable_key = 0;

public:
    std::uint64_t key = 0;
    std::vector<cards::detail::Change> changes;
};

template<class Consumer>
void PriorityPosition::enumerate_combat(Consumer consume) const {
    using namespace cards::detail;
    const Word card = fields[decision_card] - 1;
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::combat_damage) {
        for (Word amount = minimum_damage_to_current_blocker(); amount <= fields[decision_remaining]; ++amount) {
            consume(PriorityAction{code(ActionKind::assign_damage), card, amount});
        }
        return;
    }
    enumerate_declaration_card(type, card, consume);
}

template<class Consumer>
void PriorityPosition::enumerate_declaration(Consumer consume) const {
    using namespace cards::detail;
    const auto type = current_decision();
    if (!combat_declaration(type)) return;
    // Choices for one creature do not alter the other creatures' declaration menus.
    for (Word card = fields[decision_card] - 1; card != no_target; card = next_declaration_card(type, card)) {
        enumerate_declaration_card(type, card, consume);
    }
}

template<class Consumer>
void PriorityPosition::enumerate_declaration_card(Decision type, Word card, Consumer& consume) const {
    using namespace cards::detail;
    if (type == Decision::attackers) {
        consume(PriorityAction{code(ActionKind::skip_combat_card), card, no_target});
        consume(PriorityAction{code(ActionKind::attack), card, first_player_target + 1 - fields[active]});
        return;
    }
    const bool required = must_block(card);
    if (!required) consume(PriorityAction{code(ActionKind::skip_combat_card), card, no_target});
    for (Word target = next_in_mask(layout.attackers, no_target);
         target != no_target; target = next_in_mask(layout.attackers, target)) {
        if (can_block(card, target) && (!required || (keywords(target) & cards::forced_block))) {
            consume(PriorityAction{code(ActionKind::block), card, target});
        }
    }
}

template<class Consumer>
void PriorityPosition::enumerate_discard(Consumer consume) const {
    using namespace cards::detail;
    const Word start = fields[decision_card];
    std::array<Mask, block_count> hand{};
    Word available = 0;
    const Word who = actor();
    const bool sacrifice = fields[decision] == code(Decision::choose_move) && !fields[program_counter];
    const auto kind = sacrifice ? ActionKind::sacrifice : ActionKind::discard;
    for (int b = block(start); b < layout.blocks; ++b) {
        hand[b] = move_choices(who, sacrifice, b);
        if (b == block(start)) hand[b] &= (~Mask{0}) << (start % block_bits);
        available += std::popcount(hand[b]);
    }
    const Word remaining = fields[decision_remaining];
    for (int b = block(start); b < layout.blocks && available >= remaining; ++b) {
        for (Mask cards = hand[b]; cards && available >= remaining; cards &= cards - 1, --available) {
            consume(PriorityAction{code(kind), b * block_bits + std::countr_zero(cards), no_target});
        }
    }
}

template<class Consumer>
void PriorityPosition::enumerate_setup(Consumer consume) const {
    using namespace cards::detail;
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::starter) {
        consume(PriorityAction{code(ActionKind::choose_starter), 0, first_player_target});
        consume(PriorityAction{code(ActionKind::choose_starter), 0, first_player_target + 1});
    } else if (type == Decision::mulligan) {
        consume(PriorityAction{code(ActionKind::keep), 0, no_target});
        consume(PriorityAction{code(ActionKind::mulligan), 0, no_target});
    } else {
        const Word who = fields[setup_actor];
        for (int b = 0; b < layout.blocks; ++b) {
            for (Mask hand = mask(layout.zone(Zone::hand) + b) & owners[who][b]; hand; hand &= hand - 1) {
                const Word card = b * block_bits + std::countr_zero(hand);
                if (!drafted_bottom(who, card)) consume(PriorityAction{code(ActionKind::put_on_bottom), card, no_target});
            }
        }
    }
}
