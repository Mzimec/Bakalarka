/*!
 * @file priority.hpp
 * @brief Stable native interface for the rules engine, search and match runner.
 * Exported layouts are mirrored by foreign callers. Mutable simulation storage
 * is private to PriorityPosition.
 *
 * The same records describe live decisions, portable position images and the inputs to search.
 * External callers can use opaque handles while the engine owns its internal storage and undo journal.
 */
#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>

#if defined(_WIN32) && defined(CARDS_BUILD_DLL)
#define CARDS_API __declspec(dllexport)
#elif defined(_WIN32)
#define CARDS_API __declspec(dllimport)
#else
#define CARDS_API
#endif

// Flat binary interface. The wire image is separate from the compact runtime.
constexpr std::int32_t cards_capacity = 256;
constexpr std::int32_t first_player_target = cards_capacity;
// A trigger whose player explicitly chose no target is distinct from an
// unbound trigger awaiting its choice. This value occurs only in StackRow.
constexpr std::int32_t skipped_trigger_target = first_player_target + 2;
constexpr std::int32_t no_target = -1;
enum class Color : std::int32_t { white, blue, black, red, green, count };
constexpr auto color_count = static_cast<std::int32_t>(Color::count);
/*!
 * @brief Definition IDs shared by the rules catalog, deck loader and model encoders.
 * Zero is reserved for an empty card slot.
 */
enum class CardKind : std::int32_t {
    mountain = 1, island, shock, counterspell, plains, swamp, forest, serra_angel, pacifism, sworn_guardian,
    nest_robber, sentinel_spider, fencing_ace, typhoid_rats, spiritual_guardian,
    hallowed_priest, impassioned_orator, angel_of_vitality, jungle_delver, molten_ravager, opt,
    wildwood_patrol, volcanic_dragon, gigantosaurus, rumbling_baloth,
    unsummon, murder, cruel_cut, stony_strength, inescapable_blaze, cloudkin_seer, vampire_opportunist,
    goblin_gang_leader, goblin_gathering, tin_street_cadet, confront_the_assault, goblin_token, spirit_token,
    leonin_warleader, cat_token, burn_bright, winged_words, overflowing_insight, sanitarium_skeleton,
    siege_dragon, wall_of_runes, raid_bombardment, ogre_battledriver, moorland_inquisitor,
    goblin_tunneler, frilled_sea_serpent, tactical_advantage, glint, unlikely_aid, compound_fracture,
    storm_strike, angelic_reward, epic_proportions, waterknot,
    charmed_stray, baloth_packhunter, goring_ceratops, bond_of_discipline, supreme_verdict,
    woodland_mystic, ilysian_caryatid, nightmare, windstorm_drake, warden_of_evos_isle,
    waterkin_shaman, rampaging_brontodon, sleep, prized_unicorn,
    immortal_phoenix, malakir_cullblade, colossal_majesty, inspiring_commander,
    soulblade_djinn, savage_gorger, angelic_guardian, octoprophet, rabid_bite, mardu_outrider,
    windreader_sphinx, world_shaper, skeleton_archer, soulhunter_rakshasa, riddlemaster_sphinx, affectionate_indrik,
    bad_deal, demon_of_loathing, goblin_trashmaster, eternal_thirst, sengir_vampire,
#define CARDS_SHARED_CARD(id) id,
#include "../generated/rule_card_order.inc"
#undef CARDS_SHARED_CARD
    count
};
enum class Zone : std::int32_t { absent, library, hand, battlefield, stack, graveyard, exile };
enum class ActionKind : std::int32_t {
    pass, cast, play_land, skip_combat_card, attack, block, assign_damage, discard,
    choose_starter, keep, mulligan, put_on_bottom, tap_mana, concede, activate, order_trigger, scry_keep, scry_bottom,
    scry_order, accept_effect, decline_effect, target_trigger, sacrifice, choose_replacement, order_zone_move,
    accept_replacement, decline_replacement, order_player_damage, order_damage_packet, bind_spell_target, choose_entry_copy, choose_entry_attachment, surveil_keep, surveil_graveyard, surveil_order, choose_legend, search_select, search_finish, search_decline
};
enum class Phase : std::int32_t {
    isolated = 0, upkeep = 2, draw = 3, precombat_main = 4, begin_combat = 5, declare_attackers = 6,
    declare_blockers = 8, first_combat_damage = 10, combat_damage = 11, end_combat = 12,
    postcombat_main = 13, end_step = 14, cleanup = 15, pregame = 16
};
enum class Stop : std::int32_t { running, window_closed, loss };
enum class StackKind : std::int32_t { spell, triggered, activated };
/*!
 * @brief Kinds of decision the engine can suspend on.
 * A decision can represent one step of a larger declaration or choice.
 */
enum class Decision : std::int32_t {
    priority, attackers, blockers, combat_damage, discard, starter, mulligan, bottom, trigger_order, scry, optional_effect,
    trigger_target, choose_move, replacement, replacement_order, replacement_acceptance, damage_order, spell_target, entry_copy, entry_attachment, surveil, legend_keep, library_search
};
enum CombatFlag : std::int32_t { attacking = 1, blocked = 2, declared_attacker = 4 };
enum MenuFlag : std::int32_t { offer_mana = 1, offer_concede = 2, open_decklists = 4 };

/*!
 * @brief Snapshot of one physical card or reusable token slot.
 * The revision distinguishes different zone incarnations of the same slot.
 *
 * Stores mutable values for a card slot in a position image. Catalog and copy IDs
 * describe its characteristics, while the revision distinguishes incarnations.
 */
struct CardRow {
    // A vacated token slot below card_count has only its revision set.
    std::int32_t kind, owner, zone, tapped, revision, damage, attached_to;
    std::int32_t next_in_library;
    std::int32_t controlled_since, combat_flags, blocking_card, assigned_damage;
    std::int32_t discard_selected;
    std::int32_t plus_counters, temporary_power, temporary_keywords, early_damage, temporary_toughness, skip_untap;
    std::int32_t control_changed; // With two players, one bit switches control to the non-owner.
    std::int32_t copied_kind; // Zero uses the physical card's definition.
    std::int32_t triggered_this_turn; // Bit per printed once-per-turn trigger of this incarnation.
};

// Definition ID plus the evaluated and incarnation-local characteristics of the old source.
/*!
 * @brief Preserves source characteristics for use when the corresponding trigger resolves.
 */
struct TriggerFacts {
    std::int32_t kind = 0, power = 0, toughness = 0, keywords = 0, counters = 0, damage = 0, tapped = 0, types = 0;
    // Nonzero for semantic source snapshots (controller + 1).
    std::int32_t controller = 0;
    auto operator<=>(const TriggerFacts&) const = default;
};

inline constexpr std::int32_t spell_binding_capacity = cards_capacity + 2;

/*!
 * @brief Snapshot of one spell or ability waiting on the stack.
 * Target and source revisions allow later resolution to identify stale references.
 */
struct StackRow {
    std::int32_t card, target, target_revision, kind;
    std::int32_t ability, event_subject, event_revision; // Spell uses a mode/payment key. Activation uses an ability/payment key.
    std::int32_t source_revision;
    std::int32_t second_target, second_revision;
    std::int32_t controller_override; // Zero uses the source's owner, otherwise player ID plus one.
    TriggerFacts source_facts{};
};

/*!
 * @brief Captured trigger awaiting admission to the stack.
 * The event binding and source facts survive the original event.
 */
struct TriggerRow {
    std::int32_t card, ability, event_subject, source_revision, event_revision;
    std::int32_t controller_override;
    TriggerFacts source_facts{};
    std::int32_t deferred = 0; // Trigger captured while placing the preceding trigger batch.
    auto operator<=>(const TriggerRow&) const = default;
};

constexpr std::int32_t zone_replacement_capacity = 8;
// Intrinsic self-entry provider, not a slot in the installed replacement table.
constexpr std::int32_t intrinsic_entry_replacement = zone_replacement_capacity;
constexpr std::int32_t replacement_provider_controller = -2;

/*!
 * @brief Binds a rule to the incarnation and zones where its provider remains active.
 */
struct ReplacementSource {
    // Zero means global. Set bit Zone in active_zones for a bound provider.
    std::int32_t slot = 0, revision = 0;
    std::uint32_t active_zones = 0;
    bool operator==(const ReplacementSource&) const = default;
};

enum class ZoneMoveTransform : std::int32_t { redirect, tap_on_entry, add_entry_counters, change_entry_controller, copy_entry };

enum class EventField : std::int32_t {
    amount, actor, source_zone, destination, entry_types, entry_counters, entry_tapped,
    damage_origin, damage_controller, actor_life, opposing_life, turn, phase, target_is_player,
    source_is_token, source_definition, target_damage, target_counters, target_power, target_toughness,
    entry_has_attachment, actor_hand_size
};

enum class EventOp : std::int32_t {
    end, equal, at_least, at_most, includes, logical_not, logical_and, logical_or,
    redirect, tap_entry, add_counters, set_controller, prevent, multiply, skip_draw, draw_to,
    set_amount, add_amount, set_entry_counters, untap_entry, cancel_move, copy_into, attach_entry,
    begin_effects, when, emit_draw, emit_life_change
};

struct EventInstruction {
    EventOp op{};
    std::int32_t input = 0, value = 0;
    bool operator==(const EventInstruction&) const = default;
};

inline constexpr std::int32_t event_code_capacity = 512;

// Rules reference instructions owned by the position. An empty range uses the built-in transform.
/*!
 * @brief References slices of replacement bytecode in the position's instruction table.
 */
struct EventProgram {
    std::int32_t offset = 0, size = 0;
    bool operator==(const EventProgram&) const = default;
};

enum class EntryTap : std::int32_t { any, untapped, tapped };

/*!
 * @brief Tests proposed battlefield characteristics before an entry replacement is applied.
 */
struct EntryCondition {
    // An empty condition accepts every entry. Bounds read the pending entry counters.
    std::int32_t required_types = 0, excluded_types = 0;
    std::int32_t minimum_counters = 0;
    std::int32_t maximum_counters_plus_one = 0; // Zero is unbounded, one permits only zero counters.
    EntryTap tap{};
    std::int32_t self_only = 0;
    bool operator==(const EntryCondition&) const = default;
};

// A replacement for a zone change. Source zone 0 defaults to battlefield, -1 includes new tokens.
// Controller -1 matches either player. -2 follows the provider's controller.
struct ZoneReplacement {
    Zone requested{}, destination{};
    std::int32_t controller = 0, uses = 0, priority = 0, optional = 0;
    ReplacementSource provider{};
    std::int32_t source_zone = 0;
    ZoneMoveTransform transform{};
    // For copy_entry, zero asks the affected player and a positive value names slot + 1.
    std::int32_t amount = 0;
    EntryCondition entry_condition{};
    EventProgram program{};
    bool operator==(const ZoneReplacement&) const = default;
};

enum class PlayerEvent : std::int32_t { none, damage, draw };
enum class PlayerEventTransform : std::int32_t { prevent_damage = 1, multiply_damage, exile_draw, skip_draw };
enum class DamageOrigin : std::int32_t { any, combat, noncombat };
enum class DamageController : std::int32_t { any, affected, opposing };
enum class DamageTargets : std::int32_t { bound, creatures, players_and_creatures };

struct DamageCondition {
    // Bounds apply to the current amount after earlier replacements. Zero means unbounded.
    std::int32_t minimum = 0, maximum = 0;
    DamageOrigin origin{};
    DamageController controller{};
    bool operator==(const DamageCondition&) const = default;
};

constexpr std::int32_t player_replacement_capacity = 8;

// All slots contain plain values so the undo log can restore each change.
// Player -1 matches either player. -2 follows the provider's controller.
// Uses and budget -1 are unlimited.
// expires_turn 0 gives an indefinite rule. Other values name its cleanup.
struct PlayerEventReplacement {
    PlayerEventTransform transform{};
    std::int32_t player = 0, amount = 0, uses = 0, budget = 0, priority = 0, optional = 0, expires_turn = 0;
    // Zero selects player events. Otherwise damage is bound to a creature slot + 1
    // and its zone revision. 'player' can further constrain the affected controller.
    std::int32_t creature = 0, creature_revision = 0;
    ReplacementSource provider{};
    DamageCondition condition{};
    DamageTargets damage_targets{};
    EventProgram program{};
    bool operator==(const PlayerEventReplacement&) const = default;
};

constexpr std::int32_t replacement_choice_capacity = 4096;

// The board remains at the start of the interrupted operation. Choices are
// replayed in order; each packed byte is a rule index, card slot or acceptance.
/*!
 * @brief Resume data for an event interrupted by a player choice.
 * The copyable frame holds the original action and the selected prefix, so
 * the runtime can roll back and replay the pending operation.
 *
 * Stores the pending question and answers needed to resume a suspended action by replay.
 */
struct ReplacementFrame {
    std::int32_t decision, actor, card, requested_zone, origin, choice_count, selected_rule;
    PlayerEvent player_event;
    std::int32_t event_amount;
    std::int32_t damage_target; // Slot or player target + 1. Zero for other events.
    std::int32_t other_damage_source; // Second fighter's slot + 1 for its batch.
    std::int32_t action[6], entry[5];
    std::uint32_t options[cards_capacity / 32];
    std::uint32_t choices[replacement_choice_capacity / 4];
};

enum class CharacteristicLayer : std::int32_t { keyword, set_pt, add_pt, multiply_pt, switch_pt, control, suppress_abilities, type };
enum PermanentType : std::int32_t { creature_type = 1, land_type = 2, artifact_type = 4, enchantment_type = 8 };
inline constexpr std::int32_t permanent_type_mask = creature_type | land_type | artifact_type | enchantment_type;

/*!
 * @brief Encodes one change to an evaluated characteristic, with tags for explicit ordering dependencies.
 */
struct LayerChange {
    CharacteristicLayer layer{};
    std::int32_t power = 0, toughness = 0, grant = 0, remove = 0;
    std::uint32_t tag = 0, dependencies = 0;
    auto operator<=>(const LayerChange&) const = default;
};
/*!
 * @brief Continuous change bound to an incarnation or a dynamic selector.
 * The dependency group scopes ordering relationships to one application.
 *
 * Connects one layer instruction to its runtime target or selector and lifetime.
 */
struct BoundLayerChange {
    std::int32_t target = 0; // Battlefield incarnation, ID plus one.
    std::int32_t revision = 0, until_cleanup = 0;
    LayerChange change{};
    // Base controller + 1 for control changes. Zero for other layers.
    std::int32_t base_controller = 0;
    std::int32_t dependency_group = 0;
    // A zero target denotes all battlefield permanents selected by these type flags.
    std::int32_t required_types = 0, excluded_types = 0, selector_controller = 0;
    auto operator<=>(const BoundLayerChange&) const = default;
};
inline constexpr std::int32_t layer_change_capacity = 16;

/*!
 * @brief Portable snapshot of a game and any pending decision.
 * This is a fixed-width ABI record for import and export. The live simulator
 * packs only the storage needed by its deck and active features.
 *
 * Carries rules state at a decision boundary for import and export. The engine converts
 * these public records to its own flat layout when loading the image.
 */
// End-step commands over exact object incarnations. A single record is one
// delayed trigger, regardless of the number of members. State 1 waits for
// the next end step, state 2 has been captured by the normal trigger queue.
enum class DelayedAction : std::int32_t { none, sacrifice, exile };
inline constexpr std::int32_t delayed_batch_capacity = 64;
inline constexpr std::int32_t delayed_member_capacity = 8;
struct DelayedBatchRow {
    std::int32_t state, controller, source, source_revision, source_kind;
    DelayedAction action;
    std::int32_t count;
    std::int32_t members[delayed_member_capacity]; // Packed slot + revision
};
// Public turn history, independent of the legacy life-loss flag layout.
struct TurnHistory {
    std::int32_t life_lost[2], life_gained[2];
    std::int32_t attack_groups[2], spells_cast[2], cards_drawn[2];
    std::int32_t creatures_died;
};

// Owns no pointers. A choice is a committed VM boundary; ordinary native
// replacement replay still journals each action independently.
inline constexpr int semantic_local_capacity = 32;
struct SemanticContinuation {
    std::int32_t definition, role, ability, pc, actor, source_revision, target, target_revision, amount, chooser;
    std::int32_t locals[semantic_local_capacity];
    std::int32_t subject, subject_revision;
    TriggerFacts source_facts;
    std::int32_t second_target, second_revision, payment;
};
struct PositionImage {
    std::int32_t life[2], mana[color_count][2];
    std::int32_t active, priority, passes, closed, card_count, stack_size; // card_count includes vacated token slots.
    std::int32_t main_phase, lands_played[2];
    std::int32_t phase, turn, skip_first_draw, lost_players;
    // Card ID at top, or -1. Isolated windows leave library order unspecified.
    std::int32_t library_top[2];
    // During a compound decision, decision_card and damage_source are IDs plus one.
    std::int32_t decision, decision_card, damage_source, decision_remaining, had_attackers;
    std::int32_t opening_hand_size, setup_actor, setup_pending, setup_redraw, mulligans[2];
    std::int32_t random_seed, random_cursor;
    std::int32_t menu_flags;
    std::int32_t trigger_player;
    // Resolving source ID plus one. A zero program counter means an ability ends after the choice.
    std::int32_t resolving_card, program_counter, resolving_target;
    std::int32_t pending_size;
    std::int32_t cast_resume_player;
    TurnHistory history;
    std::int32_t resolving_source_revision, resolving_target_revision;
    std::int32_t failed_draw_players;
    std::int32_t resolving_controller_override;
    std::int32_t zone_replacement_count;
    ZoneReplacement zone_replacements[zone_replacement_capacity];
    std::int32_t player_replacement_count;
    PlayerEventReplacement player_replacements[player_replacement_capacity];
    ReplacementFrame replacement;
    TriggerFacts resolving_facts;
    SemanticContinuation semantic;
    std::int32_t layer_change_count, type_layer_count, dynamic_type_count;
    BoundLayerChange layer_changes[layer_change_capacity];
    std::int32_t copy_entries; // Reserve storage for optional definition overrides.
    std::int32_t draft_spell, draft_mode, draft_count;
    std::int32_t event_programs, event_code_count;
    CardRow cards[cards_capacity];
    StackRow stack[cards_capacity];
    TriggerRow pending[cards_capacity];
    // Packed target and revision. Additional bindings are concatenated in stack order.
    std::int32_t extra_bindings[cards_capacity];
    // Two opening_hand_size segments, with zero for an empty slot and ID + 1 otherwise.
    std::int32_t bottom_draft[cards_capacity];
    // For each damage-observing source, a bitset of damaged battlefield incarnations.
    std::uint32_t damage_history[cards_capacity][cards_capacity / 32];
    EventInstruction event_code[event_code_capacity];
    std::int32_t draft_bindings[spell_binding_capacity];
    DelayedBatchRow delayed_batches[delayed_batch_capacity];
};

/*!
 * @brief Initial deck definitions, rules options and deterministic setup inputs.
 *
 * Supplies the card definition IDs, opening-game settings and seed for a new position.
 */
struct GameConfig {
    std::uint32_t seed;
    // Set to -1 to draw a chooser who decides who starts.
    std::int32_t starting_player;
    std::int32_t starting_life, opening_hand_size, minimum_deck_size, maximum_copies;
    // Consecutive definition IDs for player 0 then player 1. A copy limit of 0 is unlimited.
    std::int32_t deck_size[2], definitions[cards_capacity];
    std::int32_t menu_flags;
    std::int32_t copy_entries = 0;
    std::int32_t event_programs = 0;
};

/*! @brief Card fields supported by the external duel snapshot adapter. */
struct ProjectedDuelCard {
    std::int32_t definition, owner, zone, tapped, summoning_sick, attacking;
};

/*! @brief A projection at the start of a priority or declaration decision. */
struct ProjectedDuel {
    std::int32_t life[2], mana[color_count][2], phase, turn, active, decision, lands_played;
    std::uint32_t seed;
};

/*!
 * @brief Proposed characteristics and attachment for an incoming permanent.
 * Entry replacements may modify these instructions before the move commits.
 */
struct BattlefieldEntry {
    std::int32_t controller = no_target; // The default controller is the owner.
    std::int32_t tapped = 0;
    std::int32_t plus_counters = 0;
    std::int32_t copied_kind = 0;
    std::int32_t attached_to = no_target;
};

/*!
 * @brief Compact action descriptor interpreted according to its kind.
 * Card slots and player targets share one ID space. Spell-target and cost
 * bindings have separate fields where a decision needs both.
 *
 * Interprets the same compact operand fields according to the action kind and current decision.
 */
struct PriorityAction {
    std::int32_t kind, card, target, ability = 0; // Cast uses a mode/payment key. Activation uses an ability/payment key.
    std::int32_t second_target = no_target, cost_card = no_target;
    bool operator==(const PriorityAction&) const = default;
};

/*!
 * @brief Selected action and counters for one native search invocation.
 */
struct PrioritySearchResult {
    PriorityAction choice;
    std::int32_t trajectories, nodes, advances, max_undo;
};

/*!
 * @brief Constraints established by the actual game for later hidden-world sampling.
 * Public hand membership survives until a card leaves the hand. Library
 * prefix and suffix lengths belong to the corresponding player.
 *
 * The sampler and model encoders interpret this evidence for their current viewer.
 */
struct SearchKnowledge {
    // Only a library's owner may use their own private observations.
    std::int32_t library_top[2], library_bottom[2];
    // Cards visibly moved to a hand and still there, indexed by physical slot.
    std::uint32_t public_hand[cards_capacity / 32];
};

inline constexpr std::size_t public_history_width = 16;
struct PublicHistorySummary {
    std::int32_t player[2][public_history_width]{};
};

struct PooledModel;
struct SearchHistory;
enum class SearchSelection : std::int32_t { uct, uniform_puct, heuristic_puct, neural_puct };
enum SearchHistoryOption : std::uint32_t { use_partial_history = 1, condition_history_draws = 2 };
constexpr std::uint32_t default_history_options = use_partial_history | condition_history_draws;

/*!
 * @brief Budget and evidence supplied for one sampled search.
 * @var iterations Total trajectory budget across all sampled worlds.
 * @var depth Nominal horizon in search decisions.
 * @var settlement_steps Extra allowance to finish contested rule sequences.
 * @var history Optional borrowed replay history for this search.
 *
 * Controls the number of sampled positions, the search budget and selection policy.
 * An optional live history can be used to check sampled worlds against prior observations.
 */
struct SampledSearchConfig {
    std::uint32_t seed;
    std::int32_t worlds, iterations, depth;
    SearchKnowledge knowledge;
    SearchSelection selection = SearchSelection::uct;
    std::int32_t settlement_steps = 8;
    const PooledModel* model = nullptr;
    const SearchHistory* history = nullptr;
    std::uint32_t history_options = default_history_options;
};

struct SampledSearchResult {
    PrioritySearchResult search;
    std::int32_t worlds, root_actions, covered_actions;
    double mean_value;
    std::int32_t neural_priors, heuristic_priors, neural_values, heuristic_values;
    std::int32_t history_attempts, history_advances, history_worlds;
    std::int32_t history_candidates, history_draws;
};

// Experimental settings for bounded neural search. A zero width uses ranked combat.
struct CandidateSearchOptions {
    std::int32_t root_random_width = 0, internal_random_width = 0;
    std::int32_t cache_menus = 0;
};

// Evaluation-only configuration and ungrouped canonical root diagnostics.
// visit_offset == 0: fixed q_scale; otherwise q_scale*(1+max_visits/visit_offset).
struct RootCalibrationOptions {
    std::int32_t top_k = 16, world_aware = 0;
    double q_scale = 2.0, noise_scale = 1.0, visit_offset = 0.0;
};
// P38d: aggregate exposure over successful sampled-search roots. Counts are
// world slots, not unique hidden states. Gumbel decision exposure is measured
// at elimination (or at final selection), before leftover winner visits.
struct NativeRootWorldWork {
    std::int64_t searches, requested_worlds, admitted_worlds, visited_worlds;
    std::int64_t partial_pool_searches, unused_pool_searches;
    std::int64_t min_load_sum, max_load_sum;
    std::int64_t gumbel_searches, gumbel_menu_arms, gumbel_decision_arms;
    std::int64_t gumbel_decision_worlds, gumbel_decision_slots, gumbel_full_arms;
    std::int64_t gumbel_selected_worlds, gumbel_selected_slots, gumbel_selected_full;
};
struct NativeWorldAllocationWork {
    NativeRootWorldWork opening[2], postgame[2];
};
struct RootCalibrationRow {
    std::int32_t key[8], policy_key[8];
    std::int32_t visits, selected, decision_visits, decision_worlds;
    std::uint64_t plan_fingerprint, world_fingerprint;
    double prior, mean_value, log_prior, gumbel_noise, decision_q, decision_scale, decision_score;
};

struct SearchStageWork {
    std::uint64_t calls, wall_ns;
};

struct CandidateSearchWork {
    SearchStageWork atomic, combat, ranking, requests, mana, filtering, policy, value, apply, rollback, sampling, tree;
    std::uint64_t state_encoding_ns, action_encoding_ns, forward_ns, encoded_actions;
    std::uint64_t proposals, scored_proposals, random_attempts, combat_plans, request_plans, mana_plans;
    std::uint64_t discarded_candidates;
    std::uint64_t node_visits, internal_menus, repeated_internal_menus;
    std::uint64_t cache_hits, cache_misses, cached_priors, cache_entries, cache_payload_bytes;
    std::uint64_t trajectory_fingerprint;
    struct MenuWork { std::uint64_t menus, candidates; };
    MenuWork by_request[20], by_depth[192];
};

// P38e: width histogram of concrete menu occurrences, not unique tree edges.
// Buckets: 0-1, 2-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129+.
struct NativeMenuWidthWork {
    std::uint64_t root_atomic_width;
    CandidateSearchWork::MenuWork internal_atomic[8], internal_generated[8], internal_visits[8];
};

// P38f: counts of actual proposal logits (all combat groups, not only
// the current atomic request). Mandatory combat/priority choices may
// raise the effective width above the requested budget.
struct NativePrefilterWork {
    std::uint64_t root_before, root_after, root_required;
    std::uint64_t menus, before, after, required, binding_menus, overflow_menus;
    std::uint64_t combat_menus, combat_before, combat_after, combat_overflow_menus;
    std::uint64_t policy_calls, policy_rows;
};

struct ForwardComponentWork {
    std::uint64_t calls, rows, wall_ns, thread_cpu_ns;
};

enum NeuralForwardOption : int {
    neural_repeat_board = 1,
    neural_relation_endpoints = 2,
    neural_argument_endpoints = 4,
    neural_argument_semantics = 8,
    neural_sparse_arguments = 16,
    neural_detailed_profile = 32,
    neural_cache_argument_subtrees = 64,
    neural_default_forward = neural_relation_endpoints | neural_argument_endpoints | neural_argument_semantics
        | neural_sparse_arguments,
};

struct NeuralForwardWork {
    ForwardComponentWork semantic, entity, entity_pool, relation, requirement, relation_pool;
    ForwardComponentWork global_state, argument, argument_tree, action, policy, value;
    std::uint64_t batches, state_batches, reused_state_batches, workspace_allocations, workspace_bytes;
    std::uint64_t relation_endpoint_projections, relation_endpoint_reuses;
    std::uint64_t argument_endpoint_projections, argument_endpoint_reuses, argument_semantic_reuses;
    std::uint64_t argument_feature_cells, argument_nonzeros;
    ForwardComponentWork requirement_features, requirement_endpoints, requirement_activation, argument_tree_matrix;
    ForwardComponentWork requirement_float_activation, sampled_timer_overhead, argument_subtree_lookup;
    std::uint64_t requirement_nonzeros, requirement_activation_lanes, argument_tree_products;
    std::uint64_t requirement_feature_rows, unique_requirement_features;
    std::uint64_t argument_subtrees, unique_argument_subtrees, duplicate_subtrees_in_chunk;
    std::uint64_t activation_ranges[5]; // Absolute input below 0.25, 1, 2, 4, or higher.
    double float_activation_abs_error, float_activation_max_error;
    std::uint64_t graph_visible_cards, graph_abilities, graph_links, graph_inactive_links, graph_entity_pairs;
    std::uint64_t graph_unique_assessments, graph_unsatisfied_rows, graph_inactive_rows;
    std::uint64_t requirement_rows_by_mechanic[32];
    std::uint64_t subtree_cache_hits, subtree_cache_bytes, subtree_cached_embeddings;
};

struct NeuralSearchWork {
    CandidateSearchWork search;
    NeuralForwardWork forward;
    std::uint64_t leaf_predictions, unique_leaf_inputs, policy_leaf_overlap, leaf_calls_with_prior_value;
    std::uint64_t trajectory_paths_fingerprint, root_visits_fingerprint;
    struct SubtreeWork { std::uint64_t nodes, unique, within_chunk_duplicates; };
    SubtreeWork subtrees_by_request[20], subtrees_by_turn[3];
};

// Original diagnostics layout, retained for consumers of the earlier C entry point.
struct NeuralSearchWorkV1 {
    CandidateSearchWork search;
    struct {
        ForwardComponentWork semantic, entity, entity_pool, relation, requirement, relation_pool;
        ForwardComponentWork global_state, argument, argument_tree, action, policy, value;
        std::uint64_t batches, state_batches, reused_state_batches, workspace_allocations, workspace_bytes;
        std::uint64_t relation_endpoint_projections, relation_endpoint_reuses;
        std::uint64_t argument_endpoint_projections, argument_endpoint_reuses, argument_semantic_reuses;
        std::uint64_t argument_feature_cells, argument_nonzeros;
    } forward;
    std::uint64_t leaf_predictions, unique_leaf_inputs, policy_leaf_overlap, leaf_calls_with_prior_value;
    std::uint64_t trajectory_paths_fingerprint, root_visits_fingerprint;
};

/*!
 * @brief Sampled result with statistics for nodes shared across worlds.
 */
struct InformationSearchResult {
    SampledSearchResult summary;
    std::int32_t shared_nodes, shared_non_root_nodes, opponent_nodes;
};

/*!
 * @brief Pairs an action with its prior at the current decision.
 */
struct ActionPrior {
    PriorityAction action;
    double probability;
};

/*!
 * @brief Reports visits and the estimated value of one action at the search root.
 */
struct RootActionStatistics {
    PriorityAction action;
    std::int32_t visits;
    double mean_value; // Meaningful when visits > 0.
};

enum class GreedyTraceStage : std::int32_t { tree, early_start, leaf_start, playout_step, playout_end, backup };
struct GreedyTraceEvent {
    GreedyTraceStage stage;
    std::int32_t trajectory, world, step;
    PriorityAction action;
    double value;
};

enum class SearchBackend : std::int32_t {
    ismcts, pimc, perfect_information, modular, ismcts_flat, ismcts_widening, ismcts_flat_widening,
    ismcts_target_symmetry, ismcts_widening_target_symmetry,
    ismcts_delay_tiebreak, ismcts_delay_prior, ismcts_scheduled,
    ismcts_current_belief, ismcts_oracle_hand, ismcts_shuffled_worlds, ismcts_root_value,
    ismcts_neural_prior, // Neural policy with the standard material evaluator.
    ismcts_greedy_playout, ismcts_neural_playout,
    ismcts_final_material, ismcts_final_greedy_8, ismcts_final_greedy_32,
    ismcts_terminal_greedy, ismcts_terminal_softmax, ismcts_terminal_softmax_twice,
    ismcts_final_softmax_8_twice, ismcts_final_softmax_32_twice, ismcts_terminal_uniform,
    ismcts_uct_c04, ismcts_uct_robust, ismcts_uct_c04_robust, ismcts_uct_reuse, ismcts_uct_terminal,
    ismcts_uct_reuse_stats, ismcts_uct_fresh, ismcts_uct_tuned, ismcts_uct_fpu, ismcts_uct_mast,
    ismcts_uct_adaptive, ismcts_uct_staged, ismcts_uct_paired, ismcts_uct_legal,
    ismcts_uct_anchor_pool, ismcts_uct_anchor_reuse, ismcts_uct_staged_amaf, ismcts_uct_mast_frozen,
    ismcts_uct_solved, ismcts_uct_staged_amaf_legal, ismcts_uct_ranked_combat, ismcts_uct_ranked_combat_80,
    ismcts_uct_ranked_requests, ismcts_uct_mana_requests, ismcts_uct_uniform_mana,
    ismcts_uct_terminal_greedy, ismcts_final_neural_value, ismcts_final_neural_bounded,
    neural_policy, // Match-only agent that scores the current atomic menu without search.
    ismcts_bounded_prior, ismcts_bounded_value
};

// Two slots in a wide 64-action menu are reserved for anchors.
inline constexpr int default_ranked_random_candidates = 14;
inline constexpr int max_ranked_random_candidates = 62;

struct RolloutStatistics {
    std::int64_t runs, steps, terminal, capped, deck_outs;
};

/*! @brief Offline statistics over admitted worlds. Actual-hand comparisons never affect search. */
struct BeliefDiagnostics {
    std::int32_t distinct_hands, actual_hand_matches, tracked_card_worlds, actual_hand_has_tracked_card;
    std::int32_t distinct_library_orders;
};

/*! @brief Offline evaluation of each of two forced root actions in the same worlds. */
struct PairedRootArm {
    std::int32_t visits, wins, losses, draws;
    double value_sum;
};
struct PairedRootWorld {
    std::int32_t opponent_has_tracked_card;
    PairedRootArm arms[2];
};
struct PairedRootResult {
    std::int32_t worlds;
    PairedRootWorld samples[64];
};
enum class MatchStatus : std::int32_t { win, draw, turn_limit, decision_limit, aborted, unsupported, error };

/*!
 * @brief Selects a backend and supplies the budget and model for one seat.
 */
struct MatchAgent {
    SearchBackend backend;
    SearchSelection selection;
    std::int32_t worlds, iterations, depth, settlement_steps;
    const PooledModel* model = nullptr;
};

/*!
 * @brief Summarizes termination and the work performed by each seat.
 */
struct NativeMatchReport {
    MatchStatus status;
    std::int32_t turn, lost_players, decisions[2];
    std::int32_t searches[2];
    std::int64_t trajectories[2], advances[2];
};

/*!
 * @brief One completed decision reported by the match runner.
 * The event and root-statistics buffer are valid only during the callback.
 *
 * Carries data for one decision to the observer, with optional root search statistics.
 */
struct NativeDecisionEvent {
    std::int32_t turn, phase, decision, actor, options;
    PriorityAction action;
    std::int64_t elapsed_ns;
    std::int32_t trajectories, advances, nodes, covered_actions, root_actions;
    const RootActionStatistics* root_statistics; // Borrowed until the observer returns.
    std::size_t root_statistics_count;
    std::int32_t neural_priors, heuristic_priors, neural_values, heuristic_values;
    std::int32_t history_attempts, history_advances, history_worlds;
    std::int32_t history_candidates, history_draws;
};

// Only collection modes 11/12 pass this extended payload to their history
// observer. The existing event remains its first member; old ABIs are unchanged.
// The probability buffer follows root_statistics order and lifetime.
struct NativeCompletedQEvent {
    NativeDecisionEvent event;
    const double* policy;
};

using NativeDecisionObserver = int (*)(void*, const NativeDecisionEvent*);
struct NativeLeafScoreSample {
    std::int32_t turn, phase, decision, viewer;
    double material, neural;
};
using NativeLeafScoreObserver = void (*)(void*, const NativeLeafScoreSample*);

enum class LeafInferenceStatus : std::int32_t {
    ok, projection_rejected, forward_rejected, nonfinite_value, unsupported_request,
    partial_discard, layer_change, draft_spell, extended_stack, temporary_effect, skipped_untap, terminal_state
};
// Fail-closed inference diagnostic. Zero kind means no rejected inference.
// kind: 1 = policy, 2 = value. status reuses LeafInferenceStatus; nonfinite_value
// denotes nonfinite outputs (including policy logits). Counts cover this root
// only, before the rejected call. No move or training target is committed for it.
struct NativeNeuralFailure {
    std::int32_t kind;
    LeafInferenceStatus status;
    std::int32_t turn, phase, decision, viewer, actor;
    std::int32_t root_id, root_turn, root_phase, root_decision;
    std::int32_t menu_size, neural_priors, neural_values;
};
// Diagnostic ABI, separate from the original score-only callback.
// embedding is borrowed until the callback returns; null on failed inference.
struct NativeLeafEmbeddingSample {
    std::int32_t turn, phase, decision, viewer, actor;
    std::int32_t root_id, root_turn, root_phase, root_decision;
    std::int32_t trajectory, world_index, tree_depth, first_edge;
    LeafInferenceStatus status;
    double material, neural;
    const double* embedding;
    std::size_t embedding_size;
};
using NativeLeafEmbeddingObserver = void (*)(void*, const NativeLeafEmbeddingSample*);

// Opt-in value-path probe: one live pair per search, one sampled root per
// admitted world, and first-edge/final pairs on selected trajectories.
// No existing callback layout changes. All buffers are borrowed for this call.
enum class ValuePathStage : std::int32_t { live_export, live_search, sampled_root, first_edge, final_leaf, first_atomic };
struct NativeValuePathSample {
    NativeLeafEmbeddingSample observation;
    ValuePathStage stage;
    std::int32_t action_kind, atomic_advances;
    // Exact inputs to the last state layer, in order: globals, 12 pooled
    // entity groups, 12 log group counts, pooled relations, log relation count.
    // These are pre-state-layer inputs, not raw card data.
    const double* state_inputs;
    std::size_t state_inputs_size, global_width;
};
using NativeValuePathObserver = void (*)(void*, const NativeValuePathSample*);

// P34 paired inference on the SAME position, information view and perspective.
// The teacher is a diagnostic target only; neither prediction changes search.
struct NativeValueDistillationSample {
    NativeValuePathSample student;
    LeafInferenceStatus teacher_status;
    double teacher_value;
};
using NativeValueDistillationObserver = void (*)(void*, const NativeValueDistillationSample*);

struct UctExperimentWork {
    std::int64_t reuse_searches, reuse_matches, reuse_orderings;
    std::int64_t terminal_probes, terminal_proofs, terminal_cache_hits;
};

struct UctReuseWork {
    UctExperimentWork experiment;
    std::int64_t retained_nodes, incompatible_worlds, imported_searches, imported_visits;
};

struct PriorityPosition;
// Positions are borrowed for the callback and include the sampled world's private state.
using GreedyTraceObserver = void (*)(void*, const PriorityPosition*, const GreedyTraceEvent*);
struct ModularPolicy;
using NativeTrainingObserver = int (*)(void*, const PriorityPosition*, const SearchKnowledge*, const NativeDecisionEvent*);
enum TrainingContextFlag : std::uint32_t {
    training_opponent_turn = 1, training_stack = 2, training_cheap_search = 4,
    training_main_budget = 8, training_mana_budget = 16, training_attacker_budget = 32,
    training_move_cost_budget = 64, training_blocker_budget = 128
};
using NativeHistoryTrainingObserver = int (*)(void*, const PriorityPosition*, const SearchKnowledge*,
    const NativeDecisionEvent*, const PublicHistorySummary*, std::uint32_t context_flags);

struct SelfPlayExploration {
    double noise_fraction, total_concentration, move_temperature;
    std::int32_t temperature_turns;
};
inline constexpr std::size_t belief_history_limit = 24;
inline constexpr std::size_t belief_player_width = 8; // Life, hand size, library size and mana by color.
struct BeliefHistoryEvent {
    std::int32_t actor, turn, phase, kind, definition, target_definition, stack_size;
    std::int32_t available_mana[color_count];
};
struct BeliefObservation {
    std::int32_t viewer, turn, phase, active, stack_size;
    std::int32_t players[2][belief_player_width];
    const PublicHistorySummary* summary;
    const BeliefHistoryEvent* events;
    std::size_t event_count, definitions;
    const std::int32_t* own_hand;
    const std::int32_t* opponent_revealed;
    const std::int32_t* opponent_unseen;
};
// All pointers are borrowed for this call. Hidden opponent counts are a
// supervised label and are deliberately outside the observation.
using NativeBeliefObserver = int (*)(void*, const BeliefObservation*, const std::int32_t* hidden_hand);
// Trusted in-process renderer. The callback sees the live position during one decision.
// Return the zero-based menu index, or a negative number to abort the game.
using NativeExternalChooser = int (*)(void*, const PriorityPosition*, const PositionImage*,
    const SearchKnowledge*, std::int32_t actor, const PriorityAction*, std::size_t);

extern "C" {
/*!
 * @brief Return the version of the binary layouts and entry points.
 */
CARDS_API int cards_priority_abi_version() noexcept;
/*!
 * @brief Validate and import a snapshot into an independent simulator.
 * @param image Read-only input snapshot.
 * @return Owned handle on success or null if import fails.
 */
CARDS_API PriorityPosition* cards_priority_create(const PositionImage* image) noexcept;
/*! @brief Import an external snapshot for supported decks without stack or pending effects. */
CARDS_API PriorityPosition* cards_project_duel(const ProjectedDuel* duel,
    const ProjectedDuelCard* cards, std::size_t count) noexcept;
CARDS_API PriorityPosition* cards_project_duel_with_damage(const ProjectedDuel* duel,
    const ProjectedDuelCard* cards, std::size_t count, const std::int32_t* damage) noexcept;
/*!
 * @brief Create a new game from deck definition IDs and setup settings.
 * @return Owned handle on success or null if the configuration is unsupported.
 */
CARDS_API PriorityPosition* cards_start_game(const GameConfig* config) noexcept;
/*!
 * @brief Release a position created by import or game setup.
 */
CARDS_API void cards_priority_destroy(PriorityPosition* position) noexcept;
/*!
 * @brief Export the current position into a caller-owned snapshot.
 */
CARDS_API void cards_priority_image(const PriorityPosition* position, PositionImage* output) noexcept;
CARDS_API std::int32_t cards_priority_permanent_types(const PriorityPosition* position, std::int32_t card) noexcept;
/*! @brief Read evaluated characteristics of a battlefield permanent for presentation. */
CARDS_API bool cards_priority_permanent_facts(const PriorityPosition* position, std::int32_t card, TriggerFacts* output) noexcept;
/*!
 * @brief Return the player making the current decision, or no_target on a closed or null position.
 */
CARDS_API std::int32_t cards_priority_actor(const PriorityPosition* position) noexcept;
/*!
 * @brief Read the incrementally maintained key of the full simulation state.
 */
CARDS_API std::uint64_t cards_priority_hash(const PriorityPosition* position) noexcept;
/*!
 * @brief Rebuild the full-state key from its fields for verification.
 */
CARDS_API std::uint64_t cards_priority_recompute_hash(const PriorityPosition* position) noexcept;
/*!
 * @brief Return an undo-log offset for the current position.
 */
CARDS_API std::size_t cards_priority_mark(const PriorityPosition* position) noexcept;
/*!
 * @brief Restore a mark from this position's current undo log.
 * @return One on success, zero for an invalid position or mark.
 */
CARDS_API int cards_priority_undo(PriorityPosition* position, std::size_t mark) noexcept;
// Commit the current position. Marks obtained earlier must no longer be used.
/*!
 * @brief Discard undo entries after a committed action and keep the current state.
 */
CARDS_API void cards_priority_clear_undo(PriorityPosition* position) noexcept;
// Returns the required capacity. Writes results only if the buffer fits.
/*!
 * @brief Enumerate legal actions at the current decision.
 * @param position Native state to inspect.
 * @param output Optional caller-owned buffer.
 * @param capacity Number of elements available in output.
 * @return Required element count. A short buffer receives no partial menu.
 */
CARDS_API std::size_t cards_priority_actions(const PriorityPosition* position, PriorityAction* output,
                                           std::size_t capacity) noexcept;
// Return the sampled-search menu and its actor-visible heuristic probabilities.
CARDS_API std::size_t cards_priority_action_priors(const PriorityPosition* position, ActionPrior* output,
                                                  std::size_t capacity) noexcept;
// Bounded combat probe for one legal cast selected in the actor's first main phase.
CARDS_API bool cards_priority_can_defer_cast(const PriorityPosition* position, const SearchKnowledge* knowledge,
                                             PriorityAction action) noexcept;
/*!
 * @brief Validate and apply one action at the current decision boundary.
 * @return One for an accepted action, including a suspended continuation, or zero on rejection.
 */
CARDS_API int cards_priority_apply(PriorityPosition* position, PriorityAction action) noexcept;
// Own one policy per player in a single match. Choosing advances its per-window memory.
CARDS_API ModularPolicy* cards_modular_create() noexcept;
CARDS_API void cards_modular_destroy(ModularPolicy* policy) noexcept;
/*!
 * @brief Select a legal action with one player's stateful heuristic policy.
 * The chooser updates its own memory for this match.
 */
CARDS_API int cards_modular_choose(ModularPolicy* policy, const PriorityPosition* position, PriorityAction* output) noexcept;
CARDS_API SearchHistory* cards_priority_history_create() noexcept;
// Enables model-facing public features on a fresh game history.
CARDS_API void cards_priority_history_enable_features(SearchHistory* history) noexcept;
CARDS_API const PublicHistorySummary* cards_priority_public_history(const SearchHistory* history,
    const PriorityPosition* position) noexcept;
CARDS_API void cards_priority_history_destroy(SearchHistory* history) noexcept;
// Use consecutive real actions on one position. 'before' must hold its current image.
// On success, updates knowledge and writes the new image to the separate 'after' buffer.
/*!
 * @brief Commit a live action and record evidence for later sampled searches.
 * Pass consecutive before and after snapshots for the same position.
 * The before buffer is read-only and the after buffer receives the result.
 */
CARDS_API int cards_priority_apply_with_history(PriorityPosition* position, PriorityAction action,
    SearchHistory* history, SearchKnowledge* knowledge, const PositionImage* before, PositionImage* after) noexcept;
// Apply a rule-driven move at an active player's open priority boundary.
// Stack changes are handled by resolving and countering the appropriate stack entry.
CARDS_API int cards_priority_move_card(PriorityPosition* position, std::int32_t card, Zone destination) noexcept;
/*!
 * @brief Apply a zone move with explicit entry instructions at an open rule boundary.
 */
CARDS_API int cards_priority_enter_battlefield(PriorityPosition* position, std::int32_t card,
                                               const BattlefieldEntry* entry) noexcept;
/*!
 * @brief Apply a rule-driven control change at an open rule boundary.
 */
CARDS_API int cards_priority_change_control(PriorityPosition* position, std::int32_t card, std::int32_t controller) noexcept;
CARDS_API int cards_priority_install_zone_replacement(PriorityPosition* position, const ZoneReplacement* rule) noexcept;
/*!
 * @brief Copy a validated zone-replacement program into position-owned storage.
 */
CARDS_API int cards_priority_install_zone_program(PriorityPosition* position, const ZoneReplacement* rule,
                                                 const EventInstruction* instructions, std::size_t count) noexcept;
/*!
 * @brief Copy a validated damage or draw program into position-owned storage.
 */
CARDS_API int cards_priority_install_player_program(PriorityPosition* position, const PlayerEventReplacement* rule,
                                                   const EventInstruction* instructions, std::size_t count) noexcept;
CARDS_API int cards_priority_install_player_replacement(PriorityPosition* position,
                                                       const PlayerEventReplacement* rule) noexcept;
/*!
 * @brief Search the supplied full state and restore its input position after the search.
 */
CARDS_API int cards_priority_search(PriorityPosition* position, int iterations, int depth,
                                  PrioritySearchResult* output) noexcept;
// A prior conditioned on both deck lists, public hand cards, and the actor's library knowledge.
/*!
 * @brief Search each sampled world separately and aggregate root estimates.
 */
CARDS_API int cards_priority_sampled_search(const PriorityPosition* position, const SampledSearchConfig* config,
                                            SampledSearchResult* output) noexcept;
// Shared actor-information statistics across sampled worlds during one search.
/*!
 * @brief Share actor-information nodes across sampled worlds within one decision.
 */
CARDS_API int cards_priority_information_search(const PriorityPosition* position, const SampledSearchConfig* config,
                                                InformationSearchResult* output) noexcept;
/*!
 * @brief Dispatch to an enabled search backend and return its recommendation.
 */
CARDS_API int cards_priority_choose_search(PriorityPosition* position, const SampledSearchConfig* config,
                                           SearchBackend backend, SampledSearchResult* output) noexcept;
/*!
 * @brief Return a search recommendation and its complete sequence of native actions.
 * The caller supplies space for up to spell_binding_capacity + 1 actions.
 */
CARDS_API int cards_priority_choose_plan(PriorityPosition* position, const SampledSearchConfig* config,
    SearchBackend backend, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
    std::size_t* count) noexcept;
// Search with experimental combat limits and optional exact-path caching. Work scopes are opt-in.
CARDS_API int cards_priority_candidate_search(const PriorityPosition* position, const SampledSearchConfig* config,
    const CandidateSearchOptions* options, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
    std::size_t* count, CandidateSearchWork* work) noexcept;
// Strict fixed-position diagnostic. Modes 0/1/4, 5/6 and 13..17.
// No training target or live action is committed. Rows identify full compound arms.
CARDS_API int cards_priority_root_calibration(const PriorityPosition* position, const SampledSearchConfig* config,
    const CandidateSearchOptions* options, int mode, const RootCalibrationOptions* calibration,
    SampledSearchResult* output, PriorityAction* plan, std::size_t capacity, std::size_t* count,
    RootCalibrationRow* rows, std::size_t row_capacity, std::size_t* row_count, NativeNeuralFailure* failure) noexcept;
// High-budget strict PUCT labels on a borrowed, unchanged position. Rows use
// the existing training vocabulary (compound plans marginalized to policy actions).
// The probability array is the clean Completed Q target in exactly row order.
CARDS_API int cards_priority_fixed_teacher(const PriorityPosition* position, const SampledSearchConfig* config,
    const CandidateSearchOptions* options, SampledSearchResult* output, RootActionStatistics* rows,
    double* probabilities, std::size_t capacity, std::size_t* count,
    std::uint64_t* world_fingerprint, NativeNeuralFailure* failure) noexcept;
// Compare or profile bounded inference with explicit NeuralForwardOption flags.
CARDS_API int cards_priority_neural_search(const PriorityPosition* position, const SampledSearchConfig* config,
    const CandidateSearchOptions* options, int forward_options, SampledSearchResult* output, PriorityAction* plan,
    std::size_t capacity, std::size_t* count, NeuralSearchWorkV1* work) noexcept;
CARDS_API int cards_priority_neural_search_v2(const PriorityPosition* position, const SampledSearchConfig* config,
    const CandidateSearchOptions* options, int forward_options, SampledSearchResult* output, PriorityAction* plan,
    std::size_t capacity, std::size_t* count, NeuralSearchWork* work) noexcept;
// Evaluate the visible atomic menu for a viewer. With an empty menu only its state value is computed.
CARDS_API int cards_predict_neural_menu(const PooledModel* model, const PriorityPosition* position, int viewer,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, int forward_options, double* logits, double* value) noexcept;
/*! @brief Return a ranked-request plan with an explicit number of random candidates. */
CARDS_API int cards_priority_choose_ranked_plan(PriorityPosition* position, const SampledSearchConfig* config,
    int random_candidates, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
    std::size_t* count) noexcept;
/*! @brief Return a ranked plan using the alternative mana payment solver. */
CARDS_API int cards_priority_choose_mana_plan(PriorityPosition* position, const SampledSearchConfig* config,
    int random_candidates, SampledSearchResult* output, PriorityAction* plan, std::size_t capacity,
    std::size_t* count) noexcept;
// One search with detached root statistics. A short buffer receives no partial rows.
/*!
 * @brief Run one sampled search and return detached root statistics.
 * @param rows Optional caller-owned output buffer.
 * @param capacity Number of root rows that fit in the buffer.
 * @param count Number of rows needed. Short buffers receive no partial rows.
 */
CARDS_API int cards_priority_search_report(const PriorityPosition* position, const SampledSearchConfig* config,
                                           SearchBackend backend, SampledSearchResult* output,
                                           RootActionStatistics* rows, std::size_t capacity, std::size_t* count) noexcept;
/*! @brief Report root statistics with the selected ranked-request sampling budget. */
CARDS_API int cards_priority_ranked_search_report(const PriorityPosition* position, const SampledSearchConfig* config,
    int random_candidates, SampledSearchResult* output, RootActionStatistics* rows,
    std::size_t capacity, std::size_t* count) noexcept;
/*! @brief Trace the regular greedy playout search for offline benchmark diagnostics. */
CARDS_API int cards_priority_trace_greedy_playout(const PriorityPosition* position, const SampledSearchConfig* config,
    GreedyTraceObserver observer, void* context, SampledSearchResult* output) noexcept;
/*! @brief Report rollout work for a search using a final-leaf evaluator. */
CARDS_API int cards_priority_rollout_report(const PriorityPosition* position, const SampledSearchConfig* config,
    SearchBackend backend, SampledSearchResult* output, RolloutStatistics* work) noexcept;
/*! @brief Profile repeated continuations from a single concrete position. */
CARDS_API int cards_priority_rollout_kernel(const PriorityPosition* position, SearchBackend backend, std::uint32_t seed,
    std::int32_t repeats, RolloutStatistics* work) noexcept;
/*! @brief Profile the admitted opponent hands and library orders at a live root. */
CARDS_API int cards_priority_belief_report(const PriorityPosition* position, const SampledSearchConfig* config,
    SearchBackend backend, std::int32_t tracked_definition, SampledSearchResult* output, BeliefDiagnostics* diagnostics) noexcept;
/*! @brief Compare two legal, distinct root actions with a matched world for each pair of trajectories. */
CARDS_API int cards_priority_compare_root_pair(const PriorityPosition* position, const SampledSearchConfig* config,
    SearchBackend backend, const PriorityAction* actions, std::int32_t tracked_definition, PairedRootResult* output) noexcept;
inline constexpr std::size_t combat_transition_width = 8;
struct CombatTransitionResult {
    std::int32_t matched_worlds;
    // Per offered action: own/opponent deltas in life, hand size, battlefield creatures
    // and untapped creatures without a general cannot-block restriction.
    double mean[2][combat_transition_width];
};
/*! @brief Label two legal options for the same attacker using matched current-belief worlds.
 * The continuation samples rule-legal search actions through combat. Both results for a
 * world are discarded if either continuation fails to reach the boundary within the cap.
 */
CARDS_API int cards_priority_combat_transitions(const PriorityPosition* position,
    const SampledSearchConfig* config, const PriorityAction* actions,
    CombatTransitionResult* output) noexcept;
/*!
 * @brief Look up a definition ID by exact name, returning zero if it is absent.
 */
CARDS_API int cards_definition_id(const char* name, std::size_t size) noexcept;
/*!
 * @brief Run one whole native match with a controller for each seat.
 * @param agents Two controller configurations in seat order.
 * @param observer Optional callback which may abort the match.
 * @param context Opaque caller pointer passed through to the observer.
 * @param report_roots Whether to retain root statistics for observed search decisions.
 * @return One when the report is populated, including game limits or errors.
 */
CARDS_API int cards_play_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
                               NativeMatchReport* output, NativeDecisionObserver observer, void* context,
                               std::int32_t report_roots) noexcept;
// P37: offline labels from a live driver information set. A lane specifies a
// trajectory budget and an independent seed stream (equal stream => matched
// world/menu random seeds). The diagnostic rows are borrowed until return.
struct UctTeacherLane {
    std::int32_t iterations;
    std::uint32_t stream;
};
struct UctTeacherProbe {
    std::int32_t root_id, turn, phase, decision, actor, lane, iterations;
    std::uint32_t seed;
    SampledSearchResult result;
    RolloutStatistics rollouts;
    std::int64_t elapsed_ns;
    const RootCalibrationRow* rows;
    std::size_t row_count;
};
using NativeUctTeacherObserver = int (*)(void*, const UctTeacherProbe*);
CARDS_API int cards_play_uct_teacher_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const UctTeacherLane* lanes, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativeUctTeacherObserver labels) noexcept;
// P37b: per-label world count, independent of both driver agents. Keep the
// P37 lane layout and entry point intact for existing clients.
struct UctTeacherWorldLane {
    std::int32_t iterations;
    std::uint32_t stream;
    std::int32_t worlds;
};
CARDS_API int cards_play_uct_teacher_world_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const UctTeacherWorldLane* lanes, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativeUctTeacherObserver labels) noexcept;
// P38: strict schema-5 atomic root probes on a fixed, non-neural UCT
// driver. Indices count post-pregame searched roots. Borrowed rows use the
// existing probe payload; rollout counters are zero, never terminal labels.
struct NeuralRootLane {
    std::int32_t iterations;
    std::uint32_t stream;
    std::int32_t worlds, mode, root_width;
};
struct NeuralRootProbe {
    UctTeacherProbe sample;
    std::int32_t status; // 0 ok, 1 search rejected, 2 strict neural rejection
    NativeNeuralFailure failure;
};
using NativeNeuralRootObserver = int (*)(void*, const NeuralRootProbe*);
CARDS_API int cards_play_neural_root_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
    std::size_t lane_count, const std::int32_t* root_indices, std::size_t root_count,
    NativeNeuralRootObserver labels) noexcept;
// P38b: same live probe with explicit per-lane Gumbel settings. The settings
// array has lane_count entries; PUCT ignores its entry. Old ABI is unchanged.
CARDS_API int cards_play_neural_root_calibration_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
    const RootCalibrationOptions* settings, std::size_t lane_count, const std::int32_t* root_indices,
    std::size_t root_count, NativeNeuralRootObserver labels) noexcept;
// P38e: strict matched atomic/macro cost probe. Each successful lane runs
// once without profiling for elapsed_ns, and once with profiling; verify
// identical non-timing outcomes before publishing the diagnostic counters.
struct NativeMenuCostProbe {
    NeuralRootProbe probe;
    std::int64_t profile_elapsed_ns;
    CandidateSearchWork work;
    NativeMenuWidthWork widths;
};
using NativeMenuCostObserver = int (*)(void*, const NativeMenuCostProbe*);
CARDS_API int cards_play_menu_cost_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
    const RootCalibrationOptions* settings, std::size_t lane_count, const std::int32_t* root_indices,
    std::size_t root_count, NativeMenuCostObserver labels) noexcept;
// P38f: experimental uniform pre-neural reduction for existing macro modes.
// caps[i]==0 is the unchanged baseline; 2..64 requests a soft atomic cap.
// Root calibration rows are attached to the profiled repeat only.
using NativePrefilterObserver = int (*)(void*, const NativeMenuCostProbe*, const NativePrefilterWork*);
CARDS_API int cards_play_prefilter_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const PooledModel* model, int cache_menus, const NeuralRootLane* lanes,
    const RootCalibrationOptions* settings, const std::int32_t* caps, std::size_t lane_count,
    const std::int32_t* root_indices, std::size_t root_count, NativePrefilterObserver labels) noexcept;
/*! @brief Run a measured UCT match and report search reuse and exact terminal work by seat. */
CARDS_API int cards_play_uct_experiment_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t budget_ns, UctExperimentWork* work) noexcept;
/*! @brief Measure a UCT match, including statistics imported from prior sampled positions. */
CARDS_API int cards_play_uct_reuse_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t budget_ns, UctReuseWork* work) noexcept;
/*! @brief Match supported search agents under the same cooperative decision deadline. */
CARDS_API int cards_play_timed_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeDecisionObserver observer, void* context, std::int64_t budget_ns) noexcept;
// Compare two bounded agents with independent combat limits and optional exact-path caching.
CARDS_API int cards_play_candidate_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeDecisionObserver observer, void* context, std::int64_t budget_ns,
    const CandidateSearchOptions* seat_options) noexcept;
// Match-only experiment. Each entry mixes material and neural leaves for that seat.
CARDS_API int cards_play_candidate_value_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeDecisionObserver observer, void* context, std::int64_t budget_ns,
    const CandidateSearchOptions* seat_options, const double* neural_leaf_weights) noexcept;
// Match-only experiment: scale successful neural leaves, leaving terminals and fallbacks intact.
CARDS_API int cards_play_candidate_scaling_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    const CandidateSearchOptions* seat_options, const double* value_scales,
    const double* puct_multipliers, int report_roots) noexcept;
// P1.2: reject failed post-pregame neural inference before any fallback or backup.
// Ranked candidate generation and the legacy pregame policy are unchanged.
CARDS_API int cards_play_strict_neural_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    const CandidateSearchOptions* seat_options, NativeNeuralFailure* failure) noexcept;
// Match-only strict search: 0 ranked, 1 atomic, 2 sampled, 3 neural, 4 neural-macro.
// Gumbel ranked/macro pairs: 5/6 legacy, 7/8 Q20, 9/10 combined-zero.
// Each pair uses the corresponding 0/4 slate and PUCT internally.
// P38: mode 13/14 = full atomic Gumbel K16/adaptive K; 15 = atomic
// PUCT capped root; 16/17 = capped atomic Gumbel K16/adaptive K.
// For 15..17 root_random_width is the neural Top-W cap (0 -> 64);
// internal menus remain full atomic, and internal_random_width must be 0.
// 11/12 are reserved for collection. No training ABI change.
CARDS_API int cards_play_neutral_candidate_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    const CandidateSearchOptions* seat_options, const int* seat_modes, NativeNeuralFailure* failure) noexcept;
// Macro transitions include forced steps; one compound move and all of
// its atomic continuations count as one transition. Branching depth counts
// backed-up tree edges, not all simulator advances.
struct NativeTimedDepthWork {
    std::int64_t trajectories, transition_sum, branching_sum, max_transitions, max_branching;
    std::int64_t cache_limited_searches; // timed expansion safety stop after a completed backup
};
// P46: strict mode-4 arena with identical cooperative decision clocks and
// world exposure reporting. Schema-5 pregame features required; no heuristic
// fallback. budget_ns=0 is the fixed-iteration structural control only.
// With a clock, MatchAgent::iterations is an upper bound, not a target.
CARDS_API int cards_play_timed_neutral_candidate_match(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t budget_ns, NativeWorldAllocationWork* world_work, NativeTimedDepthWork* seat_depth,
    NativeNeuralFailure* failure) noexcept;
// P48: fixed-iteration full-memo opening, timed postgame search. Separate
// per-seat model handles keep the opening and postgame inference counters
// disjoint. Both opening handles must be configured identically by the caller.
CARDS_API int cards_play_timed_opening_control_match(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t budget_ns, NativeWorldAllocationWork* world_work, NativeTimedDepthWork* postgame_depth,
    NativeNeuralFailure* failure, const PooledModel* const* opening_models, int opening_iterations,
    NativeTimedDepthWork* opening_depth) noexcept;
// P38c: strict full-atomic arena. Both seats share one frozen schema-5
// model, worlds/depth/settlement, and full PUCT opening budget. After
// pregame, allow mode 1 (PUCT) or 14 (explicit Gumbel calibration).
CARDS_API int cards_play_calibrated_root_match(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const int* seat_modes, const RootCalibrationOptions* settings,
    int opening_iterations, int cache_menus, NativeNeuralFailure* failure) noexcept;
// P38d: the opening world pool is fixed independently of post-pregame
// worlds. The observer ABI and the P38c entry point remain unchanged.
CARDS_API int cards_play_calibrated_world_match(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer,
    void* context, const int* seat_modes, const RootCalibrationOptions* settings,
    int opening_iterations, int opening_worlds, int cache_menus,
    NativeWorldAllocationWork* world_work, NativeNeuralFailure* failure) noexcept;
// Score a diagnostic position with the same evaluator used for material leaves.
CARDS_API int cards_priority_material_score(const PriorityPosition* position, int perspective, double* score) noexcept;
// Diagnostic only. Observe both scores at nonterminal sampled leaves while still backing up the neural value.
CARDS_API int cards_play_candidate_leaf_probe(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, const CandidateSearchOptions* seat_options, NativeLeafScoreObserver observer, void* context) noexcept;
// Observe final nonterminal leaf attempts, including failures, with the exact value-head input.
CARDS_API int cards_play_candidate_embedding_probe(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, const CandidateSearchOptions* seat_options, NativeLeafEmbeddingObserver observer, void* context) noexcept;
// Probe the value input before sampling, after sampling, and along real search
// trajectories. sample_round_stride >= 1; round zero always included.
CARDS_API int cards_play_candidate_value_path_probe(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, const CandidateSearchOptions* seat_options, NativeValuePathObserver observer,
    void* context, int sample_round_stride) noexcept;
// Independent fixed diagnostic model. The two agents still control search.
// With a null path observer, only the committed-action trace is recorded.
CARDS_API int cards_play_candidate_value_path_model_probe(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
    const PooledModel* diagnostic_model, NativeValuePathObserver observer, NativeDecisionObserver decision_observer,
    void* context, int sample_round_stride) noexcept;
// Collect paired teacher targets and student features at searched live roots
// and sampled final leaves, with full bounded PUCT or bounded value-only UCT.
// Terminal/failed rows have explicit statuses.
CARDS_API int cards_play_candidate_value_distillation_match(const GameConfig* game, const MatchAgent* agents,
    int max_turns, int max_decisions, NativeMatchReport* output, const CandidateSearchOptions* seat_options,
    const PooledModel* student, const PooledModel* teacher, NativeValueDistillationObserver observer,
    NativeDecisionObserver decision_observer, void* context, int sample_round_stride) noexcept;
/*! @brief Lend the live root, actor knowledge and canonical action visits before committing a searched move. */
CARDS_API int cards_play_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeTrainingObserver observer, void* context) noexcept;
CARDS_API int cards_play_training_match_with_history(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context) noexcept;
/*! @brief Collect neural self-play with optional root noise and visit sampling for the selected seats. */
CARDS_API int cards_play_exploratory_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
    const SelfPlayExploration* exploration, std::uint32_t seat_mask) noexcept;
/*! @brief Collect neural PUCT self-play with randomized per-decision trajectory budgets. */
CARDS_API int cards_play_tiered_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
    const SelfPlayExploration* exploration, std::uint32_t seat_mask) noexcept;
CARDS_API int cards_play_belief_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeBeliefObserver observer, void* context) noexcept;
// Collect with ranked bounded search and an exact-path menu cache on the selected seats.
CARDS_API int cards_play_cached_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
    const SelfPlayExploration* exploration, std::uint32_t seat_mask, int tiered_budget) noexcept;
// Both seats must use Schema 5 bounded neural PUCT. The caller must discard
// all observations from an aborted game, including earlier successful roots.
CARDS_API int cards_play_strict_neural_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
    const SelfPlayExploration* exploration, int tiered_budget, int cache_menus, NativeNeuralFailure* failure) noexcept;
// Strict collection with a shared candidate mode (0 ranked, 1 atomic, 2 sampled).
// Flag 64 on the model also activates searched opening decisions.
CARDS_API int cards_play_neutral_training_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeHistoryTrainingObserver observer, void* context,
    const SelfPlayExploration* exploration, int tiered_budget, int cache_menus, int candidate_mode,
    NativeNeuralFailure* failure) noexcept;
// Offset of the optional tail in NativeCompletedQEvent; reject mismatched ctypes layouts.
CARDS_API std::size_t cards_completed_q_policy_offset() noexcept;
/*! @brief Substitute a chooser for one seat while retaining native rules and search history. */
CARDS_API int cards_play_external_match(const GameConfig* game, const MatchAgent* agents, int max_turns, int max_decisions,
    NativeMatchReport* output, std::int32_t external_seat, NativeExternalChooser chooser, void* context) noexcept;
/*! @brief Choose a live-root move or a complete combat declaration in an imported duel. */
CARDS_API int cards_choose_projected_duel(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count) noexcept;
struct ProjectedSearchWork {
    std::int64_t trajectories, neural_priors, neural_values;
};
/*! @brief Share a time budget (or an iteration budget when zero) across an entire external choice. */
CARDS_API int cards_choose_projected_duel_timed(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
    ProjectedSearchWork* work) noexcept;
struct TreeUpdateWork {
    std::int64_t tree_updates, rollout_calls, deadline_stops;
};
struct ProjectedTreeSearchWork {
    ProjectedSearchWork search;
    TreeUpdateWork tree;
};
/*! @brief Measure uniform UCT with a deadline check after tree traversal, as in Magarena. */
CARDS_API int cards_choose_projected_duel_tree_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
    ProjectedTreeSearchWork* work) noexcept;
struct SimulatorChoiceWork {
    std::int64_t tree_choices, forced_tree_choices, rollout_choices;
};
struct UctChoiceMatchWork {
    SimulatorChoiceWork choices;
    std::int64_t reached_budget, sampled_worlds;
};
struct UctChoiceReuseWork {
    UctChoiceMatchWork work;
    UctReuseWork reuse;
};
struct UctMastBucket {
    std::uint64_t count;
    double total;
};
/*! @brief Match uniform-rollout UCT variants at the same simulated-choice budget. */
CARDS_API int cards_play_uct_choice_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t choice_budget, UctChoiceMatchWork* work) noexcept;
/*! @brief Match with a shared simulator-choice budget and a custom quota for one ranked-request seat. */
CARDS_API int cards_play_ranked_choice_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t choice_budget, UctChoiceMatchWork* work, int ranked_seat, int random_candidates) noexcept;
CARDS_API int cards_play_uct_choice_reuse_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t choice_budget, UctChoiceReuseWork* work) noexcept;
CARDS_API std::size_t cards_uct_mast_bucket_count() noexcept;
/*! @brief Collect action returns or use a frozen table. One bucket per action kind and catalog ID. */
CARDS_API int cards_play_uct_mast_match(const GameConfig* game, const MatchAgent* agents, int max_turns,
    int max_decisions, NativeMatchReport* output, NativeDecisionObserver observer, void* context,
    std::int64_t choice_budget, UctChoiceMatchWork* work, const UctMastBucket* frozen,
    UctMastBucket* learned, std::size_t buckets) noexcept;
struct ProjectedChoiceSearchWork {
    ProjectedTreeSearchWork update;
    SimulatorChoiceWork choices;
};
/*! @brief Use a simulated-choice budget (or just count choices when zero) in projected uniform UCT. */
CARDS_API int cards_choose_projected_duel_choice_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
    std::int64_t choice_budget, ProjectedChoiceSearchWork* work) noexcept;
/*! @brief Vary how many newly visited tree edges a uniform UCT trajectory can expand. */
CARDS_API int cards_choose_projected_duel_frontier_work(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
    std::int64_t choice_budget, std::int32_t frontier_expansions, ProjectedChoiceSearchWork* work) noexcept;
/*! @brief Use one search per creature as the comparison baseline for projected combat. */
CARDS_API int cards_choose_projected_duel_staged(PriorityPosition* position, const MatchAgent* agent, std::uint32_t seed,
    PriorityAction* plan, std::size_t capacity, std::size_t* count, std::int64_t budget_ns,
    ProjectedSearchWork* work) noexcept;
// Advance search knowledge after applying one real action. Before/after must be consecutive game images.
CARDS_API void cards_priority_update_knowledge(SearchKnowledge* knowledge, const PositionImage* before,
                                              PriorityAction action, const PositionImage* after) noexcept;
}
