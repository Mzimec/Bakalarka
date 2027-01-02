/*!
 * @file card_rules.hpp
 * @brief Immutable native instructions and definitions for the supported card catalog.
 * Rule records describe requirements, targets and operations. PriorityPosition
 * supplies each action's runtime bindings and executes those instructions.
 *
 * Describes the static catalog and the operands used by rule interpreters. Definitions
 * refer to targets, conditions, effects and payments through compact records and ranges.
 */
#pragma once

#include "priority.hpp"
#include "semantic_vm.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <string_view>

namespace cards {

// Card IDs are bounded by the public enum, independently of the generated rules.
constexpr bool valid_definition(int id) { return id > 0 && id < static_cast<int>(CardKind::count); }

enum class Effect : std::uint8_t { none, command, counter, creature, aura, program, permanent, modal };
enum class Target : std::uint8_t { none, player, player_or_creature, spell, creature, artifact, enchantment, card };
enum class Relation : std::uint8_t { any, own, opposing };
constexpr unsigned zone_bit(Zone zone) noexcept { return 1U << static_cast<unsigned>(zone); }
inline constexpr unsigned hand_zone = zone_bit(Zone::hand);
inline constexpr unsigned battlefield_zone = zone_bit(Zone::battlefield);
inline constexpr std::array permission_zones{Zone::hand, Zone::graveyard, Zone::exile};
struct CreatureFilter;
enum class Subtype : std::uint16_t;
struct TargetAlternative {
    std::uint8_t any_types;
    const CreatureFilter* creature_filter;
};
struct CardTargetFilter {
    bool exclude_source = false;
    bool attacking_or_blocking = false;
    std::int16_t minimum_mana_value = -1, maximum_mana_value = -1;
    std::span<const Subtype> any_subtypes{}, excluded_subtypes{};
    std::uint8_t any_colors = 0;
    std::span<const TargetAlternative> alternatives{};
};
/*!
 * @brief Definition-level match for one legal target.
 * Expresses the object type, zone and relationship to the actor.
 *
 * Encodes the required target kind, location and restrictions. The rules evaluate
 * these criteria against a candidate slot during target selection or revalidation.
 */
struct TargetSpec {
    constexpr TargetSpec(Target type = Target::none, Relation relation = Relation::any,
                         std::int8_t maximum_power = -1, bool blocking_or_blocked = false,
                         Zone zone = Zone::battlefield, const CreatureFilter* creature_filter = nullptr,
                         std::uint8_t any_types = 0, std::uint8_t excluded_types = 0,
                         const CardTargetFilter* card_filter = nullptr)
        : type(type), relation(relation), maximum_power(maximum_power), blocking_or_blocked(blocking_or_blocked),
          zone(zone), creature_filter(creature_filter), any_types(any_types), excluded_types(excluded_types), card_filter(card_filter) {}
    Target type;
    Relation relation;
    std::int8_t maximum_power;
    bool blocking_or_blocked;
    Zone zone;
    const CreatureFilter* creature_filter; // Immutable definition metadata; null for legacy targets.
    std::uint8_t any_types, excluded_types; // EventCardType bits; zero means unrestricted.
    const CardTargetFilter* card_filter;
    bool optional = false; // zero or one binding, distinct from optional resolution.
};
enum Keyword : std::uint16_t {
    flying = 1, reach = 2, vigilance = 4, haste = 8, first_strike = 16, double_strike = 32, deathtouch = 64,
    trample = 128, lifelink = 256, defender = 512, unblockable = 1024, indestructible = 2048, hexproof = 4096, cant_block = 8192,
    forced_block = 16384, prowess = 32768
};
inline constexpr std::uint16_t all_keywords = (static_cast<unsigned>(prowess) << 1) - 1;
enum class Event : std::uint8_t {
    self_enters, other_creature_enters, life_gained, becomes_blocked, attacks, own_creature_attacks,
    self_dies, opposing_creature_dies, upkeep, end_step, noncreature_cast, own_attack_group, any_creature_attacks,
    combat_damage_player, damaged_creature_dies, other_own_creature_dies, other_creature_dies,
    spell_cast, land_enters, begin_combat, card_drawn,
    life_changed, self_targeted, graveyard_leaves, self_counters_added, self_tapped
};
// Keep the original values stable; the remaining names mirror the reference
// vocabulary without changing its independent neural feature column order.
enum class Subtype : std::uint16_t {
    none, wall, goblin, soldier, dragon, thopter, griffin, elf, shaman,
    archer, bird, centaur, demon, djinn, drake, druid, horse, merfolk,
    nightmare, octopus, orc, plant, rat, scout, serpent, skeleton, sphinx,
    spider, unicorn, vampire, human, wizard, beast, cat, angel, dinosaur,
    spirit, cleric, warrior, rogue, phoenix, elemental, plains, island,
    swamp, mountain, forest, aura, equipment,
    advisor,
    ajani,
    ally,
    ape,
    artificer,
    assassin,
    avatar,
    badger,
    bard,
    bat,
    bear,
    berserker,
    boar,
    chandra,
    chimera,
    chosen_creature_type,
    citizen,
    catalog_kw_class,
    construct,
    coyote,
    crab,
    crocodile,
    cyclops,
    detective,
    devil,
    dog,
    dryad,
    dwarf,
    elder,
    eldrazi,
    elephant,
    elk,
    elspeth,
    faerie,
    fish,
    food,
    frog,
    fungus,
    gate,
    giant,
    golem,
    gremlin,
    hamster,
    homunculus,
    horror,
    hydra,
    hyena,
    insect,
    juggernaut,
    kaito,
    kirin,
    kithkin,
    knight,
    kor,
    kraken,
    liliana,
    lizard,
    mercenary,
    minotaur,
    mole,
    monk,
    monkey,
    mouse,
    naga,
    ninja,
    noble,
    ogre,
    omen,
    ooze,
    otter,
    ox,
    phyrexian,
    pirate,
    possum,
    rabbit,
    raccoon,
    ral,
    ranger,
    rhino,
    saga,
    shapeshifter,
    shark,
    skunk,
    snail,
    snake,
    squirrel,
    treasure,
    treefolk,
    turtle,
    ugin,
    vedalken,
    vehicle,
    vivien,
    warlock,
    weasel,
    werewolf,
    wolf,
    wolverine,
    wurm,
    yeti,
    zombie,
    count
};
// Static definition metadata only; no per-position allocation or serialized
// state change. Keep the neural subtype vocabulary independent of these IDs.
inline constexpr unsigned subtype_capacity = 512;
static_assert(static_cast<unsigned>(Subtype::count) <= subtype_capacity,
              "native subtype membership exceeds the mask capacity");

struct SubtypeMask {
    std::array<std::uint64_t, subtype_capacity / 64> words{};

    constexpr bool contains(unsigned index) const noexcept {
        return index < subtype_capacity && (words[index / 64] & (std::uint64_t{1} << (index % 64)));
    }
    static constexpr SubtypeMask single(unsigned index) noexcept {
        SubtypeMask result{};
        if (index < subtype_capacity) result.words[index / 64] = std::uint64_t{1} << (index % 64);
        return result;
    }
    friend constexpr SubtypeMask operator|(SubtypeMask lhs, const SubtypeMask& rhs) noexcept {
        for (std::size_t i = 0; i < lhs.words.size(); ++i) lhs.words[i] |= rhs.words[i];
        return lhs;
    }
    constexpr bool intersects(const SubtypeMask& rhs) const noexcept {
        for (std::size_t i=0;i<words.size();++i) if (words[i]&rhs.words[i]) return true;
        return false;
    }
    constexpr bool operator==(const SubtypeMask&) const noexcept = default;
};

constexpr SubtypeMask subtype_bit(Subtype subtype) noexcept {
    const auto index = static_cast<unsigned>(subtype);
    return index < static_cast<unsigned>(Subtype::count) ? SubtypeMask::single(index) : SubtypeMask{};
}
enum class PlayerSelector : std::uint8_t { opponent, bound_player, controller, both, automatic, active_player };
enum class EventBinding : std::uint8_t { none, player, creature };
enum class Op : std::uint8_t {
    none, gain_life, plus_counter, modify_self, scry, draw, damage, destroy, move_target, counter_and_untap, drain_life,
    create_tokens, create_tokens_from_graveyard_count, create_attacking_tokens, modify_group, return_self,
    destroy_group, damage_group, damage_event_subject, modify_event_creature, modify_target, modify_target_by_graveyard_count,
    tap_attached, tap_group, counter_group, modify_self_by_land_count, return_dead_source, creature_deals_damage,
    mill, return_lands, damage_by_land_count, fight_target, force_discard, force_sacrifice, both_lose_life, destroy_permanent,
    change_control, apply_layers, plus_counter_target, lose_life, tap, untap, untap_group, surveil, discard_cards, shuffle_library, return_battlefield_source, sacrifice_source, store_scalar, search_library, counter_or_token, semantic_program, fight_between_targets
};

constexpr bool reads_library(Op op) { return op == Op::draw || op == Op::scry || op == Op::mill || op == Op::surveil || op == Op::shuffle_library || op == Op::search_library; }

/*!
 * @brief Describes which characteristics a creature must satisfy for a group effect.
 */
struct CreatureFilter {
    Subtype subtype = Subtype::none;
    std::uint16_t excluded_keywords = 0;
    std::uint16_t required_keywords = 0;
    static constexpr int unbounded_min = std::numeric_limits<int>::min();
    static constexpr int unbounded_max = std::numeric_limits<int>::max();
    int minimum_power = unbounded_min;
    int maximum_power = unbounded_max;
    int minimum_toughness = unbounded_min;
    int maximum_toughness = unbounded_max;

    constexpr bool filters_power() const {
        return minimum_power != unbounded_min || maximum_power != unbounded_max;
    }
    constexpr bool filters_toughness() const {
        return minimum_toughness != unbounded_min || maximum_toughness != unbounded_max;
    }
    constexpr bool matches_keywords(unsigned value) const {
        return (value & required_keywords) == required_keywords && !(value & excluded_keywords);
    }
    constexpr bool matches_power(int value) const {
        return minimum_power <= value && value <= maximum_power;
    }
    constexpr bool matches_toughness(int value) const {
        return minimum_toughness <= value && value <= maximum_toughness;
    }
};

/*!
 * @brief Select recipients for an untargeted group effect.
 * A bound player can constrain the group without targeting its members.
 *
 * Specifies whose creatures an instruction visits and how it filters the group.
 */
struct CreatureGroup {
    PlayerSelector player = PlayerSelector::opponent;
    CreatureFilter members{};
    Subtype unless_controls = Subtype::none;
    bool exclude_source = false;
    bool same_definition = false;
    bool skip_next_untap = false;
    bool declared_attackers_only = false;
    bool attacking = false;
};

enum class PredicateOp : std::uint8_t { compare, all, any, negate };
enum class PredicateField : std::uint8_t {
    controller_life, opponent_life, turn, phase, target_power, target_toughness, target_damage,
    target_counters, target_controller, target_tapped,
    controller_turn, opponent_lost_life, card_count, source_counters, source_attacking, controller_attacked, creature_died, controller_life_changed, controller_cast_spell, target_life,
    controller_life_gained_amount, controller_life_lost_amount, opponent_life_gained_amount, opponent_life_lost_amount, card_power_sum, scalar_result
};
enum class SourceCharacteristic : std::uint8_t { none, power, toughness, counters };
enum class Comparison : std::uint8_t { equal, at_least, at_most };

/*!
 * @brief Definition-time boolean expression evaluated on the live rules state.
 *
 * Leaves compare a live value with a constant. Composite nodes combine child
 * predicates to express conditions for commands and selectable modes.
 */
struct CountSelector {
    Zone zone = Zone::battlefield;
    Relation relation = Relation::own;
    std::uint8_t types = 0;
    Subtype subtype = Subtype::none;
    int minimum_power = CreatureFilter::unbounded_min;
    bool has_counter = false, exclude_source = false;
    std::uint8_t any_colors = 0;
    std::int8_t token = 0; // 0: any, 1: token, -1: nontoken
    std::uint8_t excluded_types = 0;
    bool attacking = false;
    SubtypeMask any_subtypes{};
};

struct RulePredicate {
    PredicateOp op = PredicateOp::compare;
    PredicateField field{};
    Comparison comparison{};
    std::int32_t value = 0;
    std::span<const RulePredicate> children{};
    CountSelector count{};
    std::int32_t result_slot = -1;
    constexpr bool reads_turn_history() const noexcept {
        if (op == PredicateOp::compare && (field == PredicateField::controller_attacked
            || field == PredicateField::creature_died || field == PredicateField::controller_life_changed
            || field == PredicateField::controller_cast_spell
            || field == PredicateField::controller_life_gained_amount || field == PredicateField::controller_life_lost_amount
            || field == PredicateField::opponent_life_gained_amount || field == PredicateField::opponent_life_lost_amount)) return true;
        for (const auto& child : children) if (child.reads_turn_history()) return true;
        return false;
    }
    constexpr bool reads_life_loss() const noexcept {
        if (op == PredicateOp::compare && field == PredicateField::opponent_lost_life) return true;
        for (const auto& child : children) if (child.reads_life_loss()) return true;
        return false;
    }
};

/*!
 * @brief Filters the current recipient by evaluated types and its relation to the controller.
 */
struct TypeSelector {
    std::int32_t required, excluded;
    Relation controller = Relation::any;
};

/*!
 * @brief Ordered continuous changes and their optional dynamic recipient filter.
 *
 * Shares a static sequence across cards. Applying it installs runtime rows that
 * carry the bound recipient and duration required by layer evaluation.
 */
struct LayerProgram {
    std::span<const LayerChange> changes;
    bool until_cleanup = true;
    const TypeSelector* selector = nullptr;
};

/*!
 * @brief One immutable rules instruction with its parameters and recipients.
 * Stable references point to static predicates and layer programs.
 *
 * The operation chooses how to interpret the operands. A command may bind a group,
 * a selected target or a characteristic of the source as its amount.
 */
enum class ScalarKind : std::uint8_t { count, distinct_mana_values, source_power, target_power, source_counters, conditional, result, target_toughness, payment_x };
struct ScalarExpr {
    ScalarKind kind = ScalarKind::count;
    CountSelector count{};
    std::int32_t multiplier = 1;
    const RulePredicate* condition = nullptr;
    std::int32_t when_true = 0, when_false = 0;
    bool minimum_zero = false;
    std::int32_t slot = -1;
};

// Shared immutable query: fixed characteristic filters and bounded selection.
struct LibrarySearch {
    std::uint8_t any_types = 0;
    std::span<const Subtype> subtypes{};
    bool basic = false, basic_or_subtype = false;
    int minimum_mana_value = -1, maximum_mana_value = -1;
    int minimum = 0, maximum = 1;
    Zone destination = Zone::hand;
    bool reveal = false, tapped = false, optional = false;
    int look_count = 0;
    Zone remaining_destination = Zone::absent;
    bool remaining_bottom_random = false, types_or_subtypes = false;
    int post_untap_minimum_lands = 0;
    constexpr bool valid() const {
        return minimum >= 0 && maximum >= 1 && maximum <= 8 && minimum <= maximum
            && (!basic_or_subtype || (basic && !subtypes.empty()))
            && (!types_or_subtypes || (any_types && !subtypes.empty() && !basic))
            && (look_count == 0 ? remaining_destination == Zone::absent && !remaining_bottom_random && !types_or_subtypes
                 : look_count >= 1 && look_count <= 8 && !optional
                   && (remaining_destination == Zone::graveyard || remaining_destination == Zone::exile
                       || remaining_destination == Zone::library)
                   && remaining_bottom_random == (remaining_destination == Zone::library))
            && (destination == Zone::hand || destination == Zone::graveyard || destination == Zone::exile
                || (destination == Zone::battlefield && any_types == 2 && !types_or_subtypes)
                || (destination == Zone::library && look_count && maximum == 1 && !remaining_bottom_random && !reveal))
            && (!tapped || destination == Zone::battlefield)
            && (post_untap_minimum_lands>=0 && post_untap_minimum_lands<=255)
            && (!post_untap_minimum_lands || (!look_count && maximum==1 && tapped && destination==Zone::battlefield))
            && (minimum_mana_value < 0 || maximum_mana_value < 0 || minimum_mana_value <= maximum_mana_value);
    }
};
struct Command {
    Op op = Op::none;
    std::int32_t amount = 0;
    CardKind token{};
    CreatureGroup group{};
    std::uint16_t granted_keywords = 0;
    std::int32_t toughness_delta = 0;
    Zone destination = Zone::absent;
    bool use_second_target = false;
    SourceCharacteristic source_amount = SourceCharacteristic::none;
    const LayerProgram* layers = nullptr;
    const RulePredicate* condition = nullptr;
    PlayerSelector player = PlayerSelector::automatic;
    const ScalarExpr* amount_expr = nullptr;
    const ScalarExpr* toughness_expr = nullptr;
    std::int32_t result_slot = -1;
    const LibrarySearch* search = nullptr;
    DelayedAction delay = DelayedAction::none;
    const r1::Program* semantic = nullptr; // Experimental R1 semantic body.

    constexpr bool creates_tokens() const { return token != CardKind{} || (semantic && semantic->creates_tokens); }
    template<class Visitor>
    constexpr void for_each_created_token(Visitor visitor) const {
        if (token != CardKind{}) visitor(static_cast<int>(token));
        if (semantic && semantic->creates_tokens)
            for (const auto& instruction : semantic->code)
                if (instruction.op == r1::Opcode::create_tokens) visitor(instruction.a);
    }
    // Only the synchronous operations admitted by the optional-target compiler
    // may use this helper. Automatic draw with a player target binds to it.
    constexpr bool independent_of_target(Target type) const noexcept {
        switch(op) {
        case Op::draw: return player != PlayerSelector::bound_player && !(player == PlayerSelector::automatic && type == Target::player);
        case Op::gain_life: case Op::mill: case Op::lose_life:
            return player != PlayerSelector::bound_player;
        case Op::damage: return player != PlayerSelector::bound_player && player != PlayerSelector::automatic;
        case Op::create_tokens: return true;
        default: return false;
        }
    }
};

enum class GrantedTrigger : std::uint8_t { none, opposing_death_counter, count };

/*!
 * @brief Effects granted or imposed by a supported battlefield attachment.
 */
struct AuraRule {
    Command modifier{};
    bool restrict_combat = false;
    bool skip_untap = false;
    GrantedTrigger grant = GrantedTrigger::none;
};

/*!
 * @brief Event subscription, source conditions and executable trigger instructions.
 *
 * Describes which event activates the ability and what it binds from the event.
 * A queued trigger carries runtime facts separately from this shared definition.
 */
// Shared object/actor selection at capture time. The default retains the
// original controller-only entry and cast semantics.
enum EventCardType : std::uint8_t {
    event_creature = 1, event_land = 2, event_artifact = 4,
    event_enchantment = 8, event_instant = 16, event_sorcery = 32
};
struct TriggerFilter {
    Relation controller = Relation::own;
    Relation active_player = Relation::any;
    std::uint8_t any_types = 0, excluded_types = 0;
    Subtype subtype = Subtype::none, excluded_subtype = Subtype::none;
    std::int16_t minimum_power = -1;
    bool nontoken = false;
    std::uint16_t occurrence = 0; // 0: every event, otherwise exact draw number or first/second cast in turn
    std::uint8_t any_colors = 0; // printed color bits, zero means unrestricted
    std::uint16_t minimum_count = 0; // attack declaration size, zero means unrestricted
};

struct Trigger {
    Event event;
    Command command{};
    EventBinding binding = EventBinding::none;
    std::int16_t maximum_event_power = -1;
    std::uint16_t required_event_keywords = 0;
    bool allow_own_entry = false;
    std::uint8_t own_creature_minimum_power = 0;
    bool requires_opponent_life_loss = false;
    // Additional synchronous operations share the original binding and resolution.
    std::span<const Command> continuation{};
    bool optional = false;
    TargetSpec target{};
    TriggerFilter filter{};
    const RulePredicate* condition = nullptr;
    bool once_per_turn = false;

    constexpr const Command* counter_choice() const noexcept {
        const auto& last = continuation.empty() ? command : continuation.back();
        return last.op == Op::counter_or_token ? &last : nullptr;
    }
    constexpr bool reads_semantic_source() const noexcept {
        if (command.semantic && command.semantic->reads_source_facts) return true;
        for (const auto& step : continuation) if (step.semantic && step.semantic->reads_source_facts) return true;
        return false;
    }
    constexpr bool reads_source_facts() const noexcept {
        if (reads_semantic_source()) return true;
        auto reads = [](const Command& step) {
            return step.source_amount != SourceCharacteristic::none
                || (step.op == Op::damage && step.player != PlayerSelector::automatic);
        };
        if (reads(command)) return true;
        for (const auto& step : continuation) if (reads(step)) return true;
        return false;
    }
};

inline constexpr std::array granted_triggers{
    Trigger{Event::opposing_creature_dies, {Op::plus_counter, 1}},
};
inline constexpr int first_granted_ability = 8;

// Intrinsic triggered keywords share the ordinary Trigger interpreter, but
// have a separate stable ability index from printed and aura-granted rules.
// Never renumber these indices: stack and pending snapshots store them.
struct KeywordTrigger {
    Keyword keyword;
    Trigger trigger;
};
inline constexpr int first_keyword_ability = 24;
inline constexpr std::array keyword_triggers{
    KeywordTrigger{prowess, {Event::noncreature_cast,
        {.op = Op::modify_self, .amount = 1, .toughness_delta = 1}}},
};
static_assert(first_granted_ability + 2 * granted_triggers.size() <= first_keyword_ability);
inline constexpr int delayed_batch_ability = 31;
inline constexpr Trigger delayed_batch_trigger{Event::end_step, {}};
static_assert(first_keyword_ability + keyword_triggers.size() <= delayed_batch_ability);
constexpr const KeywordTrigger* keyword_ability(int index) noexcept {
    const int offset = index - first_keyword_ability;
    return offset >= 0 && offset < static_cast<int>(keyword_triggers.size())
        ? &keyword_triggers[offset] : nullptr;
}
inline constexpr unsigned triggered_keyword_mask = [] {
    unsigned result = 0;
    for (const auto& entry : keyword_triggers) result |= entry.keyword;
    return result;
}();
constexpr bool grants_triggered_keyword(const Command& command) noexcept {
    if (command.granted_keywords & triggered_keyword_mask) return true;
    if (command.layers) {
        for (const auto& change : command.layers->changes) {
            if (change.layer == CharacteristicLayer::keyword && (change.grant & triggered_keyword_mask)) return true;
        }
    }
    return false;
}

constexpr const Trigger* granted_ability(int index) noexcept {
    const int offset = index - first_granted_ability;
    if (offset < 0 || offset / 2 >= static_cast<int>(granted_triggers.size())) return nullptr;
    return &granted_triggers[offset / 2];
}

constexpr int encode_granted_ability(GrantedTrigger grant, int owner) noexcept {
    return first_granted_ability + 2 * (static_cast<int>(grant) - 1) + owner;
}

/*!
 * @brief Native mana requirement after decoding the printed or alternative cost.
 */
struct ManaCost {
    Color color;
    std::uint8_t colored = 0;
    std::uint16_t generic = 0;
    std::array<std::uint8_t, color_count> extra{};
    constexpr bool multicolored() const { return extra != std::array<std::uint8_t, color_count>{}; }
    constexpr int required(int index) const { return extra[index] + (index == static_cast<int>(color) ? colored : 0); }
};

// Compiled alternatives contain the complete mana price for each form.
/*!
 * @brief One supported alternative payment, including its life and X components.
 *
 * Captures a selectable cost variant and its contribution to the effect amount.
 * The selected form is encoded with the action so resolution can recover it.
 */
struct PaymentForm {
    ManaCost mana;
    std::uint8_t life = 0;
    std::uint8_t generic_per_x = 0;
    std::int16_t effect_bonus = 0;
};

inline constexpr int payment_form_bits = 5;
inline constexpr int payment_form_limit = 1 << payment_form_bits;
inline constexpr int payment_x_limit = (1 << (16 - payment_form_bits)) - 1;

constexpr int payment_key(int form, int x) noexcept { return (x << payment_form_bits) | form; }
constexpr int payment_form(int key) noexcept { return key & (payment_form_limit - 1); }
constexpr int payment_bits = 16;
constexpr int mode_choice_limit = 32767;
constexpr int cast_key(int mode, int payment) noexcept { return (mode << payment_bits) | payment; }
constexpr int cast_mode(int key) noexcept { return key >> payment_bits; }
constexpr int cast_payment(int key) noexcept { return key & ((1 << payment_bits) - 1); }
constexpr int payment_x(int key) noexcept { return cast_payment(key) >> payment_form_bits; }
constexpr int activation_key(int index, int payment) noexcept { return (payment << 5) | index; }
constexpr int activation_index(int key) noexcept { return key & 31; }
constexpr int activation_payment(int key) noexcept { return key >> 5; }

constexpr bool accepts_payment(std::span<const PaymentForm> forms, int key) noexcept {
    if (forms.empty()) return key == 0;
    if (key < 0 || key != cast_payment(key) || payment_form(key) >= static_cast<int>(forms.size())) return false;
    return !payment_x(key) || forms[payment_form(key)].generic_per_x != 0;
}

constexpr ManaCost payment_cost(ManaCost fixed, std::span<const PaymentForm> forms, int key) noexcept {
    if (forms.empty()) return fixed;
    const auto& form = forms[payment_form(key)];
    auto cost = form.mana;
    cost.generic = static_cast<std::uint16_t>(cost.generic + form.generic_per_x * payment_x(key));
    return cost;
}

constexpr int payment_life(std::span<const PaymentForm> forms, int key) noexcept {
    return forms.empty() ? 0 : forms[payment_form(key)].life;
}

constexpr Command payment_command(Command command, std::span<const PaymentForm> forms, int key, bool add_x) noexcept {
    if (!forms.empty()) {
        command.amount += forms[payment_form(key)].effect_bonus;
        if (add_x) command.amount += static_cast<std::int16_t>(payment_x(key));
    }
    return command;
}

/*!
 * @brief Two directly encoded target specifications and their distinctness rule.
 */
struct SpellTargets {
    TargetSpec first{}, second{};
    bool distinct = false;
};

/*!
 * @brief Selectable spell mode with static conditions and its effect program.
 *
 * Groups a mode's effect instructions with the target requirements and condition
 * that must hold when the mode is selected.
 */
struct SpellMode {
    std::string_view name;
    SpellTargets targets;
    std::span<const Command> commands;
    const RulePredicate* condition = nullptr;
};

/*!
 * @brief Describes a mana ability's output, including an alternate amount when its
 * power threshold is met.
 */
struct ManaProduction {
    Color color = Color::count;
    std::uint8_t amount = 1;
    std::uint8_t power_threshold = 0;
    std::uint8_t enhanced_amount = 0;
    constexpr explicit operator bool() const { return color != Color::count; }
};

/*!
 * @brief Definition of an activated ability, including timing and payment data.
 *
 * Combines the ability's zone, target, costs and resolution operands. Mana-producing
 * activations also expose their output to the automatic payment planner.
 */
enum class SacrificeKind : std::uint8_t { none, creature, other_creature, self };

struct Activation {
    ManaCost cost{Color::white};
    Command command{};
    unsigned zones = battlefield_zone;
    TargetSpec target{};
    bool tap = false;
    ManaProduction mana{};
    Subtype sacrifice_subtype = Subtype::none;
    std::span<const PaymentForm> payments{};
    bool add_x_to_command = false;
    SacrificeKind sacrifice_kind = SacrificeKind::none;
    std::span<const Command> continuation{};
    bool sorcery = false, exile_self = false;

    constexpr bool fixed_payment_recipe(int key) const noexcept {
        return accepts_payment(payments,activation_payment(key))
            && !add_x_to_command && std::all_of(payments.begin(),payments.end(),[](const PaymentForm& p) {
                return !p.generic_per_x && !p.effect_bonus;
            });
    }
    constexpr bool requires_sacrifice() const noexcept {
        return sacrifice_subtype != Subtype::none || sacrifice_kind != SacrificeKind::none;
    }
};

enum class StaticRecipient : std::uint8_t { self, other_own_creatures, own_creature_spells,
    own_artifact_spells, own_instant_sorcery_spells, own_spells, own_creatures, opposing_creatures, all_creatures, all_other_creatures };
/*!
 * @brief Supported continuous modifier evaluated from battlefield facts.
 */
struct StaticRule {
    StaticRecipient recipient = StaticRecipient::self;
    std::uint8_t minimum_life = 0; // Zero means no life requirement.
    std::uint16_t required_keywords = 0;
    std::int8_t power_delta = 0, toughness_delta = 0;
    std::uint8_t generic_discount = 0;
    Color per_basic_land = Color::count;
    Subtype required_subtype = Subtype::none;
    bool characteristic_defining = false;
    std::span<const Subtype> any_subtypes{};
    std::uint16_t granted_keywords = 0;
    const RulePredicate* condition = nullptr;
    std::uint8_t any_colors = 0;
};

/*!
 * @brief Shared immutable metadata and executable instructions for one card kind.
 * Runtime cards identify a definition by ID and store their own mutable fields.
 *
 * Maps a catalog ID to the card's printed characteristics and shared rule programs.
 * A position can refer to an alternate definition for a copied permanent.
 */
// Shared intrinsic rules. Both use the same predicates and count selectors
// as commands; neither introduces a card-specific dispatch.
struct CastDiscount {
    std::uint8_t amount = 0;
    const RulePredicate* condition = nullptr;
    std::span<const CountSelector> selectors{};
    bool sum_power = false;
};
struct EntryRule {
    bool tapped = false;
    std::uint8_t plus_counters = 0;
    const RulePredicate* condition = nullptr;
};

struct Definition {
    Color color;
    std::uint8_t colored_cost = 0;
    std::uint8_t generic_cost = 0;
    Effect effect = Effect::none;
    TargetSpec target{};
    std::uint8_t power = 0;
    std::uint8_t toughness = 0;
    bool instant = false;
    std::uint16_t keywords = 0;
    std::span<const Trigger> triggers{};
    std::span<const Activation> activations{};
    std::span<const StaticRule> continuous{};
    std::uint8_t gain_replacement_bonus = 0;
    std::span<const Command> spell_commands{};
    Command immediate{};
    bool uncounterable = false;
    bool requires_attacker = false;
    bool token = false;
    std::uint8_t own_flying_discount = 0;
    Subtype subtype = Subtype::none;
    AuraRule aura{};
    std::array<std::uint8_t, color_count> extra_mana{};
    TargetSpec second_target{};
    bool discard_cost = false;
    bool artifact = false;
    std::span<const PaymentForm> payments{};
    bool add_x_to_immediate = false;
    std::span<const SpellMode> modes{};
    bool non_aura_enchantment = false;
    unsigned cast_zones = hand_zone;
    SubtypeMask additional_subtypes{};
    using ModeCombination = std::span<const std::uint16_t>;
    std::span<const ModeCombination> mode_combinations{};
    std::uint16_t minimum_targets = 0, maximum_targets = 0;
    bool target_maximum_is_x = false;
    bool enters_tapped = false;
    std::uint8_t printed_color_mask = 0; // zero: infer; bit color_count: explicitly colorless

    std::span<const CastDiscount> cast_discounts{};
    std::span<const EntryRule> entry_rules{};
    bool legendary = false;
    bool no_intrinsic_land_mana = false;
    bool distinct_fixed_targets = false;
    constexpr bool has_intrinsic_entry() const noexcept { return enters_tapped || !entry_rules.empty(); }

    constexpr unsigned colors() const noexcept {
        if (printed_color_mask) return printed_color_mask & ((1u << color_count) - 1);
        if (token) return 1u << static_cast<unsigned>(color);
        unsigned result=0;
        for (int c=0;c<color_count;++c) if (cost().required(c)) result|=1u<<c;
        return result;
    }
    // A selected payment form changes only cost, never target or resolution.
    constexpr bool fixed_payment_recipe(int key) const noexcept {
        if (!accepts_cast(key) || cast_mode(key) || payment_x(key)) return false;
        return std::all_of(payments.begin(),payments.end(),[](const PaymentForm& f){
            return !f.life && !f.generic_per_x && !f.effect_bonus;
        });
    }

    constexpr int target_limit(int key) const noexcept {
        return target_maximum_is_x ? std::min<int>(maximum_targets, payment_x(key)) : maximum_targets;
    }

    constexpr bool has_target_range() const noexcept { return maximum_targets != 0; }

    constexpr int selected_target_count(int key) const noexcept {
        return minimum_targets + cast_mode(key) - 1;
    }

    constexpr bool has_subtype(Subtype value) const noexcept {
        const auto index = static_cast<unsigned>(value);
        return index < static_cast<unsigned>(Subtype::count)
            && (subtype == value || additional_subtypes.contains(index));
    }

    /*!
     * @brief Validate a packed mode, payment and optional target count against this definition.
     */
    constexpr bool accepts_cast(int key) const noexcept {
        if (key < 0 || !cards::accepts_payment(payments, cast_payment(key))) return false;
        const int selected = cast_mode(key);
        if (has_target_range()) return selected > 0 && selected_target_count(key) <= target_limit(key);
        return modes.empty() ? selected == 0 : selected > 0 && selected <= mode_count();
    }

    constexpr int mode_count() const noexcept {
        if (has_target_range()) return maximum_targets - minimum_targets + 1;
        return static_cast<int>(mode_combinations.empty() ? modes.size() : mode_combinations.size());
    }

    /*!
     * @brief Visit selected modes in definition order with their target-slot offset.
     */
    template<class Consumer>
    constexpr void for_each_selected_mode(int key, Consumer consume) const {
        const int selected = cast_mode(key) - 1;
        if (mode_combinations.empty()) {
            consume(modes[selected], 0);
            return;
        }
        int binding = 0;
        for (const auto i : mode_combinations[selected]) {
            const auto& mode = modes[i];
            consume(mode, binding);
            if (mode.targets.first.type != Target::none) ++binding;
        }
    }

    /*!
     * @brief Return the first two target specifications for a cast key.
     */
    constexpr SpellTargets spell_targets(int key) const noexcept {
        if (has_target_range()) {
            const auto count = selected_target_count(key);
            return {count > 0 ? target : TargetSpec{}, count > 1 ? target : TargetSpec{}, count > 1};
        }
        if (modes.empty()) return {target, second_target, distinct_fixed_targets};
        if (mode_combinations.empty()) return modes[cast_mode(key) - 1].targets;
        SpellTargets targets;
        for_each_selected_mode(key, [&](const SpellMode& mode, int binding) {
            if (mode.targets.first.type != Target::none) {
                if (binding == 1) targets.second = mode.targets.first;
                else if (!binding) targets.first = mode.targets.first;
            }
        });
        return targets;
    }

    /*!
     * @brief Count bindings for a compound mode or variable target group.
     */
    constexpr int spell_binding_count(int key) const noexcept {
        if (has_target_range()) return selected_target_count(key);
        if (mode_combinations.empty()) return 0;
        int count = 0;
        for_each_selected_mode(key, [&](const SpellMode& mode, int) { count += mode.targets.first.type != Target::none; });
        return count;
    }

    constexpr TargetSpec spell_binding(int key, int slot) const noexcept {
        if (has_target_range()) return target;
        TargetSpec spec;
        for_each_selected_mode(key, [&](const SpellMode& mode, int binding) {
            if (mode.targets.first.type != Target::none && binding == slot) spec = mode.targets.first;
        });
        return spec;
    }

    /*!
     * @brief Tell whether casting needs a sequence of target choices before payment.
     */
    constexpr bool uses_target_draft(int key) const noexcept {
        return spell_binding_count(key) > (has_target_range() ? 0 : 2);
    }

    constexpr int maximum_extra_bindings() const noexcept {
        if (has_target_range()) return std::max(0, maximum_targets - 2);
        int maximum = 0;
        for (int choice = 1; !mode_combinations.empty() && choice <= mode_count(); ++choice) {
            const auto extra = spell_binding_count(cast_key(choice, 0)) - 2;
            if (extra > maximum) maximum = extra;
        }
        return maximum;
    }

    constexpr bool has_second_target() const noexcept {
        if (maximum_targets > 1) return true;
        if (second_target.type != Target::none) return true;
        if (!mode_combinations.empty()) {
            for (int choice = 1; choice <= mode_count(); ++choice) {
                if (spell_targets(cast_key(choice, 0)).second.type != Target::none) return true;
            }
        }
        for (const auto& mode : modes) {
            if (mode.targets.second.type != Target::none) return true;
        }
        return false;
    }

    constexpr bool enchantment() const noexcept {
        return effect == Effect::aura || non_aura_enchantment;
    }

    /*!
     * @brief Inspect commands from this definition to derive required runtime features.
     */
    template<class Predicate>
    constexpr bool any_command(Predicate matches) const noexcept {
        if (matches(immediate)) return true;
        for (const auto& trigger : triggers) {
            if (matches(trigger.command)) return true;
            for (const auto& command : trigger.continuation) if (matches(command)) return true;
        }
        for (const auto& ability : activations) {
            if (matches(ability.command)) return true;
            for (const auto& command : ability.continuation) if (matches(command)) return true;
        }
        for (const auto& command : spell_commands) if (matches(command)) return true;
        for (const auto& mode : modes) {
            for (const auto& command : mode.commands) if (matches(command)) return true;
        }
        return false;
    }

    constexpr Command paid_command(int key) const noexcept {
        return payment_command(immediate, payments, key, add_x_to_immediate);
    }

    constexpr bool land() const { return effect == Effect::none; }
    constexpr bool intrinsic_land_mana() const {
        if (!land() || no_intrinsic_land_mana) return false;
        for (const auto& ability : activations) if (ability.mana) return false;
        return true;
    }
    // Native action keys index all activated abilities; model mana recipes
    // are indexed only among mana abilities, not ordinary stack abilities.
    constexpr int mana_recipe_index(int index) const noexcept {
        if (index < 0 || static_cast<std::size_t>(index) >= activations.size() || !activations[index].mana) return -1;
        int ordinal=0;
        for (int i=0;i<index;++i) if (activations[i].mana) ++ordinal;
        return ordinal;
    }
    constexpr ManaCost cost() const { return {color, colored_cost, generic_cost, extra_mana}; }
    constexpr bool requires_library() const {
        return any_command([](Command cmd) { return reads_library(cmd.op) || (cmd.semantic && cmd.semantic->reads_library); });
    }
    constexpr bool creates_tokens() const {
        return any_command([](Command cmd) { return cmd.creates_tokens(); });
    }
    constexpr bool can_grant_keywords() const {
        return any_command([](Command cmd) { return cmd.granted_keywords != 0 || (cmd.semantic && cmd.semantic->grants_keywords); });
    }
    constexpr bool can_modify_toughness() const {
        return any_command([](Command cmd) { return cmd.toughness_delta != 0 || cmd.toughness_expr || (cmd.semantic && cmd.semantic->modifies_toughness); });
    }
};

inline constexpr Trigger guardian_triggers[]{{Event::self_enters, {Op::gain_life, 4}}};
inline constexpr Trigger priest_triggers[]{{Event::life_gained, {Op::plus_counter, 1}}};
inline constexpr Trigger orator_triggers[]{{Event::other_creature_enters, {Op::gain_life, 1}}};
inline constexpr Trigger seer_triggers[]{{Event::self_enters, {Op::draw, 1}}};
inline constexpr Trigger gang_leader_triggers[]{{Event::self_enters, {Op::create_tokens, 2, CardKind::goblin_token}}};
inline constexpr Trigger cadet_triggers[]{{Event::becomes_blocked, {Op::create_tokens, 1, CardKind::goblin_token}}};
inline constexpr Trigger warleader_triggers[]{
    {Event::attacks, {Op::create_attacking_tokens, 2, CardKind::cat_token}, EventBinding::player}
};
inline constexpr Trigger siege_dragon_triggers[]{
    {Event::self_enters, {.op = Op::destroy_group, .group = {.members = {.subtype = Subtype::wall}}}},
    {Event::attacks, {.op = Op::damage_group, .amount = 2, .group = {
        PlayerSelector::bound_player, {.excluded_keywords = flying}, Subtype::wall}}, EventBinding::player},
};
inline constexpr Trigger runes_triggers[]{{Event::self_enters, {Op::scry, 1}}};
inline constexpr Trigger octoprophet_triggers[]{{Event::self_enters, {Op::scry, 2}}};
inline constexpr Trigger windreader_triggers[]{
    {.event = Event::any_creature_attacks, .command = {Op::draw, 1},
        .required_event_keywords = flying, .optional = true},
};
inline constexpr Trigger world_shaper_triggers[]{
    {.event = Event::attacks, .command = {Op::mill, 3}, .optional = true},
    {Event::self_dies, {Op::return_lands}},
};
inline constexpr Trigger archer_triggers[]{
    {.event = Event::self_enters, .command = {Op::damage, 1}, .target = Target::player_or_creature},
};
inline constexpr Trigger rakshasa_triggers[]{
    {.event = Event::self_enters, .command = {Op::damage_by_land_count}, .target = {Target::player, Relation::opposing}},
};
inline constexpr Trigger riddlemaster_triggers[]{
    {.event = Event::self_enters, .command = {.op = Op::move_target, .destination = Zone::hand},
        .optional = true, .target = {Target::creature, Relation::opposing}},
};
inline constexpr Trigger indrik_triggers[]{
    {.event = Event::self_enters, .command = {Op::fight_target}, .optional = true, .target = {Target::creature, Relation::opposing}},
};
inline constexpr Trigger demon_triggers[]{
    {Event::combat_damage_player, {Op::force_sacrifice, 1}, EventBinding::player},
};
inline constexpr Trigger sengir_triggers[]{
    {Event::damaged_creature_dies, {Op::plus_counter, 1}},
};
inline constexpr StaticRule trashmaster_rules[]{
    {.recipient = StaticRecipient::other_own_creatures, .power_delta = 1, .toughness_delta = 1,
        .required_subtype = Subtype::goblin},
};
inline constexpr Activation trashmaster_abilities[]{
    {.command = {Op::destroy_permanent}, .target = Target::artifact, .sacrifice_subtype = Subtype::goblin},
};
inline constexpr Trigger raid_triggers[]{{Event::own_creature_attacks, {Op::damage_event_subject, 1}, EventBinding::player, 2}};
inline constexpr Trigger battledriver_triggers[]{
    {Event::other_creature_enters, {.op = Op::modify_event_creature, .amount = 2, .granted_keywords = haste},
        EventBinding::creature}
};
inline constexpr Trigger waterknot_triggers[]{{Event::self_enters, {Op::tap_attached}}};
inline constexpr Activation delver_abilities[]{{{Color::green, 1, 3}, {Op::plus_counter, 1}}};
inline constexpr Activation ravager_abilities[]{{{Color::red, 1, 0}, {Op::modify_self, 1}}};
inline constexpr Activation opportunist_abilities[]{{{Color::black, 1, 6}, {Op::drain_life, 2}}};
inline constexpr Activation skeleton_abilities[]{{{Color::black, 1, 2}, {Op::return_self}, zone_bit(Zone::graveyard)}};
inline constexpr Activation inquisitor_abilities[]{{{Color::white, 1, 2}, {.op = Op::modify_self, .granted_keywords = first_strike}}};
inline constexpr Activation tunneler_abilities[]{
    {.command = {.op = Op::modify_target, .granted_keywords = unblockable},
     .target = {Target::creature, Relation::any, 2}, .tap = true}
};
inline constexpr Activation serpent_abilities[]{{{Color::blue, 2, 5}, {.op = Op::modify_self, .granted_keywords = unblockable}}};
inline constexpr Activation mystic_abilities[]{{.tap = true, .mana = {Color::green}}};
inline constexpr auto caryatid_abilities = [] {
    std::array<Activation, color_count> abilities{};
    for (int c = 0; c < color_count; ++c) {
        abilities[c].tap = true;
        abilities[c].mana = {static_cast<Color>(c), 1, 4, 2};
    }
    return abilities;
}();
inline constexpr Trigger stray_triggers[]{
    {Event::self_enters, {.op = Op::counter_group, .amount = 1,
        .group = {.player = PlayerSelector::controller, .exclude_source = true, .same_definition = true}}},
};
inline constexpr Trigger packhunter_triggers[]{
    {Event::self_enters, {.op = Op::counter_group, .amount = 2,
        .group = {.player = PlayerSelector::controller, .exclude_source = true, .same_definition = true}}},
};
inline constexpr Trigger ceratops_triggers[]{
    {Event::attacks, {.op = Op::modify_group, .group = {.player = PlayerSelector::controller, .exclude_source = true},
        .granted_keywords = double_strike}},
};
inline constexpr Trigger shaman_triggers[]{
    {.event = Event::other_creature_enters, .command = {.op = Op::modify_self, .amount = 1, .toughness_delta = 1},
     .required_event_keywords = flying, .allow_own_entry = true},
};
inline constexpr Trigger brontodon_triggers[]{
    {Event::attacks, {.op = Op::modify_self_by_land_count, .amount = 1, .toughness_delta = 1}},
};
inline constexpr Trigger phoenix_triggers[]{{Event::self_dies, {Op::return_dead_source}}};
inline constexpr Trigger cullblade_triggers[]{{Event::opposing_creature_dies, {Op::plus_counter, 1}}};
inline constexpr Trigger majesty_triggers[]{
    {.event = Event::upkeep, .command = {Op::draw, 1}, .own_creature_minimum_power = 4},
};
inline constexpr Command commander_followup[]{{Op::draw, 1}};
inline constexpr Trigger commander_triggers[]{
    {.event = Event::other_creature_enters, .command = {Op::gain_life, 1}, .maximum_event_power = 2,
     .continuation = commander_followup},
};
inline constexpr Trigger djinn_triggers[]{
    {Event::noncreature_cast, {.op = Op::modify_group, .amount = 1, .group = {.player = PlayerSelector::controller},
        .toughness_delta = 1}},
};
inline constexpr Trigger gorger_triggers[]{
    {.event = Event::end_step, .command = {Op::plus_counter, 1}, .requires_opponent_life_loss = true},
};
inline constexpr Trigger angelic_guardian_triggers[]{
    {Event::own_attack_group, {.op = Op::modify_group,
        .group = {.player = PlayerSelector::controller, .declared_attackers_only = true}, .granted_keywords = indestructible}},
};
inline constexpr StaticRule vitality_rules[]{{.minimum_life = 25, .power_delta = 2, .toughness_delta = 2}};
inline constexpr StaticRule nightmare_rules[]{
    {.power_delta = 1, .toughness_delta = 1, .per_basic_land = Color::black, .characteristic_defining = true},
};
inline constexpr StaticRule drake_rules[]{
    {.recipient = StaticRecipient::other_own_creatures, .required_keywords = flying, .power_delta = 1},
};
inline constexpr StaticRule warden_rules[]{
    {.recipient = StaticRecipient::own_creature_spells, .required_keywords = flying, .generic_discount = 1},
};

inline constexpr Command storm_strike_commands[]{
    {.op = Op::modify_target, .amount = 1, .granted_keywords = first_strike}, {Op::scry, 1},
};
inline constexpr Command bond_of_discipline_commands[]{
    {Op::tap_group}, {.op = Op::modify_group, .group = {.player = PlayerSelector::controller}, .granted_keywords = lifelink},
};
inline constexpr Command bad_deal_commands[]{{Op::draw, 2}, {Op::force_discard, 2}, {Op::both_lose_life, 2}};

constexpr std::int32_t printed_permanent_types(const Definition& def) noexcept {
    return (def.effect == Effect::creature ? creature_type : 0) | (def.land() ? land_type : 0)
        | (def.artifact ? artifact_type : 0) | (def.enchantment() ? enchantment_type : 0);
}

constexpr const Definition& definition(int id);

#include "generated/rule_definitions.inc"

inline constexpr auto unlinked_catalog = [] {
    std::array<Definition, static_cast<int>(CardKind::count) - 1> rows{{
    {Color::red},                                                   // Mountain
    {Color::blue},                                                  // Island
    {.color = Color::red, .colored_cost = 1, .effect = Effect::command,
        .target = Target::player_or_creature, .instant = true, .immediate = {Op::damage, 2}},
    rule_counterspell,
    {Color::white},                                                 // Plains
    {Color::black},                                                 // Swamp
    {Color::green},                                                 // Forest
    {Color::white, 2, 3, Effect::creature, Target::none, 4, 4, false, flying | vigilance},
    {.color = Color::white, .colored_cost = 1, .generic_cost = 1, .effect = Effect::aura, .target = Target::creature,
        .aura = {.restrict_combat = true}},
    {Color::blue, 1, 1, Effect::creature, Target::none, 1, 3},        // Sworn Guardian
    {Color::red, 1, 1, Effect::creature, Target::none, 2, 1, false, haste},
    {Color::green, 2, 3, Effect::creature, Target::none, 4, 4, false, reach | vigilance},
    {Color::white, 1, 1, Effect::creature, Target::none, 1, 1, false, double_strike},
    {Color::black, 1, 0, Effect::creature, Target::none, 1, 1, false, deathtouch},
    {Color::white, 2, 3, Effect::creature, Target::none, 3, 4, false, 0,
        guardian_triggers},
    {Color::white, 1, 1, Effect::creature, Target::none, 1, 1, false, 0,
        priest_triggers},
    {Color::white, 1, 1, Effect::creature, Target::none, 2, 2, false, 0,
        orator_triggers},
    {Color::white, 1, 2, Effect::creature, Target::none, 2, 2, false, flying, {}, {}, vitality_rules, 1},
    {Color::green, 1, 0, Effect::creature, Target::none, 1, 1, false, 0, {},
        delver_abilities},
    {Color::red, 1, 2, Effect::creature, Target::none, 0, 4, false, 0, {},
        ravager_abilities},
    rule_opt,
    {Color::green, 1, 2, Effect::creature, Target::none, 4, 2, false, trample},
    {Color::red, 2, 4, Effect::creature, Target::none, 4, 4, false, flying | haste},
    {Color::green, 5, 0, Effect::creature, Target::none, 10, 10},
    {Color::green, 2, 2, Effect::creature, Target::none, 4, 4},
    {.color = Color::blue, .colored_cost = 1, .effect = Effect::command, .target = Target::creature,
        .instant = true, .immediate = {.op = Op::move_target, .destination = Zone::hand}},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 1, .effect = Effect::command,
        .target = Target::creature, .instant = true, .immediate = {Op::destroy}},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 1, .effect = Effect::command,
        .target = {Target::creature, Relation::any, 2}, .instant = true, .immediate = {Op::destroy}},
    {.color = Color::green, .colored_cost = 1, .effect = Effect::command, .target = {Target::creature, Relation::own},
        .instant = true, .immediate = {Op::counter_and_untap, 1}},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 4, .effect = Effect::command,
        .target = Target::player_or_creature, .instant = true, .immediate = {Op::damage, 6}, .uncounterable = true},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 2, .effect = Effect::creature,
        .power = 2, .toughness = 1, .keywords = flying, .triggers = seer_triggers},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature,
        .power = 2, .toughness = 1, .activations = opportunist_abilities},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 2, .effect = Effect::creature,
        .power = 2, .toughness = 2, .triggers = gang_leader_triggers, .subtype = Subtype::goblin},
    {.color = Color::red, .colored_cost = 1, .generic_cost = 2, .effect = Effect::command,
        .immediate = {Op::create_tokens_from_graveyard_count, 2, CardKind::goblin_token}},
    {.color = Color::red, .colored_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .triggers = cadet_triggers, .subtype = Subtype::goblin},
    {.color = Color::white, .colored_cost = 1, .generic_cost = 4, .effect = Effect::command, .instant = true,
        .immediate = {Op::create_tokens, 3, CardKind::spirit_token}, .requires_attacker = true},
    {.color = Color::red, .effect = Effect::creature, .power = 1, .toughness = 1, .token = true, .subtype = Subtype::goblin},
    {.color = Color::white, .effect = Effect::creature, .power = 1, .toughness = 1, .keywords = flying, .token = true},
    {.color = Color::white, .colored_cost = 2, .generic_cost = 2, .effect = Effect::creature, .power = 4, .toughness = 4,
        .triggers = warleader_triggers},
    {.color = Color::white, .effect = Effect::creature, .power = 1, .toughness = 1, .keywords = lifelink, .token = true},
    {.color = Color::red, .colored_cost = 1, .generic_cost = 2, .effect = Effect::command, .instant = true,
        .immediate = {.op = Op::modify_group, .amount = 2, .group = {.player = PlayerSelector::controller}}},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 2, .effect = Effect::command,
        .immediate = {Op::draw, 2}, .own_flying_discount = 1},
    {.color = Color::blue, .colored_cost = 3, .generic_cost = 4, .effect = Effect::command, .target = Target::player,
        .immediate = {Op::draw, 7}},
    {.color = Color::black, .colored_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 2,
        .activations = skeleton_abilities},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 5, .effect = Effect::creature, .power = 5, .toughness = 5,
        .keywords = flying, .triggers = siege_dragon_triggers},
    {.color = Color::blue, .colored_cost = 1, .effect = Effect::creature, .toughness = 4, .keywords = defender,
        .triggers = runes_triggers, .subtype = Subtype::wall},
    {.color = Color::red, .colored_cost = 1, .generic_cost = 2, .effect = Effect::permanent, .triggers = raid_triggers, .non_aura_enchantment = true},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 2, .effect = Effect::creature, .power = 3, .toughness = 3,
        .triggers = battledriver_triggers},
    {.color = Color::white, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature, .power = 2, .toughness = 2,
        .activations = inquisitor_abilities},
    {.color = Color::red, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .activations = tunneler_abilities, .subtype = Subtype::goblin},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 4, .effect = Effect::creature, .power = 4, .toughness = 6,
        .activations = serpent_abilities},
    {.color = Color::white, .colored_cost = 1, .effect = Effect::command,
        .target = {Target::creature, Relation::own, -1, true}, .instant = true,
        .immediate = {.op = Op::modify_target, .amount = 2, .toughness_delta = 2}},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 1, .effect = Effect::command,
        .target = {Target::creature, Relation::own}, .instant = true,
        .immediate = {.op = Op::modify_target, .granted_keywords = hexproof, .toughness_delta = 3}},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 1, .effect = Effect::command, .target = Target::creature,
        .instant = true, .immediate = {.op = Op::modify_target, .amount = 2, .granted_keywords = indestructible}},
    {.color = Color::black, .colored_cost = 1, .effect = Effect::command, .target = Target::creature,
        .instant = true, .immediate = {.op = Op::modify_target_by_graveyard_count, .amount = -1, .toughness_delta = -1}},
    {.color = Color::red, .colored_cost = 1, .effect = Effect::program, .target = Target::creature, .instant = true,
        .spell_commands = storm_strike_commands},
    {.color = Color::white, .colored_cost = 2, .generic_cost = 3, .effect = Effect::aura, .target = Target::creature,
        .aura = {.modifier = {.amount = 3, .granted_keywords = flying, .toughness_delta = 3}}},
    {.color = Color::green, .colored_cost = 2, .generic_cost = 4, .effect = Effect::aura, .target = Target::creature,
        .instant = true, .aura = {.modifier = {.amount = 5, .granted_keywords = trample, .toughness_delta = 5}}},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 1, .effect = Effect::aura, .target = Target::creature,
        .triggers = waterknot_triggers, .aura = {.skip_untap = true}},
    {.color = Color::white, .colored_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .keywords = lifelink, .triggers = stray_triggers},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 3, .effect = Effect::creature, .power = 3, .toughness = 3,
        .keywords = trample, .triggers = packhunter_triggers},
    {.color = Color::white, .colored_cost = 2, .generic_cost = 5, .effect = Effect::creature, .power = 3, .toughness = 3,
        .keywords = double_strike, .triggers = ceratops_triggers},
    {.color = Color::white, .colored_cost = 1, .generic_cost = 4, .effect = Effect::program,
        .spell_commands = bond_of_discipline_commands},
    rule_supreme_verdict,
    {.color = Color::green, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .activations = mystic_abilities},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .activations = caryatid_abilities},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 5, .effect = Effect::creature, .keywords = flying,
        .continuous = nightmare_rules},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 4, .effect = Effect::creature, .power = 3, .toughness = 3,
        .keywords = flying, .continuous = drake_rules},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 2, .effect = Effect::creature, .power = 2, .toughness = 2,
        .keywords = flying, .continuous = warden_rules},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature, .power = 2, .toughness = 1,
        .triggers = shaman_triggers},
    {.color = Color::green, .colored_cost = 2, .generic_cost = 5, .effect = Effect::creature, .power = 7, .toughness = 7,
        .keywords = trample, .triggers = brontodon_triggers},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 2, .effect = Effect::command, .target = Target::player,
        .immediate = {.op = Op::tap_group, .group = {.player = PlayerSelector::bound_player, .skip_next_untap = true}}},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 3, .effect = Effect::creature, .power = 2, .toughness = 2,
        .keywords = forced_block},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 4, .effect = Effect::creature, .power = 5, .toughness = 3,
        .keywords = flying, .triggers = phoenix_triggers},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 1, .effect = Effect::creature,
        .power = 1, .toughness = 1, .triggers = cullblade_triggers},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 2, .effect = Effect::permanent, .triggers = majesty_triggers, .non_aura_enchantment = true},
    {.color = Color::white, .colored_cost = 2, .generic_cost = 4, .effect = Effect::creature, .power = 1, .toughness = 4,
        .triggers = commander_triggers},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 3, .effect = Effect::creature, .power = 4, .toughness = 3,
        .keywords = flying, .triggers = djinn_triggers},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 1, .effect = Effect::creature, .power = 1, .toughness = 1,
        .keywords = flying, .triggers = gorger_triggers},
    {.color = Color::white, .colored_cost = 2, .generic_cost = 4, .effect = Effect::creature, .power = 5, .toughness = 5,
        .keywords = flying, .triggers = angelic_guardian_triggers},
    {.color = Color::blue, .colored_cost = 1, .generic_cost = 3, .effect = Effect::creature, .power = 3, .toughness = 3,
        .triggers = octoprophet_triggers},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 1, .effect = Effect::command,
        .target = {Target::creature, Relation::own}, .immediate = {Op::creature_deals_damage},
        .second_target = {Target::creature, Relation::opposing}},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 1, .effect = Effect::creature, .power = 5, .toughness = 5,
        .discard_cost = true},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 5, .effect = Effect::creature, .power = 3, .toughness = 7,
        .keywords = flying, .triggers = windreader_triggers},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 3, .effect = Effect::creature, .power = 3, .toughness = 3,
        .triggers = world_shaper_triggers},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 3, .effect = Effect::creature, .power = 3, .toughness = 3,
        .triggers = archer_triggers},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 3, .effect = Effect::creature, .power = 5, .toughness = 5,
        .keywords = cant_block, .triggers = rakshasa_triggers},
    {.color = Color::blue, .colored_cost = 2, .generic_cost = 4, .effect = Effect::creature, .power = 5, .toughness = 5,
        .keywords = flying, .triggers = riddlemaster_triggers},
    {.color = Color::green, .colored_cost = 1, .generic_cost = 5, .effect = Effect::creature, .power = 4, .toughness = 4,
        .triggers = indrik_triggers},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 4, .effect = Effect::program,
        .spell_commands = bad_deal_commands},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 5, .effect = Effect::creature, .power = 7, .toughness = 7,
        .keywords = flying | trample, .triggers = demon_triggers},
    {.color = Color::red, .colored_cost = 2, .generic_cost = 2, .effect = Effect::creature, .power = 3, .toughness = 3,
        .activations = trashmaster_abilities, .continuous = trashmaster_rules, .subtype = Subtype::goblin},
    {.color = Color::black, .colored_cost = 1, .generic_cost = 1, .effect = Effect::aura, .target = Target::creature,
        .aura = {.modifier = {.granted_keywords = lifelink}, .grant = GrantedTrigger::opposing_death_counter}},
    {.color = Color::black, .colored_cost = 2, .generic_cost = 3, .effect = Effect::creature, .power = 4, .toughness = 4,
        .keywords = flying, .triggers = sengir_triggers},
#define CARDS_SHARED_CARD(id) rule_##id,
#include "generated/rule_card_order.inc"
#undef CARDS_SHARED_CARD
    }};
    // Complete legacy subtype memberships from the existing reference entity catalog.
    // The generated definitions already carry their own full subtype masks.
    const auto add = [&](CardKind kind, Subtype subtype) {
        auto& row = rows[static_cast<int>(kind) - 1];
        row.additional_subtypes = row.additional_subtypes | subtype_bit(subtype);
    };
    add(CardKind::mountain, Subtype::mountain);
    add(CardKind::island, Subtype::island);
    add(CardKind::plains, Subtype::plains);
    add(CardKind::swamp, Subtype::swamp);
    add(CardKind::forest, Subtype::forest);
    add(CardKind::serra_angel, Subtype::angel);
    add(CardKind::pacifism, Subtype::aura);
    add(CardKind::sworn_guardian, Subtype::merfolk);
    add(CardKind::sworn_guardian, Subtype::warrior);
    add(CardKind::nest_robber, Subtype::dinosaur);
    add(CardKind::sentinel_spider, Subtype::spider);
    add(CardKind::fencing_ace, Subtype::human);
    add(CardKind::fencing_ace, Subtype::soldier);
    add(CardKind::typhoid_rats, Subtype::rat);
    add(CardKind::spiritual_guardian, Subtype::spirit);
    add(CardKind::hallowed_priest, Subtype::cleric);
    add(CardKind::hallowed_priest, Subtype::human);
    add(CardKind::impassioned_orator, Subtype::cleric);
    add(CardKind::impassioned_orator, Subtype::human);
    add(CardKind::angel_of_vitality, Subtype::angel);
    add(CardKind::jungle_delver, Subtype::merfolk);
    add(CardKind::jungle_delver, Subtype::warrior);
    add(CardKind::molten_ravager, Subtype::elemental);
    add(CardKind::wildwood_patrol, Subtype::centaur);
    add(CardKind::wildwood_patrol, Subtype::scout);
    add(CardKind::volcanic_dragon, Subtype::dragon);
    add(CardKind::gigantosaurus, Subtype::dinosaur);
    add(CardKind::rumbling_baloth, Subtype::beast);
    add(CardKind::cloudkin_seer, Subtype::elemental);
    add(CardKind::cloudkin_seer, Subtype::wizard);
    add(CardKind::vampire_opportunist, Subtype::vampire);
    add(CardKind::goblin_gang_leader, Subtype::warrior);
    add(CardKind::spirit_token, Subtype::spirit);
    add(CardKind::leonin_warleader, Subtype::cat);
    add(CardKind::leonin_warleader, Subtype::soldier);
    add(CardKind::cat_token, Subtype::cat);
    add(CardKind::sanitarium_skeleton, Subtype::skeleton);
    add(CardKind::siege_dragon, Subtype::dragon);
    add(CardKind::ogre_battledriver, Subtype::warrior);
    add(CardKind::moorland_inquisitor, Subtype::human);
    add(CardKind::moorland_inquisitor, Subtype::soldier);
    add(CardKind::goblin_tunneler, Subtype::rogue);
    add(CardKind::frilled_sea_serpent, Subtype::serpent);
    add(CardKind::angelic_reward, Subtype::aura);
    add(CardKind::epic_proportions, Subtype::aura);
    add(CardKind::waterknot, Subtype::aura);
    add(CardKind::charmed_stray, Subtype::cat);
    add(CardKind::baloth_packhunter, Subtype::beast);
    add(CardKind::goring_ceratops, Subtype::dinosaur);
    add(CardKind::woodland_mystic, Subtype::druid);
    add(CardKind::woodland_mystic, Subtype::elf);
    add(CardKind::ilysian_caryatid, Subtype::plant);
    add(CardKind::nightmare, Subtype::horse);
    add(CardKind::nightmare, Subtype::nightmare);
    add(CardKind::windstorm_drake, Subtype::drake);
    add(CardKind::warden_of_evos_isle, Subtype::bird);
    add(CardKind::warden_of_evos_isle, Subtype::wizard);
    add(CardKind::waterkin_shaman, Subtype::elemental);
    add(CardKind::waterkin_shaman, Subtype::shaman);
    add(CardKind::rampaging_brontodon, Subtype::dinosaur);
    add(CardKind::prized_unicorn, Subtype::unicorn);
    add(CardKind::immortal_phoenix, Subtype::phoenix);
    add(CardKind::malakir_cullblade, Subtype::vampire);
    add(CardKind::malakir_cullblade, Subtype::warrior);
    add(CardKind::inspiring_commander, Subtype::human);
    add(CardKind::inspiring_commander, Subtype::soldier);
    add(CardKind::soulblade_djinn, Subtype::djinn);
    add(CardKind::savage_gorger, Subtype::vampire);
    add(CardKind::angelic_guardian, Subtype::angel);
    add(CardKind::octoprophet, Subtype::octopus);
    add(CardKind::mardu_outrider, Subtype::orc);
    add(CardKind::mardu_outrider, Subtype::warrior);
    add(CardKind::windreader_sphinx, Subtype::sphinx);
    add(CardKind::world_shaper, Subtype::merfolk);
    add(CardKind::world_shaper, Subtype::shaman);
    add(CardKind::skeleton_archer, Subtype::archer);
    add(CardKind::skeleton_archer, Subtype::skeleton);
    add(CardKind::soulhunter_rakshasa, Subtype::demon);
    add(CardKind::riddlemaster_sphinx, Subtype::sphinx);
    add(CardKind::affectionate_indrik, Subtype::beast);
    add(CardKind::demon_of_loathing, Subtype::demon);
    add(CardKind::goblin_trashmaster, Subtype::warrior);
    add(CardKind::eternal_thirst, Subtype::aura);
    add(CardKind::sengir_vampire, Subtype::vampire);
    return rows;
}();

// Opt-in only. A complete staged R1 catalog must supply the compiled
// program module and typed wrapper substitutions. The default engine retains
// the exact original generated table. No runtime dispatch or extra allocation
// is required to select the catalog.
#ifdef CARDS_R1_LINKED_CATALOG
#include "rules/semantic_catalog.hpp"
#include "generated/r1_linked_catalog.inc"
inline constexpr auto catalog = r1_linked::make_catalog();
#else
inline constexpr const auto& catalog = unlinked_catalog;
#endif

constexpr const Definition& definition(int id) { return catalog[id - 1]; }
constexpr bool matches_library_search(const LibrarySearch& query, int id) noexcept {
    if (!valid_definition(id)) return false;
    const auto& def = definition(id);
    if (def.token) return false;
    const auto permanent_types = printed_permanent_types(def);
    const auto types = permanent_types ? permanent_types : def.instant ? event_instant : event_sorcery;
    if (!query.types_or_subtypes && query.any_types && !(types & query.any_types)) return false;
    const bool basic = id == static_cast<int>(CardKind::plains) || id == static_cast<int>(CardKind::island)
        || id == static_cast<int>(CardKind::swamp) || id == static_cast<int>(CardKind::mountain)
        || id == static_cast<int>(CardKind::forest);
    bool subtype = false;
    for (auto value : query.subtypes) subtype |= def.has_subtype(value);
    if (query.types_or_subtypes ? !(types & query.any_types) && !subtype
            : query.basic_or_subtype ? !(basic || subtype)
            : ((query.basic && !basic) || (!query.subtypes.empty() && !subtype))) return false;
    int mana = def.cost().generic;
    for (int c = 0; c < color_count; ++c) mana += def.cost().required(c);
    return (query.minimum_mana_value < 0 || mana >= query.minimum_mana_value)
        && (query.maximum_mana_value < 0 || mana <= query.maximum_mana_value);
}
constexpr const LibrarySearch* library_search_spec(const Definition& def, int pc) noexcept {
    if (pc > 0) return def.effect == Effect::program && static_cast<std::size_t>(pc) <= def.spell_commands.size()
        ? def.spell_commands[pc - 1].search : nullptr;
    if (pc <= -1 && pc >= -32) {
        const auto i = -pc - 1;
        return static_cast<std::size_t>(i) < def.triggers.size() ? def.triggers[i].command.search : nullptr;
    }
    if (pc <= -33 && pc >= -64) {
        const auto i = -pc - 33;
        return static_cast<std::size_t>(i) < def.activations.size() ? def.activations[i].command.search : nullptr;
    }
    return nullptr;
}
constexpr bool observes_damage(const Definition& card) {
    for (const auto& trigger : card.triggers) if (trigger.event == Event::damaged_creature_dies) return true;
    return false;
}

inline constexpr std::array<std::string_view, catalog.size()> names{
    "Mountain", "Island", "Shock", rule_counterspell_name, "Plains", "Swamp", "Forest",
    "Serra Angel", "Pacifism", "Sworn Guardian", "Nest Robber", "Sentinel Spider", "Fencing Ace", "Typhoid Rats",
    "Spiritual Guardian", "Hallowed Priest", "Impassioned Orator", "Angel of Vitality", "Jungle Delver",
    "Molten Ravager", rule_opt_name,
    "Wildwood Patrol", "Volcanic Dragon", "Gigantosaurus", "Rumbling Baloth",
    "Unsummon", "Murder", "Cruel Cut", "Stony Strength", "Inescapable Blaze", "Cloudkin Seer", "Vampire Opportunist",
    "Goblin Gang Leader", "Goblin Gathering", "Tin Street Cadet", "Confront the Assault", "Goblin", "Spirit",
    "Leonin Warleader", "Cat",
    "Burn Bright", "Winged Words", "Overflowing Insight", "Sanitarium Skeleton",
    "Siege Dragon", "Wall of Runes", "Raid Bombardment", "Ogre Battledriver", "Moorland Inquisitor",
    "Goblin Tunneler", "Frilled Sea Serpent", "Tactical Advantage", "Glint", "Unlikely Aid", "Compound Fracture",
    "Storm Strike", "Angelic Reward", "Epic Proportions", "Waterknot",
    "Charmed Stray", "Baloth Packhunter", "Goring Ceratops", "Bond of Discipline", rule_supreme_verdict_name,
    "Woodland Mystic", "Ilysian Caryatid",
    "Nightmare", "Windstorm Drake", "Warden of Evos Isle", "Waterkin Shaman", "Rampaging Brontodon",
    "Sleep", "Prized Unicorn",
    "Immortal Phoenix", "Malakir Cullblade", "Colossal Majesty", "Inspiring Commander",
    "Soulblade Djinn", "Savage Gorger", "Angelic Guardian",
    "Octoprophet",
    "Rabid Bite", "Mardu Outrider",
    "Windreader Sphinx", "World Shaper",
    "Skeleton Archer", "Soulhunter Rakshasa", "Riddlemaster Sphinx", "Affectionate Indrik",
    "Bad Deal", "Demon of Loathing",
    "Goblin Trashmaster",
    "Eternal Thirst",
    "Sengir Vampire",
#define CARDS_SHARED_CARD(id) rule_##id##_name,
#include "generated/rule_card_order.inc"
#undef CARDS_SHARED_CARD
};
}
