/*!
 * @file card_rules.cpp
 * @brief Validate the compiled card catalog once when building the engine.
 *
 * Assembles the generated rule fragments into the native catalog. Compile-time checks
 * validate table sizes and cross-references before other modules use the catalog.
 */
#include "card_rules.hpp"

namespace {
using namespace cards;

static_assert(granted_triggers.size() + 1 == static_cast<int>(GrantedTrigger::count));

/*!
 * @brief Verifies that each form can be encoded and its command amount fits the supported range.
 */
constexpr bool valid_payment_forms(std::span<const PaymentForm> forms, Command command, bool add_x) {
    if (forms.size() > payment_form_limit) return false;
    for (const auto& form : forms) {
        if (form.mana.generic + payment_x_limit * form.generic_per_x > 65535) return false;
        const int amount = command.amount + form.effect_bonus;
        if (amount < -32768 || amount + (add_x ? payment_x_limit : 0) > 32767) return false;
    }
    return true;
}

// A variable payment may feed scalar expressions in a synchronous program.
// No continuation can lose the original payment or scalar frame.
constexpr bool valid_variable_program(const Definition& card) {
    if (card.payments.empty() || !std::all_of(card.payments.begin(),card.payments.end(),[](auto f){
        return !f.life && f.generic_per_x && !f.effect_bonus;
    })) return false;
    bool reads_x=false;
    for (const auto& cmd:card.spell_commands) {
        reads_x |= (cmd.amount_expr && cmd.amount_expr->kind==ScalarKind::payment_x)
            || (cmd.toughness_expr && cmd.toughness_expr->kind==ScalarKind::payment_x);
        switch (cmd.op) {
        case Op::store_scalar: case Op::draw: case Op::gain_life: case Op::mill:
        case Op::lose_life: case Op::damage: case Op::plus_counter_target:
        case Op::create_tokens: case Op::counter_group: case Op::damage_group:
        case Op::modify_target: case Op::modify_group: case Op::fight_between_targets:
        case Op::creature_deals_damage: case Op::tap: case Op::untap:
        case Op::destroy: case Op::move_target: break;
        default: return false;
        }
    }
    return reads_x;
}

/*!
 * @brief Check that catalog definitions fit the supported rule encodings.
 * Validates casting, target and mode combinations, activation data and table references.
 */
constexpr bool valid_catalog() {
    for (const auto& card : catalog) {
        constexpr auto castable = hand_zone | zone_bit(Zone::graveyard) | zone_bit(Zone::exile);
        if (!card.cast_zones || (card.cast_zones & ~castable) || (card.land() && card.cast_zones != hand_zone)) return false;
        if (card.payments.size() > payment_form_limit || card.mode_count() > mode_choice_limit
                || (card.effect == Effect::modal) == card.modes.empty()) return false;
        if (card.has_target_range() && (card.target.type != Target::creature || !card.modes.empty()
                || card.second_target.type != Target::none || card.discard_cost
                || card.minimum_targets > card.maximum_targets || card.maximum_targets > spell_binding_capacity
                || card.effect != Effect::command || (card.immediate.op != Op::modify_target &&
                    !(card.immediate.op == Op::semantic_program && card.immediate.semantic
                      && card.immediate.semantic->target == r1::Binding::object_range
                      && !card.immediate.semantic->can_suspend
                      && card.immediate.semantic->second_target == r1::Binding::none)))) return false;
        if (card.discard_cost && card.mode_count() > 31) return false;
        for (const auto members : card.mode_combinations) {
            if (members.empty()) return false;
            int bindings = 0, previous = -1;
            for (const auto i : members) {
                if (i >= card.modes.size() || i <= previous) return false;
                previous = i;
                if (card.modes[i].targets.second.type != Target::none) return false;
                bindings += card.modes[i].targets.first.type != Target::none;
            }
            if (bindings > spell_binding_capacity || (bindings > 2 && card.discard_cost)) return false;
        }
        for (const auto& mode : card.modes) {
            if (mode.commands.empty()) return false;
            for (const auto& command : mode.commands) {
                if (command.op == Op::scry || command.op == Op::surveil || command.op == Op::discard_cards || command.op == Op::force_discard || command.op == Op::force_sacrifice || command.op == Op::search_library) return false;
                if (command.use_second_target && mode.targets.second.type == Target::none) return false;
            }
        }
        if (card.effect == Effect::program && (card.spell_commands.empty()
                || (!card.payments.empty() && !card.fixed_payment_recipe(0) && !valid_variable_program(card)))) return false;
        if (!valid_payment_forms(card.payments, card.immediate, card.add_x_to_immediate)) return false;
        if (card.immediate.search || card.immediate.op == Op::search_library) return false;
        const auto valid_search = [](const Command& cmd) {
            return (cmd.op == Op::search_library) == (cmd.search != nullptr)
                && (!cmd.search || cmd.search->valid());
        };
        for (const auto& cmd : card.spell_commands)
            if (!valid_search(cmd) || (cmd.search && (card.spell_commands.size() != 1
                    || card.target.type != Target::none || card.effect != Effect::program))) return false;
        for (const auto& trigger : card.triggers) {
            if (!valid_search(trigger.command) || (trigger.command.search && (card.token
                    || trigger.target.type != Target::none || !trigger.continuation.empty()))) return false;
            for (const auto& cmd : trigger.continuation) if (cmd.search || cmd.op == Op::search_library) return false;
        }
        for (const auto& ability : card.activations) {
            if (!valid_search(ability.command) || (ability.command.search && (card.token
                    || ability.target.type != Target::none || !ability.continuation.empty() || ability.mana))) return false;
            for (const auto& cmd : ability.continuation) if (cmd.search || cmd.op == Op::search_library) return false;
        }
        for (const auto& ability : card.activations) {
            if (!ability.zones || (ability.zones & ~(battlefield_zone | castable))
                    || ((ability.tap || ability.mana || ability.requires_sacrifice())
                        && ability.zones != battlefield_zone)
                    || (ability.mana && (!ability.tap || ability.cost.generic || ability.cost.colored
                        || ability.cost.multicolored() || !ability.payments.empty() || ability.target.type != Target::none
                        || (ability.requires_sacrifice() && (ability.sacrifice_kind != SacrificeKind::self
                            || ability.mana.power_threshold || ability.mana.enhanced_amount))))
                    || (ability.sacrifice_kind != SacrificeKind::none && ((ability.tap && ability.sacrifice_kind != SacrificeKind::self) || ability.sacrifice_subtype != Subtype::none))
                    || (ability.exile_self && ability.zones != zone_bit(Zone::graveyard))
                    || (ability.mana && (ability.sorcery || ability.exile_self || !ability.continuation.empty()))
                    || !valid_payment_forms(ability.payments, ability.command, ability.add_x_to_command)) return false;
        }
        if (card.triggers.size() > first_granted_ability || card.activations.size() > 32) return false;
    }
    return true;
}

static_assert(valid_catalog(), "Invalid native card catalog.");
}
