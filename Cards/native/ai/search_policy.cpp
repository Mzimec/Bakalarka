/*!
 * @file search_policy.cpp
 * @brief Score native actions and provide the heuristics used by search.
 */
#include "engine/priority_state.hpp"

#include <cmath>

using namespace cards;
using namespace cards::detail;

/*!
 * @brief Normalize heuristic scores into priors with a uniform contribution.
 */
void cards::detail::normalize_priors(std::span<float> scores) noexcept {
    if (scores.empty()) return;
    const auto maximum = *std::max_element(scores.begin(), scores.end());
    double total = 0;
    for (auto& score : scores) {
        score = std::exp(score - maximum);
        total += score;
    }
    const double uniform = 0.05 / static_cast<double>(scores.size());
    for (auto& score : scores) score = static_cast<float>(0.95 * score / total + uniform);
}

/*!
 * @brief Estimate a card's material contribution in its current context.
 */
double PriorityPosition::permanent_value(Word card, bool on_board) const noexcept {
    const auto& def = definition(card);
    double value = 0.5 + 0.5 * (def.activations.size() + def.triggers.size() + def.continuous.size());
    if (def.land()) value += 1.0;
    if (on_board ? is_creature(card) : def.effect == Effect::creature) {
        const Word attack = std::max(0, on_board ? power(card) : def.power);
        const Word health = std::max(0, on_board ? toughness(card) - fields[layout.damage + card] : def.toughness);
        const Word abilities = on_board ? keywords(card) : def.keywords;
        const bool pacified = on_board && has_combat_auras && attached_restricts(card, &AuraRule::restrict_combat);
        if (!pacified && !(abilities & defender)) value += 0.6 * attack + 0.15 * health;
        if (!pacified && !(abilities & cant_block)) value += 0.3 * attack + 0.15 * health;
    }
    return value;
}

/*!
 * @brief Assign a heuristic score to one legal action from the actor's perspective.
 */
double PriorityPosition::prior_score(PriorityAction action) const noexcept {
    const Word who = actor();
    const auto sign = [&](Word player) { return player == who ? 1.0 : -1.0; };
    const auto damage = [&](Word target, Word amount, bool death_touch = false) {
        if (player_target(target)) {
            const auto player = target - first_player_target;
            return -sign(player) * (amount >= fields[life + player] ? 1000.0 : 0.2 * amount);
        }
        const bool lethal = amount > 0 && (death_touch || amount >= toughness(target) - fields[layout.damage + target]);
        return -sign(controller_of(target)) * (lethal && !(keywords(target) & indestructible)
            ? permanent_value(target, true) : 0.05 * amount);
    };
    switch (static_cast<ActionKind>(action.kind)) {
    case ActionKind::pass:
    case ActionKind::skip_combat_card: return 0;
    case ActionKind::play_land: return 3;
    case ActionKind::attack: return damage(action.target, power(action.card));
    case ActionKind::block:
        return -damage(first_player_target + who, power(action.target))
            + damage(action.target, power(action.card), keywords(action.card) & deathtouch)
            + damage(action.card, power(action.target), keywords(action.target) & deathtouch);
    case ActionKind::assign_damage:
        return damage(action.card, action.target, keywords(fields[damage_source] - 1) & deathtouch);
    case ActionKind::discard:
    case ActionKind::put_on_bottom: return -permanent_value(action.card, false);
    case ActionKind::sacrifice: return -permanent_value(action.card, true);
    case ActionKind::keep:
    case ActionKind::mulligan: {
        int lands = 0, hand = 0;
        for (int b = 0; b < layout.blocks; ++b) {
            const Mask cards = mask(layout.zone(Zone::hand) + b) & owners[who][b];
            hand += std::popcount(cards);
            for (const auto& color : land_masks) lands += std::popcount(cards & color[b]);
        }
        const bool prefer = hand >= 6 && (lands == 0 || lands >= 6);
        return (action.kind == code(ActionKind::mulligan)) == prefer ? 1.0 : 0.0;
    }
    case ActionKind::cast:
    case ActionKind::bind_spell_target:
    case ActionKind::activate: break;
    default: return -0.25;
    }
    const auto& def = definition(action.card);
    const bool binding_target = action.kind == code(ActionKind::bind_spell_target);
    const bool cast = action.kind == code(ActionKind::cast) || binding_target;
    const Word choice = binding_target ? fields[draft_mode] : action.ability;
    const auto& abilities = def.activations;
    const Command command = binding_target ? Command{} : cast ? def.paid_command(choice) : [&] {
        const auto& ability = abilities[activation_index(action.ability)];
        return payment_command(ability.command, ability.payments, activation_payment(action.ability), ability.add_x_to_command);
    }();
    const Word target = action.target;
    double score = cast && def.effect == Effect::creature ? permanent_value(action.card, false) : 0.0;
    if (action.cost_card != no_target) score -= permanent_value(action.cost_card, !cast);
    if (cast && def.effect == Effect::counter && !definition(target).uncounterable) score += permanent_value(target, false);
    if (cast && def.effect == Effect::aura) {
        if (def.aura.restrict_combat) score -= sign(controller_of(target)) * 0.7 * permanent_value(target, true);
        score += sign(controller_of(target)) * (0.6 * def.aura.modifier.amount + 0.3 * def.aura.modifier.toughness_delta);
    }
    const auto local = [&](Command effect, Word recipient) {
        switch (effect.op) {
        case Op::damage: return damage(recipient, effect.amount);
        case Op::destroy:
        case Op::destroy_permanent:
            return keywords(recipient) & indestructible ? 0.0 : -sign(controller_of(recipient)) * permanent_value(recipient, true);
        case Op::move_target:
        case Op::change_control: return -sign(controller_of(recipient)) * 0.6 * permanent_value(recipient, true);
        case Op::draw: return 1.1 * effect.amount * (player_target(recipient) ? sign(recipient - first_player_target) : 1.0);
        case Op::gain_life: return 0.15 * effect.amount;
        case Op::scry: return 0.15 * effect.amount;
        case Op::create_tokens: return 1.5 * effect.amount;
        case Op::create_tokens_from_graveyard_count: return 1.5 * effect.amount;
        case Op::modify_target:
            return sign(controller_of(recipient)) * (0.6 * effect.amount + 0.3 * effect.toughness_delta);
        case Op::modify_self:
        case Op::plus_counter: return 0.6 * effect.amount;
        case Op::return_self: return 0.8;
        case Op::destroy_group:
            if (effect.group.player != PlayerSelector::both) return 0.0;
            {
                double total = 0;
                for (int b = 0; b < layout.blocks; ++b) {
                    Mask cards = creatures_in_block(b) & mask(layout.zone(Zone::battlefield) + b);
                    for (; cards; cards &= cards - 1) {
                        const Word card = b * block_bits + std::countr_zero(cards);
                        if (!(keywords(card) & indestructible)) total -= sign(controller_of(card)) * permanent_value(card, true);
                    }
                }
                return total;
            }
        default: return 0.0;
        }
    };
    score += local(command, target);
    if (cast && def.effect == Effect::program) {
        for (const auto& step : def.spell_commands) score += local(step, target);
    } else if (cast && def.effect == Effect::modal) {
        def.for_each_selected_mode(choice, [&](const SpellMode& mode, int binding) {
            const bool targeted = mode.targets.first.type != Target::none;
            if (binding_target && (!targeted || binding != fields[draft_count])) return;
            const auto bound = !targeted ? no_target : binding_target || !binding ? target : action.second_target;
            if (targeted && bound == no_target) return;
            for (const auto& step : mode.commands) {
                const auto recipient = step.use_second_target ? action.second_target : bound;
                if (predicate(step.condition, who, recipient)) score += local(step, recipient);
            }
        });
    }
    return score;
}
