/*!
 * @file search_policy.cpp
 * @brief Score native actions and provide the heuristics used by search.
 *
 * Supplies action scores used to order candidates and construct heuristic search priors.
 * The scoring consumes the current decision and the legal action supplied by the rules.
 */
#include "combat_ordering.hpp"

#include <cmath>

using namespace cards;
using namespace cards::detail;

CombatOrdering::CombatOrdering(const PriorityPosition& world)
    : attacking(world.current_decision() == Decision::attackers) {
    life = world.fields[cards::detail::life + (attacking ? 1 - world.actor() : world.actor())];
    std::vector<Word> ready;
    for (Word card = 0; card < world.fields[card_count]; ++card) {
        if (!world.in_zone(card, Zone::battlefield) || !world.is_creature(card)) continue;
        auto& row = creatures[card];
        row.keywords = world.keywords(card);
        row.damage = std::max(0, world.power(card)) * ((row.keywords & double_strike) ? 2 : 1);
        row.health = std::max(1, world.toughness(card) - world.fields[world.layout.damage + card]);
        row.value = world.permanent_value(card, true);
        if (world.has_bit(world.layout.attackers, card)) attackers.push_back(card);
        if (world.has_bit(world.layout.blockers, card)) {
            committed_blocks.push_back({code(ActionKind::block), card, world.fields[world.layout.blocking + card] - 1});
        }
        if (attacking && world.controller_of(card) != world.actor() && !world.has_bit(world.layout.tapped, card)
                && !(row.keywords & cant_block) && !world.attached_restricts(card, &AuraRule::restrict_combat)) {
            ready.push_back(card);
        }
    }
    defenders = static_cast<Word>(ready.size());
    if (!attacking) return;
    for (Word card = 0; card < world.fields[card_count]; ++card) {
        const auto& attack = creatures[card];
        if (!attack.damage || (attack.keywords & unblockable)) continue;
        for (const auto blocker : ready) {
            const auto& defense = creatures[blocker];
            if ((attack.keywords & flying) && !(defense.keywords & (flying | reach))) continue;
            const Word lethal = (attack.keywords & deathtouch) ? 1 : defense.health;
            const Word prevented = (attack.keywords & trample) ? std::min(attack.damage, lethal) : attack.damage;
            const bool kills_blocker = attack.damage >= lethal && !(defense.keywords & indestructible);
            const bool first_kill = kills_blocker && (attack.keywords & (first_strike | double_strike))
                && !(defense.keywords & (first_strike | double_strike));
            const bool loses_attacker = !(attack.keywords & indestructible) && !first_kill && defense.damage
                && ((defense.keywords & deathtouch) || defense.damage >= attack.health);
            const BlockEstimate estimate{prevented, (loses_attacker ? attack.value : 0.0)
                - (kills_blocker ? defense.value : 0.0)};
            if (estimate.penalty() > defenses[card].penalty()) defenses[card] = estimate;
        }
    }
}

double CombatOrdering::score_attack(std::span<const PriorityAction> moves) const noexcept {
    std::array<BlockEstimate, cards_capacity> estimates;
    std::size_t count = 0;
    Word damage = 0;
    const auto include = [&](Word card) {
        damage += creatures[card].damage;
        if (defenses[card].penalty() > 0) estimates[count++] = defenses[card];
    };
    for (const auto card : attackers) include(card);
    for (const auto& action : moves) {
        if (action.kind == code(ActionKind::attack)) include(action.card);
    }
    std::ranges::sort(std::span(estimates).first(count), std::greater<>{}, [](const BlockEstimate& estimate) {
        return std::pair{estimate.penalty(), estimate.prevented};
    });
    double losses = 0;
    for (std::size_t i = 0; i < std::min(count, static_cast<std::size_t>(defenders)); ++i) {
        damage -= estimates[i].prevented;
        losses += estimates[i].loss;
    }
    return damage - losses + (damage >= life ? 48.0 : 0.0);
}

double CombatOrdering::score_block(std::span<const PriorityAction> moves) const noexcept {
    struct Group { Word health = 0, damage = 0; bool deathtouch = false; };
    std::array<Group, cards_capacity> groups{};
    double value = 0;
    const auto assign = [&](PriorityAction action) {
        if (action.kind != code(ActionKind::block)) return;
        const auto& blocker = creatures[action.card];
        const auto& attacker = creatures[action.target];
        auto& group = groups[action.target];
        const Word needed = (attacker.keywords & deathtouch) ? 1 : blocker.health;
        const bool dies = attacker.damage - group.health >= needed && !(blocker.keywords & indestructible);
        if (dies) value -= blocker.value;
        group.health += needed;
        if (dies && (attacker.keywords & (first_strike | double_strike))
                && !(blocker.keywords & (first_strike | double_strike))) return;
        group.damage += blocker.damage;
        group.deathtouch |= blocker.damage && (blocker.keywords & deathtouch);
    };
    for (const auto action : committed_blocks) assign(action);
    for (const auto action : moves) assign(action);
    Word damage = 0;
    for (const auto card : attackers) {
        const auto& attacker = creatures[card];
        const auto& group = groups[card];
        if ((group.damage >= attacker.health || group.deathtouch) && !(attacker.keywords & indestructible)) {
            value += attacker.value;
        }
        if (!group.health) damage += attacker.damage;
        else if (attacker.keywords & trample) damage += std::max(0, attacker.damage - group.health);
    }
    return value - damage - (damage >= life ? 48.0 : 0.0);
}

bool PriorityPosition::can_probe_delayed_cast(PriorityAction action) const noexcept {
    if (action.kind != code(ActionKind::cast) || action.target != no_target || action.second_target != no_target
            || action.cost_card != no_target || action.ability != 0) return false;
    const auto& def = definition(action.card);
    return !def.instant && def.modes.empty() && def.payments.empty() && def.target.type == Target::none
        && (def.effect == Effect::creature || def.effect == Effect::permanent);
}

bool PriorityPosition::mana_source_threatened(Word card) const noexcept {
    if (!fields[stack_size] || !in_zone(card, Zone::battlefield)) return false;
    const Word index = fields[stack_size] - 1;
    const Word item = fields[layout.stack + index];
    if (unpack_target(item) == card
            || (layout.stores_second_targets() && event_subject(fields[layout.stack_second + index]) == card)) return true;

    // Group effects and type/ability changes can disable a source without naming it.
    const auto threatens_group = [](const Command& command) {
        switch (command.op) {
        case Op::destroy_group: case Op::damage_group: case Op::tap_group:
        case Op::modify_group: case Op::force_sacrifice: case Op::return_lands:
        case Op::apply_layers: return true;
        default: return false;
        }
    };
    const Word source = stack_card(index);
    if (is_spell(index)) {
        const auto& def = definition(source);
        const Word choice = layout.stores_sources() ? fields[layout.stack_sources + index] : 0;
        if (def.uses_target_draft(choice) && layout.extra_bindings) {
            const auto first = layout.bindings(index);
            for (int i = 0; i < def.spell_binding_count(choice) - 2; ++i) {
                if (event_subject(fields[first + i]) == card) return true;
            }
        }
        if (threatens_group(def.immediate) || std::ranges::any_of(def.spell_commands, threatens_group)) return true;
        bool modal_threat = false;
        if (!def.modes.empty()) {
            def.for_each_selected_mode(choice, [&](const SpellMode& mode, int) {
                modal_threat |= std::ranges::any_of(mode.commands, threatens_group);
            });
        }
        return modal_threat;
    }
    if (stack_kind(item) == StackKind::activated) {
        const Word saved = stack_source_kind(index);
        return threatens_group(cards::definition(saved ? saved : physical_definition_id(source))
            .activations[stack_ability(item)].command);
    }
    const auto& trigger = trigger_rule(source, stack_ability(item), stack_source_kind(index));
    const Word subject = event_subject(fields[layout.stack_events + index]);
    return threatens_group(trigger.command) || std::ranges::any_of(trigger.continuation, threatens_group)
        || (subject == card && trigger.binding == EventBinding::creature);
}

bool PriorityPosition::can_merge_spell_targets(PriorityAction action, bool paired) const noexcept {
    if (action.kind != code(ActionKind::cast) || !valid_card(action.target)) return false;
    const auto& def = definition(action.card);
    if (def.effect != Effect::command || !def.modes.empty() || def.has_target_range() || def.discard_cost) return false;
    if (paired) {
        return def.immediate.op == Op::creature_deals_damage
            && def.target.relation == Relation::own && def.second_target.relation == Relation::opposing;
    }
    return def.immediate.op == Op::damage && def.second_target.type == Target::none
        && def.target.zone == Zone::battlefield;
}

bool PriorityPosition::equivalent_target_groups(std::array<Word, cards_capacity>& groups) const noexcept {
    // Restrict merging to windows without references from stack frames, attachments,
    // combat, or effects whose inputs can bind to a live incarnation.
    const auto step = fields[phase];
    if ((step != code(Phase::precombat_main) && step != code(Phase::postcombat_main))
            || current_decision() != Decision::priority || fields[stack_size] || fields[pending_size]
            || fields[resolving_card] || fields[cast_resume_player] || fields[zone_replacement_count]
            || fields[player_replacement_count] || fields[layer_change_count] || fields[type_layer_count]
            || fields[dynamic_type_count]) return false;

    groups.fill(no_target);
    std::array<Word, catalog.size()> head{};
    std::array<Word, cards_capacity> next;
    bool duplicate = false;
    const auto same_state = [&](Word a, Word b) {
        if (owner_of(a) != owner_of(b)) return false;
        for (const auto field : {layout.tapped, layout.controlled_by_other}) {
            if (has_bit(field, a) != has_bit(field, b)) return false;
        }
        for (const auto field : {layout.revisions, layout.controlled, layout.damage, layout.counters, layout.temporary}) {
            if (fields[field + a] != fields[field + b]) return false;
        }
        return temporary_keywords(a) == temporary_keywords(b) && temporary_toughness(a) == temporary_toughness(b)
            && (!layout.untap_storage || has_bit(layout.skip_untap, a) == has_bit(layout.skip_untap, b));
    };
    for (int b = 0; b < layout.blocks; ++b) {
        if (mask(layout.attackers + b) || mask(layout.blockers + b)
                || (layout.attack_group_storage && mask(layout.declared_attackers + b))) return false;
        for (Mask board = mask(layout.zone(Zone::battlefield) + b); board; board &= board - 1) {
            const Word card = b * block_bits + std::countr_zero(board);
            if (fields[layout.attached + card]) return false;
            const auto& def = definition(card);
            if (def.effect != Effect::creature || copied_kind(card) || !def.activations.empty() || !def.triggers.empty()
                    || !def.continuous.empty() || def.gain_replacement_bonus) continue;
            auto& first = head[definition_id(card) - 1];
            Word representative = first - 1;
            for (; representative != no_target; representative = next[representative] - 1) {
                if (same_state(card, representative)) break;
            }
            if (representative == no_target) {
                next[card] = first;
                first = card + 1;
                representative = card;
            } else {
                duplicate = true;
            }
            groups[card] = representative;
        }
    }
    return duplicate && std::none_of(fields.begin() + layout.damage_history, fields.begin() + layout.stack_facts,
                                    [](Word entry) { return entry != 0; });
}

/*!
 * @brief Normalize heuristic scores into priors with a uniform contribution.
 *
 * Converts heuristic scores for one legal menu into priors consumed by PUCT.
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

// Probe the existing payer with a land tapped first. A different physical copy
// of the same land is only interesting when the remaining resources differ.
bool PriorityPosition::may_try_search_payment(PriorityAction action) const noexcept {
    using namespace cards::detail;
    if (current_decision() != Decision::priority || fields[phase] == code(Phase::pregame)
            || !(fields[menu_flags] & MenuFlag::offer_mana) || has_replacements()) return false;
    if (action.kind == code(ActionKind::cast)) {
        const auto& def = definition(action.card);
        return !def.uses_target_draft(action.ability)
            && spell_cost(actor(), def, cards::cast_payment(action.ability)).generic > 0;
    }
    if (action.kind == code(ActionKind::activate)) {
        const auto& ability = definition(action.card).activations[cards::activation_index(action.ability)];
        return !ability.mana && cards::payment_cost(ability.cost, ability.payments,
            cards::activation_payment(action.ability)).generic > 0;
    }
    return false;
}

std::vector<PriorityAction> PriorityPosition::search_payment_prefixes(PriorityAction action) {
    using namespace cards::detail;
    std::vector<PriorityAction> options;
    if (!may_try_search_payment(action)) return options;
    const auto who = actor();
    auto reserved = no_target;
    const auto cost = [&] {
        const auto& def = definition(action.card);
        if (action.kind == code(ActionKind::cast)) return spell_cost(who, def, cards::cast_payment(action.ability));
        const auto& ability = def.activations[cards::activation_index(action.ability)];
        if (ability.tap) reserved = action.card;
        return cards::payment_cost(ability.cost, ability.payments, cards::activation_payment(action.ability));
    }();
    const auto remaining = [&] {
        std::array<Word, color_count + block_count> result{};
        for (int c = 0; c < color_count; ++c) {
            result[c] = fields[mana + 2 * c + who];
            for (int b = 0; b < layout.blocks; ++b) result[c] += std::popcount(untapped_lands(who, c, b));
        }
        // A mana creature can have a separate tactical role even on the same color.
        for (int b = 0; b < layout.blocks; ++b) {
            result[color_count + b] = std::bit_cast<Word>(mana_creatures[b] & mask(layout.tapped + b));
        }
        return result;
    };
    const auto mark = changes.size();
    const auto before = key;
    pay_mana(who, cost, reserved);
    const auto ordinary = remaining();
    std::array<Word, color_count> spare;
    spare.fill(no_target);
    for (int c = 0; c < color_count; ++c) {
        for (int b = 0; b < layout.blocks; ++b) {
            const auto group = untapped_lands(who, c, b);
            if (!group) continue;
            spare[c] = b * block_bits + std::countr_zero(group);
            break;
        }
    }
    restore(mark, before);
    auto previous = ordinary;
    for (const auto land : spare) {
        if (land == no_target) continue;
        const PriorityAction tap{code(ActionKind::tap_mana), land, no_target};
        if (!legal(tap)) continue;
        apply_legal(tap);
        if (legal(action)) {
            pay_mana(who, cost, reserved);
            const auto alternative = remaining();
            if (alternative != ordinary && alternative != previous) {
                options.push_back(tap);
                previous = alternative;
            }
        }
        restore(mark, before);
        if (options.size() == 2) break;
    }
    return options;
}

bool PriorityPosition::may_extend_search_request(PriorityAction action) const noexcept {
    const auto request = current_decision();
    if (request == Decision::discard || request == Decision::choose_move) return fields[decision_remaining] > 1;
    if (request == Decision::trigger_order) return true;
    if (request == Decision::combat_damage) {
        const Word attacker = fields[damage_source] - 1;
        const Word next = next_blocker(attacker, action.card);
        return action.target < fields[decision_remaining] && next != no_target
            && ((keywords(attacker) & trample) || next_blocker(attacker, next) != no_target);
    }
    return (request == Decision::priority || request == Decision::spell_target)
        && composition_after(action) == Decision::spell_target;
}

double PriorityPosition::search_request_score(PriorityAction action) const noexcept {
    const auto kind = static_cast<ActionKind>(action.kind);
    if (kind == ActionKind::cast && action.second_target != no_target
            && definition(action.card).immediate.op == Op::creature_deals_damage) {
        const Word target = action.second_target;
        const Word amount = std::max(0, power(action.target));
        const auto abilities = keywords(action.target);
        const bool killed = !(keywords(target) & indestructible) && amount
            && ((abilities & deathtouch) || amount >= toughness(target) - fields[layout.damage + target]);
        return killed ? permanent_value(target, true) : 0.05 * amount;
    }
    if (kind == ActionKind::assign_damage) {
        const Word attacker = fields[damage_source] - 1;
        const Word lethal = std::max(1, toughness(action.card) - fields[layout.damage + action.card]);
        const Word useful = (keywords(attacker) & deathtouch) ? 1 : lethal;
        double score = prior_score(action) - 0.01 * std::max(0, action.target - useful);
        if (!may_extend_search_request(action)) {
            const Word rest = fields[decision_remaining] - action.target;
            const Word next = next_blocker(attacker, action.card);
            if (next != no_target && rest && !(keywords(attacker) & trample)) {
                score += prior_score({code(ActionKind::assign_damage), next, rest});
            } else if (next == no_target && (keywords(attacker) & trample)) {
                score += rest >= fields[life + 1 - actor()] ? 1000.0 : 0.2 * rest;
            }
        }
        return score;
    }
    if (kind == ActionKind::order_trigger) {
        const auto row = pending_trigger(action.target);
        const auto& rule = trigger_rule(row.card, row.ability, row.source_facts.kind);
        // A draw put on the stack before scry lets the scry resolve first.
        return rule.command.op == Op::draw ? 0.5 : 0.0;
    }
    return prior_score(action);
}

std::pair<Word, Word> PriorityPosition::search_damage_range() const noexcept {
    return {minimum_damage_to_current_blocker(), fields[decision_remaining]};
}

Word PriorityPosition::search_damage_lethal(PriorityAction action) const noexcept {
    const Word lethal = std::max(0, toughness(action.card) - fields[layout.damage + action.card]);
    return (keywords(fields[damage_source] - 1) & deathtouch) ? std::min(1, lethal) : lethal;
}

/*!
 * @brief Assign a heuristic score to one legal action from the actor's perspective.
 *
 * Uses the decision type and action operands to estimate the local attractiveness of the move.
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
