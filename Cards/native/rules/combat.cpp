/*!
 * @file combat.cpp
 * @brief Run combat declarations, damage assignment and simultaneous damage.
 *
 * Builds legal declarations and damage assignments in stages. The position records
 * decisions between stages so search can explore them and undo each alternative.
 */
#include "engine/priority_state.hpp"

using namespace cards::detail;

bool PriorityPosition::attached_restricts(Word card, bool cards::AuraRule::*restriction) const noexcept {
    for (int b = 0; b < layout.blocks; ++b) {
        Mask candidates = aura_masks[b] & mask(layout.zone(Zone::battlefield) + b);
        for (; candidates; candidates &= candidates - 1) {
            const Word aura = b * block_bits + std::countr_zero(candidates);
            if (fields[layout.attached + aura] == card + 1 && !abilities_suppressed(aura)
                    && definition(aura).aura.*restriction) return true;
        }
    }
    return false;
}

PriorityPosition::Word PriorityPosition::next_in_mask(std::size_t slab, Word after) const noexcept {
    const Word start = after + 1;
    for (int b = block(start); b < layout.blocks; ++b) {
        Mask available = mask(slab + b);
        if (b == block(start)) available &= (~Mask{0}) << (start % block_bits);
        if (available) return b * block_bits + std::countr_zero(available);
    }
    return no_target;
}

/*!
 * @brief Test a prospective block against the current evasion and blocking restrictions.
 *
 * Checks the individual pairing. Declaration constraints such as required blocks are
 * handled by the rules that build and finish the full block declaration.
 */
bool PriorityPosition::can_block(Word blocker, Word attacker) const noexcept {
    if (!valid_card(attacker) || !has_bit(layout.attackers, attacker)) return false;
    const Word attack = keywords(attacker);
    const Word defense = keywords(blocker);
    return !(attack & cards::unblockable) && !(defense & cards::cant_block)
        && (!(attack & cards::flying) || (defense & (cards::flying | cards::reach)));
}

/*!
 * @brief Check whether the creature has a blocking requirement it can satisfy.
 */
bool PriorityPosition::must_block(Word blocker) const noexcept {
    if (!has_forced_blocks && !fields[layer_change_count]) return false;
    for (Word target = next_in_mask(layout.attackers, no_target);
         target != no_target; target = next_in_mask(layout.attackers, target)) {
        if ((keywords(target) & cards::forced_block) && can_block(blocker, target)) return true;
    }
    return false;
}

/*!
 * @brief Find the next creature that needs a declaration choice.
 */
PriorityPosition::Word PriorityPosition::next_declaration_card(Decision type, Word after) const noexcept {
    const bool attacks = type == Decision::attackers;
    const Word who = attacks ? fields[active] : 1 - fields[active];
    const Word start = after + 1;
    for (int b = block(start); b < layout.blocks; ++b) {
        Mask candidates = creatures_in_block(b) & mask(layout.zone(Zone::battlefield) + b)
            & ~mask(layout.tapped + b) & controller_mask(who, b);
        if (b == block(start)) candidates &= (~Mask{0}) << (start % block_bits);
        for (; candidates; candidates &= candidates - 1) {
            const Word card = b * block_bits + std::countr_zero(candidates);
            if (has_combat_auras && attached_restricts(card, &cards::AuraRule::restrict_combat)) continue;
            if (attacks) {
                const auto abilities = keywords(card);
                if (abilities & cards::defender) continue;
                if (fields[layout.controlled + card] < fields[turn] || (abilities & cards::haste)) return card;
                continue;
            }
            for (Word target = next_in_mask(layout.attackers, no_target);
                 target != no_target; target = next_in_mask(layout.attackers, target)) {
                if (can_block(card, target)) return card;
            }
        }
    }
    return no_target;
}

std::size_t PriorityPosition::remaining_declarations() const noexcept {
    const auto type = current_decision();
    if (type != Decision::attackers && type != Decision::blockers) return 0;
    std::size_t count = 0;
    for (Word card = fields[decision_card] - 1; card != no_target; card = next_declaration_card(type, card)) ++count;
    return count;
}

bool PriorityPosition::declaration_fits(std::size_t maximum) const noexcept {
    const auto type = current_decision();
    if (type != Decision::attackers && type != Decision::blockers) return true;
    for (Word card = fields[decision_card] - 1; card != no_target; card = next_declaration_card(type, card)) {
        std::size_t choices = 2;
        if (type == Decision::blockers) {
            const bool required = must_block(card);
            choices = !required;
            for (Word attacker = next_in_mask(layout.attackers, no_target); attacker != no_target;
                 attacker = next_in_mask(layout.attackers, attacker)) {
                choices += can_block(card, attacker) && (!required || (keywords(attacker) & cards::forced_block));
            }
        }
        if (!choices || choices > maximum) return false;
        // Each creature makes its declaration independently under the supported combat rules.
        maximum /= choices;
    }
    return true;
}

/*!
 * @brief Open a native decision for declaring attackers or blockers.
 */
void PriorityPosition::begin_declaration(Decision type) {
    const Word first = next_declaration_card(type, no_target);
    if (first == no_target) {
        finish_declaration(type);
        return;
    }
    write(decision, code(type));
    write(decision_card, first + 1);
}

/*!
 * @brief Commit the declarations and open the next trigger or priority boundary.
 *
 * Taps attackers without vigilance and captures attack triggers. For blockers,
 * it captures each attacker's first change to blocked.
 */
void PriorityPosition::finish_declaration(Decision type) {
    write(decision, code(Decision::priority));
    write(decision_card, 0);
    if (type == Decision::attackers) {
        Word attacker = next_in_mask(layout.attackers, no_target);
        write(had_attackers, attacker != no_target);
        if (attacker != no_target && tracks_turn_history)
            add_history(history_attack_groups + fields[active], 1);
        if (attacker != no_target && layout.attack_group_storage) {
            for (int b = 0; b < layout.blocks; ++b) write(layout.declared_attackers + b, fields[layout.attackers + b]);
            Word count=0;
            for (int b=0;b<layout.blocks;++b) count+=std::popcount(mask(layout.declared_attackers+b));
            capture_player_event(fields[active], cards::Event::own_attack_group, attack_group_sources,count);
        }
        for (; attacker != no_target; attacker = next_in_mask(layout.attackers, attacker)) {
            if (!(keywords(attacker) & cards::vigilance)) tap_permanent(attacker);
            capture_declared_attacker(attacker);
        }
    } else {
        for (Word blocker = next_in_mask(layout.blockers, no_target);
             blocker != no_target; blocker = next_in_mask(layout.blockers, blocker)) {
            const Word attacker = fields[layout.blocking + blocker] - 1;
            if (has_bit(layout.blocked, attacker)) continue;
            set_bit(layout.blocked, attacker);
            if (has_triggers) capture_triggers(attacker, cards::Event::becomes_blocked);
        }
    }
    finish_resolution();
}

PriorityPosition::Word PriorityPosition::next_blocker(Word attacker, Word after) const noexcept {
    for (Word blocker = next_in_mask(layout.blockers, after);
         blocker != no_target; blocker = next_in_mask(layout.blockers, blocker)) {
        if (fields[layout.blocking + blocker] == attacker + 1) return blocker;
    }
    return no_target;
}

bool PriorityPosition::needs_first_damage() const noexcept {
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask cards = mask(layout.attackers + b) | mask(layout.blockers + b); cards; cards &= cards - 1) {
            if (keywords(b * block_bits + std::countr_zero(cards)) & (cards::first_strike | cards::double_strike)) return true;
        }
    }
    return false;
}

/*!
 * @brief Uses recorded first-step participation and current keywords to determine which
 * creatures can assign damage in this step.
 */
bool PriorityPosition::deals_in_current_step(Word creature) const noexcept {
    const bool first = fields[phase] == code(Phase::first_combat_damage);
    const bool dealt_early = has_bit(layout.early_damage, creature);
    return first ? dealt_early : !dealt_early || (keywords(creature) & cards::double_strike);
}

/*!
 * @brief Record the creatures with first strike or double strike as the first damage step begins.
 */
void PriorityPosition::record_first_damage() {
    for (int b = 0; b < layout.blocks; ++b) {
        const Mask participants = mask(layout.attackers + b) | mask(layout.blockers + b);
        Mask early = 0;
        for (Mask cards = participants; cards; cards &= cards - 1) {
            const int slot = std::countr_zero(cards);
            if (keywords(b * block_bits + slot) & (cards::first_strike | cards::double_strike)) early |= bit(slot);
        }
        write(layout.early_damage + b, std::bit_cast<Word>(early));
    }
}

/*!
 * @brief Prepare the next explicit assignment choice or deal automatically assigned damage.
 */
void PriorityPosition::begin_damage(Word previous) {
    for (Word attacker = next_in_mask(layout.attackers, previous);
         attacker != no_target; attacker = next_in_mask(layout.attackers, attacker)) {
        if (!deals_in_current_step(attacker)) continue;
        const Word first = next_blocker(attacker, no_target);
        const Word amount = std::max(0, power(attacker));
        if (amount && first != no_target
                && ((keywords(attacker) & cards::trample) || next_blocker(attacker, first) != no_target)) {
            write(decision, code(Decision::combat_damage));
            write(decision_card, first + 1);
            write(damage_source, attacker + 1);
            write(decision_remaining, amount);
            return;
        }
    }
    write(decision, code(Decision::priority));
    write(decision_card, 0);
    write(damage_source, 0);
    write(decision_remaining, 0);
    deal_combat_damage();
}

/*!
 * @brief Compute the lethal assignment needed before advancing past the current blocker.
 *
 * Computes the lethal assignment for the current blocker, accounting for marked
 * damage and the attacker's deathtouch when applicable.
 */
Word PriorityPosition::minimum_damage_to_current_blocker() const noexcept {
    const Word attacker = fields[damage_source] - 1;
    const Word current = fields[decision_card] - 1;
    const auto abilities = keywords(attacker);
    if (!(abilities & cards::trample) || next_blocker(attacker, current) != no_target) return 0;
    const bool deathtouch = abilities & cards::deathtouch;
    const auto lethal = [&](Word blocker) {
        const Word unmarked = std::max(0, toughness(blocker) - fields[layout.damage + blocker]);
        return deathtouch ? std::min(1, unmarked) : unmarked;
    };
    const Word remaining = fields[decision_remaining];
    for (Word blocker = next_blocker(attacker, no_target); blocker != current; blocker = next_blocker(attacker, blocker)) {
        if (fields[layout.assignment + blocker] < lethal(blocker)) return remaining;
    }
    return std::min(remaining, lethal(current));
}

/*!
 * @brief Check a decision against the active combat prompt.
 */
bool PriorityPosition::legal_combat(PriorityAction action) const noexcept {
    if (action.card != fields[decision_card] - 1) return false;
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::combat_damage) {
        return action.kind == code(ActionKind::assign_damage) && action.target >= minimum_damage_to_current_blocker()
            && action.target <= fields[decision_remaining];
    }
    if (action.kind == code(ActionKind::skip_combat_card)) {
        return action.target == no_target && (type == Decision::attackers || !must_block(action.card));
    }
    if (type == Decision::attackers) {
        return action.kind == code(ActionKind::attack) && action.target == first_player_target + 1 - fields[active];
    }
    return action.kind == code(ActionKind::block) && can_block(action.card, action.target)
        && (!must_block(action.card) || (keywords(action.target) & cards::forced_block));
}

/*!
 * @brief Advance the active declaration or damage assignment by one choice.
 */
void PriorityPosition::apply_combat(PriorityAction action) {
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::combat_damage) {
        const Word attacker = fields[damage_source] - 1;
        write(layout.assignment + action.card, action.target);
        const Word remaining = fields[decision_remaining] - action.target;
        const Word next = next_blocker(attacker, action.card);
        const bool trample = keywords(attacker) & cards::trample;
        if (remaining && next != no_target && (trample || next_blocker(attacker, next) != no_target)) {
            write(decision_card, next + 1);
            write(decision_remaining, remaining);
            return;
        }
        if (remaining && !trample) {
            assert(next != no_target);
            write(layout.assignment + next, remaining);
        }
        begin_damage(attacker);
        return;
    }
    if (action.kind == code(ActionKind::attack)) {
        set_bit(layout.attackers, action.card);
    } else if (action.kind == code(ActionKind::block)) {
        set_bit(layout.blockers, action.card);
        write(layout.blocking + action.card, action.target + 1);
    }
    const Word next = next_declaration_card(type, action.card);
    if (next == no_target) finish_declaration(type);
    else write(decision_card, next + 1);
}

/*!
 * @brief Collect damage packets, apply replacements, then process damage and its consequences.
 *
 * Collects attacker and blocker packets, applies replacements, then commits
 * damage and lifelink. Creature deaths are handled after packets have been processed.
 */
void PriorityPosition::deal_combat_damage() {
    std::array<Word, cards_capacity> damage{};
    std::array<std::uint16_t, cards_capacity> blocker_counts{};
    std::array<bool, cards_capacity> lethal{};
    std::array<Word, cards_capacity> lifelink_amounts{};
    bool gains_life = false;
    Word to_player = 0;
    const Word defender = 1 - fields[active];

    const auto record_lifelink = [&](Word source, Word amount, Word abilities) {
        if (amount && (abilities & cards::lifelink)) {
            gains_life = true;
            lifelink_amounts[source] += amount;
        }
    };
    const Word defender_target = first_player_target + defender;
    const DamageContext combat{DamageOrigin::combat};
    const bool shared = fields[player_replacement_count] && has_shared_damage(combat);
    DamageBatch batch;
    const bool order_damage = !shared && fields[player_replacement_count] && competing_damage(defender_target);
    Masks damage_sources{};
    std::array<Word, cards_capacity> player_damage;
    Masks protected_creatures{}, ordered_creatures{}, deferred_blockers{};
    std::array<Word, cards_capacity> blocker_damage;
    for (Word i = 0; !shared && i < fields[player_replacement_count]; ++i) {
        const auto rule = player_replacement(i);
        if (!rule.creature || !rule.uses || !rule.budget) continue;
        const Word target = rule.creature - 1;
        if (!in_zone(target, Zone::battlefield)) continue;
        const Word who = controller_of(target);
        // A living participant can only take combat damage from the other
        // side. Amounts can change during rewriting, so don't prefilter those.
        if (!matches_recipient(rule, who, target)
                || !matches_damage_context(rule.condition, {DamageOrigin::combat, 1 - who}, who)) continue;
        protected_creatures[block(target)] |= bit(target);
        if (rule.uses > 0 || rule.budget > 0) ordered_creatures[block(target)] |= bit(target);
    }
    const auto in_damage_order = [&](Word target, Masks sources, const auto& apply) {
        const Word who = player_target(target) ? target - first_player_target : controller_of(target);
        std::array<Word, cards_capacity> order;
        Word size = 0, remaining = 0;
        for (const auto mask : sources) remaining += std::popcount(mask);
        for (; remaining > 1; --remaining) {
            const auto selected = resolve_replacement_choice(Decision::damage_order, who, no_target,
                Zone::absent, sources, 0, PlayerEvent::damage, 0, target);
            order[size++] = selected;
            sources[block(selected)] &= ~bit(selected);
        }
        for (int b = 0; b < block_count; ++b) {
            if (sources[b]) order[size++] = b * block_bits + std::countr_zero(sources[b]);
        }
        for (Word i = 0; i < size; ++i) apply(order[i]);
    };
    const auto apply_creature_packet = [&](Word source, Word target, Word amount, Word abilities) {
        if (amount > 0 && (protected_creatures[block(target)] & bit(target))) {
            amount = replace_damage(source, target, amount, {DamageOrigin::combat, controller_of(source)});
        }
        damage[target] += amount;
        if (layout.damage_sources) record_damage(source, target, amount);
        lethal[target] |= amount && (abilities & cards::deathtouch);
        record_lifelink(source, amount, abilities);
    };
    const auto apply_player_packet = [&](Word source, Word amount) {
        const Word actual = !shared && fields[player_replacement_count]
            ? replace_damage(source, defender_target, amount, {DamageOrigin::combat, controller_of(source)}) : amount;
        to_player += actual;
        if (has_combat_damage_triggers && actual > 0) {
            capture_triggers(source, cards::Event::combat_damage_player, first_player_target + defender);
        }
        if (actual) record_lifelink(source, actual, keywords(source));
    };
    const auto send_player_packet = [&](Word source, Word amount) {
        if (amount <= 0) return;
        if (shared) {
            batch.add(defender, source, amount);
        } else if (order_damage) {
            damage_sources[block(source)] |= bit(source);
            player_damage[source] = amount;
        } else {
            apply_player_packet(source, amount);
        }
    };
    for (Word blocker = next_in_mask(layout.blockers, no_target);
         blocker != no_target; blocker = next_in_mask(layout.blockers, blocker)) {
        const Word attacker = fields[layout.blocking + blocker] - 1;
        if (!has_bit(layout.attackers, attacker)) continue;
        ++blocker_counts[attacker];
        if (deals_in_current_step(blocker)) {
            const Word amount = std::max(0, power(blocker));
            if (shared) {
                batch.add(fields[active], blocker, amount);
            } else if (amount > 0 && (ordered_creatures[block(attacker)] & bit(attacker))) {
                deferred_blockers[block(blocker)] |= bit(blocker);
                blocker_damage[blocker] = amount;
            } else {
                apply_creature_packet(blocker, attacker, amount, amount ? keywords(blocker) : 0);
            }
        }
    }
    // Separate targets have separate finite resources. Only packets competing
    // for the same creature-bound budget need a choice of order.
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask targets = ordered_creatures[b] & mask(layout.attackers + b); targets; targets &= targets - 1) {
            const Word attacker = b * block_bits + std::countr_zero(targets);
            Masks sources{};
            for (Word blocker = next_blocker(attacker, no_target);
                 blocker != no_target; blocker = next_blocker(attacker, blocker)) {
                sources[block(blocker)] |= deferred_blockers[block(blocker)] & bit(blocker);
            }
            in_damage_order(attacker, sources, [&](Word blocker) {
                apply_creature_packet(blocker, attacker, blocker_damage[blocker], keywords(blocker));
            });
        }
    }
    for (Word attacker = next_in_mask(layout.attackers, no_target);
         attacker != no_target; attacker = next_in_mask(layout.attackers, attacker)) {
        if (!deals_in_current_step(attacker)) continue;
        if (!has_bit(layout.blocked, attacker)) {
            send_player_packet(attacker, std::max(0, power(attacker)));
        } else if (keywords(attacker) & cards::trample) {
            Word excess = std::max(0, power(attacker));
            for (Word blocker = next_blocker(attacker, no_target);
                 blocker != no_target; blocker = next_blocker(attacker, blocker)) {
                excess -= fields[layout.assignment + blocker];
            }
            send_player_packet(attacker, excess);
        }
    }
    if (order_damage) {
        in_damage_order(defender_target, damage_sources, [&](Word source) {
            apply_player_packet(source, player_damage[source]);
        });
    }
    for (Word blocker = next_in_mask(layout.blockers, no_target);
         blocker != no_target; blocker = next_in_mask(layout.blockers, blocker)) {
        const Word attacker = fields[layout.blocking + blocker] - 1;
        if (has_bit(layout.attackers, attacker) && deals_in_current_step(attacker)) {
            const auto abilities = keywords(attacker);
            const Word amount = blocker_counts[attacker] == 1 && !(abilities & cards::trample)
                ? std::max(0, power(attacker)) : fields[layout.assignment + blocker];
            if (shared) batch.add(defender, blocker, amount);
            else apply_creature_packet(attacker, blocker, amount, abilities);
        }
        write(layout.assignment + blocker, 0);
    }
    // Resolve shared replacement budgets over the full batch before distributing damage.
    if (shared) {
        rewrite_damage_batch(batch, combat);
        visit_damage_batch(batch, [&](const DamagePacket& packet) {
            if (player_target(packet.target)) apply_player_packet(packet.source, packet.amount);
            else apply_creature_packet(packet.source, packet.target, packet.amount, keywords(packet.source));
        });
    }

    // All contributions were established before a creature can leave combat.
    change_life(defender, -to_player);
    if (gains_life) {
        // Damage from one source is one gain. Distinct sources each get their own replacements and triggers.
        for (Word card = 0; card < fields[card_count]; ++card) {
            if (lifelink_amounts[card]) gain_life(controller_of(card), lifelink_amounts[card]);
        }
    }
    Masks victims{}, deathtouch_victims{};
    for (Word card = 0; card < fields[card_count]; ++card) {
        if (damage[card] && apply_creature_damage(card, damage[card], lethal[card])) {
            victims[block(card)] |= bit(card);
            if (lethal[card]) deathtouch_victims[block(card)] |= bit(card);
        }
    }
    if (std::any_of(victims.begin(), victims.end(), [](Mask group) { return group != 0; })) {
        settle_lethal_moves(victims, deathtouch_victims);
    }
    finish_resolution(false);
}

/*!
 * @brief Clear the combat decisions and relationships at the end of combat.
 */
void PriorityPosition::reset_combat() {
    for (Word blocker = next_in_mask(layout.blockers, no_target);
         blocker != no_target; blocker = next_in_mask(layout.blockers, blocker)) {
        write(layout.blocking + blocker, 0);
    }
    for (int b = 0; b < layout.blocks; ++b) {
        write(layout.attackers + b, 0);
        write(layout.blocked + b, 0);
        write(layout.blockers + b, 0);
        write(layout.early_damage + b, 0);
        if (layout.attack_group_storage) write(layout.declared_attackers + b, 0);
    }
    write(had_attackers, 0);
}
