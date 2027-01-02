/*!
 * @file turn.cpp
 * @brief Advance phases and resolve end-of-turn cleanup.
 *
 * Advances the active turn through priority windows, combat and cleanup. Rules that
 * require player input expose a pending decision before turn progression continues.
 */
#include "../engine/priority_state.hpp"

using namespace cards::detail;

/*!
 * @brief Empty mana pools and advance to the next phase or turn-based action.
 * Open a priority window only after the new phase's automatic work and required choices.
 *
 * Runs rules at the boundary between priority windows, including combat and turn-based actions.
 * Progress pauses when those rules open another decision.
 */
void PriorityPosition::advance_window() {
    const Word actor = fields[active];
    const auto current = static_cast<Phase>(fields[phase]);
    if (current == Phase::isolated) {
        write(closed, code(Stop::window_closed));
        return;
    }
    for (int i = 0; i < 2 * color_count; ++i) write(mana + i, 0);
    auto next = Phase::upkeep;
    switch (current) {
    case Phase::upkeep:
        if (fields[turn] == 1 && fields[skip_first_draw]) {
            next = Phase::precombat_main;
        } else {
            next = Phase::draw;
        }
        break;
    case Phase::draw: next = Phase::precombat_main; break;
    case Phase::precombat_main: next = Phase::begin_combat; break;
    case Phase::begin_combat: next = Phase::declare_attackers; break;
    case Phase::declare_attackers:
        next = fields[had_attackers] ? Phase::declare_blockers : Phase::end_combat;
        break;
    case Phase::declare_blockers:
        next = needs_first_damage() ? Phase::first_combat_damage : Phase::combat_damage;
        break;
    case Phase::first_combat_damage: next = Phase::combat_damage; break;
    case Phase::combat_damage: next = Phase::end_combat; break;
    case Phase::end_combat:
        reset_combat();
        next = Phase::postcombat_main;
        break;
    case Phase::postcombat_main: next = Phase::end_step; break;
    case Phase::end_step: case Phase::cleanup: begin_cleanup(); return;
    default: assert(false); break;
    }

    write(phase, code(next));
    write(main_phase, main(next));
    if (next == Phase::draw) {
        if (!draw_with_replacements(actor)) {
            lose(1 << actor);
            return;
        }
    }
    switch (next) {
    case Phase::declare_attackers: begin_declaration(Decision::attackers); return;
    case Phase::declare_blockers: begin_declaration(Decision::blockers); return;
    case Phase::first_combat_damage: record_first_damage(); [[fallthrough]];
    case Phase::combat_damage: begin_damage(no_target); return;
    case Phase::begin_combat:
        if (has_combat_start_observers) capture_player_event(actor, cards::Event::begin_combat, combat_start_sources);
        if (fields[pending_size]) finish_resolution();
        else open_priority();
        break;
    case Phase::end_step:
        if (has_end_triggers) capture_player_event(actor, cards::Event::end_step, end_sources);
        capture_delayed_batches();
        if (fields[pending_size]) finish_resolution();
        else open_priority();
        break;
    default: open_priority(); break;
    }
}

/*!
 * @brief Collect the required discard while temporary effects and damage still apply.
 */
void PriorityPosition::begin_cleanup() {
    write(phase, code(Phase::cleanup));
    Word hand = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        hand += std::popcount(mask(layout.zone(Zone::hand) + b) & owners[fields[active]][b]);
    }
    if (hand <= 7) {
        finish_cleanup();
        return;
    }
    write(decision, code(Decision::discard));
    write(decision_remaining, hand - 7);
}

/*!
 * @brief Apply the current discard decision and continue the waiting rules operation.
 *
 * Accumulates the selected cards before moving them. The final choice resumes
 * either cleanup or the suspended spell or ability.
 */
void PriorityPosition::apply_discard(Word card) {
    set_bit(layout.discarded, card);
    const Word remaining = fields[decision_remaining] - 1;
    write(decision_remaining, remaining);
    if (remaining) {
        write(decision_card, card + 1);
        return;
    }
    const bool in_effect = fields[decision] == code(Decision::choose_move);
    const Word next = fields[program_counter];
    const bool sacrifice = in_effect && !next;
    const bool batch_discard = !sacrifice && (fields[zone_replacement_count] || fields[semantic_frame]);
    Masks chosen{};
    for (Word selected = next_in_mask(layout.discarded, no_target);
         selected != no_target; selected = next_in_mask(layout.discarded, selected)) {
        if (sacrifice || batch_discard) chosen[block(selected)] |= bit(selected);
        else move_card(selected, Zone::hand, Zone::graveyard);
        clear_bit(layout.discarded, selected);
    }
    if (batch_discard) move_batch(chosen, Zone::hand, Zone::graveyard);
    write(decision, code(Decision::priority));
    write(decision_card, 0);
    if (!in_effect) {
        finish_cleanup();
    } else {
        if (fields[semantic_frame]) {
            if (sacrifice) creatures_die(chosen);
            resume_semantic_program();
        } else if (sacrifice) {
            creatures_die(chosen);
            write(resolving_card, 0);
            write(resolving_controller_override, 0);
            write(resolving_target, 0);
            if (fields[resolving_facts]) write_trigger_facts(resolving_facts, 0, {});
        } else if (next == -1) {
            // Terminal discard in an activated or triggered program. Its
            // synchronous prefix has already resolved, so never replay it.
            write(resolving_card, 0);
            write(resolving_controller_override, 0);
            write(resolving_target, 0);
            write(program_counter, 0);
            if (fields[resolving_facts]) write_trigger_facts(resolving_facts, 0, {});
        } else {
            run_spell_program(fields[resolving_card] - 1, next, no_target);
        }
        if (fields[decision] == code(Decision::priority)) finish_resolution();
    }
}

/*!
 * @brief Return eligible sacrifice or discard slots for one block.
 */
PriorityPosition::Mask PriorityPosition::move_choices(Word who, bool sacrifice, int block) const noexcept {
    if (sacrifice) return matching_creatures(who, block, {});
    return mask(layout.zone(Zone::hand) + block) & owners[who][block];
}

/*!
 * @brief Remove damage and end temporary effects together after discard.
 * State-based actions or waiting triggers may open an exceptional cleanup priority window.
 */
void PriorityPosition::finish_cleanup() {
    Masks permanents{};
    for (auto field = layout.damage_history; field < layout.stack_facts; ++field) write(field, 0);
    for (int b = 0; b < layout.blocks; ++b) {
        permanents[b] = mask(layout.zone(Zone::battlefield) + b);
        for (Mask creatures = permanents[b];
             creatures; creatures &= creatures - 1) {
            const Word card = b * block_bits + std::countr_zero(creatures);
            write(layout.damage + card, 0);
            write(layout.temporary + card, 0);
            if (layout.modifier_storage) write(layout.temporary_keywords + card, 0);
            if (layout.toughness_storage) write(layout.temporary_toughness + card, 0);
        }
    }
    expire_player_replacements();
    if (fields[layer_change_count]) retire_layer_changes(no_target, true);
    const auto mark = changes.size();
    settle_continuous(true);
    bool moved = false;
    for (int b = 0; b < layout.blocks; ++b) {
        moved |= permanents[b] != mask(layout.zone(Zone::battlefield) + b);
    }
    if (moved || changes.size() != mark || fields[pending_size]) {
        finish_resolution();
        return;
    }

    const Word actor = 1 - fields[active];
    for (int b = 0; b < layout.blocks; ++b) {
        const auto slot = layout.tapped + b;
        Mask untap = mask(slot) & controller_mask(actor, b);
        if (layout.untap_storage) {
            const auto skips = layout.skip_untap + b;
            untap &= ~mask(skips);
            write(skips, std::bit_cast<Word>(mask(skips) & ~controller_mask(actor, b)));
        }
        if (has_untap_auras) {
            for (Mask remaining = untap; remaining; remaining &= remaining - 1) {
                const Word card = b * block_bits + std::countr_zero(remaining);
                if (attached_restricts(card, &cards::AuraRule::skip_untap)) untap &= ~bit(card);
            }
        }
        write(slot, std::bit_cast<Word>(mask(slot) & ~untap));
    }
    write(active, actor);
    write(turn, fields[turn] + 1);
    write(lands_played, 0);
    write(lands_played + 1, 0);
    for (std::size_t i = 0; i < history_words; ++i) write(turn_history + i, 0);
    if (layout.stores_trigger_limits()) for (Word card = 0; card < fields[card_count]; ++card)
        write(layout.triggered_this_turn + card, 0);
    write(phase, code(Phase::upkeep));
    if (has_upkeep_triggers) capture_player_event(actor, cards::Event::upkeep, upkeep_sources);
    if (fields[pending_size]) finish_resolution();
    else open_priority();
}
