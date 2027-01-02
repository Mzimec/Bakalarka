/*!
 * @file replacement.cpp
 * @brief Interpret replacement effects before committing game events.
 * Choices can suspend an action and cause deterministic replay from an undo mark.
 *
 * Selects applicable providers for damage, draws and zone moves. An event can be
 * rewritten several times before the rules commit it, with player choices handled through replay.
 */
#include "engine/priority_state.hpp"

#include <stdexcept>

using namespace cards::detail;

namespace {
/*!
 * @brief Signal that event rewriting requires another player decision.
 *
 * Carries the options and affected player back to the transaction boundary.
 * The action that raised it is replayed after the player selects an option.
 */
struct ReplacementChoice {
    Decision decision;
    Word actor, card, selected_rule;
    Zone destination;
    PriorityPosition::Masks options;
    PlayerEvent player_event;
    Word amount, damage_target, other_damage_source;
};

bool rule_active(const PlayerEventReplacement& rule) noexcept {
    return rule.uses != 0 && rule.budget != 0;
}

bool comparison(EventOp op) noexcept {
    return op >= EventOp::equal && op <= EventOp::includes;
}

bool predicate_instruction(EventOp op) noexcept {
    return op >= EventOp::equal && op <= EventOp::logical_or;
}

bool mutation_instruction(EventOp op) noexcept {
    return (op >= EventOp::redirect && op <= EventOp::attach_entry)
        || op == EventOp::emit_draw || op == EventOp::emit_life_change;
}
}

/*!
 * @brief Validate the predicate stack and transformation instructions for the event type.
 *
 * Checks that a program reads and writes fields available for this event kind.
 * Validates operand stack usage before the interpreter executes the program.
 */
bool cards::detail::valid_event_program(std::span<const EventInstruction> program, PlayerEvent type, bool entry) noexcept {
    if (program.size() > event_code_capacity) return false;
    Word depth = 0;
    bool effects = false, mutated = false;
    for (std::size_t i = 0; i < program.size(); ++i) {
        const auto& step = program[i];
        if (comparison(step.op)) {
            const auto field = static_cast<EventField>(step.input);
            if (field < EventField::amount || field > EventField::actor_hand_size) return false;
            if (((field >= EventField::entry_types && field <= EventField::entry_tapped)
                    || field == EventField::entry_has_attachment) && !entry) return false;
            if ((field == EventField::damage_origin || field == EventField::damage_controller
                    || field == EventField::target_is_player
                    || (field >= EventField::target_damage && field <= EventField::target_toughness)) && type != PlayerEvent::damage) return false;
            if (field == EventField::actor_hand_size && type != PlayerEvent::draw) return false;
            ++depth;
        } else if (step.op >= EventOp::logical_not && step.op <= EventOp::logical_or) {
            if (step.input || step.value || depth < (step.op == EventOp::logical_not ? 1 : 2)) return false;
            if (step.op != EventOp::logical_not) --depth;
        } else if (step.op == EventOp::begin_effects) {
            if (effects || depth > 1 || step.input || step.value) return false;
            effects = true;
            depth = 0;
        } else if (step.op == EventOp::when) {
            if (!effects || depth != 1 || step.input || step.value <= 0
                    || static_cast<std::size_t>(step.value) > program.size() - i - 1) return false;
            for (int j = 1; j <= step.value; ++j) {
                if (!mutation_instruction(program[i + j].op)) return false;
            }
            depth = 0;
        } else {
            if (depth > (effects ? 0 : 1) || step.input) return false;
            effects = mutated = true;
            depth = 0;
            switch (step.op) {
            case EventOp::redirect:
                if (type != PlayerEvent::none || !replaceable_zone(static_cast<Zone>(step.value))) return false;
                break;
            case EventOp::tap_entry:
                if (!entry || step.value) return false;
                break;
            case EventOp::add_counters:
                if (!entry || step.value < 1 || step.value > stat_limit) return false;
                break;
            case EventOp::set_controller:
                if (!entry || !player(step.value)) return false;
                break;
            case EventOp::prevent: case EventOp::multiply:
                if (type != PlayerEvent::damage || step.value < 1 || step.value > stat_limit) return false;
                break;
            case EventOp::set_amount:
                if (type != PlayerEvent::damage || step.value < 0 || step.value > stat_limit) return false;
                break;
            case EventOp::add_amount:
                if (type != PlayerEvent::damage || step.value < -stat_limit || step.value > stat_limit) return false;
                break;
            case EventOp::set_entry_counters:
                if (!entry || step.value < 0 || step.value > stat_limit) return false;
                break;
            case EventOp::untap_entry:
                if (!entry || step.value) return false;
                break;
            case EventOp::cancel_move:
                if (type != PlayerEvent::none || step.value) return false;
                break;
            case EventOp::copy_into:
                if (!entry || step.value < 0 || step.value > cards_capacity) return false;
                break;
            case EventOp::attach_entry:
                if (!entry || step.value < 1 || step.value > cards_capacity) return false;
                break;
            case EventOp::emit_draw:
                if (type != PlayerEvent::draw || step.value < 1 || step.value > cards_capacity) return false;
                break;
            case EventOp::emit_life_change:
                if (type != PlayerEvent::draw || !step.value || step.value < -stat_limit || step.value > stat_limit) return false;
                break;
            case EventOp::skip_draw:
                if (type != PlayerEvent::draw || step.value) return false;
                break;
            case EventOp::draw_to:
                if (type != PlayerEvent::draw || !replaceable_zone(static_cast<Zone>(step.value))
                        || step.value == code(Zone::library) || step.value == code(Zone::battlefield)) return false;
                break;
            default: return false;
            }
        }
    }
    return program.empty() || (mutated && !depth);
}

EventInstruction PriorityPosition::event_instruction(Word index) const noexcept {
    const auto base = layout.event_code + index * event_instruction_words;
    return {static_cast<EventOp>(fields[base]), fields[base + 1], fields[base + 2]};
}

void PriorityPosition::write_event_instruction(Word index, EventInstruction instruction) {
    const auto base = layout.event_code + index * event_instruction_words;
    write(base, static_cast<Word>(instruction.op));
    write(base + 1, instruction.input);
    write(base + 2, instruction.value);
}

/*!
 * @brief Reclaim code for inactive programs and journal the affected offsets.
 *
 * Reclaims instruction slots held by inactive rules and adjusts the ranges of surviving rules.
 * Use journaled writes so compaction can be undone along with the action that triggered it.
 */
void PriorityPosition::compact_event_programs() {
    std::array<EventInstruction, event_code_capacity> compact;
    Word used = 0;
    const auto retain = [&](EventProgram& range) {
        if (!range.size) return;
        for (Word i = 0; i < range.size; ++i) compact[used + i] = event_instruction(range.offset + i);
        range.offset = used;
        used += range.size;
    };
    for (Word i = 0; i < fields[zone_replacement_count]; ++i) {
        auto rule = zone_replacement(i);
        retain(rule.program);
        set_zone_replacement(i, rule);
    }
    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
        auto rule = player_replacement(i);
        retain(rule.program);
        set_player_replacement(i, rule);
    }
    for (Word i = 0; i < fields[event_code_count]; ++i) write_event_instruction(i, i < used ? compact[i] : EventInstruction{});
    write(event_code_count, used);
}

EventProgram PriorityPosition::store_event_program(std::span<const EventInstruction> code) {
    if (code.empty()) return {};
    if (code.size() > static_cast<std::size_t>(event_code_capacity - fields[event_code_count])) compact_event_programs();
    if (code.size() > static_cast<std::size_t>(event_code_capacity - fields[event_code_count])) {
        throw std::length_error("Native replacement instruction pool exhausted");
    }
    const EventProgram range{fields[event_code_count], static_cast<Word>(code.size())};
    for (Word i = 0; i < range.size; ++i) write_event_instruction(range.offset + i, code[i]);
    write(event_code_count, range.offset + range.size);
    return range;
}

PriorityPosition::Word PriorityPosition::event_entry_types(const ReplacementEvent& event, Word& memo) const noexcept {
    if (memo == no_target) {
        const auto& incoming = event.entry.copied_kind ? cards::definition(event.entry.copied_kind)
            : event.incoming_token_kind ? cards::definition(event.incoming_token_kind) : definition(event.subject);
        memo = projected_entry_types(event.subject, event.actor, cards::printed_permanent_types(incoming));
    }
    return memo;
}

/*!
 * @brief Evaluate the predicate instructions against a prospective event.
 *
 * Reads replacement event fields without consuming the provider's uses or prevention budget.
 */
bool PriorityPosition::event_predicate(const EventProgram& program, const ReplacementEvent& event,
                                       Word& projected_types) const noexcept {
    bool values[event_code_capacity];
    std::size_t size = 0;
    for (Word i = 0; i < program.size; ++i) {
        const auto step = event_instruction(program.offset + i);
        if (comparison(step.op)) {
            Word value = 0;
            switch (static_cast<EventField>(step.input)) {
            case EventField::amount: value = event.amount; break;
            case EventField::actor: value = event.actor; break;
            case EventField::source_zone: value = code(event.source); break;
            case EventField::destination: value = code(event.destination); break;
            case EventField::entry_types: value = event_entry_types(event, projected_types); break;
            case EventField::entry_counters: value = event.entry.plus_counters; break;
            case EventField::entry_tapped: value = event.entry.tapped; break;
            case EventField::damage_origin: value = static_cast<Word>(event.damage.origin); break;
            case EventField::damage_controller: value = event.damage.controller; break;
            case EventField::actor_life: value = fields[life + event.actor]; break;
            case EventField::opposing_life: value = fields[life + 1 - event.actor]; break;
            case EventField::turn: value = fields[turn]; break;
            case EventField::phase: value = fields[phase]; break;
            case EventField::target_is_player: value = player_target(event.target); break;
            case EventField::source_is_token:
                value = event.incoming_token_kind != 0 || (valid_card(event.subject) && event.subject >= layout.roster);
                break;
            case EventField::source_definition:
                value = event.damage.source_definition ? event.damage.source_definition
                    : event.incoming_token_kind ? event.incoming_token_kind
                    : valid_card(event.subject) ? definition_id(event.subject) : 0;
                break;
            case EventField::target_damage: case EventField::target_counters:
            case EventField::target_power: case EventField::target_toughness:
                value = -1;
                if (valid_card(event.target) && in_zone(event.target, Zone::battlefield)) {
                    if (static_cast<EventField>(step.input) == EventField::target_damage) value = fields[layout.damage + event.target];
                    else if (static_cast<EventField>(step.input) == EventField::target_counters) value = fields[layout.counters + event.target];
                    else if (static_cast<EventField>(step.input) == EventField::target_power) value = power(event.target);
                    else value = toughness(event.target);
                }
                break;
            case EventField::entry_has_attachment: value = event.attached_to != no_target; break;
            case EventField::actor_hand_size:
                for (int b = 0; b < layout.blocks; ++b) {
                    value += std::popcount(mask(layout.zone(Zone::hand) + b) & owners[event.actor][b]);
                }
                break;
            }
            if (step.op == EventOp::equal) values[size++] = value == step.value;
            else if (step.op == EventOp::at_least) values[size++] = value >= step.value;
            else if (step.op == EventOp::at_most) values[size++] = value <= step.value;
            else values[size++] = (value & step.value) == step.value;
        } else if (step.op == EventOp::logical_not) {
            values[size - 1] = !values[size - 1];
        } else if (step.op == EventOp::logical_and || step.op == EventOp::logical_or) {
            const bool last = values[--size];
            values[size - 1] = step.op == EventOp::logical_and ? values[size - 1] && last : values[size - 1] || last;
        } else {
            break;
        }
    }
    return !size || values[0];
}

/*!
 * @brief Apply the guarded transformation to the pending event and record any follow-up operations.
 *
 * Evaluates conditions and rewrites the pending event. Some draw programs schedule
 * follow-up operations for the draw handler to execute.
 */
bool PriorityPosition::run_event_program(const EventProgram& program, ReplacementEvent& event, Word rule_index) {
    if (!program.size) return false;
    Word i = 0;
    // Applicability already evaluated the leading predicate. A guard in the
    // effect body reads the updated event at that point in the transformation.
    while (i < program.size && predicate_instruction(event_instruction(program.offset + i).op)) ++i;
    if (i < program.size && event_instruction(program.offset + i).op == EventOp::begin_effects) ++i;
    for (; i < program.size; ++i) {
        auto step = event_instruction(program.offset + i);
        if (predicate_instruction(step.op)) {
            const auto begin = i;
            do {
                step = event_instruction(program.offset + ++i);
            } while (predicate_instruction(step.op));
            assert(step.op == EventOp::when);
            Word projected_types = no_target;
            if (!event_predicate({program.offset + begin, i - begin}, event, projected_types)) i += step.value;
            continue;
        }
        switch (step.op) {
        case EventOp::redirect:
            if (step.value != code(Zone::battlefield) || event.source == Zone::battlefield
                    || event.incoming_token_kind || can_enter_battlefield(event.subject, event.attached_to)) {
                event.destination = static_cast<Zone>(step.value);
            }
            break;
        case EventOp::tap_entry: event.entry.tapped = 1; break;
        case EventOp::add_counters:
            if (event.entry.plus_counters > stat_limit - step.value) {
                throw std::overflow_error("Native entry counters exceed their range");
            }
            event.entry.plus_counters += step.value;
            break;
        case EventOp::set_controller: event.entry.controller = step.value; break;
        case EventOp::prevent: {
            const auto budget_at = player_replacement_rules + rule_index * player_replacement_words + player_replacement_budget;
            const auto budget = fields[budget_at];
            const auto n = std::min(event.amount, budget < 0 ? step.value : std::min(budget, step.value));
            if (budget >= 0) write(budget_at, budget - n);
            event.amount -= n;
            break;
        }
        case EventOp::multiply:
            if (event.amount > stat_limit / step.value) throw std::overflow_error("Native replacement damage exceeds its range");
            event.amount *= step.value;
            break;
        case EventOp::set_amount: event.amount = step.value; break;
        case EventOp::add_amount:
            if (event.amount + step.value > stat_limit) throw std::overflow_error("Native replacement damage exceeds its range");
            event.amount = std::max(0, event.amount + step.value);
            break;
        case EventOp::set_entry_counters: event.entry.plus_counters = step.value; break;
        case EventOp::untap_entry: event.entry.tapped = 0; break;
        case EventOp::cancel_move: event.destination = event.source; break;
        case EventOp::copy_into:
            if (event.destination == Zone::battlefield) apply_copy_entry(event, step.value);
            break;
        case EventOp::attach_entry: {
            const auto host = step.value - 1;
            if (event.destination == Zone::battlefield && host != event.subject && valid_card(host)
                    && in_zone(host, Zone::battlefield) && is_creature(host)) {
                event.attached_to = event.entry.attached_to = host;
            }
            break;
        }
        case EventOp::emit_draw: case EventOp::emit_life_change:
            event.draw_replacement->operations.push_back(step);
            event.destination = Zone::absent;
            break;
        case EventOp::skip_draw: event.destination = Zone::absent; break;
        case EventOp::draw_to: event.destination = static_cast<Zone>(step.value); break;
        default: break; // The predicate has already been evaluated.
        }
        if (event.type == PlayerEvent::none) update_zone_actor(event);
    }
    return true;
}

bool PriorityPosition::has_replacements() const noexcept {
    return fields[zone_replacement_count] || fields[player_replacement_count];
}

PriorityAction PriorityPosition::replacement_option(Word option) const noexcept {
    if (current_decision() == Decision::entry_copy || current_decision() == Decision::entry_attachment) {
        const auto kind = current_decision() == Decision::entry_copy
            ? ActionKind::choose_entry_copy : ActionKind::choose_entry_attachment;
        return {code(kind), fields[replacement_card], option};
    }
    if (current_decision() == Decision::legend_keep) return {code(ActionKind::choose_legend), option, no_target};
    if (current_decision() == Decision::replacement_order) {
        return {code(ActionKind::order_zone_move), option, no_target};
    }
    if (current_decision() == Decision::damage_order) {
        if (fields[replacement_damage_target]) {
            return {code(ActionKind::order_player_damage), option, fields[replacement_damage_target] - 1};
        }
        const auto packet = decode_damage_packet(fields[replacement_actor], option, fields[replacement_card],
                                                 fields[replacement_other_damage_source] - 1, 0);
        return {code(ActionKind::order_damage_packet), option, packet.target, 0, packet.source};
    }
    if (current_decision() == Decision::replacement_acceptance) {
        return {code(option ? ActionKind::accept_replacement : ActionKind::decline_replacement),
                fields[replacement_card], fields[replacement_rule]};
    }
    return {code(ActionKind::choose_replacement), fields[replacement_card], option};
}

Word PriorityPosition::replacement_selection(PriorityAction action) const noexcept {
    if (current_decision() == Decision::replacement_order || current_decision() == Decision::damage_order || current_decision() == Decision::legend_keep) return action.card;
    if (current_decision() == Decision::replacement_acceptance) return action.kind == code(ActionKind::accept_replacement);
    return action.target;
}

/*!
 * @brief Run an action with its recorded replacement choices from a reversible mark.
 * On suspension, undo the partial action and keep the information needed to replay it.
 *
 * Saves the starting position, applies the action and collects choices in order.
 * A suspended action exposes a decision only after its partial writes have been reversed.
 */
bool PriorityPosition::apply_with_replacements(ReplacementOrigin origin, PriorityAction action, BattlefieldEntry entry) {
    const auto mark = changes.size();
    const auto saved_key = key;
    const bool pending = fields[replacement_decision] != 0;
    ReplacementReplay replay;
    // Recover the original action and append the new answer to its replay choices.
    if (pending) {
        replay.pending_kind = static_cast<Decision>(fields[replacement_decision]);
        replay.count = fields[replacement_count];
        for (Word i = 0; i < replay.count; ++i) {
            replay.choices[i] = static_cast<std::uint8_t>(mask(replacement_choices + i / 4) >> (8 * (i % 4)));
        }
        if (replay.count == replacement_choice_capacity) throw std::length_error("Too many replacement choices");
        replay.choices[replay.count++] = static_cast<std::uint8_t>(replacement_selection(action));
        origin = static_cast<ReplacementOrigin>(fields[replacement_origin]);
        std::array<Word, 6> words;
        std::copy_n(fields.begin() + replacement_action, words.size(), words.begin());
        action = std::bit_cast<PriorityAction>(words);
        entry = {fields[replacement_entry], fields[replacement_entry + 1], fields[replacement_entry + 2],
                 fields[replacement_entry + 3], fields[replacement_entry + 4]};
    }

    replacement_replay = &replay;
    try {
        if (pending) write(replacement_decision, 0);
        bool applied = false;
        switch (origin) {
        case ReplacementOrigin::action:
            if (legal(action)) {
                apply_action(action);
                applied = true;
            }
            break;
        case ReplacementOrigin::move:
            applied = apply_zone_move_body(action.card, static_cast<Zone>(action.target), entry);
            break;
        case ReplacementOrigin::control:
            applied = apply_control_change_body(action.card, action.target);
            break;
        }
        if (pending) {
            if (!applied || replay.consumed != replay.count) throw std::invalid_argument("Replacement replay did not match");
            const auto end = replacement_choices + (fields[replacement_count] + 3) / 4;
            for (auto field = replacement_frame; field < end; ++field) write(field, 0);
        }
        replacement_replay = nullptr;
        return applied;
    // Publish the new decision over the restored position, discarding partial rule effects.
    } catch (const ReplacementChoice& choice) {
        replacement_replay = nullptr;
        restore(mark, saved_key);
        if (replay.count == replacement_choice_capacity) throw std::length_error("Too many replacement choices");
        write(replacement_decision, code(choice.decision));
        write(replacement_actor, choice.actor);
        write(replacement_card, choice.card);
        write(replacement_zone, code(choice.destination));
        write(replacement_origin, static_cast<Word>(origin));
        write(replacement_count, replay.count);
        write(replacement_rule, choice.selected_rule);
        write(replacement_player_event, code(choice.player_event));
        write(replacement_event_amount, choice.amount);
        write(replacement_damage_target, choice.damage_target + 1);
        write(replacement_other_damage_source, choice.other_damage_source + 1);
        write(replacement_entry, entry.controller);
        write(replacement_entry + 1, entry.tapped);
        write(replacement_entry + 2, entry.plus_counters);
        write(replacement_entry + 3, entry.copied_kind);
        write(replacement_entry + 4, entry.attached_to);
        const auto words = std::bit_cast<std::array<Word, 6>>(action);
        for (std::size_t i = 0; i < words.size(); ++i) write(replacement_action + i, words[i]);
        for (int b = 0; b < block_count; ++b) write(replacement_options + b, std::bit_cast<Word>(choice.options[b]));
        if (pending) {
            const Word i = replay.count - 1;
            const auto field = replacement_choices + i / 4;
            write(field, std::bit_cast<Word>(mask(field) | (Mask{replay.choices[i]} << (8 * (i % 4)))));
        }
        return true;
    } catch (...) {
        replacement_replay = nullptr;
        restore(mark, saved_key);
        throw;
    }
}

/*!
 * @brief Consume the next replayed choice or suspend execution to request a new one.
 */
PriorityPosition::Word PriorityPosition::resolve_replacement_choice(Decision kind, Word who, Word card,
                                                                    Zone destination, const Masks& options,
                                                                    Word selected_rule, PlayerEvent event, Word amount,
                                                                    Word damage_target, Word other_damage_source) {
    auto& replay = *replacement_replay;
    if (replay.consumed == replay.count) {
        throw ReplacementChoice{kind, who, card, selected_rule, destination, options, event, amount,
                                damage_target, other_damage_source};
    }
    if (replay.consumed + 1 == replay.count) {
        if (kind != replay.pending_kind || who != fields[replacement_actor] || card != fields[replacement_card]
                || code(destination) != fields[replacement_zone] || selected_rule != fields[replacement_rule]
                || code(event) != fields[replacement_player_event] || amount != fields[replacement_event_amount]
                || damage_target + 1 != fields[replacement_damage_target]
                || other_damage_source + 1 != fields[replacement_other_damage_source]) {
            throw std::invalid_argument("Replacement boundary did not match");
        }
        for (int block_index = 0; block_index < block_count; ++block_index) {
            if (options[block_index] != mask(replacement_options + block_index)) {
                throw std::invalid_argument("Replacement menu did not match");
            }
        }
    }
    const Word option = replay.choices[replay.consumed++];
    if (!(options[block(option)] & bit(option))) throw std::invalid_argument("Replacement choice is unavailable");
    return option;
}

PlayerEventReplacement PriorityPosition::player_replacement(Word id) const noexcept {
    std::array<Word, player_replacement_words> words;
    std::copy_n(fields.begin() + player_replacement_rules + id * player_replacement_words, words.size(), words.begin());
    return std::bit_cast<PlayerEventReplacement>(words);
}

/*!
 * @brief Check whether the referenced replacement provider is still in the required incarnation.
 *
 * Checks the provider's slot, incarnation and zone against the current position.
 */
bool PriorityPosition::can_bind_provider(const ReplacementSource& source) const noexcept {
    if (!source.slot) return true;
    const Word slot = source.slot - 1;
    return valid_card(slot) && definition_id(slot) && fields[layout.revisions + slot] == source.revision
        && (source.active_zones & bit(code(zone_of(slot)))) != 0;
}

bool PriorityPosition::matches_controller(Word selector, const ReplacementSource& provider, Word who) const noexcept {
    if (provider.slot && abilities_suppressed(provider.slot - 1)) return false;
    return selector == no_target || selector == who
        || (selector == replacement_provider_controller && controller_of(provider.slot - 1) == who);
}

/*!
 * @brief Validate and bind a damage or draw rule to the position.
 */
bool PriorityPosition::install_player_replacement(PlayerEventReplacement rule, std::span<const EventInstruction> code) {
    if (!open_rule_boundary() || rule.program != EventProgram{} || (!code.empty() && !layout.stores_event_programs())
            || !valid_event_program(code, player_event(rule.transform), false) || !valid_player_replacement(rule) || !rule_active(rule)
            || (rule.expires_turn && rule.expires_turn < fields[turn]) || !can_bind_provider(rule.provider)) return false;
    const Word creature = rule.creature - 1;
    if (rule.creature && (!valid_card(creature) || !in_zone(creature, Zone::battlefield)
            || !is_creature(creature)
            || fields[layout.revisions + creature] != rule.creature_revision)) return false;
    const Word count = fields[player_replacement_count];
    if (count == player_replacement_capacity) {
        Word expired = 0;
        for (Word i = 0; i < count; ++i) expired += !rule_active(player_replacement(i));
        if (!expired) return false;
    }

    Word next = 0;
    for (Word i = 0; i < count; ++i) {
        const auto candidate = player_replacement(i);
        if (rule_active(candidate)) set_player_replacement(next++, candidate);
    }
    set_player_replacement(next++, rule);
    for (Word i = next; i < count; ++i) set_player_replacement(i, {});
    write(player_replacement_count, next);
    if (!code.empty()) {
        rule.program = store_event_program(code);
        set_player_replacement(next - 1, rule);
    }
    return true;
}

void PriorityPosition::set_player_replacement(Word index, const PlayerEventReplacement& rule) {
    const auto base = player_replacement_rules + index * player_replacement_words;
    const auto words = std::bit_cast<std::array<Word, player_replacement_words>>(rule);
    for (std::size_t i = 0; i < words.size(); ++i) write(base + i, words[i]);
}

void PriorityPosition::expire_player_replacements() {
    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
        const auto rule = player_replacement(i);
        if (rule.expires_turn && rule.expires_turn <= fields[turn]) {
            write(player_replacement_rules + i * player_replacement_words + player_replacement_uses, 0);
        }
    }
}

/*!
 * @brief Deactivate replacements whose bound source is departing.
 */
void PriorityPosition::retire_bound_replacements(Word card, Zone source) {
    for (Word i = 0; i < fields[zone_replacement_count]; ++i) {
        if (zone_replacement(i).provider.slot == card + 1) {
            write(zone_replacement_rules + i * zone_replacement_words + replacement_uses, 0);
        }
    }
    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
        const auto rule = player_replacement(i);
        if (rule.provider.slot == card + 1 || (source == Zone::battlefield && rule.creature == card + 1)) {
            write(player_replacement_rules + i * player_replacement_words + player_replacement_uses, 0);
        }
    }
}

bool PriorityPosition::matches_recipient(const PlayerEventReplacement& rule, Word who, Word creature) const noexcept {
    if (!matches_controller(rule.player, rule.provider, who)) return false;
    if (rule.damage_targets != DamageTargets::bound) {
        return creature != no_target || rule.damage_targets == DamageTargets::players_and_creatures;
    }
    return rule.creature == creature + 1
        && (creature == no_target || rule.creature_revision == fields[layout.revisions + creature]);
}

bool PriorityPosition::competing_damage(Word target) const noexcept {
    const Word creature = player_target(target) ? no_target : target;
    const Word who = creature == no_target ? target - first_player_target : controller_of(creature);
    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
        const auto rule = player_replacement(i);
        if (rule_active(rule) && player_event(rule.transform) == PlayerEvent::damage
                && matches_recipient(rule, who, creature) && (rule.uses > 0 || rule.budget > 0)
                && matches_damage_context(rule.condition, {DamageOrigin::combat, 1 - who}, who)) return true;
    }
    return false;
}

bool PriorityPosition::has_shared_damage(DamageContext damage) const noexcept {
    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
        const auto rule = player_replacement(i);
        if (rule.damage_targets != DamageTargets::bound && rule_active(rule)
                && (rule.condition.origin == DamageOrigin::any || rule.condition.origin == damage.origin)) return true;
    }
    return false;
}

PriorityPosition::DamagePacket PriorityPosition::decode_damage_packet(
        Word who, Word option, Word source, Word other_source, Word amount) const noexcept {
    if (source != no_target) return {other_source != no_target && option == source ? other_source : source, option, amount};
    // The affected side distinguishes a blocker's outbound and inbound
    // packets. Unblocked damage and excess trample use the attacker's slot.
    if (who == fields[active]) return {option, fields[layout.blocking + option] - 1, amount};
    if (has_bit(layout.attackers, option)) return {option, first_player_target + who, amount};
    return {fields[layout.blocking + option] - 1, option, amount};
}

/*!
 * @brief Resolve replacements for simultaneous damage packets before applying the resulting damage.
 *
 * Processes packets that may compete for a shared replacement resource.
 * Collects ordering choices before applying rewrites that can consume that resource.
 */
void PriorityPosition::rewrite_damage_batch(DamageBatch& batch, DamageContext damage) {
    const auto source_context = [&](const DamagePacket& packet) {
        return player(damage.controller) ? damage : DamageContext{damage.origin, controller_of(packet.source)};
    };
    std::array<std::pair<Word, Word>, 2 * cards_capacity> order;
    Word size = 0;
    // Collect both players' choices before resolving any event, in APNAP order.
    for (Word offset = 0; offset < 2; ++offset) {
        const Word who = fields[active] ^ offset;
        auto remaining = batch.queued[who];
        Word count = 0;
        for (Mask ids : remaining) count += std::popcount(ids);
        bool competing = false;
        if (count > 1) {
            for (int b = 0; b < block_count && !competing; ++b) {
                for (Mask ids = remaining[b]; ids && !competing; ids &= ids - 1) {
                    const auto packet = decode_damage_packet(who, b * block_bits + std::countr_zero(ids),
                                                             batch.source, batch.other_source, 0);
                    const Word creature = player_target(packet.target) ? no_target : packet.target;
                    for (Word i = 0; i < fields[player_replacement_count]; ++i) {
                        const auto rule = player_replacement(i);
                        if (rule_active(rule) && player_event(rule.transform) == PlayerEvent::damage
                                && (rule.uses > 0 || rule.budget > 0) && matches_recipient(rule, who, creature)
                                && matches_damage_context(rule.condition, source_context(packet), who)) {
                            competing = true;
                            break;
                        }
                    }
                }
            }
        }
        for (; competing && count > 1; --count) {
            const Word selected = resolve_replacement_choice(Decision::damage_order, who, batch.source, Zone::absent,
                remaining, 0, PlayerEvent::damage, 0, no_target, batch.other_source);
            order[size++] = {who, selected};
            remaining[block(selected)] &= ~bit(selected);
        }
        for (int b = 0; b < block_count; ++b) {
            for (Mask ids = remaining[b]; ids; ids &= ids - 1) {
                order[size++] = {who, b * block_bits + std::countr_zero(ids)};
            }
        }
    }
    for (Word i = 0; i < size; ++i) {
        const auto [who, option] = order[i];
        auto& amount = batch.amounts[who][option];
        const auto packet = decode_damage_packet(who, option, batch.source, batch.other_source, amount);
        amount = replace_damage(packet.source, packet.target, amount, source_context(packet));
    }
}

/*!
 * @brief Count eligible copy sources and optionally collect them as masks.
 *
 * Builds the eligible source mask for an as-enters copy choice.
 * The entering card has no battlefield incarnation yet.
 */
PriorityPosition::Word PriorityPosition::entry_copy_options(Word entering_card, Masks* output) const noexcept {
    Word total = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask slots = mask(layout.zone(Zone::battlefield) + b); slots; slots &= slots - 1) {
            const Word slot = b * block_bits + std::countr_zero(slots);
            if (slot == entering_card || !copyable_permanent(definition_id(slot))) continue;
            if (!output) return 1;
            (*output)[b] |= bit(slot);
            ++total;
        }
    }
    return total;
}

/*!
 * @brief Set the prospective entrant's copy definition from the selected source.
 *
 * Stores the chosen definition on the entry event. The zone-move commit applies
 * that override, leaving the underlying card identity available for later zone changes.
 */
void PriorityPosition::apply_copy_entry(ReplacementEvent& event, Word source_code) {
    Word source = source_code - 1;
    if (!source_code) {
        Masks options{};
        const auto size = entry_copy_options(event.subject, &options);
        if (size > 1) {
            source = resolve_replacement_choice(Decision::entry_copy, event.actor, event.subject, Zone::battlefield, options);
        } else {
            for (int b = 0; b < layout.blocks; ++b) {
                if (options[b]) source = b * block_bits + std::countr_zero(options[b]);
            }
        }
    }
    if (source != event.subject && valid_card(source) && in_zone(source, Zone::battlefield)
            && copyable_permanent(definition_id(source))) event.entry.copied_kind = definition_id(source);
}

void PriorityPosition::update_zone_actor(ReplacementEvent& event) const noexcept {
    event.actor = event.destination == Zone::battlefield && event.entry.controller != no_target
        ? event.entry.controller
        : event.incoming_token_kind ? event.incoming_token_owner : controller_of(event.subject);
}

bool PriorityPosition::matches_zone_move(const ReplacementEvent& event, const ZoneReplacement& rule,
                                         Word& projected_types) const noexcept {
    if (!rule.uses || rule.requested != event.destination || !matches_source_zone(rule, event.source)
            || !matches_controller(rule.controller, rule.provider, event.actor)) return false;
    const auto& condition = rule.entry_condition;
    if (condition.self_only && (event.incoming_token_kind || rule.provider.slot != event.subject + 1)) return false;
    if ((condition.tap == EntryTap::tapped && !event.entry.tapped)
            || (condition.tap == EntryTap::untapped && event.entry.tapped)
            || event.entry.plus_counters < condition.minimum_counters
            || (condition.maximum_counters_plus_one && event.entry.plus_counters >= condition.maximum_counters_plus_one)) {
        return false;
    }
    if (condition.required_types || condition.excluded_types) {
        event_entry_types(event, projected_types);
        if ((projected_types & condition.required_types) != condition.required_types
                || (projected_types & condition.excluded_types)) return false;
    }
    if (rule.program.size) return event_predicate(rule.program, event, projected_types);
    switch (rule.transform) {
    case ZoneMoveTransform::redirect:
        return rule.destination != Zone::battlefield || rule.destination == event.source
            || event.incoming_token_kind || can_enter_battlefield(event.subject, event.attached_to);
    case ZoneMoveTransform::tap_on_entry: return !event.entry.tapped;
    case ZoneMoveTransform::add_entry_counters: case ZoneMoveTransform::change_entry_controller: return true;
    case ZoneMoveTransform::copy_entry:
        return rule.amount ? valid_card(rule.amount - 1) && event.subject != rule.amount - 1
            && in_zone(rule.amount - 1, Zone::battlefield) && copyable_permanent(definition_id(rule.amount - 1))
            : entry_copy_options(event.subject) != 0;
    }
    return false;
}

/*!
 * @brief Select the next applicable replacement using event priority and the affected player's choice.
 *
 * Finds usable providers for the event as currently rewritten. When an affected player
 * must choose, the replay mechanism supplies the answer or suspends the action.
 */
const cards::Definition* PriorityPosition::intrinsic_entry_definition(const ReplacementEvent& event) const noexcept {
    if (event.type != PlayerEvent::none || event.destination != Zone::battlefield
            || event.source == Zone::battlefield) return nullptr;
    const auto kind = event.entry.copied_kind ? event.entry.copied_kind
        : event.incoming_token_kind ? event.incoming_token_kind
        : valid_card(event.subject) ? physical_definition_id(event.subject) : 0;
    return cards::valid_definition(kind) ? &cards::definition(kind) : nullptr;
}

bool PriorityPosition::intrinsic_entry_applies(const ReplacementEvent& event) const noexcept {
    const auto* def = intrinsic_entry_definition(event);
    if (!def) return false;
    if (def->enters_tapped && !event.entry.tapped) return true;
    for (const auto& rule : def->entry_rules)
        if ((rule.plus_counters || (rule.tapped && !event.entry.tapped))
                && predicate(rule.condition, event.actor)) return true;
    return false;
}

void PriorityPosition::apply_intrinsic_entry(ReplacementEvent& event) const {
    const auto* def = intrinsic_entry_definition(event);
    if (!def) return;
    if (def->enters_tapped) event.entry.tapped = 1;
    for (const auto& rule : def->entry_rules) {
        if (!predicate(rule.condition, event.actor)) continue;
        if (rule.tapped) event.entry.tapped = 1;
        if (event.entry.plus_counters > stat_limit - rule.plus_counters)
            throw std::overflow_error("Native entry counters exceed their range");
        event.entry.plus_counters += rule.plus_counters;
    }
}

PriorityPosition::Word PriorityPosition::choose_replacement(const ReplacementEvent& event, Mask& considered) {
    const bool zone_move = event.type == PlayerEvent::none;
    const Zone requested_zone = zone_move ? event.destination : Zone::absent;
    if (zone_move && event.source == requested_zone) return no_target;
    const Word count = fields[zone_move ? zone_replacement_count : player_replacement_count];
    const Word creature = event.target == no_target || player_target(event.target) ? no_target : event.target;
    Word projected_types = no_target;
    for (;;) {
        Masks options{};
        Word chosen = no_target, priority_value = 0;
        for (Word i = 0; i < count; ++i) {
            if (considered & bit(i)) continue;
            Word category;
            if (zone_move) {
                const auto rule = zone_replacement(i);
                if (!matches_zone_move(event, rule, projected_types)) continue;
                category = rule.priority;
            } else {
                const auto rule = player_replacement(i);
                if (!rule_active(rule) || player_event(rule.transform) != event.type
                        || !matches_recipient(rule, event.actor, creature)
                        || (event.type == PlayerEvent::damage
                            && (!matches_damage_amount(rule.condition, event.amount)
                                || !matches_damage_context(rule.condition, event.damage, event.actor)))
                        || (!rule.program.size
                            ? (rule.transform == PlayerEventTransform::exile_draw && fields[library_top + event.actor] == no_target)
                            : !event_predicate(rule.program, event, projected_types))) continue;
                category = rule.priority;
            }
            if (chosen == no_target || category < priority_value) {
                chosen = i;
                priority_value = category;
                options[0] = bit(i);
            } else if (category == priority_value) {
                options[0] |= bit(i);
            }
        }
        // Entry characteristics participate in the ordinary replacement ordering.
        // Control (1) and copy (2) replacements precede ordinary effects (4).
        constexpr Word ordinary_priority = 4;
        if (!(considered & bit(intrinsic_entry_replacement)) && intrinsic_entry_applies(event)) {
            if (chosen == no_target || ordinary_priority < priority_value) {
                chosen = intrinsic_entry_replacement;
                options[0] = bit(chosen);
            } else if (ordinary_priority == priority_value) {
                options[0] |= bit(intrinsic_entry_replacement);
            }
        }
        if (chosen == no_target) return no_target;
        if (std::popcount(options[0]) > 1) {
            chosen = resolve_replacement_choice(Decision::replacement, event.actor, event.subject,
                requested_zone, options, 0, event.type, event.amount, event.target);
        }
        considered |= bit(chosen);
        if (zone_move && chosen == intrinsic_entry_replacement) return chosen;
        const auto base = zone_move ? zone_replacement_rules + chosen * zone_replacement_words
                                    : player_replacement_rules + chosen * player_replacement_words;
        const auto optional = zone_move ? offsetof(ZoneReplacement, optional) : offsetof(PlayerEventReplacement, optional);
        const auto uses = base + (zone_move ? replacement_uses : player_replacement_uses);
        if (fields[base + optional / sizeof(Word)]) {
            Masks acceptance{};
            acceptance[0] = 3;
            if (!resolve_replacement_choice(Decision::replacement_acceptance, event.actor, event.subject,
                    requested_zone, acceptance, chosen, event.type, event.amount, event.target)) continue;
        }
        if (fields[uses] > 0) write(uses, fields[uses] - 1);
        return chosen;
    }
}

/*!
 * @brief Resolve the attachment choice for an Aura entering outside normal targeted spell resolution.
 */
void PriorityPosition::prepare_aura_entry(ReplacementEvent& event) {
    if (event.destination != Zone::battlefield || event.source == Zone::battlefield) return;
    const auto kind = event.entry.copied_kind ? event.entry.copied_kind
        : event.incoming_token_kind ? event.incoming_token_kind : definition_id(event.subject);
    if (!cards::valid_definition(kind) || cards::definition(kind).effect != cards::Effect::aura) return;

    const auto valid_host = [&](Word host) {
        return valid_card(host) && host != event.subject && in_zone(host, Zone::battlefield) && is_creature(host);
    };
    if (event.attached_to == no_target) {
        Masks options{};
        Word first = no_target, count = 0;
        for (int b = 0; b < layout.blocks; ++b) {
            options[b] = creatures_in_block(b) & mask(layout.zone(Zone::battlefield) + b);
            if (!options[b]) continue;
            if (first == no_target) first = b * block_bits + std::countr_zero(options[b]);
            count += std::popcount(options[b]);
        }
        event.attached_to = count > 1
            ? resolve_replacement_choice(Decision::entry_attachment, event.actor, event.subject, Zone::battlefield, options)
            : first;
    }
    if (!valid_host(event.attached_to)) {
        event.destination = event.source == Zone::stack ? Zone::graveyard : event.source;
        return;
    }
    event.entry.attached_to = event.attached_to;
}

/*!
 * @brief Repeatedly rewrite the event while tracking replacements already considered.
 *
 * Filters providers again after each transformation because the new event fields may
 * change which rules apply. The considered mask travels with a continued draw.
 */
PriorityPosition::ReplacementEvent PriorityPosition::rewrite_event(ReplacementEvent event) {
    Mask considered = event.draw_replacement ? event.draw_replacement->considered : 0;
    for (;;) {
        const Word chosen = choose_replacement(event, considered);
        if (chosen == no_target) {
            if (event.type == PlayerEvent::none) {
                const auto destination = event.destination;
                prepare_aura_entry(event);
                if (destination != event.destination && event.destination == Zone::graveyard) continue;
            }
            return event;
        }
        if (event.type == PlayerEvent::none) {
            // Use the same zone transform as an installed tap-on-entry provider.
            ZoneReplacement rule{};
            if (chosen == intrinsic_entry_replacement) {
                apply_intrinsic_entry(event);
                continue;
            }
            rule = zone_replacement(chosen);
            if (!run_event_program(rule.program, event, chosen)) switch (rule.transform) {
            case ZoneMoveTransform::redirect: event.destination = rule.destination; break;
            case ZoneMoveTransform::tap_on_entry: event.entry.tapped = 1; break;
            case ZoneMoveTransform::add_entry_counters:
                if (event.entry.plus_counters > stat_limit - rule.amount) {
                    throw std::overflow_error("Native entry counters exceed their range");
                }
                event.entry.plus_counters += rule.amount;
                break;
            case ZoneMoveTransform::change_entry_controller: event.entry.controller = rule.amount; break;
            case ZoneMoveTransform::copy_entry: apply_copy_entry(event, rule.amount); break;
            }
            update_zone_actor(event);
            continue;
        }
        const auto rule = player_replacement(chosen);
        if (run_event_program(rule.program, event, chosen)) {
            if (event.draw_replacement && !event.draw_replacement->operations.empty()) {
                event.draw_replacement->considered = considered;
                return event;
            }
            if ((event.type == PlayerEvent::damage && !event.amount)
                    || (event.type == PlayerEvent::draw && event.destination != Zone::hand)) return event;
            continue;
        }
        switch (rule.transform) {
        case PlayerEventTransform::prevent_damage: {
            const Word prevented = std::min(event.amount, rule.budget < 0 ? rule.amount : rule.budget);
            if (rule.budget > 0) {
                write(player_replacement_rules + chosen * player_replacement_words + player_replacement_budget,
                      rule.budget - prevented);
            }
            event.amount -= prevented;
            if (!event.amount) return event;
            break;
        }
        case PlayerEventTransform::multiply_damage:
            if (event.amount > stat_limit / rule.amount) throw std::overflow_error("Native replacement damage exceeds its range");
            event.amount *= rule.amount;
            break;
        case PlayerEventTransform::exile_draw:
            event.destination = Zone::exile;
            return event;
        case PlayerEventTransform::skip_draw:
            event.destination = Zone::absent;
            return event;
        }
    }
}

PriorityPosition::Word PriorityPosition::replace_player_damage(Word source, Word who, Word amount, Word damage_controller) {
    return replace_damage(source, first_player_target + who, amount, {DamageOrigin::noncombat, damage_controller});
}

PriorityPosition::Word PriorityPosition::replace_damage(Word source, Word target, Word amount, DamageContext damage) {
    if (amount <= 0 || !fields[player_replacement_count]) return amount;
    const Word who = player_target(target) ? target - first_player_target : controller_of(target);
    return rewrite_event({PlayerEvent::damage, who, source, Zone::absent, amount, target, damage}).amount;
}

/*!
 * @brief Process a draw and the follow-up operations emitted by its replacements.
 */
bool PriorityPosition::draw_with_replacements(Word who, Mask considered, Word* drawn) {
    if (!fields[player_replacement_count]) {
        const bool drew=draw_top(who);
        if (drew) { if (drawn) ++*drawn; record_draw(who); }
        return drew;
    }
    DrawReplacement replacement{{}, considered};
    const auto event = rewrite_event({
        .type = PlayerEvent::draw, .actor = who, .subject = no_target, .destination = Zone::hand,
        .draw_replacement = &replacement,
    });
    if (!replacement.operations.empty()) {
        bool drew = true;
        for (const auto& operation : replacement.operations) {
            if (operation.op == EventOp::emit_draw) {
                for (Word i = 0; i < operation.value; ++i) {
                    drew = draw_with_replacements(who, replacement.considered, drawn) && drew;
                }
            } else if (operation.value > 0) {
                gain_life(who, operation.value);
            } else {
                change_life(who, operation.value);
            }
        }
        return drew;
    }
    if (event.destination == Zone::absent) return true;
    // Draw applies its ordinary move internally, while an exile replacement yields a new zone operation.
    const bool drew=move_library_top(who, event.destination, event.destination != Zone::hand);
    if (drew && event.destination==Zone::hand) { if (drawn) ++*drawn; record_draw(who); }
    return drew;
}

/*!
 * @brief Check whether eligible zone replacements with limited uses can make move ordering matter.
 */
bool PriorityPosition::competing_zone_uses(Word who, Zone source, Zone destination) const noexcept {
    std::array<Mask, 2> reachable{};
    reachable[who] = Mask{1} << code(destination);
    for (;;) {
        auto next = reachable;
        for (Word i = 0; i < fields[zone_replacement_count]; ++i) {
            const auto rule = zone_replacement(i);
            if (!rule.uses || rule.requested == source || !matches_source_zone(rule, source)) continue;
            for (Word actor = 0; actor < 2; ++actor) {
                if (!(reachable[actor] & (Mask{1} << code(rule.requested)))
                        || !matches_controller(rule.controller, rule.provider, actor)) continue;
                if (rule.uses > 0) return true;
                if (rule.program.size) {
                    for (Word j = 0; j < rule.program.size; ++j) {
                        const auto step = event_instruction(rule.program.offset + j);
                        if (step.op == EventOp::set_controller) next[step.value] |= bit(code(Zone::battlefield));
                        if (step.op == EventOp::redirect) {
                            next[0] |= bit(step.value);
                            next[1] |= bit(step.value);
                        }
                    }
                } else if (rule.transform == ZoneMoveTransform::change_entry_controller) {
                    next[rule.amount] |= Mask{1} << code(Zone::battlefield);
                } else if (rule.transform == ZoneMoveTransform::redirect) {
                    // A redirect can leave or restore a previously prepared entry controller.
                    const auto zone = Mask{1} << code(rule.destination);
                    next[actor] |= zone;
                    if (rule.requested == Zone::battlefield || rule.destination == Zone::battlefield) {
                        next[1 - actor] |= zone;
                    }
                }
            }
        }
        if (next == reachable) return false;
        reachable = next;
    }
}
