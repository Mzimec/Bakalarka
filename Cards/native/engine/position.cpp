/*!
 * @file position.cpp
 * @brief Import, validate and export the native position image.
 * The live position stores mutable game data in flat slabs and refers to immutable rule definitions by ID.
 *
 * Validates and converts the public position image to the engine's compact field layout.
 * It also rebuilds derived card membership indexes and exports snapshots for consumers outside the engine.
 */
#include "../engine/priority_state.hpp"

namespace {
using namespace cards::detail;

/*!
 * @brief Choose slab sizes for the features present in the image and its card definitions.
 *
 * Inspects the roster and imported records to size the required field ranges.
 * The constructor and validator use the same layout calculation.
 */
Layout layout_for(const PositionImage& image) {
    Word roster = image.card_count;
    LayoutFeatures features;
    Word range_capacity = 0;
    features.event_programs = image.event_programs != 0;
    // Ordinary token activations outlive reusable token slots. Reserve the
    // existing captured-source storage before the first such token is made.
    const auto token_activates = [](Word kind) {
        return cards::valid_definition(kind) && cards::definition(kind).token
            && !cards::definition(kind).activations.empty();
    };
    const auto observe_token_activation = [&](Word kind) {
        if (token_activates(kind)) features.abilities = features.trigger_facts = true;
        if (cards::valid_definition(kind) && cards::definition(kind).token) {
            const auto& def=cards::definition(kind);
            if (def.any_command([](cards::Command c){return c.semantic && c.semantic->reads_source_facts;}))
                features.semantic_source_facts=features.trigger_facts=true;
        }
    };
    for (Word i = 0; i < image.card_count; ++i) {
        const auto& row = image.cards[i];
        if (row.zone == code(Zone::absent)
                || (cards::valid_definition(row.kind) && cards::definition(row.kind).token)) {
            roster = i;
            features.tokens = true;
            break;
        }
        if (cards::valid_definition(row.kind)) {
            const auto& def = cards::definition(row.kind);
            features.tokens |= def.creates_tokens();
            features.semantic_source_facts |= def.any_command([](cards::Command c){return c.semantic && c.semantic->reads_source_facts;});
            features.attack_group |= def.any_command([](cards::Command c){
                return c.semantic && std::any_of(c.semantic->code.begin(),c.semantic->code.end(),[](auto i){return i.op==cards::r1::Opcode::declared_attacker;});
            });
            features.delayed_batches |= def.any_command([](cards::Command command) {
                return command.delay != DelayedAction::none || (command.semantic && command.semantic->schedules_delays);
            });
            def.any_command([&](cards::Command command) {
                command.for_each_created_token([&](Word kind) {
                    observe_token_activation(kind);
                    if (cards::valid_definition(kind)) features.keyword_triggers |=
                        (cards::definition(kind).keywords & cards::triggered_keyword_mask) != 0;
                });
                return false;
            });
            features.keyword_triggers |= (def.keywords & cards::triggered_keyword_mask)
                || (def.aura.modifier.granted_keywords & cards::triggered_keyword_mask)
                || def.any_command([](cards::Command command) {
                    return cards::grants_triggered_keyword(command);
                });
            const bool grants_trigger = def.aura.grant != cards::GrantedTrigger::none;
            features.triggers |= !def.triggers.empty() || grants_trigger;
            features.keywords |= def.can_grant_keywords();
            features.toughness |= def.can_modify_toughness();
            features.abilities |= !def.activations.empty() || !def.triggers.empty() || grants_trigger
                || !def.payments.empty() || !def.modes.empty() || def.has_target_range();
            features.untap |= def.any_command([](cards::Command command) { return command.group.skip_next_untap || (command.semantic && command.semantic->skips_untap); });
            features.second_targets |= def.has_second_target();
            if (def.has_target_range()) {
                range_capacity = std::max<Word>(range_capacity, def.maximum_targets);
            } else {
                features.extra_bindings = std::max(features.extra_bindings, def.maximum_extra_bindings());
            }
            features.damage_sources += cards::observes_damage(def);
            for (const auto& ability : def.activations) {
                features.activation_payments |= !ability.payments.empty();
                features.trigger_facts |= ability.command.semantic && ability.command.semantic->reads_source_facts;
                for (const auto& step : ability.continuation)
                    features.trigger_facts |= step.semantic && step.semantic->reads_source_facts;
            }
            for (const auto& ability : def.triggers) {
                features.attack_group |= ability.event == cards::Event::own_attack_group;
                features.trigger_facts |= ability.reads_source_facts();
                features.trigger_limits |= ability.once_per_turn;
            }
        }
    }
    if (image.copy_entries) {
        // Copies can acquire a definition with storage requirements absent from both decks.
        features.tokens = features.triggers = features.keywords = features.toughness = true;
        features.abilities = features.untap = features.attack_group = features.second_targets = true;
        features.activation_payments = features.trigger_facts = features.copies = true;
        features.semantic_source_facts = true;
        features.damage_sources = cards_capacity;
        features.trigger_limits = true;
        features.delayed_batches = std::any_of(cards::catalog.begin(), cards::catalog.end(), [](const auto& def) {
            return def.any_command([](cards::Command command) { return command.delay != DelayedAction::none || (command.semantic && command.semantic->schedules_delays); });
        });
        features.keyword_triggers |= std::any_of(cards::catalog.begin(), cards::catalog.end(), [](const auto& def) {
            return (def.keywords & cards::triggered_keyword_mask) || def.any_command(cards::grants_triggered_keyword);
        });
    }
    // A snapshot can include grants or pending keyword triggers that no longer
    // have a live provider. Reserve their storage even when importing it.
    for (Word i = 0; i < std::clamp(image.layer_change_count, 0, layer_change_capacity); ++i) {
        const auto& change = image.layer_changes[i].change;
        features.keyword_triggers |= change.layer == CharacteristicLayer::keyword
            && (change.grant & cards::triggered_keyword_mask);
    }
    for (Word i = roster; i < std::clamp(image.card_count, 0, cards_capacity); ++i) {
        const auto kind = effective_definition(image.cards[i]);
        observe_token_activation(kind);
        if (cards::valid_definition(kind)) features.keyword_triggers |=
            (cards::definition(kind).keywords & cards::triggered_keyword_mask) != 0;
    }
    for (Word i = 0; i < std::clamp(image.stack_size, 0, cards_capacity); ++i) {
        if (image.stack[i].kind == code(StackKind::triggered))
            features.keyword_triggers |= cards::keyword_ability(image.stack[i].ability) != nullptr;
        else if (image.stack[i].kind == code(StackKind::activated))
            observe_token_activation(image.stack[i].source_facts.kind);
    }
    for (Word i = 0; i < std::clamp(image.pending_size, 0, cards_capacity); ++i)
        features.keyword_triggers |= cards::keyword_ability(image.pending[i].ability) != nullptr;
    if (features.keyword_triggers)
        features.triggers = features.abilities = features.toughness = features.trigger_facts = true;
    // A delay can outlive every creator or token (including a copied source).
    features.delayed_batches |= std::any_of(std::begin(image.delayed_batches), std::end(image.delayed_batches),
                                           [](const auto& row) { return row.state != 0; });
    if (features.delayed_batches) features.triggers = features.abilities = features.trigger_facts = true;
    // A range uses distinct creatures, while separate modal bindings may
    // reuse the same card. Only the range is limited by the board capacity.
    const auto slots = features.tokens ? cards_capacity : roster;
    const auto range = std::min(range_capacity, std::max(0, slots - 1));
    features.draft_capacity = std::max(range, features.extra_bindings ? features.extra_bindings + 2 : 0);
    features.extra_bindings = std::max(features.extra_bindings, range - 2);
    return Layout(roster, image.opening_hand_size, features);
}

/*!
 * @brief Validate opening hands and pending mulligan choices against the setup stage.
 */
bool valid_setup_fields(const PositionImage& image, bool pregame) {
    const Word size = image.opening_hand_size;
    if (size < 0 || size > image.card_count / 2) return false;
    for (const Word count : image.mulligans) {
        if (count < 0 || count > size) return false;
    }
    const Word pending = image.setup_pending;
    const Word redraw = image.setup_redraw;
    if (!pregame) {
        return image.setup_actor == 0 && pending == 0 && redraw == 0
            && std::all_of(std::begin(image.bottom_draft), std::end(image.bottom_draft),
                           [](Word slot) { return slot == 0; });
    }
    if (!player(image.setup_actor) || pending < 0 || pending > 3 || redraw < 0 || redraw > 3
            || image.closed || image.passes || image.stack_size || image.decision_card || image.damage_source) return false;
    const auto choice = static_cast<Decision>(image.decision);
    if (choice == Decision::starter) {
        if (pending || redraw || image.mulligans[0] || image.mulligans[1] || image.decision_remaining) return false;
    } else {
        const Word first = (pending & (1 << image.active)) ? image.active : 1 - image.active;
        if (!pending || image.setup_actor != first) return false;
        if (choice == Decision::mulligan) {
            if ((pending & redraw) || image.decision_remaining) return false;
            for (Word actor = 0; actor < 2; ++actor) {
                if (((pending | redraw) & (1 << actor)) && image.mulligans[actor] >= size) return false;
            }
        } else if (choice == Decision::bottom) {
            if (pending & ~redraw || image.decision_remaining < 1
                    || image.decision_remaining > image.mulligans[image.setup_actor]) return false;
        } else {
            return false;
        }
    }
    std::array<Word, 2> hand{}, totals{};
    for (Word card = 0; card < image.card_count; ++card) {
        const auto& row = image.cards[card];
        if (!player(row.owner) || (row.zone != code(Zone::hand) && row.zone != code(Zone::library))) return false;
        ++totals[row.owner];
        if (row.zone == code(Zone::hand)) ++hand[row.owner];
    }
    std::array<bool, cards_capacity> selected{};
    for (Word actor = 0; actor < 2; ++actor) {
        const Word counts = image.mulligans[actor];
        const bool drawing = choice == Decision::bottom && (redraw & (1 << actor));
        const Word expected = choice == Decision::starter ? 0 : size - (drawing ? 0 : counts);
        if (totals[actor] < size || hand[actor] != expected || image.lands_played[actor]) return false;
        for (const auto& pool : image.mana) {
            if (pool[actor]) return false;
        }
        Word used = 0;
        if (drawing) {
            if (!counts) return false;
            if (actor == image.setup_actor) used = counts - image.decision_remaining;
            else if (!(pending & (1 << actor))) used = counts;
        }
        for (Word i = 0; i < size; ++i) {
            const Word slot = image.bottom_draft[actor * size + i];
            if (i >= used) {
                if (slot) return false;
                continue;
            }
            if (slot < 1 || slot > image.card_count || selected[slot - 1]) return false;
            const auto& row = image.cards[slot - 1];
            if (row.owner != actor || row.zone != code(Zone::hand)) return false;
            selected[slot - 1] = true;
        }
    }
    return std::all_of(image.bottom_draft + 2 * size, image.bottom_draft + cards_capacity,
                       [](Word slot) { return slot == 0; });
}

}

/*!
 * @brief Validate bounds and references before reading a position image into the engine.
 *
 * Checks ranges, references and structural consistency at the import boundary
 * before any record is packed into runtime storage.
 */
bool cards::detail::valid(const PositionImage& image) {
    if (!player(image.active) || !player(image.priority) || image.passes < 0 || image.passes > 3
            || image.closed < code(Stop::running) || image.closed > code(Stop::loss)
            || (image.main_phase != 0 && image.main_phase != 1)
            || image.card_count < 0 || image.card_count > cards_capacity
            || image.stack_size < 0 || image.stack_size > cards_capacity
            || !valid_menu(image.menu_flags)) return false;
    if (image.opening_hand_size < 0 || image.opening_hand_size > image.card_count / 2) return false;
    if (image.copy_entries != 0 && image.copy_entries != 1) return false;
    if ((image.event_programs != 0 && image.event_programs != 1) || image.event_code_count < 0
            || image.event_code_count > event_code_capacity || (!image.event_programs && image.event_code_count)) return false;
    if (std::any_of(image.event_code + image.event_code_count, image.event_code + event_code_capacity,
                    [](EventInstruction step) { return step != EventInstruction{}; })) return false;
    const auto layout = layout_for(image);
    if (layout.words > UINT32_MAX) return false;
    for (Word card = 0; card < cards_capacity; ++card) {
        const auto& row = image.cards[card];
        if (row.copied_kind && (!image.copy_entries || card >= image.card_count
                || row.zone != code(Zone::battlefield) || row.copied_kind == row.kind || !copyable_permanent(row.copied_kind))) return false;
    }
    if (image.stack_size > layout.stack_slots || image.pending_size < 0 || image.pending_size > layout.stack_slots) return false;

    const auto current_phase = static_cast<Phase>(image.phase);
    if (image.zone_replacement_count < 0 || image.zone_replacement_count > zone_replacement_capacity
            || image.player_replacement_count < 0 || image.player_replacement_count > player_replacement_capacity
            || (current_phase == Phase::pregame && (image.zone_replacement_count || image.player_replacement_count))) return false;
    const auto valid_provider = [&](const ReplacementSource& provider, bool enabled) {
        if (!provider.slot) return true;
        if (provider.slot > image.card_count) return false;
        if (!enabled) return true;
        const auto& card = image.cards[provider.slot - 1];
        return card.revision == provider.revision && valid_definition(card.kind)
            && public_zone(static_cast<Zone>(card.zone)) && (provider.active_zones & bit(card.zone));
    };
    std::array<bool, event_code_capacity> program_words{};
    const auto valid_program_ref = [&](EventProgram range, PlayerEvent type, bool entry) {
        if (!range.size) return range.offset == 0;
        if (range.size < 0 || range.offset < 0 || range.offset > image.event_code_count
                || range.size > image.event_code_count - range.offset) return false;
        const std::span code(image.event_code + range.offset, static_cast<std::size_t>(range.size));
        if (!valid_event_program(code, type, entry)) return false;
        for (Word i = range.offset; i < range.offset + range.size; ++i) {
            if (program_words[i] || (image.event_code[i].op == EventOp::copy_into && !image.copy_entries)) return false;
            program_words[i] = true;
        }
        return true;
    };
    for (Word i = 0; i < zone_replacement_capacity; ++i) {
        const auto& rule = image.zone_replacements[i];
        if (i < image.zone_replacement_count
                ? (!valid_zone_replacement(rule) || !valid_provider(rule.provider, rule.uses != 0)
                    || !valid_program_ref(rule.program, PlayerEvent::none, rule.requested == Zone::battlefield)
                    || (rule.transform == ZoneMoveTransform::copy_entry
                        && (!image.copy_entries || rule.amount > image.card_count)))
                : rule != ZoneReplacement{}) return false;
    }
    for (Word i = 0; i < player_replacement_capacity; ++i) {
        const auto& rule = image.player_replacements[i];
        if (i < image.player_replacement_count) {
            if (!valid_player_replacement(rule) || !valid_provider(rule.provider, rule.uses && rule.budget)
                    || !valid_program_ref(rule.program, player_event(rule.transform), false)
                    || rule.creature > image.card_count
                    || (rule.uses && rule.expires_turn && rule.expires_turn < image.turn)) return false;
            if (rule.creature && rule.uses && rule.budget) {
                const auto& target = image.cards[rule.creature - 1];
                if (target.revision != rule.creature_revision || target.zone != code(Zone::battlefield)
                        || !valid_definition(target.kind)) return false;
            }
        } else if (rule != PlayerEventReplacement{}) {
            return false;
        }
    }
    const auto& replacement = image.replacement;
    if (replacement.entry[3] && (!image.copy_entries || !copyable_permanent(replacement.entry[3]))) return false;
    if (replacement.decision && (replacement.entry[4] < no_target || replacement.entry[4] >= image.card_count)) return false;
    if (!replacement.decision) {
        const auto words = std::bit_cast<std::array<Word, sizeof(ReplacementFrame) / sizeof(Word)>>(replacement);
        if (std::any_of(words.begin(), words.end(), [](Word value) { return value != 0; })) return false;
    } else {
        const bool rule = replacement.decision == code(Decision::replacement);
        const bool acceptance = replacement.decision == code(Decision::replacement_acceptance);
        const bool zone_order = replacement.decision == code(Decision::replacement_order);
        const bool damage_order = replacement.decision == code(Decision::damage_order);
        const bool entry_copy = replacement.decision == code(Decision::entry_copy);
        const bool entry_attachment = replacement.decision == code(Decision::entry_attachment);
        const bool legend = replacement.decision == code(Decision::legend_keep);
        const auto event = replacement.player_event;
        const bool zone_event = event == PlayerEvent::none;
        const bool batch_order = damage_order && !replacement.damage_target;
        const Word rule_count = zone_event ? image.zone_replacement_count : image.player_replacement_count;
        if (event == PlayerEvent::damage && !batch_order) {
            if (replacement.damage_target <= 0 || replacement.damage_target > first_player_target + 2) return false;
            const Word target = replacement.damage_target - 1;
            if (player_target(target) ? (target != first_player_target + replacement.actor)
                : (target >= image.card_count || image.cards[target].zone != code(Zone::battlefield))) return false;
        } else if (replacement.damage_target) return false;
        if (replacement.other_damage_source && !batch_order) return false;
        if ((!rule_count && !entry_attachment && !legend) || image.closed || current_phase == Phase::pregame
                || (!zone_event && event != PlayerEvent::damage && event != PlayerEvent::draw)
                || (!rule && !acceptance && !zone_order && !damage_order && !entry_copy && !entry_attachment && !legend)
                || !player(replacement.actor) || replacement.origin < static_cast<Word>(ReplacementOrigin::action)
                || replacement.origin > static_cast<Word>(ReplacementOrigin::control)
                || replacement.choice_count < 0 || replacement.choice_count >= replacement_choice_capacity) return false;
        Word options = 0;
        for (int b = 0; b < block_count; ++b) options += std::popcount(replacement.options[b]);
        if (options < 2) return false;
        if (!acceptance && replacement.selected_rule) return false;
        if (rule || acceptance) {
            if (std::any_of(replacement.options + 1, replacement.options + block_count,
                                   [](Mask mask) { return mask != 0; })) return false;
            if (rule) {
                Mask allowed = (Mask{1} << rule_count) - 1;
                if (zone_event && replacement.requested_zone == code(Zone::battlefield))
                    allowed |= bit(intrinsic_entry_replacement);
                if (replacement.options[0] & ~allowed) return false;
            }
            if (zone_event) {
                if (replacement.card < 0 || replacement.card >= cards_capacity || replacement.event_amount
                        || !replaceable_zone(static_cast<Zone>(replacement.requested_zone))) return false;
            } else if (replacement.requested_zone != code(Zone::absent)
                    || (event == PlayerEvent::draw && (replacement.card != no_target || replacement.event_amount))
                    || (event == PlayerEvent::damage && (replacement.card < 0 || replacement.card >= cards_capacity
                        || replacement.event_amount <= 0))) return false;
            if (acceptance) {
                const Word selected = replacement.selected_rule;
                if (replacement.options[0] != 3 || selected < 0 || selected >= rule_count) return false;
                if (zone_event ? !image.zone_replacements[selected].optional
                        : (!image.player_replacements[selected].optional
                            || player_event(image.player_replacements[selected].transform) != event)) return false;
            } else if (!zone_event) {
                for (Mask bits = replacement.options[0]; bits; bits &= bits - 1) {
                    if (player_event(image.player_replacements[std::countr_zero(bits)].transform) != event) return false;
                }
            }
        } else if (legend) {
            if (!zone_event || replacement.requested_zone != code(Zone::graveyard)
                    || replacement.card != no_target || replacement.event_amount) return false;
            for (int b = 0; b < block_count; ++b) {
                for (Mask slots = replacement.options[b]; slots; slots &= slots - 1) {
                    const Word option = b * block_bits + std::countr_zero(slots);
                    if (option >= layout.capacity) return false;
                    // Replay restores the position *before* entry/copy/control.
                    // An option can still be on the stack, or be a new token slot.
                    if (option >= image.card_count || image.cards[option].zone == code(Zone::absent)) {
                        if (option < layout.roster || replacement.origin != static_cast<Word>(ReplacementOrigin::action)) return false;
                    } else if (!image.copy_entries && !cards::definition(effective_definition(image.cards[option])).legendary) return false;
                }
            }
        } else if (entry_copy || entry_attachment) {
            if ((entry_copy && !image.copy_entries) || !zone_event || replacement.requested_zone != code(Zone::battlefield)
                    || replacement.card < 0 || replacement.card >= layout.capacity || replacement.event_amount) return false;
            if ((replacement.card >= image.card_count || image.cards[replacement.card].zone == code(Zone::absent))
                    && (replacement.card < layout.roster || replacement.origin != static_cast<Word>(ReplacementOrigin::action))) return false;
            for (int b = 0; b < block_count; ++b) {
                for (Mask slots = replacement.options[b]; slots; slots &= slots - 1) {
                    const auto option = b * block_bits + std::countr_zero(slots);
                    if (option >= image.card_count || option == replacement.card
                            || image.cards[option].zone != code(Zone::battlefield)
                            || (entry_copy && !copyable_permanent(effective_definition(image.cards[option])))) return false;
                }
            }
        } else {
            if ((!batch_order && replacement.card != no_target) || replacement.event_amount
                    || (zone_order && (!zone_event || !replaceable_zone(static_cast<Zone>(replacement.requested_zone))))
                    || (damage_order && (event != PlayerEvent::damage || replacement.requested_zone != code(Zone::absent)))) return false;
        }
        if (batch_order) {
            const Word source = replacement.card;
            if (source < no_target || source >= image.card_count || replacement.other_damage_source < 0
                    || replacement.other_damage_source > image.card_count) return false;
            const Word other = replacement.other_damage_source - 1;
            if (other != no_target && (source == no_target || source == other)) return false;
            for (int b = 0; b < block_count; ++b) {
                for (Mask ids = replacement.options[b]; ids; ids &= ids - 1) {
                    const Word option = b * block_bits + std::countr_zero(ids);
                    if (option >= image.card_count) return false;
                    const auto& card = image.cards[option];
                    if (card.zone != code(Zone::battlefield)) return false;
                    if (source != no_target) {
                        if (controller_of(card) != replacement.actor
                                || (other != no_target && option != source && option != other)) return false;
                    } else if (card.combat_flags & CombatFlag::attacking) {
                        if (replacement.actor == image.active) return false;
                    } else if (card.blocking_card <= 0 || card.blocking_card > image.card_count
                            || !(image.cards[card.blocking_card - 1].combat_flags & CombatFlag::attacking)) return false;
                }
            }
        }
        for (Word i = replacement.choice_count; i < replacement_choice_capacity; ++i) {
            if ((replacement.choices[i / 4] >> (8 * (i % 4))) & 255U) return false;
        }
    }
    const bool isolated = current_phase == Phase::isolated;
    const bool pregame = current_phase == Phase::pregame;
    const auto stop = static_cast<Stop>(image.closed);
    const auto choice = static_cast<Decision>(image.decision);
    const bool drafting = choice == Decision::spell_target;
    if (!drafting && (image.draft_spell || image.draft_mode || image.draft_count)) return false;
    if (drafting && (pregame || image.closed || image.draft_spell < 1 || image.draft_spell > image.card_count
            || image.draft_count < 0 || image.draft_count >= layout.draft_capacity)) return false;
    for (Word i = image.draft_count; i < spell_binding_capacity; ++i) {
        if (image.draft_bindings[i]) return false;
    }
    if (!supported_phase(current_phase) || image.lost_players < 0 || image.lost_players > 3
            || (image.skip_first_draw != 0 && image.skip_first_draw != 1)
            || (isolated && (image.turn != 0 || image.skip_first_draw != 0))
            || (pregame && (image.turn != 0 || image.main_phase))
            || (!pregame && !isolated && (image.turn <= 0 || image.turn > 1000000
                                         || (image.main_phase != 0) != main(current_phase)))
            || !valid_setup_fields(image, pregame)) {
        return false;
    }
    const bool semantic = image.semantic.definition != 0;
    if (!semantic && std::bit_cast<std::array<Word,semantic_words>>(image.semantic) != std::array<Word,semantic_words>{}) return false;
    const Word lethal = (image.life[0] <= 0 ? 1 : 0) | (image.life[1] <= 0 ? 2 : 0);
    if ((!semantic && (lethal & image.lost_players) != lethal) || (stop == Stop::loss) != (image.lost_players != 0)) return false;
    if (stop == Stop::window_closed && (!isolated || image.passes != 3 || image.stack_size)) return false;
    const bool placing_triggers = choice == Decision::trigger_order || choice == Decision::trigger_target;
    if (!placing_triggers && image.trigger_player) return false;
    if (!placing_triggers && !semantic && image.pending_size) return false;
    if (image.cast_resume_player && (!placing_triggers || image.cast_resume_player < 1
            || image.cast_resume_player > 2
            || image.cast_resume_player != image.priority + 1
            || (image.passes & (1 << image.priority)))) return false;
    for (const auto value : std::bit_cast<std::array<Word, cards::detail::history_words>>(image.history)) {
        if (value < 0 || (pregame && value)) return false;
    }
    const bool choosing_move = choice == Decision::choose_move;
    const bool choosing_sacrifice = choosing_move && !image.program_counter;
    if (image.failed_draw_players < 0 || image.failed_draw_players > 3
            || (image.failed_draw_players && !semantic && (!choosing_move || choosing_sacrifice))) return false;
    const bool library_choice = choice == Decision::scry || choice == Decision::surveil;
    const bool search_choice = choice == Decision::library_search;
    const bool suspended = library_choice || search_choice || choice == Decision::optional_effect || choosing_move;
    if (!suspended && (image.resolving_card || image.program_counter || image.resolving_target)) return false;
    if (image.resolving_controller_override < 0 || image.resolving_controller_override > 2
            || (!suspended && image.resolving_controller_override)) return false;
    if (choice != Decision::optional_effect && (image.resolving_source_revision || image.resolving_target_revision)) return false;
    if (pregame) {
        if (stop != Stop::running) return false;
    } else if (placing_triggers || suspended) {
        if (!player(image.trigger_player) || stop != Stop::running || (!image.cast_resume_player && image.passes != 3)
                || image.damage_source || (placing_triggers && image.decision_remaining)) return false;
        if (choice == Decision::trigger_target) {
            if (image.decision_card < 1 || image.decision_card > image.stack_size) return false;
        } else if (choosing_move) {
            if (image.resolving_card < 1 || image.resolving_card > image.card_count || image.program_counter < -1
                    || image.resolving_target < first_player_target + 1
                    || image.resolving_target > first_player_target + 2 || image.decision_remaining < 1
                    || image.decision_card < 0 || image.decision_card > image.card_count) return false;
        } else if (image.decision_card) return false;
        if (search_choice && (isolated || image.resolving_card < 1 || image.resolving_card > image.card_count
                || !image.program_counter || image.resolving_target || image.decision_remaining < 1
                || image.decision_remaining > 8)) return false;
        if (library_choice && (isolated || image.resolving_card < 1 || image.resolving_card > image.card_count
                || image.program_counter < 0 || image.decision_remaining < 1 || image.decision_remaining > max_scry_cards)) return false;
        if (choice == Decision::optional_effect && (image.resolving_card < 1 || image.resolving_card > image.card_count
                || image.program_counter < 1 || image.decision_remaining || image.resolving_target < 0
                || image.resolving_target > first_player_target + 2)) return false;
    } else if (choice == Decision::priority || drafting) {
        if (image.damage_source || image.decision_remaining || image.decision_card
                || (stop == Stop::running && (image.passes & (1 << image.priority)))) return false;
    } else {
        if (stop != Stop::running || image.stack_size || image.passes != 3
                || image.decision_card < 0 || image.decision_card > image.card_count
                || (choice != Decision::discard && image.decision_card == 0)) return false;
        switch (choice) {
        case Decision::attackers: if (current_phase != Phase::declare_attackers || image.had_attackers) return false; break;
        case Decision::blockers: if (current_phase != Phase::declare_blockers || !image.had_attackers) return false; break;
        case Decision::combat_damage:
            if ((current_phase != Phase::first_combat_damage && current_phase != Phase::combat_damage)
                    || !image.had_attackers) return false;
            break;
        case Decision::discard: if (current_phase != Phase::cleanup || image.decision_remaining < 1
                || image.decision_remaining > image.card_count || image.damage_source) return false; break;
        default: return false;
        }
        if (choice == Decision::combat_damage) {
            if (image.damage_source < 1 || image.damage_source > image.card_count
                    || image.decision_remaining < 1 || image.decision_remaining > 2 * stat_limit + 16) return false;
        } else if (choice != Decision::discard && (image.damage_source || image.decision_remaining)) return false;
    }
    if (image.had_attackers < 0 || image.had_attackers > 1) return false;
    const bool combat = current_phase == Phase::declare_attackers || current_phase == Phase::declare_blockers
        || current_phase == Phase::first_combat_damage || current_phase == Phase::combat_damage
        || current_phase == Phase::end_combat;
    if (!combat && image.had_attackers) return false;

    for (Word id = 0; id < 2; ++id) {
        if (image.life[id] < -1000000 || image.life[id] > 1000000
                || image.lands_played[id] < 0 || image.lands_played[id] > 1) return false;
        for (const auto& pool : image.mana) {
            if (pool[id] < 0 || pool[id] > pool_limit) return false;
        }
    }

    const auto valid_card = [&](Word id) { return id >= 0 && id < image.card_count; };
    if (image.layer_change_count < 0 || image.layer_change_count > layer_change_capacity
            || (current_phase == Phase::pregame && image.layer_change_count)) return false;
    std::array<Word, cards_capacity> base_control{};
    Word type_changes = 0, dynamic_changes = 0;
    for (Word i = 0; i < layer_change_capacity; ++i) {
        const auto& binding = image.layer_changes[i];
        if (i >= image.layer_change_count) {
            if (binding != BoundLayerChange{}) return false;
            continue;
        }
        const auto& change = binding.change;
        if (binding.target < 0 || binding.target > image.card_count || binding.dependency_group < 0
                || (binding.until_cleanup != 0 && binding.until_cleanup != 1)
                || (change.tag && !std::has_single_bit(change.tag))) return false;
        if (binding.target) {
            const auto& target = image.cards[binding.target - 1];
            if (target.zone != code(Zone::battlefield) || binding.revision != target.revision || !valid_definition(target.kind)
                    || binding.required_types || binding.excluded_types || binding.selector_controller) return false;
        } else {
            if (binding.revision || change.layer != CharacteristicLayer::type || binding.base_controller
                    || ((binding.required_types | binding.excluded_types) & ~permanent_type_mask)
                    || (binding.required_types & binding.excluded_types) || binding.selector_controller < 0
                    || binding.selector_controller > 2) return false;
            ++dynamic_changes;
        }
        if (change.layer == CharacteristicLayer::control) {
            auto& base = base_control[binding.target - 1];
            if (!player(binding.base_controller - 1) || (base && base != binding.base_controller)
                    || !player(change.power) || change.toughness || change.grant || change.remove) return false;
            base = binding.base_controller;
            continue;
        }
        if (binding.base_controller) return false;
        if (change.layer == CharacteristicLayer::type) {
            ++type_changes;
            if (change.power || change.toughness || ((change.grant | change.remove) & ~permanent_type_mask)
                    || (change.grant & change.remove)) return false;
            continue;
        }
        if (change.layer == CharacteristicLayer::suppress_abilities) {
            if (change.power || change.toughness || change.grant || change.remove) return false;
            continue;
        }
        if (change.layer == CharacteristicLayer::keyword) {
            if (change.power || change.toughness || ((change.grant | change.remove) & ~all_keywords)
                    || (change.grant & change.remove)) return false;
        } else {
            if (change.grant || change.remove) return false;
            switch (change.layer) {
            case CharacteristicLayer::set_pt: case CharacteristicLayer::add_pt:
                if (change.power < -32768 || change.power > 32767 || change.toughness < -32768
                        || change.toughness > 32767) return false;
                break;
            case CharacteristicLayer::multiply_pt:
                if (change.power < 0 || change.power > 16 || change.toughness < 0 || change.toughness > 16) return false;
                break;
            case CharacteristicLayer::switch_pt:
                if (change.power || change.toughness) return false;
                break;
            default: return false;
            }
        }
    }
    if (type_changes != image.type_layer_count || dynamic_changes != image.dynamic_type_count) return false;
    std::array<Word, cards_capacity> dynamic_types;
    if (dynamic_changes) {
        std::array<Word, cards_capacity> controllers;
        for (Word card = 0; card < image.card_count; ++card) {
            const auto& row = image.cards[card];
            const bool battlefield = row.zone == code(Zone::battlefield) && valid_definition(row.kind);
            controllers[card] = battlefield ? controller_of(row) : no_target;
            dynamic_types[card] = battlefield ? printed_permanent_types(definition(effective_definition(row))) : 0;
        }
        std::array<BoundLayerChange, layer_change_capacity> rules;
        std::size_t count = 0;
        for (Word i = 0; i < image.layer_change_count; ++i) {
            const auto& binding = image.layer_changes[i];
            if (binding.change.layer == CharacteristicLayer::type) rules[count++] = binding;
        }
        resolve_type_changes(std::span(dynamic_types).first(image.card_count), std::span(controllers).first(image.card_count),
                             std::span(rules).first(count));
    }
    const auto effective_types = [&](Word card) {
        if (dynamic_changes && image.cards[card].zone == code(Zone::battlefield)) return dynamic_types[card];
        const auto kind = effective_definition(image.cards[card]);
        if (!valid_definition(kind)) return Word{0};
        const auto printed = printed_permanent_types(definition(kind));
        if (!type_changes) return printed;
        std::array<BoundLayerChange, layer_change_capacity> rows;
        std::size_t count = 0;
        for (Word i = 0; i < image.layer_change_count; ++i) {
            const auto& binding = image.layer_changes[i];
            if (binding.target == card + 1 && binding.change.layer == CharacteristicLayer::type) rows[count++] = binding;
        }
        return apply_type_changes(printed, std::span(rows).first(count));
    };
    for (Word card = 0; card < image.card_count; ++card) {
        if (!base_control[card]) continue;
        std::array<BoundLayerChange, layer_change_capacity> controls;
        std::size_t count = 0;
        for (Word i = 0; i < image.layer_change_count; ++i) {
            const auto& binding = image.layer_changes[i];
            if (binding.target == card + 1 && binding.base_controller) controls[count++] = binding;
        }
        order_layer_changes(std::span(controls).first(count));
        if (cards::detail::controller_of(image.cards[card]) != controls[count - 1].change.power) return false;
    }
    const Word choosing_player = search_choice ? override_controller(image.cards[image.resolving_card - 1].owner, image.resolving_controller_override)
        : choosing_move ? image.resolving_target - first_player_target - 1 : image.active;
    const Zone choice_zone = search_choice ? Zone::library : choosing_sacrifice ? Zone::battlefield : Zone::hand;
    const auto* search_query = search_choice ? library_search_spec_for_image(image) : nullptr;
    if (search_choice && (!player(choosing_player) || !search_query || !search_query->valid())) return false;
    Word search_drafted = 0;
    std::array<Word, 2> pending_counts{};
    for (Word i = 0; i < cards_capacity; ++i) {
        const CardRow row = image.cards[i];
        if (!valid_card(i)) {
            if (row.kind || row.owner || row.zone || row.tapped || row.revision || row.damage || row.attached_to
                    || row.next_in_library || row.controlled_since || row.combat_flags
                    || row.blocking_card || row.assigned_damage || row.discard_selected
                    || row.plus_counters || row.temporary_power || row.temporary_keywords || row.early_damage
                    || row.temporary_toughness || row.skip_untap || row.control_changed || row.triggered_this_turn) {
                return false;
            }
            continue;
        }
        if (row.zone == code(Zone::absent)) {
            if (i < layout.roster || row.revision < 2 || row.revision > 1000000 || row.kind || row.owner
                    || row.tapped || row.damage || row.attached_to || row.next_in_library || row.controlled_since
                    || row.combat_flags || row.blocking_card || row.assigned_damage || row.discard_selected
                    || row.plus_counters || row.temporary_power || row.temporary_keywords || row.early_damage
                    || row.temporary_toughness || row.skip_untap || row.control_changed || row.triggered_this_turn) return false;
            continue;
        }
        if (!player(row.owner) || !valid_definition(row.kind)
                || row.zone < code(Zone::library) || row.zone > code(Zone::exile)
                || (row.tapped != 0 && row.tapped != 1) || row.revision < 0 || row.revision > 1000000
                || row.damage < 0) return false;
        if ((isolated || row.zone != code(Zone::library)) && row.next_in_library != no_target) return false;
        const auto& def = definition(effective_definition(row));
        const bool battlefield = row.zone == code(Zone::battlefield);
        Word permitted_limits = 0;
        for (std::size_t t = 0; t < def.triggers.size(); ++t)
            if (def.triggers[t].once_per_turn) permitted_limits |= 1 << t;
        if (row.triggered_this_turn && (!battlefield || !layout.stores_trigger_limits()
                || (row.triggered_this_turn & ~permitted_limits))) return false;
        if (row.control_changed < 0 || row.control_changed > 1 || (row.control_changed && !battlefield)) return false;
        if (i < layout.roster ? definition(row.kind).token : !definition(row.kind).token || !battlefield || row.revision < 1) return false;
        if (row.skip_untap && (row.skip_untap != 1 || !layout.untap_storage || !battlefield)) return false;
        if (row.plus_counters < 0 || row.plus_counters > stat_limit
                || row.temporary_power < -stat_limit || row.temporary_power > stat_limit
                || row.temporary_toughness < -stat_limit || row.temporary_toughness > stat_limit
                || (row.temporary_toughness && !layout.toughness_storage)
                || (row.temporary_keywords & ~cards::all_keywords)
                || (row.temporary_keywords && (!layout.modifier_storage || (row.temporary_keywords & def.keywords)))
                || ((row.plus_counters || row.temporary_power || row.temporary_keywords || row.temporary_toughness)
                    && !battlefield)) return false;
        if (row.discard_selected && (row.discard_selected != 1 || (choice != Decision::discard && !choosing_move && !search_choice)
                || controller_of(row) != choosing_player || row.zone != code(choice_zone) || (!search_choice && i >= image.decision_card)
                || (search_choice && !matches_library_search(*search_query, row.kind))
                || (choosing_sacrifice && !(effective_types(i) & creature_type)))) return false;
        if (search_choice) search_drafted += row.discard_selected;
        if (row.controlled_since < 0 || row.controlled_since > image.turn
                || (row.controlled_since && !battlefield)) return false;
        if (row.early_damage && (row.early_damage != 1
                || (!row.blocking_card && !(row.combat_flags & CombatFlag::attacking))
                || (current_phase != Phase::first_combat_damage && current_phase != Phase::combat_damage
                    && current_phase != Phase::end_combat))) return false;
        if (row.combat_flags || row.blocking_card || row.assigned_damage) {
            if (!combat || !battlefield || !(effective_types(i) & creature_type) || row.combat_flags < 0
                    || (row.combat_flags & ~(CombatFlag::attacking | CombatFlag::blocked | CombatFlag::declared_attacker))) return false;
            if ((row.combat_flags & CombatFlag::declared_attacker) && (!layout.attack_group_storage || !image.had_attackers)) return false;
            if (controller_of(row) == image.active) {
                if (!(row.combat_flags & CombatFlag::attacking) || row.blocking_card || row.assigned_damage
                        || (row.combat_flags & CombatFlag::blocked && !image.had_attackers)) return false;
            } else if (row.combat_flags || row.blocking_card < 1 || row.blocking_card > image.card_count
                    || row.assigned_damage < 0
                    || (row.assigned_damage && (choice != Decision::combat_damage || row.assigned_damage > 2 * stat_limit + 16))) return false;
        }
        if ((row.tapped || row.damage || row.attached_to != no_target) && !battlefield) return false;
        if (!battlefield) continue;
        switch (def.effect) {
        case Effect::none:
        case Effect::creature:
        case Effect::permanent:
            if (row.attached_to != no_target) return false;
            break;
        case Effect::aura:
            if (!valid_card(row.attached_to)) return false;
            break;
        default:
            return false;
        }
    }
    const auto valid_facts = [](const TriggerFacts& facts, Word kind, bool used) {
        if (!used) return facts == TriggerFacts{};
        return facts.kind == kind && facts.power >= -stat_limit && facts.power <= stat_limit
            && facts.toughness >= -stat_limit && facts.toughness <= stat_limit
            && facts.keywords >= 0 && !(facts.keywords & ~all_keywords)
            && facts.counters >= 0 && facts.counters <= stat_limit && facts.damage >= 0 && facts.damage <= stat_limit
            && (facts.tapped == 0 || facts.tapped == 1) && !(facts.types & ~permanent_type_mask)
            && facts.controller >= 0 && facts.controller <= 2;
    };
    // Delayed batch references are not target bindings. Validate exact
    // incarnations, state and one queue/stack occurrence for each captured batch.
    std::array<Word, delayed_batch_capacity> delayed_refs{};
    for (Word i=0; i<delayed_batch_capacity; ++i) {
        const auto& d=image.delayed_batches[i];
        if (!d.state) {
            if (std::bit_cast<std::array<Word, delayed_batch_words>>(d) != std::array<Word, delayed_batch_words>{}) return false;
            continue;
        }
        if (!layout.stores_delayed_batches() || (d.state!=1 && d.state!=2)
                || !player(d.controller) || !valid_card(d.source)
                || d.source_revision<0 || d.source_revision>image.cards[d.source].revision
                || !valid_definition(d.source_kind)
                || (d.source_revision==image.cards[d.source].revision && d.source_kind!=effective_definition(image.cards[d.source]))
                || (d.action!=DelayedAction::sacrifice && d.action!=DelayedAction::exile)
                || d.count<0 || d.count>delayed_member_capacity) return false;
        Word previous=no_target;
        for (Word n=0;n<delayed_member_capacity;++n) {
            const Word ref=d.members[n];
            if (n>=d.count) { if (ref) return false; continue; }
            const Word slot=event_subject(ref), revision=event_revision(ref);
            if (slot<=previous || !valid_card(slot) || slot<layout.roster || revision<=0
                    || revision>image.cards[slot].revision
                    || (revision==image.cards[slot].revision && image.cards[slot].zone!=code(Zone::battlefield))) return false;
            previous=slot;
        }
    }
    const auto valid_trigger = [&](const TriggerRow& row) {
        if (row.ability==delayed_batch_ability) {
            if (row.event_subject<0 || row.event_subject>=delayed_batch_capacity || row.event_revision) return false;
            const auto& d=image.delayed_batches[row.event_subject];
            return d.state==2 && row.card==d.source && row.source_revision==d.source_revision
                && row.source_facts==TriggerFacts{d.source_kind} && row.controller_override==d.controller+1
                && ++delayed_refs[row.event_subject]==1;
        }
        if (!valid_card(row.card) || row.source_revision < 0 || row.controller_override < 0 || row.controller_override > 2) return false;
        const auto& card = image.cards[row.card];
        if (row.source_revision > card.revision
                || (card.zone != code(Zone::battlefield) && row.source_revision == card.revision)) return false;
        if (const auto* keyword = keyword_ability(row.ability)) {
            const auto kind = row.source_facts.kind;
            return layout.keyword_trigger_storage && valid_definition(kind)
                && row.event_subject == no_target && !row.event_revision
                && valid_facts(row.source_facts, kind, true)
                && (row.source_facts.keywords & keyword->keyword)
                && (row.card < layout.roster || row.controller_override)
                && (row.card >= layout.roster || kind == card.kind || (image.copy_entries && copyable_permanent(kind)))
                && (row.source_revision != card.revision || kind == effective_definition(card));
        }
        if (granted_ability(row.ability)) {
            const auto grant = static_cast<GrantedTrigger>((row.ability - first_granted_ability) / 2 + 1);
            return row.event_subject == no_target && !row.event_revision
                && !row.controller_override && row.source_facts == TriggerFacts{}
                && std::any_of(image.cards, image.cards + image.card_count, [&](const CardRow& source) {
                    return source.kind && definition(effective_definition(source)).aura.grant == grant;
                });
        }
        if (row.card >= layout.roster && (!image.copy_entries || !row.source_facts.kind || !row.controller_override)) return false;
        const Word kind = row.source_facts.kind ? row.source_facts.kind : card.kind;
        if (!valid_definition(kind)
                || (kind != card.kind && (!image.copy_entries || !copyable_permanent(kind)))
                || (row.source_revision == card.revision && kind != effective_definition(card))) return false;
        const auto& def = definition(kind);
        if (def.token || row.ability < 0 || static_cast<std::size_t>(row.ability) >= def.triggers.size()) return false;
        const auto& ability = def.triggers[row.ability];
        if (!valid_facts(row.source_facts, kind, ability.reads_source_facts() || kind != card.kind)
                || (row.source_facts.controller!=0)!=ability.reads_semantic_source()) return false;
        if (isolated && (reads_library(ability.command.op)
                || std::any_of(ability.continuation.begin(), ability.continuation.end(),
                               [](const Command& command) { return reads_library(command.op); }))) return false;
        switch (ability.binding) {
        case EventBinding::none: return row.event_subject == no_target && row.event_revision == 0;
        case EventBinding::player:
            return row.event_subject == first_player_target + 1 - override_controller(card.owner, row.controller_override)
                && row.event_revision == 0;
        case EventBinding::creature:
            if (!valid_card(row.event_subject) || row.event_revision < 0) return false;
            const auto& subject = image.cards[row.event_subject];
            return row.event_revision <= subject.revision
                && (subject.kind || row.event_revision < subject.revision);
        }
        return false;
    };
    for (Word i = 0; i < cards_capacity; ++i) {
        const auto& row = image.pending[i];
        if (i >= image.pending_size) {
            if (row != TriggerRow{}) return false;
            continue;
        }
        if (!valid_trigger(row) || (i && row < image.pending[i - 1])
                || (row.deferred != 0 && row.deferred != 1)
                || (row.deferred && choice != Decision::trigger_order && choice != Decision::trigger_target)) return false;
        const Word controller = granted_ability(row.ability) ? row.ability & 1
            : override_controller(image.cards[row.card].owner, row.controller_override);
        if (!row.deferred) ++pending_counts[controller];
    }
    if (choice == Decision::trigger_order && (pending_counts[image.trigger_player] < 2
            || (image.trigger_player != image.active && pending_counts[image.active]))) return false;
    if (choice == Decision::trigger_target && (pending_counts[image.trigger_player]
            || (image.trigger_player != image.active && pending_counts[image.active]))) return false;
    for (Word i = 0; i < image.card_count; ++i) {
        const auto& row = image.cards[i];
        if (row.zone == code(Zone::absent)) continue;
        if (row.blocking_card) {
            const auto& attacker = image.cards[row.blocking_card - 1];
            if ((attacker.combat_flags & CombatFlag::attacking) && controller_of(attacker) != image.active) return false;
        }
        if (image.cards[i].attached_to == no_target) continue;
        const auto& host = image.cards[image.cards[i].attached_to];
        if (host.zone != code(Zone::battlefield) || image.cards[i].attached_to == i || (effective_types(i) & creature_type)
                || !(effective_types(image.cards[i].attached_to) & creature_type)) return false;
    }
    Word move_candidates = 0, move_drafted = 0;
    if (choice == Decision::discard || choosing_move) {
        Word hand = 0, drafted = 0, available = 0;
        for (Word i = 0; i < image.card_count; ++i) {
            const auto& row = image.cards[i];
            if (controller_of(row) != choosing_player || row.zone != code(choice_zone)
                    || (choosing_sacrifice && !(effective_types(i) & creature_type))) continue;
            ++hand;
            drafted += row.discard_selected;
            available += i >= image.decision_card;
        }
        if ((choice == Decision::discard && image.decision_remaining != hand - drafted - 7)
                || available < image.decision_remaining
                || (image.decision_card && !image.cards[image.decision_card - 1].discard_selected)) return false;
        move_candidates = hand;
        move_drafted = drafted;
    } else if (!pregame && choice != Decision::priority && !drafting && !placing_triggers && !suspended) {
        const auto& candidate = image.cards[image.decision_card - 1];
        const Word who = choice == Decision::attackers ? image.active : 1 - image.active;
        if (controller_of(candidate) != who || candidate.zone != code(Zone::battlefield)
                || !(effective_types(image.decision_card - 1) & creature_type)) return false;
        if (choice == Decision::combat_damage) {
            const auto& source = image.cards[image.damage_source - 1];
            if (!source.kind) return false;
            if (candidate.blocking_card != image.damage_source || !(source.combat_flags & CombatFlag::attacking)
                    || !(source.combat_flags & CombatFlag::blocked)) return false;
        }
    }
    std::array<bool, cards_capacity> in_library{};
    for (Word actor = 0; actor < 2; ++actor) {
        if (isolated && image.library_top[actor] != no_target) return false;
        for (Word card = image.library_top[actor]; card != no_target; card = image.cards[card].next_in_library) {
            if (!valid_card(card) || in_library[card] || image.cards[card].zone != code(Zone::library)
                    || image.cards[card].owner != actor) return false;
            in_library[card] = true;
        }
    }
    if (!isolated) {
        for (Word i = 0; i < image.card_count; ++i) {
            if ((image.cards[i].zone == code(Zone::library)) != in_library[i]) return false;
        }
    }
    if (search_choice && search_query->look_count) {
        Word drafted = 0, card = image.library_top[choosing_player];
        for (Word i = 0; i < search_query->look_count && card != no_target; ++i) {
            drafted += image.cards[card].discard_selected;
            card = image.cards[card].next_in_library;
        }
        if (drafted != search_drafted) return false;
    }

    // A binding can be stale at a later priority window. Check its shape and
    // revision here, and leave current eligibility to resolution.
    const auto valid_binding = [&](Target target, Word id, Word revision) {
        if (target == Target::none) return id == no_target && revision == 0;
        if (player_target(id)) return (target == Target::player || target == Target::player_or_creature) && revision == 0;
        if (target == Target::player || !valid_card(id)) return false;
        const auto& row = image.cards[id];
        if (revision < 0 || revision > row.revision) return false;
        if (!row.kind) return target != Target::spell && revision < row.revision;
        const auto& def = definition(row.kind);
        // Effective types may have changed since the target was selected.
        return target != Target::spell || !def.land();
    };
    const auto valid_optional_binding = [&](TargetSpec spec, Word id, Word revision) {
        return (spec.optional && id == no_target && revision == 0) || valid_binding(spec.type,id,revision);
    };
    std::array<bool, cards_capacity> on_stack{};
    if (semantic) {
        using namespace cards::r1;
        const auto& frame=image.semantic;
        if ((!library_choice && !choosing_move && !search_choice && choice!=Decision::optional_effect)
                || !valid_card(image.resolving_card-1) || !player(frame.actor) || !player(frame.chooser)
                || frame.amount<1 || frame.amount>limit || image.resolving_facts!=TriggerFacts{}) return false;
        const auto* program=semantic_spec(frame.definition,frame.role,frame.ability);
        if (!program || !program->can_suspend || frame.pc<1
                || static_cast<std::size_t>(frame.pc)>=program->code.size()
                || program->code[frame.pc-1].op!=Opcode::choice) return false;
        const auto operation=static_cast<Choice>(program->code[frame.pc-1].a);
        if (image.program_counter!=(operation==Choice::force_sacrifice?0:1)
                || image.resolving_source_revision || image.resolving_target_revision) return false;
        if (!valid_facts(frame.source_facts,frame.definition,program->reads_source_facts)
                || (program->reads_source_facts && !frame.source_facts.controller)) return false;
        if (program->event==Binding::none && (frame.subject!=no_target || frame.subject_revision)) return false;
        if (program->event==Binding::player && (!player_target(frame.subject) || frame.subject_revision)) return false;
        if (program->event==Binding::object && (!valid_card(frame.subject) || frame.subject_revision<0
                || frame.subject_revision>image.cards[frame.subject].revision)) return false;
        const auto& source=image.cards[image.resolving_card-1];
        if (frame.source_revision<0 || frame.source_revision>source.revision) return false;
        if (frame.source_revision==source.revision && effective_definition(source)!=frame.definition) return false;
        if (program->target==Binding::none && (frame.target!=no_target || frame.target_revision)) return false;
        if (program->target==Binding::player && (!player_target(frame.target) || frame.target_revision)) return false;
        const auto valid_object = [&](Word target,Word revision,bool missing) {
            return target==no_target ? missing && revision==0 : valid_card(target)&&revision>=0&&revision<=image.cards[target].revision;
        };
        if ((program->target==Binding::object || program->target==Binding::optional_object)
                && !valid_object(frame.target,frame.target_revision,program->target==Binding::optional_object||program->second_target==Binding::object)) return false;
        if (program->second_target==Binding::object) {
            if (!valid_object(frame.second_target,frame.second_revision,true)
                    || (frame.target==no_target && frame.second_target==no_target)) return false;
        } else if (frame.second_target!=no_target || frame.second_revision) return false;
        if (program->target==Binding::object_range) return false;
        const auto& owner_def=definition(frame.definition);
        if (frame.role==static_cast<Word>(SemanticRole::spell)) {
            if (!owner_def.accepts_cast(frame.payment)) return false;
        } else if (frame.role==static_cast<Word>(SemanticRole::activation)) {
            if (!accepts_payment(owner_def.activations[frame.ability].payments,frame.payment)) return false;
        } else if (frame.payment) return false;
        if (program->target==Binding::spell && !valid_binding(Target::spell,frame.target,frame.target_revision)) return false;
        if (program->target==Binding::damageable && !valid_binding(Target::player_or_creature,frame.target,frame.target_revision)) return false;
        for (int i=0;i<semantic_local_capacity;++i) {
            const Word v=frame.locals[i];
            if (!(program->persistent_locals & (1u<<i))) { if (v) return false; }
            else if (v < -limit || v > limit || ((program->binary_locals & (1u<<i)) && (v<0 || v>1))) return false;
        }
        if (frame.role==static_cast<Word>(SemanticRole::spell)) {
            if (source.zone!=code(Zone::stack) || source.owner!=frame.actor || source.revision!=frame.source_revision) return false;
            on_stack[image.resolving_card-1]=true;
        }
        if (operation==Choice::library_search) {
            if (!search_choice || !search_query || choosing_player!=frame.chooser || frame.amount!=search_query->maximum
                    || image.decision_remaining!=search_query->maximum-search_drafted) return false;
        } else if (operation==Choice::binary) {
            const auto slot=program->code[frame.pc-1].b;
            if (choice!=Decision::optional_effect || frame.amount!=1 || image.resolving_target
                    || image.resolving_controller_override!=frame.chooser+1
                    || slot<0 || slot>=semantic_local_capacity || !(program->binary_locals&(1u<<slot))
                    || frame.locals[slot]) return false;
        } else if (operation==Choice::discard || operation==Choice::force_sacrifice) {
            if (!choosing_move || choosing_player!=frame.chooser
                    || image.decision_remaining!=std::min(move_candidates,frame.amount)-move_drafted) return false;
        } else {
            if (frame.amount>max_scry_cards || image.resolving_target
                    || (operation==Choice::scry ? choice!=Decision::scry : operation==Choice::surveil ? choice!=Decision::surveil : true)
                    || override_controller(source.owner,image.resolving_controller_override)!=frame.chooser) return false;
            Word count=0;
            for (Word card=image.library_top[frame.chooser]; card!=no_target && count<frame.amount;
                 card=image.cards[card].next_in_library) ++count;
            if (count!=image.decision_remaining) return false;
        }
    }
    if (choosing_move && !semantic) {
        const auto& source = image.cards[image.resolving_card - 1];
        const Word who = override_controller(source.owner, image.resolving_controller_override);
        const Word kind = image.resolving_facts.kind ? image.resolving_facts.kind : source.kind;
        if (!valid_definition(kind) || (choosing_sacrifice && choosing_player == who)
                || (image.failed_draw_players && (image.failed_draw_players != (1 << who)
                    || image.library_top[who] != no_target))) return false;
        const auto& def = definition(kind);
        Word required = 0;
        if (choosing_sacrifice) {
            for (const auto& rule : def.triggers) {
                if (rule.command.op == Op::force_sacrifice) required = rule.command.amount;
            }
        } else if (image.program_counter == -1) {
            auto matches = [&](const auto& ability) {
                const auto& last = ability.continuation.empty() ? ability.command : ability.continuation.back();
                return ability.target.type == Target::none && last.op == Op::discard_cards
                    && choosing_player == (last.player == PlayerSelector::controller ? who : 1-who)
                    && image.decision_remaining == std::min(move_candidates, last.amount) - move_drafted;
            };
            for (const auto& ability : def.triggers) if (matches(ability))
                required = (ability.continuation.empty() ? ability.command : ability.continuation.back()).amount;
            for (const auto& ability : def.activations) if (matches(ability))
                required = (ability.continuation.empty() ? ability.command : ability.continuation.back()).amount;
            if (!required) return false;
        } else {
            if (image.resolving_controller_override || source.zone != code(Zone::stack) || def.effect != Effect::program
                    || image.program_counter > static_cast<Word>(def.spell_commands.size())) return false;
            const auto& command = def.spell_commands[image.program_counter - 1];
            if (command.op == Op::force_discard && choosing_player != who) required = command.amount;
            if (command.op == Op::discard_cards && def.target.type == Target::none
                && choosing_player == (command.player == PlayerSelector::controller ? who : 1-who))
                required = command.amount;
            on_stack[image.resolving_card - 1] = true;
        }
        if (image.decision_remaining != std::min(move_candidates, required) - move_drafted) return false;
    }
    if (search_choice && !semantic) {
        const auto& source = image.cards[image.resolving_card - 1];
        if (!valid_definition(source.kind) || image.decision_remaining != search_query->maximum - search_drafted) return false;
        if (image.program_counter > 0) {
            if (image.resolving_controller_override || source.zone != code(Zone::stack)) return false;
            on_stack[image.resolving_card - 1] = true;
        }
    }
    if (choice != Decision::optional_effect && image.resolving_facts != TriggerFacts{}) {
        const auto kind = image.resolving_facts.kind;
        if (!image.copy_entries || image.program_counter > 0 || (!library_choice && !choosing_move && !search_choice)
                || !copyable_permanent(kind) || !valid_facts(image.resolving_facts, kind, true)) return false;
    }
    if (choice == Decision::optional_effect && !semantic) {
        const auto& source = image.cards[image.resolving_card - 1];
        const Word kind = image.resolving_facts.kind ? image.resolving_facts.kind : source.kind;
        if (!valid_definition(kind) || (kind != source.kind && (!image.copy_entries || !copyable_permanent(kind)))) return false;
        const auto triggers = definition(kind).triggers;
        if (static_cast<std::size_t>(image.program_counter) > triggers.size()
                || (!triggers[image.program_counter - 1].optional && !triggers[image.program_counter - 1].counter_choice())
                || (triggers[image.program_counter - 1].counter_choice() &&
                    (source.zone != code(Zone::battlefield) || image.resolving_source_revision != source.revision
                     || image.resolving_target || image.resolving_target_revision))
                || !valid_facts(image.resolving_facts, kind, triggers[image.program_counter - 1].reads_source_facts() || kind != source.kind)
                || (isolated && reads_library(triggers[image.program_counter - 1].command.op))
                || image.resolving_source_revision < 0 || image.resolving_source_revision > source.revision
                || !valid_optional_binding(triggers[image.program_counter - 1].target,
                                  image.resolving_target - 1, image.resolving_target_revision)) return false;
    }
    if (library_choice && !semantic) {
        const auto& spell = image.cards[image.resolving_card - 1];
        const Word who = override_controller(spell.owner, image.resolving_controller_override);
        const Word kind = image.resolving_facts.kind ? image.resolving_facts.kind : spell.kind;
        if (!valid_definition(kind) || image.library_top[who] == no_target) return false;
        const auto& def = definition(kind);
        const auto matches_scry = [&](const Command& command) {
            if (command.op != (choice == Decision::surveil ? Op::surveil : Op::scry)) return false;
            Word count = 0;
            for (Word card = image.library_top[who]; card != no_target && count < command.amount;
                 card = image.cards[card].next_in_library) ++count;
            return count == image.decision_remaining;
        };
        if (image.program_counter) {
            if (image.resolving_controller_override || spell.zone != code(Zone::stack) || def.effect != cards::Effect::program
                    || image.program_counter > static_cast<Word>(def.spell_commands.size())
                    || !matches_scry(def.spell_commands[image.program_counter - 1])
                    || image.resolving_target < 0 || image.resolving_target > first_player_target + 2
                    || !valid_binding(def.target.type, image.resolving_target - 1, 0)) return false;
            on_stack[image.resolving_card - 1] = true;
        } else {
            const auto terminal_matches = [&](const auto& ability) {
                return ability.target.type == Target::none
                    && matches_scry(ability.continuation.empty() ? ability.command : ability.continuation.back());
            };
            if (image.resolving_target || (std::none_of(def.triggers.begin(), def.triggers.end(), terminal_matches)
                    && std::none_of(def.activations.begin(), def.activations.end(), terminal_matches)))
            return false;
        }
    }
    Word first_unbound = 0;
    Word extra_used = 0;
    for (Word i = 0; i < cards_capacity; ++i) {
        const StackRow row = image.stack[i];
        if (i >= image.stack_size) {
            if (row.card || row.target || row.target_revision || row.kind || row.ability
                    || row.event_subject || row.event_revision || row.source_revision
                    || row.second_target || row.second_revision || row.controller_override
                    || row.source_facts != TriggerFacts{}) return false;
            continue;
        }
        if (!valid_card(row.card) || row.target_revision < 0
                || row.target_revision > 1000000 || row.controller_override < 0 || row.controller_override > 2) return false;
        if (row.second_target < 0 || row.second_target > first_player_target + 2) return false;
        if (row.kind != code(StackKind::spell) && (row.second_target || row.second_revision)) return false;
        if (row.kind == code(StackKind::triggered)) {
            if (!valid_trigger({row.card, row.ability, row.event_subject, row.source_revision, row.event_revision,
                                row.controller_override, row.source_facts})) return false;
            const auto* grant = granted_ability(row.ability);
            const Word kind = row.source_facts.kind ? row.source_facts.kind : image.cards[row.card].kind;
            const auto* keyword = keyword_ability(row.ability);
            const auto spec = row.ability==delayed_batch_ability ? TargetSpec{}
                : grant ? grant->target : keyword ? keyword->trigger.target
                : definition(kind).triggers[row.ability].target;
            if (spec.type != Target::none && row.target == no_target) {
                const Word who = override_controller(image.cards[row.card].owner, row.controller_override);
                if (!placing_triggers || row.target_revision || who != image.trigger_player) return false;
                if (!first_unbound) first_unbound = i + 1;
            } else if (row.target == skipped_trigger_target) {
                if (!spec.optional || row.target_revision) return false;
            } else if (!valid_binding(spec.type, row.target, row.target_revision)) return false;
            continue;
        }
        const auto& source = image.cards[row.card];
        if (row.event_subject || row.event_revision) return false;
        if (row.kind == code(StackKind::activated)) {
            const Word index = activation_index(row.ability);
            const Word captured = row.source_facts.kind;
            const bool token_source = row.card >= layout.roster;
            const bool normal_token = token_source && valid_definition(captured) && definition(captured).token;
            if ((!row.source_facts.controller && row.source_facts != TriggerFacts{captured})
                    || (row.source_facts.controller && !valid_facts(row.source_facts,captured,true))
                    || (captured && !normal_token && !row.source_facts.controller && (!image.copy_entries || !copyable_permanent(captured)))
                    || (row.source_revision == source.revision
                        && (captured ? captured : source.kind) != effective_definition(source))) return false;
            if (token_source && (!captured || !row.controller_override)) return false;
            if (!captured && !source.kind) return false;
            const auto& origin = definition(captured ? captured : source.kind);
            if (row.ability < 0 || static_cast<std::size_t>(index) >= origin.activations.size()) return false;
            const auto& ability = origin.activations[index];
            const bool semantic_facts=(ability.command.semantic && ability.command.semantic->reads_source_facts)
                || std::any_of(ability.continuation.begin(),ability.continuation.end(),[](const auto& c){return c.semantic && c.semantic->reads_source_facts;});
            if (semantic_facts != (row.source_facts.controller!=0)) return false;
            if (ability.mana || !accepts_payment(ability.payments, activation_payment(row.ability))
                    || row.source_revision < 0 || row.source_revision > image.cards[row.card].revision
                    || !valid_optional_binding(ability.target, row.target, row.target_revision)) return false;
            continue;
        }
        if (!source.kind || row.card >= layout.roster) return false;
        const auto& def = definition(source.kind);
        if (row.kind != code(StackKind::spell) || row.source_facts != TriggerFacts{} || on_stack[row.card] || def.land()
                || !def.accepts_cast(row.ability) || row.source_revision || row.controller_override
                || (isolated && def.requires_library())) return false;
        const auto targets = def.spell_targets(row.ability);
        if (row.target == row.card || row.second_target == row.card + 1
                || (targets.distinct && (def.has_target_range() ? row.target >= row.second_target - 1 : row.target == row.second_target - 1))
                || !valid_optional_binding(targets.first, row.target, row.target_revision)
                || !valid_binding(targets.second.type, row.second_target - 1, row.second_revision)) return false;
        const auto count = std::max(0, def.spell_binding_count(row.ability) - 2);
        if (extra_used + count > cards_capacity) return false;
        Word previous = row.second_target - 1;
        for (Word slot = 0; slot < count; ++slot) {
            const auto packed = image.extra_bindings[extra_used++];
            const auto id = event_subject(packed);
            if (id == row.card || (def.has_target_range() && id <= previous)
                    || !valid_binding(def.spell_binding(row.ability, slot + 2).type, id, event_revision(packed))) {
                return false;
            }
            previous = id;
        }
        on_stack[row.card] = true;
    }
    for (Word i=0;i<delayed_batch_capacity;++i)
        if (delayed_refs[i] != (image.delayed_batches[i].state==2 ? 1 : 0)) return false;
    if (std::any_of(image.extra_bindings + extra_used, image.extra_bindings + cards_capacity, [](Word x) { return x != 0; })) return false;
    if (choice == Decision::trigger_target && first_unbound != image.decision_card) return false;
    for (Word i = 0; i < image.card_count; ++i) {
        if ((image.cards[i].zone == code(Zone::stack)) != on_stack[i]) return false;
    }
    std::array<Mask, block_count> living{};
    if (layout.damage_sources) {
        for (Word i = 0; i < image.card_count; ++i) {
            const auto& row = image.cards[i];
            if (row.zone == code(Zone::battlefield)) {
                living[block(i)] |= bit(i);
            }
        }
    }
    for (Word i = 0; i < cards_capacity; ++i) {
        const auto& history = image.damage_history[i];
        if (std::all_of(std::begin(history), std::end(history), [](Mask group) { return group == 0; })) continue;
        if (!(living[block(i)] & bit(i)) || !observes_damage(definition(effective_definition(image.cards[i])))) return false;
        for (int b = 0; b < block_count; ++b) if (history[b] & ~living[b]) return false;
    }
    return true;
}

/*!
 * @brief Index a card by the rule features in its effective definition.
 *
 * Adds a slot to definition-dependent indexes used for targeted scans, such as
 * looking up mana sources, granted abilities and trigger observers.
 */
void PriorityPosition::classify_card(Word card, const cards::Definition& def) noexcept {
    using namespace cards::detail;
    if (def.land()) land_masks[static_cast<int>(def.color)][block(card)] |= bit(card);
    has_legendary |= def.legendary;
    has_forced_blocks |= (def.keywords & cards::forced_block) != 0;
    if (card < layout.roster && def.effect == cards::Effect::creature) creature_masks[block(card)] |= bit(card);
    if (card >= layout.roster && def.effect != cards::Effect::creature) noncreature_tokens[block(card)] |= bit(card);
    if (def.artifact) artifact_masks[block(card)] |= bit(card);
    if (def.enchantment()) enchantment_masks[block(card)] |= bit(card);
    if (def.cast_zones & ~cards::hand_zone) {
        has_alternative_cast_zones = true;
        for (const auto zone : {Zone::graveyard, Zone::exile}) {
            if (def.cast_zones & cards::zone_bit(zone)) zone_casts[code(zone)][block(card)] |= bit(card);
        }
    }
    if (def.effect == cards::Effect::aura) {
        has_auras = true;
        aura_masks[block(card)] |= bit(card);
        has_stat_auras |= def.aura.modifier.amount || def.aura.modifier.toughness_delta || def.aura.modifier.granted_keywords;
        has_combat_auras |= def.aura.restrict_combat;
        has_untap_auras |= def.aura.skip_untap;
        if (def.aura.grant != cards::GrantedTrigger::none) {
            aura_grant_masks[block(card)] |= bit(card);
            has_aura_grants = has_death_triggers = true;
        }
    }
    if (cards::observes_damage(def)) {
        damage_observers[block(card)] |= bit(card);
        has_death_triggers = true;
        if (layout.stores_copies()) damage_rows[card] = static_cast<std::uint16_t>(card + 1);
    }
    auto track_predicate = [&](const cards::RulePredicate* p) { tracks_life_loss |= p && p->reads_life_loss(); tracks_turn_history |= p && p->reads_turn_history(); };
    auto track_command = [&](const cards::Command& c) {
        track_predicate(c.condition);
        tracks_turn_history |= c.semantic && c.semantic->reads_history;
        if (c.amount_expr) track_predicate(c.amount_expr->condition);
        if (c.toughness_expr) track_predicate(c.toughness_expr->condition);
    };
    for (const auto& discount : def.cast_discounts) track_predicate(discount.condition);
    for (const auto& rule : def.entry_rules) track_predicate(rule.condition);
    track_command(def.immediate);
    for (const auto& command : def.spell_commands) track_command(command);
    for (const auto& mode : def.modes) {
        track_predicate(mode.condition);
        for (const auto& command : mode.commands) track_command(command);
    }
    for (const auto& rule : def.triggers) {
        track_predicate(rule.condition);
        track_command(rule.command);
        for (const auto& command : rule.continuation) track_command(command);
        has_targeted_triggers |= rule.target.type != cards::Target::none;
        has_combat_damage_triggers |= rule.event == cards::Event::combat_damage_player;
        if (rule.event == cards::Event::other_creature_enters) {
            enter_masks[block(card)] |= bit(card);
            global_creature_entry_observers |= rule.filter.controller != cards::Relation::own;
        }
        if (rule.event == cards::Event::land_enters) {
            land_enter_sources[block(card)] |= bit(card); has_land_enter_observers = true;
        }
        if (rule.event == cards::Event::begin_combat) {
            combat_start_sources[block(card)] |= bit(card); has_combat_start_observers = true;
        }
        if (rule.event == cards::Event::spell_cast) {
            spell_cast_sources[block(card)] |= bit(card); has_spell_cast_observers = true;
            tracks_turn_history |= rule.filter.occurrence != 0;
        }
        if (rule.event == cards::Event::card_drawn) { draw_observers[block(card)] |= bit(card); has_draw_observers = tracks_turn_history = true; }
        if (rule.event == cards::Event::life_gained) life_trigger_masks[block(card)] |= bit(card);
        if (rule.event == cards::Event::life_changed) { life_changed_sources[block(card)] |= bit(card); has_life_changed_observers = true; }
        if (rule.event == cards::Event::graveyard_leaves) { graveyard_leave_sources[block(card)] |= bit(card); has_graveyard_leave_observers = true; }
        if (rule.event == cards::Event::self_targeted) has_target_observers = true;
        if (rule.event == cards::Event::self_counters_added) has_counter_observers = true;
        if (rule.event == cards::Event::self_tapped) has_tap_observers = true;
        if (rule.event == cards::Event::own_creature_attacks) attack_observers[block(card)] |= bit(card);
        if (rule.event == cards::Event::any_creature_attacks) {
            global_attack_observers[block(card)] |= bit(card);
            has_global_attack_observers = true;
        }
        if (rule.event == cards::Event::opposing_creature_dies) death_observers[block(card)] |= bit(card);
        if (rule.event == cards::Event::other_own_creature_dies || rule.event == cards::Event::other_creature_dies) {
            other_death_observers[block(card)] |= bit(card);
            has_death_triggers = true;
        }
        if (rule.event == cards::Event::self_dies || rule.event == cards::Event::opposing_creature_dies) has_death_triggers = true;
        if (rule.event == cards::Event::upkeep) {
            upkeep_sources[block(card)] |= bit(card);
            has_upkeep_triggers = true;
        }
        if (rule.event == cards::Event::end_step) {
            end_sources[block(card)] |= bit(card);
            has_end_triggers = true;
        }
        if (rule.event == cards::Event::noncreature_cast) {
            cast_sources[block(card)] |= bit(card);
            has_cast_triggers = true;
        }
        if (rule.event == cards::Event::own_attack_group) attack_group_sources[block(card)] |= bit(card);
        tracks_life_loss |= rule.requires_opponent_life_loss;
    }
    // Nonproducing lands still contribute to land counts, but must be
    // excluded from the intrinsic colored-land fast path.
    if (def.land() && def.no_intrinsic_land_mana) {
        mana_creatures[block(card)] |= bit(card);
        has_mana_creatures = true;
    }
    for (const auto& ability : def.activations) {
        track_command(ability.command);
        for (const auto& instruction : ability.continuation) track_command(instruction);
        if (ability.zones & cards::battlefield_zone) activation_masks[block(card)] |= bit(card);
        for (const auto zone : cards::permission_zones) {
            if (!(ability.zones & cards::zone_bit(zone))) continue;
            zone_activations[code(zone)][block(card)] |= bit(card);
            has_nonbattlefield_activations = true;
        }
        has_activations = true;
        if (ability.mana) {
            mana_creatures[block(card)] |= bit(card);
            has_mana_creatures = true;
            has_consumable_mana |= ability.requires_sacrifice();
        }
    }
    if (def.gain_replacement_bonus) gain_modifier_masks[block(card)] |= bit(card);
    for (const auto& rule : def.continuous) {
        track_predicate(rule.condition);
        has_static_keywords |= rule.granted_keywords != 0;
        if (rule.recipient == cards::StaticRecipient::self && rule.toughness_delta) {
            continuous_masks[block(card)] |= bit(card);
            has_continuous = true;
        } else if (rule.recipient == cards::StaticRecipient::other_own_creatures
                || rule.recipient == cards::StaticRecipient::own_creatures
                || rule.recipient == cards::StaticRecipient::opposing_creatures
                || rule.recipient == cards::StaticRecipient::all_creatures
                || rule.recipient == cards::StaticRecipient::all_other_creatures) {
            has_cross_controller_modifiers |= rule.recipient == cards::StaticRecipient::opposing_creatures
                || rule.recipient == cards::StaticRecipient::all_creatures
                || rule.recipient == cards::StaticRecipient::all_other_creatures;
            shared_modifiers[block(card)] |= bit(card);
            has_shared_modifiers = true;
            if (rule.toughness_delta) has_continuous = has_shared_toughness = true;
        } else if (rule.generic_discount) {
            cost_reducers[block(card)] |= bit(card);
            has_reducers = true;
        }
    }
    has_triggers |= !def.triggers.empty() || def.aura.grant != cards::GrantedTrigger::none;
}

/*!
 * @brief Refresh derived indexes after the effective definition changes or is restored.
 *
 * Refreshes the slot's indexes when its effective definition changes or is restored.
 */
void PriorityPosition::rebuild_copy_classification(Word card) noexcept {
    using namespace cards::detail;
    const auto group = block(card);
    const auto keep = ~bit(card);
    // Membership must be exact. Capability flags may stay true after the last copy leaves.
    for (auto* masks : {&creature_masks, &noncreature_tokens, &aura_masks, &artifact_masks, &enchantment_masks, &aura_grant_masks,
                        &enter_masks, &life_trigger_masks, &life_changed_sources, &graveyard_leave_sources, &attack_observers, &activation_masks, &death_observers, &other_death_observers,
                        &upkeep_sources, &end_sources, &cast_sources, &attack_group_sources, &global_attack_observers, &draw_observers,
                        &land_enter_sources, &combat_start_sources, &spell_cast_sources,
                        &damage_observers, &mana_creatures, &gain_modifier_masks, &continuous_masks, &shared_modifiers,
                        &cost_reducers}) (*masks)[group] &= keep;
    for (auto& masks : land_masks) masks[group] &= keep;
    for (auto& masks : zone_activations) masks[group] &= keep;
    for (auto& masks : zone_casts) masks[group] &= keep;
    damage_rows[card] = 0;
    if (const auto kind = definition_id(card)) classify_card(card, cards::definition(kind));
}

/*!
 * @brief Journal the effective definition override and refresh its indexes.
 */
void PriorityPosition::set_copied_kind(Word card, Word kind) {
    assert(layout.stores_copies() && valid_card(card));
    if (kind == physical_definition_id(card)) kind = 0;
    if (copied_kind(card) == kind) return;
    write(layout.copies + card, kind);
    dynamic_type_cached = false;
    rebuild_copy_classification(card);
}

/*!
 * @brief Build the packed runtime position from a validated image.
 *
 * Builds the compact storage from the validated image, initializes derived indexes
 * and establishes the starting key before normal journaled writes begin.
 */
PriorityPosition::PriorityPosition(const PositionImage& image)
    : layout(layout_for(image)), fields(layout.words) {
    using namespace cards::detail;
    std::memcpy(fields.data(), &image, header_words * sizeof(Word));
    if (image.draft_count > 0) {
        std::copy_n(image.draft_bindings, image.draft_count, fields.begin() + layout.draft_bindings);
    }
    if (layout.stores_event_programs()) {
        std::memcpy(fields.data() + layout.event_code, image.event_code, image.event_code_count * sizeof(EventInstruction));
    }
    std::uint16_t damage_row = 0;
    if (layout.stores_delayed_batches())
        std::memcpy(fields.data()+layout.delayed_batches,image.delayed_batches,sizeof(image.delayed_batches));
    has_triggers = layout.keyword_trigger_storage || layout.stores_delayed_batches();
    if (layout.stores_copies()) {
        has_legendary = true; // copied characteristics may introduce a legendary permanent
        tracks_life_loss = tracks_turn_history = true;
        has_triggers = has_targeted_triggers = true;
    }
    for (Word card = 0; card < image.card_count; ++card) {
        const auto row = image.cards[card];
        fields[layout.revisions + card] = row.revision;
        if (layout.stores_trigger_limits()) fields[layout.triggered_this_turn + card] = row.triggered_this_turn;
        if (row.zone == code(Zone::absent)) continue;
        const auto& def = cards::definition(cards::detail::effective_definition(row));
        if (card < layout.roster) {
            definitions[card] = static_cast<std::uint16_t>(row.kind);
            owners[row.owner][block(card)] |= bit(card);
            immutable_key ^= random_word(layout.words + card, 2 * row.kind + row.owner);
        } else {
            fields[layout.token_meta + card - layout.roster] = 2 * row.kind + row.owner;
            init_bit(token_owner_slab(row.owner), card, true);
        }
        if (layout.stores_copies()) fields[layout.copies + card] = row.copied_kind;
        classify_card(card, def);
        if (cards::observes_damage(def)) {
            if (!layout.stores_copies()) damage_rows[card] = ++damage_row;
            for (int b = 0; b < layout.blocks; ++b) {
                fields[layout.damage_history + (damage_rows[card] - 1) * layout.blocks + b]
                    = std::bit_cast<Word>(image.damage_history[card][b]);
            }
        }

        const auto field = layout.zone(static_cast<Zone>(row.zone)) + block(card);
        fields[field] = std::bit_cast<Word>(mask(field) | bit(card));
        if (row.tapped) {
            const auto tap = layout.tapped + block(card);
            fields[tap] = std::bit_cast<Word>(mask(tap) | bit(card));
        }
        fields[layout.damage + card] = row.damage;
        fields[layout.attached + card] = row.attached_to + 1;
        fields[layout.library_next + card] = row.next_in_library + 1;
        fields[layout.controlled + card] = row.controlled_since;
        init_bit(layout.controlled_by_other, card, row.control_changed);
        fields[layout.blocking + card] = row.blocking_card;
        fields[layout.assignment + card] = row.assigned_damage;
        fields[layout.counters + card] = row.plus_counters;
        fields[layout.temporary + card] = row.temporary_power;
        if (layout.modifier_storage) fields[layout.temporary_keywords + card] = row.temporary_keywords;
        if (layout.toughness_storage) fields[layout.temporary_toughness + card] = row.temporary_toughness;
        init_bit(layout.attackers, card, row.combat_flags & CombatFlag::attacking);
        init_bit(layout.blocked, card, row.combat_flags & CombatFlag::blocked);
        if (layout.attack_group_storage) init_bit(layout.declared_attackers, card, row.combat_flags & CombatFlag::declared_attacker);
        init_bit(layout.blockers, card, row.blocking_card);
        init_bit(layout.discarded, card, row.discard_selected);
        init_bit(layout.early_damage, card, row.early_damage);
        if (layout.untap_storage) init_bit(layout.skip_untap, card, row.skip_untap);
    }
    Word extra_used = 0;
    for (Word i = 0; i < image.stack_size; ++i) {
        const auto& row = image.stack[i];
        const bool spell = row.kind == code(StackKind::spell);
        const bool activated = row.kind == code(StackKind::activated);
        const Word ability_index = spell ? 0 : activated ? cards::activation_index(row.ability) : row.ability;
        fields[layout.stack + i] = (row.controller_override << controller_shift) | (ability_index << ability_shift)
            | (row.kind << action_shift) | pack(row.card, row.target);
        fields[layout.stack_revisions + i] = row.target_revision;
        if (layout.stores_sources()) fields[layout.stack_sources + i] = spell ? row.ability : row.source_revision;
        if (activated && layout.stores_activation_payments()) fields[layout.stack_payments + i] = cards::activation_payment(row.ability);
        if (layout.stores_second_targets()) {
            fields[layout.stack_second + i] = pack_event(row.second_target - 1, row.second_revision);
        }
        if (spell && layout.extra_bindings) {
            const auto count = std::max(0, definition(row.card).spell_binding_count(row.ability) - 2);
            std::copy_n(image.extra_bindings + extra_used, count, fields.begin() + layout.bindings(i));
            extra_used += count;
        }
        if (row.kind == code(StackKind::triggered)) {
            fields[layout.stack_events + i] = pack_event(row.event_subject, row.event_revision);
        }
        if (layout.stores_trigger_facts()) {
            const auto facts = std::bit_cast<std::array<Word, trigger_fact_words>>(row.source_facts);
            std::copy(facts.begin(), facts.end(), fields.begin() + layout.stack_facts + i * trigger_fact_words);
        }
    }
    for (Word i = 0; i < image.pending_size; ++i) {
        const auto& row = image.pending[i];
        fields[layout.pending + i] = row.card | (row.ability << ability_shift) | (row.controller_override << controller_shift)
            | (row.deferred ? pending_deferred_bit : 0);
        fields[layout.pending_revisions + i] = row.source_revision;
        fields[layout.pending_events + i] = pack_event(row.event_subject, row.event_revision);
        if (layout.stores_trigger_facts()) {
            const auto facts = std::bit_cast<std::array<Word, trigger_fact_words>>(row.source_facts);
            std::copy(facts.begin(), facts.end(), fields.begin() + layout.pending_facts + i * trigger_fact_words);
        }
    }
    std::copy_n(image.bottom_draft, 2 * image.opening_hand_size, fields.begin() + layout.bottom);
    for (Word who = 0; who < 2; ++who) {
        Word tail = image.library_top[who];
        while (tail != no_target && image.cards[tail].next_in_library != no_target) {
            tail = image.cards[tail].next_in_library;
        }
        fields[layout.library_tail + who] = tail + 1;
    }
    key = recompute();
}

/*!
 * @brief Check live rule invariants that depend on the imported board.
 */
bool PriorityPosition::valid_board_snapshot() const noexcept {
    using namespace cards::detail;
    // Older imported discard snapshots may have expired modifiers early.
    const bool cleanup_discard = fields[decision] == code(Decision::discard) || fields[semantic_frame];
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask creatures = creatures_in_block(b) & mask(layout.zone(Zone::battlefield) + b);
             creatures; creatures &= creatures - 1) {
            const Word card = b * block_bits + std::countr_zero(creatures);
            const Word limit = toughness(card);
            if (!cleanup_discard && (limit <= 0
                    || (fields[layout.damage + card] >= limit && !(keywords(card) & cards::indestructible)))) return false;
        }
    }
    if (fields[decision] == code(Decision::combat_damage)) {
        const Word attacker = fields[damage_source] - 1;
        if (fields[decision_remaining] > power(attacker)
                || (!(keywords(attacker) & cards::trample)
                    && next_blocker(attacker, fields[decision_card] - 1) == no_target)) return false;
    }
    if (fields[decision] == code(Decision::spell_target)) {
        const auto card = fields[draft_spell] - 1;
        const auto choice = fields[draft_mode];
        const auto who = fields[priority];
        if (!valid_card(card) || !definition_id(card) || controller_of(card) != who) return false;
        const auto& def = definition(card);
        if (!(def.cast_zones & cards::zone_bit(cast_origin(card, def)))
                || !def.accepts_cast(choice) || !def.uses_target_draft(choice)
                || fields[draft_count] >= def.spell_binding_count(choice)
                || !can_cast(def, who, sorcery_window(who))
                || !can_pay_spell(who, def, cards::cast_payment(choice))
                || !mode_conditions(def, choice, who) || !available_spell_bindings(def, choice, who, card)) return false;
        Word previous = no_target;
        for (Word i = 0; i < fields[draft_count]; ++i) {
            const auto packed = fields[layout.draft_bindings + i];
            const auto target = event_subject(packed);
            if (target == card || (def.has_target_range() && target <= previous)
                    || !valid_target(def.spell_binding(choice, i), target, who)
                    || event_revision(packed) != (valid_card(target) ? fields[layout.revisions + target] : 0)) return false;
            previous = target;
        }
        if (def.has_target_range() && fields[draft_count]) {
            Word remaining = def.spell_binding_count(choice) - fields[draft_count];
            for_each_target(def.target, who, [&](Word target) { remaining -= target > previous && target != card; });
            if (remaining > 0) return false;
        }
    }
    return true;
}

/*!
 * @brief Write a detached snapshot in the interchange layout.
 *
 * Expands packed fields back to caller-facing records for snapshots and consumers
 * that do not use the internal word layout.
 */
void PriorityPosition::export_image(PositionImage& output) const noexcept {
    using namespace cards::detail;
    // The wire image uses zero for every unused field. Clear it in place so
    // exporting does not put another full image on the caller's stack.
    const auto header_bytes = header_words * sizeof(Word);
    auto* bytes = reinterpret_cast<std::byte*>(&output);
    std::memset(bytes + header_bytes, 0, sizeof(output) - header_bytes);
    std::memcpy(bytes, fields.data(), header_bytes);
    if (fields[draft_count]) {
        std::copy_n(fields.begin() + layout.draft_bindings, fields[draft_count], output.draft_bindings);
    }
    for (Word i = 0; i < fields[event_code_count]; ++i) output.event_code[i] = event_instruction(i);
    for (Word card = 0; card < fields[card_count]; ++card) {
        auto& row = output.cards[card];
        row.revision = fields[layout.revisions + card];
        row.kind = physical_definition_id(card);
        row.copied_kind = copied_kind(card);
        if (layout.stores_trigger_limits()) row.triggered_this_turn = fields[layout.triggered_this_turn + card];
        if (!row.kind) continue;
        row.owner = owner_of(card);
        row.zone = code(zone_of(card));
        row.tapped = (mask(layout.tapped + block(card)) & bit(card)) != 0;
        row.damage = fields[layout.damage + card];
        row.attached_to = fields[layout.attached + card] - 1;
        row.next_in_library = fields[layout.library_next + card] - 1;
        row.controlled_since = fields[layout.controlled + card];
        if (has_bit(layout.attackers, card)) row.combat_flags |= CombatFlag::attacking;
        if (has_bit(layout.blocked, card)) row.combat_flags |= CombatFlag::blocked;
        if (layout.attack_group_storage && has_bit(layout.declared_attackers, card)) row.combat_flags |= CombatFlag::declared_attacker;
        row.blocking_card = fields[layout.blocking + card];
        row.assigned_damage = fields[layout.assignment + card];
        row.discard_selected = has_bit(layout.discarded, card);
        row.plus_counters = fields[layout.counters + card];
        row.temporary_power = fields[layout.temporary + card];
        row.temporary_keywords = temporary_keywords(card);
        row.early_damage = has_bit(layout.early_damage, card);
        row.temporary_toughness = temporary_toughness(card);
        row.skip_untap = layout.untap_storage && has_bit(layout.skip_untap, card);
        row.control_changed = has_bit(layout.controlled_by_other, card);
        if (damage_rows[card]) {
            const auto history = layout.damage_history + (damage_rows[card] - 1) * layout.blocks;
            for (int b = 0; b < layout.blocks; ++b) output.damage_history[card][b] = mask(history + b);
        }
    }
    Word extra_used = 0;
    for (Word i = 0; i < fields[stack_size]; ++i) {
        const Word row = fields[layout.stack + i];
        const auto kind = stack_kind(row);
        const Word event = kind == StackKind::triggered ? fields[layout.stack_events + i] : 0;
        const Word second = layout.stores_second_targets() ? fields[layout.stack_second + i] : 0;
        const Word source_data = layout.stores_sources() ? fields[layout.stack_sources + i] : 0;
        const Word ability_or_choice = kind == StackKind::spell ? source_data
            : kind == StackKind::activated && layout.stores_activation_payments()
                ? cards::activation_key(stack_ability(row), fields[layout.stack_payments + i]) : stack_ability(row);
        output.stack[i] = {stack_card(i), unpack_target(row), fields[layout.stack_revisions + i], code(kind),
                            ability_or_choice, kind == StackKind::triggered ? event_subject(event) : 0, event_revision(event),
                            kind == StackKind::spell ? 0 : source_data,
                            event_subject(second) + 1, event_revision(second), controller_override(row),
                            kind != StackKind::spell && layout.stores_trigger_facts()
                                ? read_trigger_facts(layout.stack_facts, i) : TriggerFacts{}};
        if (kind == StackKind::spell && layout.extra_bindings) {
            const auto count = std::max(0, definition(stack_card(i)).spell_binding_count(ability_or_choice) - 2);
            assert(extra_used + count <= cards_capacity);
            std::copy_n(fields.begin() + layout.bindings(i), count, output.extra_bindings + extra_used);
            extra_used += count;
        }
    }
    for (Word i = 0; i < fields[pending_size]; ++i) output.pending[i] = pending_trigger(i);
    if (layout.stores_delayed_batches())
        std::memcpy(output.delayed_batches,fields.data()+layout.delayed_batches,sizeof(output.delayed_batches));
    std::copy_n(fields.begin() + layout.bottom, 2 * fields[opening_hand_size], output.bottom_draft);
}
