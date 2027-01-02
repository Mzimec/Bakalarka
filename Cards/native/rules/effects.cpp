/*!
 * @file effects.cpp
 * @brief Resolve commands and maintain continuous effects, zone moves and pending triggers.
 *
 * Evaluates continuous characteristics, changes zones and interprets commands on the stack.
 * It captures trigger facts around rules events and exposes intervening choices through the position.
 */
#include "engine/priority_state.hpp"

#include <stdexcept>

using namespace cards;
using namespace cards::detail;

/*!
 * @brief Store a spell or ability with its source incarnation and captured facts.
 *
 * Writes the source, binding and incarnation into the stack row so resolution can
 * identify the originally chosen objects after intervening priority actions.
 */
void PriorityPosition::push_stack(Word card, Word target, StackKind kind, Word source_revision,
                                  Word ability, Word subject, Word subject_revision, Word second_target, Word controller,
                                  TriggerFacts facts) {
    const Word index = fields[stack_size];
    if (index >= layout.stack_slots) throw std::length_error("Native stack capacity exceeded");
    const Word who = controller == no_target ? controller_of(card) : controller;
    const Word control = kind == StackKind::triggered && granted_ability(ability) ? 0
        : kind == StackKind::triggered && ability == delayed_batch_ability ? who + 1
        : card >= layout.roster ? who + 1 : controller_code(owner_of(card), who);
    const Word ability_index = kind == StackKind::spell ? 0
        : kind == StackKind::activated ? activation_index(ability) : ability;
    write(layout.stack + index, (control << controller_shift) | (ability_index << ability_shift)
        | (code(kind) << action_shift) | pack(card, target));
    if (kind != StackKind::spell) {
        write(layout.stack_sources + index, source_revision == no_target ? fields[layout.revisions + card] : source_revision);
    } else if (ability) {
        assert(layout.stores_sources());
        write(layout.stack_sources + index, ability);
    }
    if (kind == StackKind::activated && activation_payment(ability)) {
        assert(layout.stores_activation_payments());
        write(layout.stack_payments + index, activation_payment(ability));
    }
    if (valid_card(target)) {
        write(layout.stack_revisions + index, fields[layout.revisions + target]);
    }
    if (has_triggers) write(layout.stack_events + index, pack_event(subject, subject_revision));
    if (layout.stores_second_targets()) {
        write(layout.stack_second + index,
              pack_event(second_target, valid_card(second_target) ? fields[layout.revisions + second_target] : 0));
    }
    if (kind == StackKind::activated && (card >= layout.roster || copied_kind(card))) {
        assert(layout.stores_trigger_facts());
        facts.kind = definition_id(card);
    }
    if (kind == StackKind::activated) {
        const auto& a=definition(card).activations[ability_index];
        if ((a.command.semantic && a.command.semantic->reads_source_facts) ||
            std::any_of(a.continuation.begin(),a.continuation.end(),[](const auto& c){return c.semantic && c.semantic->reads_source_facts;}))
            facts=semantic_source_facts(card);
    }
    if (facts.kind) write_trigger_facts(layout.stack_facts, index, facts);
    write(stack_size, index + 1);
}

Word PriorityPosition::land_count(Word actor, Color color) const noexcept {
    Word count = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask land = 0;
        if (color == Color::count) {
            for (const auto& matching : land_masks) land |= matching[b];
        } else {
            land = land_masks[static_cast<int>(color)][b] & ~mana_creatures[b];
        }
        if (fields[type_layer_count]) {
            const auto effective = changed_type_mask(land_type, b, land);
            land = color == Color::count ? effective : land & effective;
        }
        count += std::popcount(land & controller_mask(actor, b) & mask(layout.zone(Zone::battlefield) + b));
    }
    return count;
}

// Shared recipient selection and source-relative conditions.
bool PriorityPosition::static_recipient_matches(Word source, Word card, const StaticRule& rule) const noexcept {
    const auto actor = controller_of(card);
    const auto who = controller_of(source);
    const bool eligible = (rule.recipient == StaticRecipient::self && source==card)
        || (rule.recipient == StaticRecipient::other_own_creatures && who==actor && source!=card)
        || (rule.recipient == StaticRecipient::own_creatures && who==actor)
        || (rule.recipient == StaticRecipient::opposing_creatures && who!=actor)
        || (rule.recipient == StaticRecipient::all_creatures)
        || (rule.recipient == StaticRecipient::all_other_creatures && source!=card);
    return eligible && (!rule.any_colors || (definition(card).colors() & rule.any_colors)) && (rule.required_subtype == Subtype::none || definition(card).has_subtype(rule.required_subtype))
        && (rule.any_subtypes.empty() || std::any_of(rule.any_subtypes.begin(),rule.any_subtypes.end(),
            [&](Subtype subtype){return definition(card).has_subtype(subtype);}))
        && (!rule.minimum_life || fields[life+who] >= rule.minimum_life)
        && predicate(rule.condition,who,no_target,source);
}

// Only dependency-free grants are authored here. Predicates may read raw
// source counters/combat state but not derived stats or keywords.
Word PriorityPosition::static_keywords(Word card) const noexcept {
    if (!in_zone(card,Zone::battlefield) || !is_creature(card)) return 0;
    Word result=0;
    if (!abilities_suppressed(card)) {
        for (const auto& rule : definition(card).continuous)
            if (rule.granted_keywords && rule.recipient==StaticRecipient::self && static_recipient_matches(card,card,rule))
                result |= rule.granted_keywords;
    }
    const auto actor=controller_of(card);
    if (has_shared_modifiers) for (int b=0;b<layout.blocks;++b) {
        Mask sources=shared_modifiers[b] & mask(layout.zone(Zone::battlefield)+b);
        if (!has_cross_controller_modifiers) sources &= controller_mask(actor,b);
        for (;sources;sources&=sources-1) {
            const auto source=b*block_bits+std::countr_zero(sources);
            if (abilities_suppressed(source)) continue;
            for (const auto& rule : definition(source).continuous)
                if (rule.granted_keywords && rule.recipient!=StaticRecipient::self && static_recipient_matches(source,card,rule))
                    result |= rule.granted_keywords;
        }
    }
    return result;
}

/**
 * Combines static contributions. The caller can exclude characteristic-defining
 * abilities when evaluating a later layer.
 */
PriorityPosition::AuraStats PriorityPosition::continuous_stats(Word card, bool include_cda) const noexcept {
    AuraStats total;
    const auto own_rules = abilities_suppressed(card) ? std::span<const StaticRule>{} : definition(card).continuous;
    if (own_rules.empty() && !has_shared_modifiers) return total;
    const Word actor = controller_of(card);
    for (const auto& rule : own_rules) {
        if (rule.recipient != StaticRecipient::self || (rule.characteristic_defining && !include_cda)
                || (rule.minimum_life && fields[life + actor] < rule.minimum_life)
                || (rule.condition && (!in_zone(card,Zone::battlefield) || !predicate(rule.condition,actor,no_target,card)))) continue;
        const Word multiplier = rule.per_basic_land == Color::count ? 1 : land_count(actor, rule.per_basic_land);
        total.power += multiplier * rule.power_delta;
        total.toughness += multiplier * rule.toughness_delta;
    }
    if (has_shared_modifiers) {
        const Word current_keywords = keywords(card);
        for (int b = 0; b < layout.blocks; ++b) {
            Mask sources = shared_modifiers[b] & mask(layout.zone(Zone::battlefield) + b);
            if (!has_cross_controller_modifiers) sources &= controller_mask(actor,b);
            for (; sources; sources &= sources - 1) {
                const auto source = b * block_bits + std::countr_zero(sources);
                if (abilities_suppressed(source)) continue;
                for (const auto& rule : definition(source).continuous) {
                    if ((rule.power_delta || rule.toughness_delta) && static_recipient_matches(source,card,rule)
                            && (current_keywords & rule.required_keywords) == rule.required_keywords) {
                        total.power += rule.power_delta;
                        total.toughness += rule.toughness_delta;
                    }
                }
            }
        }
    }
    return total;
}

namespace {

using LayerGraph = std::array<Mask, layer_change_capacity>;

Word earliest_layer(const LayerGraph& edges, Mask pending) noexcept {
    LayerGraph reachable{};
    for (Mask rest = pending; rest; rest &= rest - 1) {
        const auto i = std::countr_zero(rest);
        reachable[i] = (edges[i] & pending) | bit(i);
    }
    // Compute which pending instructions can reach each other to detect dependency cycles.
    for (Mask pivots = pending; pivots; pivots &= pivots - 1) {
        const auto pivot = std::countr_zero(pivots);
        for (Mask rest = pending; rest; rest &= rest - 1) {
            const auto i = std::countr_zero(rest);
            if (reachable[i] & bit(pivot)) reachable[i] |= reachable[pivot];
        }
    }
    // Dependencies within the same remaining cycle yield to timestamp order.
    for (Mask rest = pending; rest; rest &= rest - 1) {
        const auto i = std::countr_zero(rest);
        Mask dependencies = edges[i] & pending;
        for (; dependencies; dependencies &= dependencies - 1) {
            if (!(reachable[std::countr_zero(dependencies)] & bit(i))) break;
        }
        if (!dependencies) return i;
    }
    assert(false);
    return std::countr_zero(pending);
}

bool selects_type(const BoundLayerChange& rule, Word card, Word controller, Word types) noexcept {
    return controller >= 0 && (rule.target ? rule.target == card + 1
        : (!rule.selector_controller || rule.selector_controller == controller + 1)
            && (types & rule.required_types) == rule.required_types && !(types & rule.excluded_types));
}

Word changed_types(Word current, const BoundLayerChange& rule) noexcept {
    return (current | rule.change.grant) & ~rule.change.remove;
}

}

/*!
 * @brief Order layer instructions by their explicit dependencies and timestamps.
 *
 * Moves dependency providers ahead of rules that read them. Input order breaks
 * ties or determines the order within a dependency cycle.
 */
void cards::detail::order_layer_changes(std::span<BoundLayerChange> rules) noexcept {
    if (rules.size() < 2 || std::none_of(rules.begin(), rules.end(), [](const BoundLayerChange& rule) {
            return rule.change.dependencies != 0;
        })) return;
    const auto category = [](CharacteristicLayer layer) {
        if (layer == CharacteristicLayer::multiply_pt) return CharacteristicLayer::add_pt;
        if (layer == CharacteristicLayer::suppress_abilities) return CharacteristicLayer::keyword;
        return layer;
    };
    LayerGraph edges{};
    for (std::size_t i = 0; i < rules.size(); ++i) {
        for (std::size_t j = 0; j < rules.size(); ++j) {
            if (rules[i].dependency_group == rules[j].dependency_group
                    && category(rules[i].change.layer) == category(rules[j].change.layer)
                    && (rules[i].change.dependencies & rules[j].change.tag)) {
                edges[i] |= bit(static_cast<Word>(j));
            }
        }
    }

    std::array<BoundLayerChange, layer_change_capacity> ordered;
    Mask pending = (Mask{1} << rules.size()) - 1;
    for (std::size_t output = 0; pending; ++output) {
        const auto next = earliest_layer(edges, pending);
        ordered[output] = rules[next];
        pending &= ~bit(next);
    }
    std::copy_n(ordered.begin(), rules.size(), rules.begin());
}

Word cards::detail::apply_type_changes(Word printed, std::span<BoundLayerChange> changes) noexcept {
    order_layer_changes(changes);
    for (const auto& binding : changes) printed = changed_types(printed, binding);
    return printed;
}

/*!
 * @brief Apply the type layer to a board projection.
 * Evaluate selectors against the type information produced by earlier instructions.
 *
 * Applies type changes to the complete working board. A dynamic selector reads the
 * types produced by preceding changes in the layer.
 */
void cards::detail::resolve_type_changes(std::span<Word> types, std::span<const Word> controllers,
                                       std::span<const BoundLayerChange> rules) noexcept {
    Mask pending = (Mask{1} << rules.size()) - 1;
    while (pending) {
        LayerGraph edges{};
        for (Mask a = pending; a; a &= a - 1) {
            const auto i = std::countr_zero(a);
            const auto& dependent = rules[i];
            for (Mask b = pending & ~bit(i); b; b &= b - 1) {
                const auto j = std::countr_zero(b);
                const auto& prerequisite = rules[j];
                if (dependent.dependency_group == prerequisite.dependency_group
                        && (dependent.change.dependencies & prerequisite.change.tag)) {
                    edges[i] |= bit(j);
                    continue;
                }
                if (dependent.target) continue;
                // Compare the actual affected set before and after the other type effect.
                for (Word card = 0; card < static_cast<Word>(types.size()); ++card) {
                    const Word current = types[card], who = controllers[card];
                    if (selects_type(prerequisite, card, who, current)
                            && selects_type(dependent, card, who, current)
                               != selects_type(dependent, card, who, changed_types(current, prerequisite))) {
                        edges[i] |= bit(j);
                        break;
                    }
                }
            }
        }
        const auto next = earliest_layer(edges, pending);
        const auto& rule = rules[next];
        for (Word card = 0; card < static_cast<Word>(types.size()); ++card) {
            if (selects_type(rule, card, controllers[card], types[card])) types[card] = changed_types(types[card], rule);
        }
        pending &= ~bit(next);
    }
}

void PriorityPosition::read_type_board(std::span<Word> types, std::span<Word> controllers) const noexcept {
    for (Word card = 0; card < static_cast<Word>(types.size()); ++card) {
        const bool battlefield = valid_card(card) && in_zone(card, Zone::battlefield);
        controllers[card] = battlefield ? controller_of(card) : no_target;
        types[card] = battlefield ? printed_permanent_types(definition(card)) : 0;
    }
}

std::size_t PriorityPosition::read_type_layers(std::span<BoundLayerChange> rows) const noexcept {
    std::size_t count = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto rule = layer_change(i);
        if (rule.change.layer == CharacteristicLayer::type) rows[count++] = rule;
    }
    return count;
}

/*!
 * @brief Evaluate an incoming permanent's types for a prospective entry event.
 */
Word PriorityPosition::projected_entry_types(Word card, Word controller, Word printed) const noexcept {
    if (!fields[dynamic_type_count]) return printed;
    std::array<Word, cards_capacity> types, controllers;
    std::array<BoundLayerChange, layer_change_capacity> rows;
    const auto size = std::max(card + 1, fields[card_count]);
    const auto view = std::span(types).first(size);
    const auto ownership = std::span(controllers).first(size);
    read_type_board(view, ownership);
    types[card] = printed;
    controllers[card] = controller;
    resolve_type_changes(view, ownership, std::span(rows).first(read_type_layers(rows)));
    return types[card];
}

/*!
 * @brief Rebuild the cached type projection when relevant runtime fields change.
 *
 * Rebuilds the derived type data from current battlefield rows and active type layers.
 */
void PriorityPosition::refresh_dynamic_types() const noexcept {
    if (dynamic_type_cached) return;
    std::array<Word, cards_capacity> controllers;
    std::array<BoundLayerChange, layer_change_capacity> rows;
    const auto view = std::span(dynamic_types).first(fields[card_count]);
    const auto ownership = std::span(controllers).first(view.size());
    read_type_board(view, ownership);
    resolve_type_changes(view, ownership, std::span(rows).first(read_type_layers(rows)));
    dynamic_type_cached = true;
}

Word PriorityPosition::layered_types(Word card, Word printed) const noexcept {
    if (fields[dynamic_type_count] && in_zone(card, Zone::battlefield)) {
        refresh_dynamic_types();
        return dynamic_types[card];
    }
    std::array<BoundLayerChange, layer_change_capacity> layers;
    std::size_t count = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto binding = layer_change(i);
        if (binding.change.layer == CharacteristicLayer::type && binding.target == card + 1) layers[count++] = binding;
    }
    return apply_type_changes(printed, std::span(layers).first(count));
}

PriorityPosition::Mask PriorityPosition::changed_type_mask(Word type, int group, Mask printed) const noexcept {
    if (fields[dynamic_type_count]) {
        refresh_dynamic_types();
        for (Mask slots = mask(layout.zone(Zone::battlefield) + group); slots; slots &= slots - 1) {
            const Word card = group * block_bits + std::countr_zero(slots);
            if (dynamic_types[card] & type) printed |= bit(card);
            else printed &= ~bit(card);
        }
        return printed;
    }
    Mask affected = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto binding = layer_change(i);
        const Word card = binding.target - 1;
        if (binding.change.layer == CharacteristicLayer::type && block(card) == group) affected |= bit(card);
    }
    for (; affected; affected &= affected - 1) {
        const Word card = group * block_bits + std::countr_zero(affected);
        if (permanent_types(card) & type) printed |= bit(card);
        else printed &= ~bit(card);
    }
    return printed;
}

Word PriorityPosition::power(Word card) const noexcept {
    if (fields[layer_change_count] && in_zone(card, Zone::battlefield)) return layered_stats(card).power;
    return definition(card).power + fields[layout.counters + card] + fields[layout.temporary + card]
        + continuous_stats(card).power + aura_stats(card).power;
}

Word PriorityPosition::toughness(Word card) const noexcept {
    if (fields[layer_change_count] && in_zone(card, Zone::battlefield)) return layered_stats(card).toughness;
    return definition(card).toughness + fields[layout.counters + card] + continuous_stats(card).toughness
        + temporary_toughness(card) + aura_stats(card).toughness;
}

BoundLayerChange PriorityPosition::layer_change(Word index) const noexcept {
    std::array<Word, layer_change_words> words;
    std::copy_n(fields.begin() + layer_changes + index * layer_change_words, words.size(), words.begin());
    return std::bit_cast<BoundLayerChange>(words);
}

void PriorityPosition::set_layer_change(Word index, const BoundLayerChange& layer) {
    const auto words = std::bit_cast<std::array<Word, layer_change_words>>(layer);
    for (std::size_t i = 0; i < words.size(); ++i) write(layer_changes + index * layer_change_words + i, words[i]);
}

Word PriorityPosition::layered_controller(Word card, Word base) const noexcept {
    std::array<BoundLayerChange, layer_change_capacity> selected;
    std::size_t count = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto layer = layer_change(i);
        if (layer.target == card + 1 && layer.change.layer == CharacteristicLayer::control) {
            selected[count++] = layer;
        }
    }
    order_layer_changes(std::span(selected).first(count));
    return count ? selected[count - 1].change.power : base;
}

/*!
 * @brief Bind command layer instructions to a permanent or a selector and apply their current consequences.
 *
 * Turns a static layer program into runtime rows bound to the relevant recipient or controller.
 * The rows retain the information needed to expire them at the proper boundary.
 */
void PriorityPosition::apply_layers(Word target, const Command& command, Word who) {
    const auto* selector = command.layers->selector;
    if (!selector && !in_zone(target, Zone::battlefield)) return;
    Word count = fields[layer_change_count];
    if (command.layers->changes.size() > static_cast<std::size_t>(layer_change_capacity - count)) {
        throw std::length_error("Native continuous-effect capacity exceeded");
    }
    const bool changes_control = std::any_of(command.layers->changes.begin(), command.layers->changes.end(),
        [](const LayerChange& layer) { return layer.layer == CharacteristicLayer::control; });
    const auto type_changes = std::count_if(command.layers->changes.begin(), command.layers->changes.end(),
        [](const LayerChange& layer) { return layer.layer == CharacteristicLayer::type; });
    const bool was_creature = !selector && type_changes && is_creature(target);
    Word base = selector ? who : controller_of(target);
    Word dependency_group = 0;
    if (std::any_of(command.layers->changes.begin(), command.layers->changes.end(),
                    [](const LayerChange& layer) { return layer.tag || layer.dependencies; })) {
        for (Word i = 0; i < count; ++i) dependency_group = std::max(dependency_group, layer_change(i).dependency_group);
        if (dependency_group == std::numeric_limits<Word>::max()) throw std::overflow_error("Layer dependency group overflow");
        ++dependency_group;
    }
    if (changes_control) {
        for (Word i = 0; i < count; ++i) {
            const auto binding = layer_change(i);
            if (binding.target == target + 1 && binding.base_controller) {
                base = binding.base_controller - 1;
                break;
            }
        }
    }
    for (auto layer : command.layers->changes) {
        const bool control = layer.layer == CharacteristicLayer::control;
        if (control) layer.power = layer.power ? 1 - who : who;
        const Word recipient_controller = !selector || selector->controller == Relation::any ? 0
            : (selector->controller == Relation::own ? who : 1 - who) + 1;
        set_layer_change(count++, {selector ? 0 : target + 1, selector ? 0 : fields[layout.revisions + target],
                                  command.layers->until_cleanup, layer, control ? base + 1 : 0, dependency_group,
                                  selector ? selector->required : 0, selector ? selector->excluded : 0,
                                  recipient_controller});
    }
    write(layer_change_count, count);
    if (type_changes) {
        dynamic_type_cached = false;
        write(type_layer_count, fields[type_layer_count] + static_cast<Word>(type_changes));
        if (selector) write(dynamic_type_count, fields[dynamic_type_count] + static_cast<Word>(type_changes));
    }
    if (changes_control) set_effective_controller(target, layered_controller(target, base));
    if (was_creature && !is_creature(target)) leave_creature_type(target);
}

/*!
 * @brief Expire changes that end at cleanup or when their bound object leaves.
 */
void PriorityPosition::retire_layer_changes(Word target, bool cleanup) {
    const Word count = fields[layer_change_count];
    Word next = 0;
    std::array<BoundLayerChange, layer_change_capacity> expired_controls;
    std::size_t expired = 0;
    Word type_changes = fields[type_layer_count];
    Word dynamic_changes = fields[dynamic_type_count];
    Masks previous_creatures{};
    // Snapshot type membership before compaction overwrites any of the old rows.
    if (cleanup && type_changes) {
        for (Word i = 0; i < count; ++i) {
            const auto effect = layer_change(i);
            if (effect.target && effect.until_cleanup && effect.change.layer == CharacteristicLayer::type
                    && is_creature(effect.target - 1)) {
                const Word card = effect.target - 1;
                previous_creatures[block(card)] |= bit(card);
            }
        }
    }
    for (Word i = 0; i < count; ++i) {
        const auto layer = layer_change(i);
        if (cleanup ? bool(layer.until_cleanup) : layer.target == target + 1) {
            if (cleanup && layer.base_controller) expired_controls[expired++] = layer;
            if (layer.change.layer == CharacteristicLayer::type) {
                --type_changes;
                if (!layer.target) --dynamic_changes;
            }
            continue;
        }
        if (next != i) set_layer_change(next, layer);
        ++next;
    }
    for (Word i = next; i < count; ++i) set_layer_change(i, {});
    write(layer_change_count, next);
    write(type_layer_count, type_changes);
    const bool dynamic_expired = fields[dynamic_type_count] != dynamic_changes;
    write(dynamic_type_count, dynamic_changes);
    dynamic_type_cached = false;
    for (std::size_t i = 0; i < expired; ++i) {
        const auto effect = expired_controls[i];
        set_effective_controller(effect.target - 1, layered_controller(effect.target - 1, effect.base_controller - 1));
    }
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask cards = previous_creatures[b]; cards; cards &= cards - 1) {
            const Word card = b * block_bits + std::countr_zero(cards);
            if (!is_creature(card)) leave_creature_type(card);
        }
    }
    if (cleanup && dynamic_expired) settle_type_membership();
}

/*!
 * @brief Reconcile battlefield membership after continuous type changes.
 */
void PriorityPosition::settle_type_membership() {
    for (int b = 0; b < layout.blocks; ++b) {
        Mask noncreatures = mask(layout.zone(Zone::battlefield) + b) & ~creatures_in_block(b);
        for (; noncreatures; noncreatures &= noncreatures - 1) {
            leave_creature_type(b * block_bits + std::countr_zero(noncreatures));
        }
    }
}

bool PriorityPosition::has_ability_suppression(Word card) const noexcept {
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto layer = layer_change(i);
        if (layer.target == card + 1 && layer.change.layer == CharacteristicLayer::suppress_abilities) return true;
    }
    return false;
}

Word PriorityPosition::layered_keywords(Word card, Word base) const noexcept {
    std::array<BoundLayerChange, layer_change_capacity> selected;
    std::size_t count = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto layer = layer_change(i);
        if (layer.target == card + 1 && (layer.change.layer == CharacteristicLayer::keyword
                || layer.change.layer == CharacteristicLayer::suppress_abilities)) selected[count++] = layer;
    }
    const auto rules = std::span(selected).first(count);
    order_layer_changes(rules);
    for (const auto& binding : rules) {
        const auto& rule = binding.change;
        if (rule.layer == CharacteristicLayer::suppress_abilities) base = 0;
        else base = (base | rule.grant) & ~rule.remove;
    }
    return base;
}

Word PriorityPosition::keyword_instances(Word card, Keyword keyword) const noexcept {
    // Layer grants of a triggered keyword are not idempotent. A remove or
    // suppress instruction clears every earlier instance; later grants add
    // fresh instances. Ordinary combat keywords still use the fast bitset.
    Word count = (definition(card).keywords & keyword) != 0;
    count += (temporary_keywords(card) & keyword) != 0;
    if (has_stat_auras) {
        for (int b = 0; b < layout.blocks; ++b) {
            Mask auras = aura_masks[b] & mask(layout.zone(Zone::battlefield) + b);
            for (; auras; auras &= auras - 1) {
                Word aura = b * block_bits + std::countr_zero(auras);
                if (fields[layout.attached + aura] == card + 1 && !abilities_suppressed(aura)
                        && (definition(aura).aura.modifier.granted_keywords & keyword)) ++count;
            }
        }
    }
    if (!fields[layer_change_count]) return count;
    std::array<BoundLayerChange, layer_change_capacity> selected;
    std::size_t n = 0;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto layer = layer_change(i);
        if (layer.target == card + 1 && (layer.change.layer == CharacteristicLayer::keyword
                || layer.change.layer == CharacteristicLayer::suppress_abilities)) selected[n++] = layer;
    }
    const auto changes = std::span(selected).first(n);
    order_layer_changes(changes);
    for (const auto& binding : changes) {
        const auto& change = binding.change;
        if (change.layer == CharacteristicLayer::suppress_abilities || (change.remove & keyword)) count = 0;
        if (change.layer == CharacteristicLayer::keyword && (change.grant & keyword)) ++count;
    }
    return count;
}

PriorityPosition::AuraStats PriorityPosition::layered_stats(Word card) const noexcept {
    Word attack = definition(card).power, health = definition(card).toughness;
    // Array order is timestamp order. Read every layer against the output of the previous layer.
    std::array<BoundLayerChange, layer_change_capacity> selected;
    std::size_t count = 0;
    bool sets_base = false;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        const auto layer = layer_change(i);
        if (layer.target != card + 1 || layer.change.layer == CharacteristicLayer::keyword
                || layer.change.layer == CharacteristicLayer::control
                || layer.change.layer == CharacteristicLayer::suppress_abilities
                || layer.change.layer == CharacteristicLayer::type) continue;
        selected[count++] = layer;
    }
    order_layer_changes(std::span(selected).first(count));
    for (std::size_t i = 0; i < count; ++i) {
        const auto& change = selected[i].change;
        if (change.layer == CharacteristicLayer::set_pt) {
            sets_base = true;
            attack = change.power;
            health = change.toughness;
        }
    }
    const auto continuous = continuous_stats(card, !sets_base);
    const auto aura = aura_stats(card);
    const auto counters = fields[layout.counters + card];
    attack += counters + fields[layout.temporary + card] + continuous.power + aura.power;
    health += counters + temporary_toughness(card) + continuous.toughness + aura.toughness;
    const auto multiply = [](Word value, Word factor) {
        return static_cast<Word>(std::clamp<std::int64_t>(static_cast<std::int64_t>(value) * factor, -stat_limit, stat_limit));
    };
    for (std::size_t i = 0; i < count; ++i) {
        const auto& change = selected[i].change;
        if (change.layer == CharacteristicLayer::add_pt) {
            attack += change.power;
            health += change.toughness;
        } else if (change.layer == CharacteristicLayer::multiply_pt) {
            attack = multiply(attack, change.power);
            health = multiply(health, change.toughness);
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (selected[i].change.layer == CharacteristicLayer::switch_pt) std::swap(attack, health);
    }
    return {attack, health};
}

PriorityPosition::AuraStats PriorityPosition::aura_stats(Word card) const noexcept {
    AuraStats total;
    if (!has_stat_auras) return total;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask auras = aura_masks[b] & mask(layout.zone(Zone::battlefield) + b);
        for (; auras; auras &= auras - 1) {
            const Word aura = b * block_bits + std::countr_zero(auras);
            if (fields[layout.attached + aura] != card + 1 || abilities_suppressed(aura)) continue;
            const auto& modifier = definition(aura).aura.modifier;
            total.power += modifier.amount;
            total.toughness += modifier.toughness_delta;
            total.keywords |= modifier.granted_keywords;
        }
    }
    return total;
}

void PriorityPosition::destroy_creature(Word card) {
    if (!(keywords(card) & indestructible)) one_creature_dies(card);
}

void PriorityPosition::check_creature_survival(Word card) {
    if (has_lethal_damage(card, false)) one_creature_dies(card, true);
}

void PriorityPosition::one_creature_dies(Word victim, bool lethal, bool deathtouch) {
    Masks victims{};
    victims[block(victim)] = bit(victim);
    if (lethal && fields[zone_replacement_count]) {
        Masks deathtouch_victims{};
        if (deathtouch) deathtouch_victims = victims;
        settle_lethal_moves(victims, deathtouch_victims);
    } else {
        creatures_die(victims);
    }
}

/*!
 * @brief Process lethal creatures as a group, including zone replacements.
 */
void PriorityPosition::settle_lethal_moves(Masks victims, const Masks& deathtouch_victims) {
    if (!fields[zone_replacement_count]) {
        creatures_die(victims);
        return;
    }
    // A replacement that leaves a lethal creature in play cannot finish the SBA.
    for (int attempt = 0; attempt < 128; ++attempt) {
        move_batch(victims, Zone::battlefield, Zone::graveyard);
        bool pending = false;
        for (int b = 0; b < layout.blocks; ++b) {
            victims[b] &= mask(layout.zone(Zone::battlefield) + b);
            for (Mask remaining = victims[b]; remaining; remaining &= remaining - 1) {
                const Word card = b * block_bits + std::countr_zero(remaining);
                if (!has_lethal_damage(card, deathtouch_victims[b] & bit(card))) victims[b] &= ~bit(card);
            }
            pending |= victims[b] != 0;
        }
        if (!pending) return;
    }
    throw std::logic_error("Native lethal checks did not settle");
}

void PriorityPosition::creatures_die(const Masks& victims) {
    if (fields[zone_replacement_count]) {
        move_batch(victims, Zone::battlefield, Zone::graveyard);
        return;
    }
    if (has_death_triggers || tracks_turn_history) capture_deaths(victims);
    if (layout.semantic_source_storage || executing_source_facts) {
        for (int b=0;b<layout.blocks;++b)
            for (Mask ids=victims[b];ids;ids&=ids-1)
                refresh_semantic_source(b*block_bits+std::countr_zero(ids));
    }
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask ids = victims[b]; ids; ids &= ids - 1) {
            const Word victim = b * block_bits + std::countr_zero(ids);
            write_zone_move(victim, Zone::battlefield, Zone::graveyard);
        }
    }
    if (!has_auras) return;
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask ids = victims[b]; ids; ids &= ids - 1) detach_auras(b * block_bits + std::countr_zero(ids));
    }
}

void PriorityPosition::move_batch(const Masks& selected, Zone source, Zone destination) {
    std::array<ZoneMove, cards_capacity> moves;
    std::size_t size = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask remaining = selected[b]; remaining; remaining &= remaining - 1) {
            const Word card = b * block_bits + std::countr_zero(remaining);
            moves[size++] = {card, source, destination};
        }
    }
    apply_zone_batch({moves.data(), size});
}

/*!
 * @brief Prepare replacements, capture relevant deaths, then commit a simultaneous group of moves.
 * Emit move notifications after all moves in the group have been committed.
 *
 * Collects ordering choices for competing replacements and rewrites the moves.
 * Then captures deaths, commits each move and sends notifications in separate passes.
 */
void PriorityPosition::apply_zone_batch(std::span<ZoneMove> moves) {
    if (moves.empty()) return;
    const auto source = moves.front().source;
    const auto destination = moves.front().destination;
    assert(moves.size() <= cards_capacity && std::all_of(moves.begin(), moves.end(), [&](const ZoneMove& move) {
        return move.source == source && move.destination == destination && source != destination;
    }));

    // Capture each affected player's ordering before applying any replacements.
    std::array<std::uint16_t, cards_capacity> order, by_card;
    std::size_t size = 0;
    if (fields[zone_replacement_count] && replaceable_zone(destination)) {
        for (Word offset = 0; offset < 2; ++offset) {
            const Word actor = fields[active] ^ offset;
            Masks options{};
            std::size_t count = 0;
            for (std::uint16_t i = 0; i < moves.size(); ++i) {
                const auto& move = moves[i];
                const Word affected = destination == Zone::battlefield && move.entry.controller != no_target
                    ? move.entry.controller : controller_of(move.card);
                if (affected != actor) continue;
                by_card[move.card] = i;
                options[block(move.card)] |= bit(move.card);
                order[size + count++] = i;
            }
            if (count > 1 && competing_zone_uses(actor, source, destination)) {
                for (; count > 1; --count) {
                    const Word card = resolve_replacement_choice(Decision::replacement_order, actor, no_target,
                                                                 destination, options);
                    order[size++] = by_card[card];
                    options[block(card)] &= ~bit(card);
                }
                for (int b = 0; b < layout.blocks; ++b) {
                    if (options[b]) {
                        order[size++] = by_card[b * block_bits + std::countr_zero(options[b])];
                        break;
                    }
                }
            } else {
                size += count;
            }
        }
        for (std::size_t i = 0; i < size; ++i) moves[order[i]] = prepare_zone_move(moves[order[i]]);
    } else {
        size = moves.size();
        for (std::size_t i = 0; i < size; ++i) {
            order[i] = static_cast<std::uint16_t>(i);
            if (destination == Zone::battlefield) {
                const auto kind = moves[i].entry.copied_kind ? moves[i].entry.copied_kind : physical_definition_id(moves[i].card);
                if (cards::definition(kind).has_intrinsic_entry()) moves[i] = prepare_zone_move(moves[i]);
            }
        }
    }

    if (source == Zone::battlefield && (has_death_triggers || tracks_turn_history)) {
        Masks deaths{};
        for (const auto& move : moves) {
            if (move.destination == Zone::graveyard && is_creature(move.card)) {
                deaths[block(move.card)] |= bit(move.card);
            }
        }
        capture_deaths(deaths);
    }
    for (const auto& move : moves) if (move.source!=move.destination) refresh_semantic_source(move.card);
    // Commit the entire batch before notifying arrivals, so their triggers can see the new board.
    for (std::size_t i = 0; i < size; ++i) commit_zone_move(moves[order[i]]);
    for (std::size_t i = 0; i < size; ++i) notify_zone_move(moves[order[i]]);
}

void PriorityPosition::mill_cards(Word who, Word count) {
    std::array<ZoneMove, cards_capacity> moves;
    Word size = 0;
    Word card = fields[library_top + who];
    for (; card != no_target && size < count; card = fields[layout.library_next + card] - 1) {
        moves[size++] = {card, Zone::library, Zone::graveyard};
    }
    apply_zone_batch({moves.data(), static_cast<std::size_t>(size)});
}

void PriorityPosition::return_lands(Word who) {
    std::array<ZoneMove, cards_capacity> moves;
    Word size = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask lands = 0;
        for (const auto& color : land_masks) lands |= color[b];
        lands &= owners[who][b] & mask(layout.zone(Zone::graveyard) + b);
        for (; lands; lands &= lands - 1) {
            moves[size++] = {b * block_bits + std::countr_zero(lands), Zone::graveyard,
                             Zone::battlefield, {.tapped = 1}};
        }
    }
    apply_zone_batch({moves.data(), static_cast<std::size_t>(size)});
}

/*!
 * @brief Queue eligible dies triggers while departing objects still have their battlefield characteristics.
 *
 * Uses the pre-move battlefield to identify observers, including creatures dying in
 * the same batch and abilities granted by attachments.
 */
void PriorityPosition::capture_deaths(const Masks& deaths) {
    if (tracks_turn_history) {
        Word count = 0;
        for (int b = 0; b < layout.blocks; ++b) count += std::popcount(deaths[b]);
        if (count) add_history(history_creatures_died, count);
    }
    if (!has_death_triggers) return;
    std::array<Masks, granted_triggers.size()> granted_hosts{};
    if (has_aura_grants) {
        for (int b = 0; b < layout.blocks; ++b) {
            Mask auras = aura_grant_masks[b] & mask(layout.zone(Zone::battlefield) + b);
            for (; auras; auras &= auras - 1) {
                const Word aura = b * block_bits + std::countr_zero(auras);
                if (abilities_suppressed(aura)) continue;
                const Word host = fields[layout.attached + aura] - 1;
                const auto grant = static_cast<std::size_t>(definition(aura).aura.grant) - 1;
                granted_hosts[grant][block(host)] |= bit(host);
            }
        }
    }
    // Every ability sees the same battlefield before any of this batch leaves.
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask ids = deaths[b]; ids; ids &= ids - 1) {
            const Word victim = b * block_bits + std::countr_zero(ids);
            const Word event_power = power(victim), event_keywords = keywords(victim);
            capture_triggers(victim, Event::self_dies,no_target,0,event_power,event_keywords,no_target,false,victim);
            const Word victim_controller = controller_of(victim);
            const Word opponent = 1 - victim_controller;
            for (int watchers = 0; watchers < layout.blocks; ++watchers) {
                if (layout.damage_sources) {
                    Mask sources = damage_observers[watchers] & mask(layout.zone(Zone::battlefield) + watchers);
                    for (; sources; sources &= sources - 1) {
                        const Word source = watchers * block_bits + std::countr_zero(sources);
                        const auto history = layout.damage_history + (damage_rows[source] - 1) * layout.blocks;
                        if (has_bit(history, victim)) capture_triggers(source, Event::damaged_creature_dies,no_target,0,event_power,event_keywords,no_target,false,victim);
                    }
                }
                Mask sources = death_observers[watchers] & controller_mask(opponent, watchers)
                    & mask(layout.zone(Zone::battlefield) + watchers);
                for (; sources; sources &= sources - 1) {
                    capture_triggers(watchers * block_bits + std::countr_zero(sources), Event::opposing_creature_dies,
                                     no_target,0,event_power,event_keywords,no_target,false,victim);
                }
                Mask other_sources = other_death_observers[watchers] & mask(layout.zone(Zone::battlefield) + watchers);
                if (watchers == b) other_sources &= ~bit(victim);
                for (; other_sources; other_sources &= other_sources - 1) {
                    const Word source = watchers * block_bits + std::countr_zero(other_sources);
                    if (controller_of(source) == victim_controller)
                        capture_triggers(source, Event::other_own_creature_dies,no_target,0,event_power,event_keywords,no_target,false,victim);
                    capture_triggers(source, Event::other_creature_dies,no_target,0,event_power,event_keywords,no_target,false,victim);
                }
                if (!has_aura_grants) continue;
                for (std::size_t grant = 0; grant < granted_hosts.size(); ++grant) {
                    if (granted_triggers[grant].event != Event::opposing_creature_dies) continue;
                    Mask hosts = granted_hosts[grant][watchers] & controller_mask(opponent, watchers);
                    for (; hosts; hosts &= hosts - 1) {
                        const Word host = watchers * block_bits + std::countr_zero(hosts);
                        if (abilities_suppressed(host)) continue;
                        const auto ability = encode_granted_ability(static_cast<GrantedTrigger>(grant + 1), opponent);
                        queue_trigger({host, ability, no_target, fields[layout.revisions + host], 0});
                    }
                }
            }
        }
    }
}

bool PriorityPosition::can_enter_battlefield(Word card, Word attached_to) const noexcept {
    const auto kind = definition(card).effect;
    if (kind == Effect::aura) {
        return valid_card(attached_to) && attached_to != card && in_zone(attached_to, Zone::battlefield)
            && is_creature(attached_to);
    }
    return kind == Effect::none || kind == Effect::creature || kind == Effect::permanent;
}

bool PriorityPosition::valid_aura_host(Word aura, Word host) const noexcept {
    return valid_card(host) && host != aura && in_zone(host, Zone::battlefield) && is_creature(host) && !is_creature(aura);
}

bool PriorityPosition::collect_illegal_auras(Masks& victims) const noexcept {
    bool found = false;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask auras = aura_masks[b] & mask(layout.zone(Zone::battlefield) + b);
        for (; auras; auras &= auras - 1) {
            const Word card = b * block_bits + std::countr_zero(auras);
            if (!valid_aura_host(card, fields[layout.attached + card] - 1)) {
                victims[b] |= bit(card);
                found = true;
            }
        }
    }
    return found;
}

void PriorityPosition::detach_auras(Word card) {
    if (!has_auras) return;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask auras = aura_masks[b] & mask(layout.zone(Zone::battlefield) + b);
        for (; auras; auras &= auras - 1) {
            const Word aura = b * block_bits + std::countr_zero(auras);
            if (fields[layout.attached + aura] != card + 1) continue;
            for (int attempt = 0; in_zone(aura, Zone::battlefield); ++attempt) {
                if (attempt == 128) throw std::logic_error("Native aura cleanup did not settle");
                move_card(aura, Zone::battlefield, Zone::graveyard);
            }
        }
    }
}

/*!
 * @brief Apply one move through replacement, death capture, commit and notification.
 */
void PriorityPosition::apply_zone_operation(ZoneMove operation, bool replace) {
    if (replace && ((fields[zone_replacement_count] && replaceable_zone(operation.destination))
            || (operation.destination == Zone::battlefield && (definition(operation.card).has_intrinsic_entry() || operation.entry.copied_kind
                || (definition(operation.card).effect == Effect::aura
                    && !can_enter_battlefield(operation.card, operation.attached_to)))))) {
        operation = prepare_zone_move(operation);
    }
    // Record deaths from the final destination while the departing object is still visible.
    if ((has_death_triggers || tracks_turn_history) && operation.source == Zone::battlefield && operation.destination == Zone::graveyard
            && is_creature(operation.card)) {
        Masks deaths{};
        deaths[block(operation.card)] = bit(operation.card);
        capture_deaths(deaths);
    }
    if (operation.source!=operation.destination) refresh_semantic_source(operation.card);
    commit_zone_move(operation);
    notify_zone_move(operation);
}

/*!
 * @brief Update the runtime zone, library links and battlefield entry fields for a prepared move.
 *
 * Updates membership and zone-specific state, including revision and entry characteristics.
 * Notifications are handled by the caller so simultaneous moves can finish together.
 */
void PriorityPosition::commit_zone_move(const ZoneMove& operation) {
    const auto card = operation.card;
    const auto source = operation.source;
    const auto destination = operation.destination;
    if (source == destination) return;
    if (source == Zone::library) {
        const Word owner = owner_of(card);
        const auto head = library_top + owner;
        const auto tail = layout.library_tail + owner;
        const Word next = fields[layout.library_next + card] - 1;
        Word previous = no_target;
        for (Word slot = fields[head]; slot != card; slot = fields[layout.library_next + slot] - 1) {
            assert(slot != no_target);
            previous = slot;
        }
        if (previous == no_target) write(head, next);
        else write(layout.library_next + previous, next + 1);
        if (fields[tail] == card + 1) write(tail, previous + 1);
        write(layout.library_next + card, 0);
    }

    write_zone_move(card, source, destination);
    if (destination == Zone::library && card < layout.roster) {
        const Word owner = owner_of(card);
        const auto head = library_top + owner;
        if (fields[head] == no_target) write(layout.library_tail + owner, card + 1);
        write(layout.library_next + card, fields[head] + 1);
        write(head, card);
    }
    if (destination == Zone::battlefield) {
        const auto& entry = operation.entry;
        if (entry.copied_kind) set_copied_kind(card, entry.copied_kind);
        assert(can_enter_battlefield(card, operation.attached_to));
        if (definition(card).effect == Effect::aura && valid_aura_host(card, operation.attached_to)) {
            write(layout.attached + card, operation.attached_to + 1);
        }
        if (entry.controller != no_target) change_control(card, entry.controller);
        if (entry.tapped) set_bit(layout.tapped, card);
        if (entry.plus_counters) write(layout.counters + card, entry.plus_counters);
    }
}

/*!
 * @brief Process departure and entry bookkeeping for a committed zone move.
 */
void PriorityPosition::notify_zone_move(const ZoneMove& operation) {
    if (operation.source == operation.destination) return;
    if (operation.source == Zone::battlefield) detach_auras(operation.card);
    if (operation.source == Zone::graveyard && has_graveyard_leave_observers)
        capture_player_event(owner_of(operation.card), Event::graveyard_leaves, graveyard_leave_sources);
    if (operation.destination == Zone::battlefield) arrive_on_battlefield(operation.card);
}

void PriorityPosition::arrive_on_battlefield(Word card) {
    if (!has_triggers) return;
    if (is_creature(card)) capture_creature_entered(card);
    else capture_triggers(card, Event::self_enters);
    if (has_counter_observers && fields[layout.counters + card] > 0) capture_triggers(card, Event::self_counters_added);
    if (has_land_enter_observers && (permanent_types(card) & land_type))
        capture_object_event(card, controller_of(card), Event::land_enters, land_enter_sources);
}

/*!
 * @brief Check whether the position is at an open priority boundary for a direct rule operation.
 */
bool PriorityPosition::open_rule_boundary() const noexcept {
    return !fields[closed] && fields[phase] != code(Phase::pregame) && fields[phase] != code(Phase::isolated)
        && !fields[replacement_decision] && fields[decision] == code(Decision::priority)
        && !fields[passes] && fields[priority] == fields[active];
}

ZoneReplacement PriorityPosition::zone_replacement(Word index) const noexcept {
    const auto row = zone_replacement_rules + index * zone_replacement_words;
    std::array<Word, zone_replacement_words> words;
    std::copy_n(fields.begin() + row, words.size(), words.begin());
    return std::bit_cast<ZoneReplacement>(words);
}

/*!
 * @brief Rewrite a pending zone move before modifying the object or its zones.
 */
PriorityPosition::ZoneMove PriorityPosition::prepare_zone_move(ZoneMove move) {
    const Word actor = move.destination == Zone::battlefield && move.entry.controller != no_target
        ? move.entry.controller : controller_of(move.card);
    const auto resolved = rewrite_event({PlayerEvent::none, actor, move.card, move.destination,
                                         0, no_target, {}, move.source, move.entry, move.attached_to});
    move.destination = resolved.destination;
    move.entry = resolved.entry;
    move.attached_to = resolved.attached_to;
    return move;
}

/*!
 * @brief Validate and install a zone replacement and its optional event program.
 */
bool PriorityPosition::install_zone_replacement(ZoneReplacement rule, std::span<const EventInstruction> code) {
    if (!open_rule_boundary() || rule.program != EventProgram{} || (!code.empty() && !layout.stores_event_programs())
            || !valid_event_program(code, PlayerEvent::none, rule.requested == Zone::battlefield)
            || !valid_zone_replacement(rule) || !rule.uses || !can_bind_provider(rule.provider)) return false;
    if (!layout.stores_copies() && std::any_of(code.begin(), code.end(), [](EventInstruction step) {
            return step.op == EventOp::copy_into;
        })) return false;
    if (rule.transform == ZoneMoveTransform::copy_entry
            && (!layout.stores_copies() || (rule.amount && !valid_card(rule.amount - 1)))) return false;
    const Word count = fields[zone_replacement_count];
    if (count == zone_replacement_capacity) {
        Word expired = 0;
        for (Word i = 0; i < count; ++i) expired += !zone_replacement(i).uses;
        if (!expired) return false;
    }

    Word next = 0;
    for (Word i = 0; i < count; ++i) {
        const auto active_rule = zone_replacement(i);
        if (active_rule.uses) set_zone_replacement(next++, active_rule);
    }
    set_zone_replacement(next++, rule);
    for (Word i = next; i < count; ++i) set_zone_replacement(i, {});
    write(zone_replacement_count, next);
    if (!code.empty()) {
        rule.program = store_event_program(code);
        set_zone_replacement(next - 1, rule);
    }
    return true;
}

void PriorityPosition::set_zone_replacement(Word index, const ZoneReplacement& rule) {
    const auto row = zone_replacement_rules + index * zone_replacement_words;
    const auto words = std::bit_cast<std::array<Word, zone_replacement_words>>(rule);
    for (std::size_t field = 0; field < words.size(); ++field) write(row + field, words[field]);
}

bool PriorityPosition::apply_zone_move(Word card, Zone destination, BattlefieldEntry entry) {
    if (!open_rule_boundary()) return false;
    if (has_rule_choices() || (destination == Zone::battlefield && entry.attached_to == no_target
            && (entry.copied_kind || (valid_card(card) && definition_id(card) && definition(card).effect == Effect::aura)))) {
        return apply_with_replacements(ReplacementOrigin::move, {0, card, code(destination)}, entry);
    }
    return apply_zone_move_body(card, destination, entry);
}

bool PriorityPosition::apply_zone_move_body(Word card, Zone destination, BattlefieldEntry entry) {
    if (!open_rule_boundary() || !valid_card(card) || !definition_id(card) || destination == Zone::stack
            || code(destination) < code(Zone::library) || code(destination) > code(Zone::exile)) return false;
    const auto source = zone_of(card);
    if (source == Zone::stack || source == Zone::absent) return false;
    if (source == destination) return true;
    if (destination == Zone::battlefield && !can_enter_battlefield(card, entry.attached_to)
            && definition(card).effect != Effect::aura && !entry.copied_kind) return false;
    if (entry.attached_to != no_target && (destination != Zone::battlefield || !valid_card(entry.attached_to)
            || !in_zone(entry.attached_to, Zone::battlefield) || entry.attached_to == card)) return false;
    if (entry.controller != no_target && !player(entry.controller)) return false;
    if (entry.copied_kind && (!layout.stores_copies() || destination != Zone::battlefield
            || !copyable_permanent(entry.copied_kind))) return false;
    if (entry.tapped < 0 || entry.tapped > 1 || entry.plus_counters < 0 || entry.plus_counters > stat_limit) return false;

    move_card(card, source, destination, entry, entry.attached_to);
    // A suspended trigger-order/target decision resumes the active player's priority.
    write(passes, 3);
    finish_resolution();
    return true;
}

bool PriorityPosition::apply_control_change(Word card, Word controller) {
    if (!open_rule_boundary()) return false;
    if (has_rule_choices()) {
        return apply_with_replacements(ReplacementOrigin::control, {0, card, controller}, {});
    }
    return apply_control_change_body(card, controller);
}

bool PriorityPosition::apply_control_change_body(Word card, Word controller) {
    if (!open_rule_boundary() || !player(controller) || !valid_card(card) || !in_zone(card, Zone::battlefield)) return false;
    const Word previous = controller_of(card);
    change_control(card, controller);
    if (controller_of(card) == previous) return true;
    write(passes, 3);
    finish_resolution();
    return true;
}

/*!
 * @brief Change base control and re-evaluate the permanent's effective controller.
 */
void PriorityPosition::change_control(Word card, Word controller) {
    bool layered = false;
    for (Word i = 0; i < fields[layer_change_count]; ++i) {
        auto binding = layer_change(i);
        if (binding.target == card + 1 && binding.base_controller) {
            binding.base_controller = controller + 1;
            set_layer_change(i, binding);
            layered = true;
        }
    }
    if (!layered) set_effective_controller(card, controller);
}

void PriorityPosition::set_effective_controller(Word card, Word controller) {
    if (controller_of(card) == controller) return;
    dynamic_type_cached = false;
    if (owner_of(card) == controller) clear_bit(layout.controlled_by_other, card);
    else set_bit(layout.controlled_by_other, card);
    write(layout.controlled + card, fields[turn]);
    remove_from_combat(card);
}

void PriorityPosition::leave_creature_type(Word card) {
    remove_from_combat(card);
    detach_auras(card);
}

void PriorityPosition::remove_from_combat(Word card) {
    clear_bit(layout.attackers, card);
    clear_bit(layout.blocked, card);
    clear_bit(layout.blockers, card);
    clear_bit(layout.early_damage, card);
    if (layout.attack_group_storage) clear_bit(layout.declared_attackers, card);
    write(layout.blocking + card, 0);
    write(layout.assignment + card, 0);
}

bool PriorityPosition::apply_creature_damage(Word card, Word amount, bool deathtouch) {
    const Word damage = fields[layout.damage + card] + amount;
    write(layout.damage + card, damage);
    return has_lethal_damage(card, deathtouch);
}

bool PriorityPosition::has_lethal_damage(Word card, bool deathtouch) const noexcept {
    const auto limit = toughness(card);
    return limit <= 0 || ((deathtouch || fields[layout.damage + card] >= limit) && !(keywords(card) & indestructible));
}

void PriorityPosition::mark_damage(Word card, Word amount, bool deathtouch) {
    if (apply_creature_damage(card, amount, deathtouch)) one_creature_dies(card, true, deathtouch);
}

/*!
 * @brief Record the source and creature involved in damage for later rule checks.
 */
void PriorityPosition::record_damage(Word source, Word target, Word amount) {
    if (!amount || !damage_rows[source]) return;
    const auto history = layout.damage_history + (damage_rows[source] - 1) * layout.blocks;
    set_bit(history, target);
}

void PriorityPosition::forget_damage(Word card) {
    for (Word row = 1; row <= layout.damage_sources; ++row) {
        const auto history = layout.damage_history + (row - 1) * layout.blocks;
        if (row == damage_rows[card]) {
            for (int b = 0; b < layout.blocks; ++b) write(history + b, 0);
        } else {
            clear_bit(history, card);
        }
    }
}

/*!
 * @brief Repeat state-based checks for illegal attachments and lethal creatures until the board stabilizes.
 *
 * Rechecks battlefield characteristics and state-based results until dependent changes settle.
 */
void PriorityPosition::settle_continuous(bool force) {
    const bool check_auras = layout.stores_copies() && has_auras;
    if (!force && !has_continuous && !fields[layer_change_count] && !check_auras && !has_legendary) return;
    for (int attempt = 0; attempt < 128; ++attempt) {
        if (fields[dynamic_type_count]) settle_type_membership();
        Masks victims{};
        for (int b = 0; b < layout.blocks; ++b) {
            const Mask check = has_shared_toughness || fields[layer_change_count]
                ? creatures_in_block(b) : continuous_masks[b] & creatures_in_block(b);
            Mask candidates = check & mask(layout.zone(Zone::battlefield) + b);
            for (; candidates; candidates &= candidates - 1) {
                const Word card = b * block_bits + std::countr_zero(candidates);
                if (has_lethal_damage(card, false)) victims[b] |= bit(card);
            }
        }
        // The legend rule is a state-based action, not destruction or sacrifice.
        // Collect every choice in APNAP order before moving any of the victims.
        if (has_legendary) {
            for (Word offset = 0; offset < 2; ++offset) {
                const Word who = fields[active] ^ offset;
                Masks remaining{};
                for (int b = 0; b < layout.blocks; ++b) {
                    for (Mask slots = controller_mask(who, b) & mask(layout.zone(Zone::battlefield) + b);
                         slots; slots &= slots - 1) {
                        const Word card = b * block_bits + std::countr_zero(slots);
                        if (definition(card).legendary) remaining[b] |= bit(card);
                    }
                }
                for (int b = 0; b < layout.blocks; ++b) {
                    while (remaining[b]) {
                        const Word first = b * block_bits + std::countr_zero(remaining[b]);
                        const auto kind = definition_id(first);
                        Masks group{};
                        int count = 0;
                        for (int j = b; j < layout.blocks; ++j) {
                            for (Mask slots = remaining[j]; slots; slots &= slots - 1) {
                                const Word card = j * block_bits + std::countr_zero(slots);
                                if (definition_id(card) == kind) {
                                    group[j] |= bit(card);
                                    remaining[j] &= ~bit(card);
                                    ++count;
                                }
                            }
                        }
                        if (count < 2) continue;
                        const Word keep = resolve_replacement_choice(Decision::legend_keep, who, no_target,
                                                                     Zone::graveyard, group);
                        group[block(keep)] &= ~bit(keep);
                        for (int j = b; j < layout.blocks; ++j) victims[j] |= group[j];
                    }
                }
            }
        }
        const bool illegal_auras = check_auras && collect_illegal_auras(victims);
        if (std::none_of(victims.begin(), victims.end(), [](Mask group) { return group != 0; })) return;
        if (illegal_auras || has_legendary) move_batch(victims, Zone::battlefield, Zone::graveyard);
        else creatures_die(victims);
    }
    throw std::logic_error("Native continuous checks did not settle");
}

TriggerFacts PriorityPosition::source_facts(Word card) const noexcept {
    const bool creature = is_creature(card);
    return {definition_id(card), creature ? power(card) : 0, creature ? toughness(card) : 0,
            keywords(card), fields[layout.counters + card], fields[layout.damage + card], has_bit(layout.tapped, card), permanent_types(card)};
}

TriggerFacts PriorityPosition::semantic_source_facts(Word card) const noexcept {
    auto facts=source_facts(card);
    facts.controller=controller_of(card)+1;
    return facts;
}

void PriorityPosition::refresh_semantic_source(Word card) {
    const auto revision=fields[layout.revisions+card];
    if (executing_source_facts && executing_source==card && executing_revision==revision)
        *executing_source_facts=semantic_source_facts(card);
    if (fields[semantic_frame] && fields[resolving_card]-1==card) {
        auto frame=semantic_state();
        if (frame.source_revision==revision && frame.source_facts.controller) {
            frame.source_facts=semantic_source_facts(card);
            write_semantic(frame);
        }
    }
    if (!layout.semantic_source_storage || !layout.stores_trigger_facts()) return;
    for (Word i=0;i<fields[stack_size];++i) {
        if (is_spell(i) || stack_card(i)!=card || fields[layout.stack_sources+i]!=revision) continue;
        if (read_trigger_facts(layout.stack_facts,i).controller)
            write_trigger_facts(layout.stack_facts,i,semantic_source_facts(card));
    }
    for (Word i=0;i<fields[pending_size];++i) {
        const auto row=pending_trigger(i);
        if (row.card==card && row.source_revision==revision && row.source_facts.controller)
            write_trigger_facts(layout.pending_facts,i,semantic_source_facts(card));
    }
}

TriggerFacts PriorityPosition::read_trigger_facts(std::size_t base, Word index) const noexcept {
    std::array<Word, trigger_fact_words> words;
    std::copy_n(fields.begin() + base + index * trigger_fact_words, words.size(), words.begin());
    return std::bit_cast<TriggerFacts>(words);
}

void PriorityPosition::write_trigger_facts(std::size_t base, Word index, TriggerFacts facts) {
    const auto words = std::bit_cast<std::array<Word, trigger_fact_words>>(facts);
    for (std::size_t i = 0; i < words.size(); ++i) write(base + index * trigger_fact_words + i, words[i]);
}

Command PriorityPosition::sourced_command(Word source, Word revision, Command command, TriggerFacts facts) const noexcept {
    if (command.source_amount == SourceCharacteristic::none) return command;
    if (in_zone(source, Zone::battlefield) && fields[layout.revisions + source] == revision) facts = source_facts(source);
    switch (command.source_amount) {
    case SourceCharacteristic::power: command.amount = facts.power; break;
    case SourceCharacteristic::toughness: command.amount = facts.toughness; break;
    case SourceCharacteristic::counters: command.amount = facts.counters; break;
    default: break;
    }
    command.amount = std::max(0, command.amount);
    return command;
}

TriggerRow PriorityPosition::pending_trigger(Word index) const noexcept {
    const Word packed = fields[layout.pending + index];
    const Word event = fields[layout.pending_events + index];
    return {packed & slot_mask, stack_ability(packed), event_subject(event),
            fields[layout.pending_revisions + index], event_revision(event), controller_override(packed),
            layout.stores_trigger_facts() ? read_trigger_facts(layout.pending_facts, index) : TriggerFacts{},
            (packed & pending_deferred_bit) != 0};
}

void PriorityPosition::remember_suspended_definition(TriggerFacts facts) {
    if (layout.stores_copies() && facts.kind
            && (fields[decision] == code(Decision::scry) || fields[decision] == code(Decision::surveil) || fields[decision] == code(Decision::choose_move) || fields[decision] == code(Decision::library_search))) {
        write_trigger_facts(resolving_facts, 0, facts);
    }
}

/*!
 * @brief Append a captured trigger to the pending queue for later stack placement.
 */
void PriorityPosition::queue_trigger(TriggerRow trigger) {
    const Word size = fields[pending_size];
    if (size >= layout.stack_slots) throw std::length_error("Native pending trigger capacity exceeded");
    Word index = size;
    while (index && trigger < pending_trigger(index - 1)) {
        write(layout.pending + index, fields[layout.pending + index - 1]);
        write(layout.pending_revisions + index, fields[layout.pending_revisions + index - 1]);
        write(layout.pending_events + index, fields[layout.pending_events + index - 1]);
        if (layout.stores_trigger_facts()) write_trigger_facts(layout.pending_facts, index, read_trigger_facts(layout.pending_facts, index - 1));
        --index;
    }
    write(layout.pending + index, trigger.card | (trigger.ability << ability_shift)
        | (trigger.controller_override << controller_shift) | (trigger.deferred ? pending_deferred_bit : 0));
    write(layout.pending_revisions + index, trigger.source_revision);
    write(layout.pending_events + index, pack_event(trigger.event_subject, trigger.event_revision));
    if (layout.stores_trigger_facts()) write_trigger_facts(layout.pending_facts, index, trigger.source_facts);
    write(pending_size, size + 1);
}

/*!
 * @brief Match a source's trigger definitions to the event and capture the data needed for resolution.
 *
 * Takes facts about the source while the event is visible to the ability and queues
 * matching triggers. Source revision distinguishes a returned card from its previous incarnation.
 */
void PriorityPosition::capture_triggers(Word source, Event event, Word subject, Word subject_revision,
                                        Word event_power, Word event_keywords, Word event_actor, bool deferred, Word observed_card) {
    if (abilities_suppressed(source)) return;
    const auto triggers = definition(source).triggers;
    const Word who = controller_of(source);
    for (Word ability = 0; ability < static_cast<Word>(triggers.size()); ++ability) {
        const auto& rule = triggers[ability];
        if (rule.event != event || (rule.filter.occurrence && (event==Event::card_drawn || event==Event::spell_cast) && event_power!=rule.filter.occurrence) || (rule.maximum_event_power >= 0 && event_power > rule.maximum_event_power)) continue;
        if ((event_keywords & rule.required_event_keywords) != rule.required_event_keywords
                || (event == Event::other_creature_enters && subject == source && !rule.allow_own_entry)) continue;
        // Object filters evaluate while the event object is present. No
        // new persistent fields are necessary for the filter itself.
        const auto& f = rule.filter;
        auto relation_matches = [who](Relation relation, Word actor) {
            return relation == Relation::any || (relation == Relation::own ? actor == who : actor != who);
        };
        if (event_actor != no_target && (!relation_matches(f.controller, event_actor)
                || !relation_matches(f.active_player, fields[active]))) continue;
        if ((f.minimum_power >= 0 && event_power < f.minimum_power) || (f.minimum_count && event_power < f.minimum_count)) continue;
        const Word filter_card = observed_card == no_target ? subject : observed_card;
        if (f.any_types || f.excluded_types || f.subtype != Subtype::none
                || f.excluded_subtype != Subtype::none || f.nontoken || f.any_colors) {
            if (!valid_card(filter_card)) continue;
            const auto& object = definition(filter_card);
            const Word types = object_types(filter_card,event == Event::spell_cast ? Zone::stack : Zone::battlefield);
            if ((f.any_types && !(types & f.any_types)) || (types & f.excluded_types)
                    || (f.subtype != Subtype::none && !object.has_subtype(f.subtype))
                    || (f.excluded_subtype != Subtype::none && object.has_subtype(f.excluded_subtype))
                    || (f.nontoken && object.token) || (f.any_colors && !(object.colors() & f.any_colors))) continue;
        }
        if (!trigger_condition(who, rule, source)) continue;
        if (rule.once_per_turn) {
            assert(layout.stores_trigger_limits());
            const auto field = layout.triggered_this_turn + source;
            const Word used = 1 << ability;
            if (fields[field] & used) continue;
            write(field, fields[field] | used);
        }
        const bool binds = rule.binding != EventBinding::none;
        queue_trigger({source, ability, binds ? subject : no_target, fields[layout.revisions + source],
                       binds ? subject_revision : 0, source >= layout.roster ? who + 1 : controller_code(owner_of(source), who),
                       rule.reads_semantic_source() ? semantic_source_facts(source) : (rule.reads_source_facts() || copied_kind(source)) ? source_facts(source) : TriggerFacts{}, deferred});
    }
}

void PriorityPosition::tap_permanent(Word card) {
    if (has_bit(layout.tapped,card)) return;
    set_bit(layout.tapped,card);
    if (has_tap_observers && in_zone(card,Zone::battlefield)) capture_triggers(card,Event::self_tapped);
}

void PriorityPosition::capture_player_event(Word actor, Event event, const Masks& subscribers, Word event_count) {
    const bool phase_event = event == Event::upkeep || event == Event::end_step || event == Event::begin_combat;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask sources = subscribers[b] & mask(layout.zone(Zone::battlefield) + b);
        if (!phase_event) sources &= controller_mask(actor, b);
        for (; sources; sources &= sources - 1)
            capture_triggers(b * block_bits + std::countr_zero(sources), event, no_target, 0, event_count, 0,
                             phase_event ? actor : no_target);
    }
}

void PriorityPosition::capture_targeted(Word target, Word actor, bool deferred) {
    if (!has_target_observers || !valid_card(target) || !in_zone(target, Zone::battlefield)) return;
    capture_triggers(target, Event::self_targeted, no_target, 0, 0, 0, actor, deferred);
}

void PriorityPosition::capture_object_event(Word object, Word actor, Event event, const Masks& subscribers, Word occurrence) {
    // All subscribers can have an independent controller filter.
    const bool creature = event == Event::other_creature_enters;
    const Word event_power = creature ? power(object) : occurrence;
    const Word event_keywords = creature ? keywords(object) : 0;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask sources = subscribers[b] & mask(layout.zone(Zone::battlefield) + b);
        if (creature && !global_creature_entry_observers) sources &= controller_mask(actor, b);
        for (; sources; sources &= sources - 1)
            capture_triggers(b * block_bits + std::countr_zero(sources), event, object,
                             fields[layout.revisions + object], event_power, event_keywords, actor);
    }
}

void PriorityPosition::capture_keyword_triggers(Word actor, Event event) {
    if (!layout.keyword_trigger_storage) return;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask sources = controller_mask(actor, b) & mask(layout.zone(Zone::battlefield) + b);
        for (; sources; sources &= sources - 1) {
            const auto source = b * block_bits + std::countr_zero(sources);
            const auto present = keywords(source);
            for (std::size_t i = 0; i < keyword_triggers.size(); ++i) {
                const auto& entry = keyword_triggers[i];
                if (entry.trigger.event != event || !(present & entry.keyword)) continue;
                const auto count = keyword_instances(source, entry.keyword);
                const auto facts = source_facts(source);
                for (Word n = 0; n < count; ++n) {
                    queue_trigger({source, first_keyword_ability + static_cast<Word>(i), no_target,
                        fields[layout.revisions + source], 0,
                        source >= layout.roster ? actor + 1 : controller_code(owner_of(source), actor), facts});
                }
            }
        }
    }
}

bool PriorityPosition::trigger_condition(Word who, const Trigger& ability, Word source) const noexcept {
    return (!ability.own_creature_minimum_power || player_controls_power(who, ability.own_creature_minimum_power))
        && (!ability.requires_opponent_life_loss || fields[history_life_lost + 1 - who])
        && predicate(ability.condition, who, no_target, source);
}

void PriorityPosition::capture_declared_attacker(Word attacker) {
    if (!has_triggers) return;
    const Word who = controller_of(attacker);
    const Word defender = first_player_target + 1 - who;
    const Word event_power = power(attacker), event_keywords = keywords(attacker);
    capture_triggers(attacker, Event::attacks, defender, 0, event_power, event_keywords,no_target,false,attacker);
    for (int b = 0; b < layout.blocks; ++b) {
        Mask observers = attack_observers[b] & controller_mask(who, b) & mask(layout.zone(Zone::battlefield) + b);
        if (!observers) continue;
        for (; observers; observers &= observers - 1) {
            capture_triggers(b * block_bits + std::countr_zero(observers), Event::own_creature_attacks, defender, 0, event_power,event_keywords,no_target,false,attacker);
        }
    }
    if (has_global_attack_observers) {
        for (int b = 0; b < layout.blocks; ++b) {
            Mask observers = global_attack_observers[b] & mask(layout.zone(Zone::battlefield) + b);
            for (; observers; observers &= observers - 1) {
                capture_triggers(b * block_bits + std::countr_zero(observers), Event::any_creature_attacks,
                                 no_target, 0, event_power, event_keywords,no_target,false,attacker);
            }
        }
    }
}

void PriorityPosition::capture_creature_entered(Word source) {
    if (!has_triggers) return;
    const Word who = controller_of(source);
    capture_triggers(source, Event::self_enters);
    capture_object_event(source, who, Event::other_creature_enters, enter_masks);
}

/*!
 * @brief Apply effective life gain and collect the resulting player-event triggers.
 */
void PriorityPosition::gain_life(Word who, Word amount) {
    if (amount <= 0) return;
    // Each applicable additive replacement can replace the same event once.
    for (int b = 0; b < layout.blocks; ++b) {
        Mask sources = gain_modifier_masks[b] & controller_mask(who, b) & mask(layout.zone(Zone::battlefield) + b);
        for (; sources; sources &= sources - 1) {
            const auto source = b * block_bits + std::countr_zero(sources);
            if (!abilities_suppressed(source)) amount += definition(source).gain_replacement_bonus;
        }
    }
    change_life(who, amount);
    for (int b = 0; b < layout.blocks; ++b) {
        Mask triggers = life_trigger_masks[b] & controller_mask(who, b) & mask(layout.zone(Zone::battlefield) + b);
        for (; triggers; triggers &= triggers - 1) {
            capture_triggers(b * block_bits + std::countr_zero(triggers), Event::life_gained);
        }
    }
}

void PriorityPosition::change_life(Word who, Word amount) {
    if (!amount) return;
    write(life + who, fields[life + who] + amount);
    if (amount < 0 && (tracks_life_loss || tracks_turn_history)) add_history(history_life_lost + who, -static_cast<std::int64_t>(amount));
    if (amount > 0 && tracks_turn_history) add_history(history_life_gained + who, amount);
    if (has_life_changed_observers) capture_player_event(who, Event::life_changed, life_changed_sources);
}

PriorityPosition::Mask PriorityPosition::matching_creatures(Word who, int b, CreatureFilter filter) const noexcept {
    Mask result = creatures_in_block(b) & controller_mask(who, b) & mask(layout.zone(Zone::battlefield) + b);
    const bool checks_keywords = filter.required_keywords || filter.excluded_keywords;
    const bool checks_power = filter.filters_power(), checks_toughness = filter.filters_toughness();
    if (filter.subtype == Subtype::none && !checks_keywords && !checks_power && !checks_toughness) return result;
    for (Mask remaining = result; remaining; remaining &= remaining - 1) {
        const Word card = b * block_bits + std::countr_zero(remaining);
        if ((filter.subtype != Subtype::none && !definition(card).has_subtype(filter.subtype))
                || (checks_keywords && !filter.matches_keywords(keywords(card)))
                || (checks_power && !filter.matches_power(power(card)))
                || (checks_toughness && !filter.matches_toughness(toughness(card)))) result &= ~bit(card);
    }
    return result;
}

bool PriorityPosition::player_controls_power(Word player, Word minimum) const noexcept {
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask creatures = matching_creatures(player, b, {}); creatures; creatures &= creatures - 1) {
            if (power(b * block_bits + std::countr_zero(creatures)) >= minimum) return true;
        }
    }
    return false;
}

/*!
 * @brief Apply a command to matching creatures, batching zone changes where required.
 */
void PriorityPosition::resolve_creature_group(Word source, Word subject, const Command& command, Word controller) {
    const auto& group = command.group;
    Word players = 0;
    switch (group.player) {
    case PlayerSelector::controller: players = 1 << controller; break;
    case PlayerSelector::opponent: players = 1 << (1 - controller); break;
    case PlayerSelector::bound_player: players = 1 << (subject - first_player_target); break;
    case PlayerSelector::both: players = 3; break;
    case PlayerSelector::active_player: players = 1 << fields[active]; break;
    case PlayerSelector::automatic: throw std::logic_error("Group requires explicit player selector");
    }
    if (group.unless_controls != Subtype::none) {
        for (Word remaining = players; remaining; remaining &= remaining - 1) {
            const auto who = std::countr_zero(static_cast<unsigned>(remaining));
            for (int b = 0; b < layout.blocks; ++b) {
                if (matching_creatures(who, b, {group.unless_controls})) return;
            }
        }
    }
    Masks victims{}, modified{};
    const Word source_keywords = command.op == Op::damage_group && valid_card(source) ? keywords(source) : 0;
    Word life_gain = 0;
    const auto apply_damage = [&](Word card, Word amount) {
        if (amount <= 0) return;
        if (source_keywords & lifelink) life_gain += amount;
        if (apply_creature_damage(card, amount, source_keywords & deathtouch)) victims[block(card)] |= bit(card);
    };
    const DamageContext context{DamageOrigin::noncombat, controller};
    const bool shared = command.op == Op::damage_group && fields[player_replacement_count] && has_shared_damage(context);
    DamageBatch batch(source);
    // Membership is determined before mutations, even across bitset blocks or controllers.
    // In particular a live characteristic filter must not observe its own group adjustment.
    std::array<Masks, 2> membership{};
    for (Word remaining = players; remaining; remaining &= remaining - 1) {
        const auto who = std::countr_zero(static_cast<unsigned>(remaining));
        for (int b = 0; b < layout.blocks; ++b) {
            membership[who][b] = matching_creatures(who, b, group.members);
            if (group.declared_attackers_only) membership[who][b] &= mask(layout.declared_attackers + b);
            if (group.attacking) membership[who][b] &= mask(layout.attackers + b);
        }
    }
    for (; players; players &= players - 1) {
        const auto who = std::countr_zero(static_cast<unsigned>(players));
        for (int b = 0; b < layout.blocks; ++b) {
            Mask selected = membership[who][b];
            for (; selected; selected &= selected - 1) {
                const Word card = b * block_bits + std::countr_zero(selected);
                if (group.exclude_source && card == source) continue;
                if (group.same_definition && definition_id(card) != definition_id(source)) continue;
                switch (command.op) {
                case Op::destroy_group:
                    if (!(keywords(card) & indestructible)) victims[b] |= bit(card);
                    break;
                case Op::damage_group: {
                    if (shared) {
                        batch.add(who, card, command.amount);
                        break;
                    }
                    const auto amount = creature_damage_amount(source, card, command.amount, controller);
                    apply_damage(card, amount);
                    break;
                }
                case Op::modify_group:
                    modify_creature(card, command, 1, false);
                    if (command.toughness_delta) modified[b] |= bit(card);
                    break;
                case Op::tap_group:
                    tap_permanent(card);
                    if (group.skip_next_untap) set_bit(layout.skip_untap, card);
                    break;
                case Op::untap_group:
                    clear_bit(layout.tapped, card);
                    break;
                case Op::counter_group:
                    add_plus_counters(card, command.amount);
                    break;
                default: assert(false); break;
                }
            }
        }
    }
    if (shared) {
        rewrite_damage_batch(batch, context);
        visit_damage_batch(batch, [&](const DamagePacket& packet) {
            if (layout.damage_sources) record_damage(packet.source, packet.target, packet.amount);
            apply_damage(packet.target, packet.amount);
        });
    }
    // A group modifier affects the complete selected set before lethal checks.
    // In particular, death triggers must see all members that die together.
    if (command.op == Op::modify_group) {
        for (int b = 0; b < layout.blocks; ++b) {
            for (Mask remaining = modified[b]; remaining; remaining &= remaining - 1) {
                const Word card = b * block_bits + std::countr_zero(remaining);
                if (has_lethal_damage(card, false)) victims[b] |= bit(card);
            }
        }
    }
    if (life_gain) gain_life(controller, life_gain);
    if (std::any_of(victims.begin(), victims.end(), [](Mask group) { return group != 0; })) {
        if (command.op == Op::damage_group || command.op == Op::modify_group)
            settle_lethal_moves(victims, source_keywords & deathtouch ? victims : Masks{});
        else creatures_die(victims);
    }
}

void PriorityPosition::add_plus_counters(Word card, Word amount) {
    const auto slot = layout.counters + card;
    if (amount <= 0 || amount > stat_limit - fields[slot])
        throw std::overflow_error("Native counters exceed their range");
    write(slot, fields[slot] + amount);
    if (has_counter_observers) capture_triggers(card, Event::self_counters_added);
}

void PriorityPosition::modify_creature(Word card, const Command& command, Word multiplier, bool check_survival) {
    const auto power_slot = layout.temporary + card;
    write(power_slot, fields[power_slot] + multiplier * command.amount);
    if (command.granted_keywords) {
        assert(layout.modifier_storage);
        const auto keyword_slot = layout.temporary_keywords + card;
        write(keyword_slot, fields[keyword_slot] | (command.granted_keywords & ~definition(card).keywords));
    }
    if (command.toughness_delta) {
        assert(layout.toughness_storage);
        const auto slot = layout.temporary_toughness + card;
        write(slot, fields[slot] + multiplier * command.toughness_delta);
        if (check_survival) check_creature_survival(card);
    }
}

/*!
 * @brief Dispatch a trigger command with the captured source and subject incarnations.
 *
 * Dispatches the instruction's operation with its source and target bindings.
 * When an amount depends on the source, resolution can consult captured facts.
 */
// All fixed player effects use the same recipient selection, including trigger
// and activation resolution. Automatic preserves the original controller
// binding (and the original targeted spell draw convention).
PriorityPosition::Word PriorityPosition::resolve_player_command(Command command, Word target, Word who, Word source, Word source_keywords) {
    Word result=0;
    const bool captures=command.result_slot>=0;
    auto apply = [&](Word player) {
        switch (command.op) {
        case Op::damage: {
            const auto amount = replace_player_damage(source, player, command.amount, who);
            change_life(player, -amount);
            if (amount > 0 && (source_keywords & lifelink)) gain_life(who, amount);
            break;
        }
        case Op::draw: draw_cards(player, command.amount,captures?&result:nullptr); break;
        case Op::mill: mill_cards(player, command.amount); break;
        case Op::gain_life: if (command.amount > 0) gain_life(player, command.amount); break;
        case Op::lose_life:
        case Op::both_lose_life: {
            const Word before=fields[life+player];
            change_life(player, -command.amount);
            if (captures) result+=before-fields[life+player];
            break;
        }
        default: throw std::logic_error("Not a player command");
        }
    };
    const auto selector = command.op == Op::both_lose_life ? PlayerSelector::both : command.player;
    switch (selector) {
    case PlayerSelector::automatic:
        apply(command.op == Op::draw && player_target(target) ? target - first_player_target : who);
        break;
    case PlayerSelector::controller: apply(who); break;
    case PlayerSelector::opponent: apply(1 - who); break;
    case PlayerSelector::active_player: apply(fields[active]); break;
    case PlayerSelector::bound_player:
        if (!player_target(target)) throw std::logic_error("Player command requires a bound player");
        apply(target - first_player_target);
        break;
    case PlayerSelector::both:
        // Draws and other sequential player effects follow active-player order.
        apply(fields[active]);
        apply(1 - fields[active]);
        break;
    }
    return result;
}

void PriorityPosition::resolve_command(Word source, Word revision, Command command, Word subject, Word subject_revision, Word who, TriggerFacts facts, ScalarFrame* frame) {
    if (frame && command.result_slot>=0 && command.result_slot<static_cast<Word>(frame->size()))
        (*frame)[command.result_slot]=0;
    if (command.condition && !predicate(command.condition, who, subject, live_target_source(source,revision), frame)) return;
    if (!evaluate_scalars(command,who,live_target_source(source,revision),subject,frame)) return;
    switch (command.op) {
    case Op::semantic_program:
        if (!command.semantic) throw std::logic_error("Missing semantic program");
        resolve_semantic_program(*command.semantic, who, source, revision, no_target, 0, 0, 0, facts, subject, subject_revision);
        return;
    case Op::damage:
        if (command.player != PlayerSelector::automatic) {
            const bool same = in_zone(source, Zone::battlefield) && fields[layout.revisions + source] == revision;
            const Word abilities = same || !facts.kind ? keywords(source) : facts.keywords;
            resolve_player_command(command, subject, who, source, abilities);
        }
        return;
    case Op::gain_life:
    case Op::draw:
    case Op::mill:
    case Op::lose_life:
    case Op::both_lose_life:
        // Event subjects are not selected player targets.
        {
            const Word result=resolve_player_command(command, no_target, who);
            if (frame && command.result_slot>=0 && command.result_slot<static_cast<Word>(frame->size())) (*frame)[command.result_slot]=result;
        }
        return;
    case Op::force_sacrifice: begin_move_choice(source, subject, command.amount, 0, who); return;
    case Op::discard_cards: {
        const Word recipient = command.player == PlayerSelector::controller ? who : 1-who;
        begin_move_choice(source, first_player_target + recipient, command.amount, -1, who);
        return;
    }
    case Op::return_lands: return_lands(who); return;
    case Op::scry: case Op::surveil: begin_scry(source, 0, command.amount, who, no_target, command.op == Op::surveil); return;
    case Op::search_library: {
        const auto& def = cards::definition(facts.kind ? facts.kind : physical_definition_id(source));
        Word pc = 0;
        for (Word i = 0; i < static_cast<Word>(def.triggers.size()); ++i)
            if (def.triggers[i].command.search == command.search) pc = -1-i;
        for (Word i = 0; i < static_cast<Word>(def.activations.size()); ++i)
            if (def.activations[i].command.search == command.search) pc = -33-i;
        if (!pc || !command.search) throw std::logic_error("Invalid library search continuation");
        begin_library_search(source, pc, who, *command.search);
        return;
    }
    case Op::shuffle_library: shuffle_library(who); return;
    case Op::create_tokens:
    case Op::create_attacking_tokens:
        create_tokens(who, command, command.amount, subject,
                      {source, revision, facts.kind ? facts.kind : physical_definition_id(source)});
        return;
    case Op::destroy_group:
    case Op::damage_group:
    case Op::modify_group:
    case Op::tap_group:
    case Op::untap_group:
    case Op::counter_group:
        resolve_creature_group(source, subject, command, who);
        return;
    case Op::damage_event_subject:
        resolve_spell_command(source, subject, {Op::damage, command.amount}, who);
        return;
    case Op::modify_event_creature:
        if (valid_card(subject) && in_zone(subject, Zone::battlefield) && fields[layout.revisions + subject] == subject_revision) {
            modify_creature(subject, command);
        }
        return;
    case Op::drain_life:
        change_life(1 - who, -command.amount);
        gain_life(who, command.amount);
        return;
    case Op::return_self:
        if (in_zone(source, Zone::graveyard) && fields[layout.revisions + source] == revision) {
            move_card(source, Zone::graveyard, Zone::hand);
        }
        return;
    case Op::return_dead_source:
        if (in_zone(source, Zone::graveyard) && fields[layout.revisions + source] == revision + 1) {
            move_card(source, Zone::graveyard, Zone::hand);
        }
        return;
    default: break;
    }
    if (!in_zone(source, Zone::battlefield) || fields[layout.revisions + source] != revision) return;
    switch (command.op) {
    case Op::return_battlefield_source: move_card(source, Zone::battlefield, Zone::hand); break;
    case Op::sacrifice_source:
        // A resolving ability cannot sacrifice a permanent another player now controls.
        if (controller_of(source) == who) move_card(source, Zone::battlefield, Zone::graveyard);
        break;
    case Op::tap: tap_permanent(source); break;
    case Op::untap: clear_bit(layout.tapped, source); break;
    case Op::plus_counter:
        add_plus_counters(source, command.amount);
        break;
    case Op::modify_self: modify_creature(source, command); break;
    case Op::modify_self_by_land_count: modify_creature(source, command, land_count(who)); break;
    case Op::tap_attached:
        if (fields[layout.attached + source]) tap_permanent(fields[layout.attached + source] - 1);
        break;
    default: break;
    }
}

void PriorityPosition::create_tokens(Word who, Command command, Word count, Word defender, DelayOrigin origin) {
    assert(layout.token_storage && cards::definition(static_cast<Word>(command.token)).token);
    if (fields[zone_replacement_count] || cards::definition(static_cast<Word>(command.token)).has_intrinsic_entry()) {
        create_tokens_with_replacements(who, command, count, defender, origin);
        return;
    }
    commit_token_batch(who, command, count, defender, {}, origin);
}

PriorityPosition::Word PriorityPosition::next_token_slot(Word first) const noexcept {
    // A surviving blocker can still refer to the old attacker until combat ends.
    for (; first < fields[card_count]; ++first) {
        if (!definition_id(first) && next_blocker(first, no_target) == no_target) break;
    }
    return first;
}

/*!
 * @brief Prepare prospective token entries and resolve their competing replacements before committing the batch.
 */
void PriorityPosition::create_tokens_with_replacements(Word who, Command command, Word count, Word defender, DelayOrigin origin) {
    if (count <= 0) return;
    Masks available{};
    Word next = layout.roster;
    for (Word n = 0; n < count; ++n) {
        const Word slot = next_token_slot(next);
        if (slot >= layout.capacity) throw std::length_error("Native token capacity exceeded");
        available[block(slot)] |= bit(slot);
        next = slot + 1;
    }

    std::array<Word, cards_capacity> order;
    Word ordered = 0;
    if (count > 1 && competing_zone_uses(who, Zone::absent, Zone::battlefield)) {
        for (; ordered < count - 1; ++ordered) {
            const Word slot = resolve_replacement_choice(Decision::replacement_order, who, no_target,
                                                         Zone::battlefield, available);
            order[ordered] = slot;
            available[block(slot)] &= ~bit(slot);
        }
    }
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask slots = available[b]; slots; slots &= slots - 1) {
            order[ordered++] = b * block_bits + std::countr_zero(slots);
        }
    }

    std::array<BattlefieldEntry, cards_capacity> entries;
    Word survivors = 0;
    for (Word i = 0; i < count; ++i) {
        const auto event = rewrite_event({
            .type = PlayerEvent::none, .actor = who, .subject = order[i], .destination = Zone::battlefield,
            .incoming_token_kind = static_cast<Word>(command.token), .incoming_token_owner = who,
        });
        if (event.destination == Zone::battlefield) entries[survivors++] = event.entry;
    }
    commit_token_batch(who, command, survivors, defender, std::span(entries).first(survivors), origin);
}

/*!
 * @brief Materialize prepared token entries and then capture their entry triggers.
 */
void PriorityPosition::commit_token_batch(Word who, Command command, Word count, Word defender,
                                          std::span<const BattlefieldEntry> entries, DelayOrigin origin) {
    Masks arrived{};
    Word card = layout.roster;
    for (Word n = 0; n < count; ++n, ++card) {
        card = next_token_slot(card);
        if (card == layout.capacity) throw std::length_error("Native token capacity exceeded");
        if (card == fields[card_count]) write(card_count, card + 1);
        write_token_meta(card, 2 * static_cast<Word>(command.token) + who);
        write(layout.revisions + card, fields[layout.revisions + card] + 1);
        write(layout.controlled + card, fields[turn]);
        set_bit(token_owner_slab(who), card);
        set_bit(layout.zone(Zone::battlefield), card);
        if (!entries.empty()) {
            const auto& entry = entries[n];
            if (entry.copied_kind) set_copied_kind(card, entry.copied_kind);
            if (definition(card).effect == Effect::aura && valid_aura_host(card, entry.attached_to)) {
                write(layout.attached + card, entry.attached_to + 1);
            }
            if (entry.controller != no_target) change_control(card, entry.controller);
            if (entry.tapped) set_bit(layout.tapped, card);
            if (entry.plus_counters) write(layout.counters + card, entry.plus_counters);
        }
        if (command.op == Op::create_attacking_tokens) {
            assert(defender == first_player_target + 1 - who);
            set_bit(layout.tapped, card);
        }
        arrived[block(card)] |= bit(card);
    }
    if (command.delay != DelayedAction::none) schedule_delayed_batch(who, command.delay, origin, arrived);
    if (!count) return;
    dynamic_type_cached = false;
    if (command.op == Op::create_attacking_tokens && defender == first_player_target + 1 - who) {
        for (int b = 0; b < layout.blocks; ++b) {
            Mask attacking = arrived[b] & creatures_in_block(b) & controller_mask(who, b);
            for (; attacking; attacking &= attacking - 1) set_bit(layout.attackers, b * block_bits + std::countr_zero(attacking));
        }
    }
    if (!has_triggers) return;
    // Triggers see the complete group, including other tokens created with this one.
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask slots = arrived[b]; slots; slots &= slots - 1) {
            arrive_on_battlefield(b * block_bits + std::countr_zero(slots));
        }
    }
}

DelayedBatchRow PriorityPosition::delayed_batch(Word index) const noexcept {
    assert(layout.stores_delayed_batches() && index>=0 && index<delayed_batch_capacity);
    DelayedBatchRow row{};
    std::memcpy(&row,fields.data()+layout.delayed_batches+index*delayed_batch_words,sizeof(row));
    return row;
}
void PriorityPosition::write_delayed_batch(Word index, const DelayedBatchRow& row) {
    assert(layout.stores_delayed_batches() && index>=0 && index<delayed_batch_capacity);
    const auto words=std::bit_cast<std::array<Word,delayed_batch_words>>(row);
    for(std::size_t n=0;n<words.size();++n) write(layout.delayed_batches+index*delayed_batch_words+n,words[n]);
}
void PriorityPosition::schedule_delayed_batch(Word who, DelayedAction action, DelayOrigin origin, const Masks& members) {
    if (!layout.stores_delayed_batches() || !valid_card(origin.source) || !valid_definition(origin.kind))
        throw std::logic_error("Invalid delayed batch origin");
    Word index=0;
    for (;index<delayed_batch_capacity && delayed_batch(index).state;++index) {}
    if (index==delayed_batch_capacity) throw std::length_error("Native delayed batch capacity exceeded");
    DelayedBatchRow row{1,who,origin.source,origin.revision,origin.kind,action,0,{}};
    for(int b=0;b<layout.blocks;++b) for(Mask slots=members[b];slots;slots&=slots-1) {
        const Word slot=b*block_bits+std::countr_zero(slots);
        if(row.count==delayed_member_capacity) throw std::length_error("Native delayed member capacity exceeded");
        row.members[row.count++]=pack_event(slot,fields[layout.revisions+slot]);
    }
    write_delayed_batch(index,row);
}
void PriorityPosition::capture_delayed_batches() {
    if(!layout.stores_delayed_batches()) return;
    for(Word i=0;i<delayed_batch_capacity;++i) {
        auto row=delayed_batch(i);
        if(row.state!=1) continue;
        row.state=2;
        write_delayed_batch(i,row);
        queue_trigger({row.source,delayed_batch_ability,i,row.source_revision,0,row.controller+1,TriggerFacts{row.source_kind}});
    }
}
void PriorityPosition::resolve_delayed_batch(Word index) {
    const auto row=delayed_batch(index);
    if(row.state!=2) throw std::logic_error("Invalid delayed batch resolution");
    write_delayed_batch(index,{});
    Masks live{};
    for(Word n=0;n<row.count;++n) {
        const Word slot=event_subject(row.members[n]);
        if(in_zone(slot,Zone::battlefield) && fields[layout.revisions+slot]==event_revision(row.members[n])
                && (row.action!=DelayedAction::sacrifice || controller_of(slot)==row.controller))
            live[block(slot)]|=bit(slot);
    }
    move_batch(live,Zone::battlefield,row.action==DelayedAction::sacrifice ? Zone::graveyard : Zone::exile);
}

/*!
 * @brief Evaluate a rule predicate, including compound conditions, against the current rule state.
 */
PriorityPosition::Word PriorityPosition::count_query(const CountSelector& query, Word who, Word source, bool sum_power, bool distinct_mana) const noexcept {
    Word value = 0;
    std::array<Word, cards_capacity> distinct;
    Word distinct_count = 0;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask objects = mask(layout.zone(query.zone) + b);
        if (query.relation != Relation::any) {
            const Word actor = query.relation == Relation::own ? who : 1 - who;
            objects &= query.zone == Zone::battlefield ? controller_mask(actor,b) : owner_mask(actor,b);
        }
        if (query.exclude_source && valid_card(source) && block(source)==b) objects &= ~bit(source);
        if (!sum_power && !distinct_mana && !query.excluded_types && !query.attacking && !query.types && query.subtype == Subtype::none && query.any_subtypes == SubtypeMask{} && query.minimum_power == CreatureFilter::unbounded_min && !query.has_counter && !query.any_colors && !query.token) {
            value += std::popcount(objects);
            continue;
        }
        for (; objects; objects &= objects-1) {
            const Word object = b*block_bits + std::countr_zero(objects);
            const auto& def = definition(object);
            const Word types = object_types(object,query.zone);
            if ((query.types && !(types & query.types)) || (types & query.excluded_types) ||
                (query.attacking && !has_bit(layout.attackers,object)) ||
                (query.subtype != Subtype::none && !def.has_subtype(query.subtype)) ||
                (query.any_subtypes != SubtypeMask{} && !(def.additional_subtypes | subtype_bit(def.subtype)).intersects(query.any_subtypes)) ||
                (query.minimum_power != CreatureFilter::unbounded_min &&
                    (!is_creature(object) || power(object) < query.minimum_power)) ||
                (query.has_counter && !fields[layout.counters + object]) ||
                (query.any_colors && !(def.colors() & query.any_colors)) ||
                (query.token && (cards::definition(physical_definition_id(object)).token != (query.token > 0)))) continue;
            if (distinct_mana) {
                const auto cost=def.cost();
                Word mv=cost.generic;
                for (int c=0;c<color_count;++c) mv+=cost.required(c);
                if (std::find(distinct.begin(),distinct.begin()+distinct_count,mv)!=distinct.begin()+distinct_count) continue;
                distinct[distinct_count++]=mv;
            }
            value += sum_power ? power(object) : 1;
        }
    }
    return value;
}

PriorityPosition::Word PriorityPosition::scalar_value(const ScalarExpr& expr, Word who, Word source, Word target, const ScalarFrame* frame, Word paid_x) const noexcept {
    Word value = 0;
    switch (expr.kind) {
    case ScalarKind::payment_x: value=paid_x; break;
    case ScalarKind::count: value=count_query(expr.count,who,source); break;
    case ScalarKind::distinct_mana_values: value=count_query(expr.count,who,source,false,true); break;
    case ScalarKind::source_power: if (valid_card(source) && in_zone(source,Zone::battlefield) && is_creature(source)) value=power(source); break;
    case ScalarKind::target_toughness: if (valid_card(target) && in_zone(target,Zone::battlefield) && is_creature(target)) value=toughness(target); break;
    case ScalarKind::target_power: if (valid_card(target) && in_zone(target,Zone::battlefield) && is_creature(target)) value=power(target); break;
    case ScalarKind::source_counters: if (valid_card(source) && in_zone(source,Zone::battlefield)) value=fields[layout.counters+source]; break;
    case ScalarKind::result: if (frame && expr.slot>=0 && expr.slot<static_cast<Word>(frame->size())) value=(*frame)[expr.slot]; break;
    case ScalarKind::conditional: value=predicate(expr.condition,who,target,source,frame)?expr.when_true:expr.when_false; break;
    }
    return (expr.minimum_zero ? std::max(0,value) : value)*expr.multiplier;
}

bool PriorityPosition::evaluate_scalars(Command& command, Word who, Word source, Word target, ScalarFrame* frame, Word paid_x) const noexcept {
    if (command.op==Op::store_scalar) {
        if (frame && command.amount_expr && command.result_slot>=0 && command.result_slot<static_cast<Word>(frame->size()))
            (*frame)[command.result_slot]=scalar_value(*command.amount_expr,who,source,target,frame,paid_x);
        return false;
    }
    if (!command.amount_expr && !command.toughness_expr) return true;
    if (command.amount_expr) command.amount=scalar_value(*command.amount_expr,who,source,target,frame,paid_x);
    if (command.toughness_expr) command.toughness_delta=scalar_value(*command.toughness_expr,who,source,target,frame,paid_x);
    command.amount_expr=nullptr;command.toughness_expr=nullptr;
    switch (command.op) {
    case Op::modify_self: case Op::modify_target: case Op::modify_group:
        return command.amount || command.toughness_delta || command.granted_keywords;
    default: return command.amount>0;
    }
}

bool PriorityPosition::predicate(const RulePredicate* condition, Word who, Word target, Word source, const ScalarFrame* frame) const noexcept {
    if (!condition) return true;
    const auto& rule = *condition;
    const auto matches = [&](const RulePredicate& child) { return predicate(&child, who, target, source, frame); };
    switch (rule.op) {
    case PredicateOp::all: return std::all_of(rule.children.begin(), rule.children.end(), matches);
    case PredicateOp::any: return std::any_of(rule.children.begin(), rule.children.end(), matches);
    case PredicateOp::negate: return !matches(rule.children.front());
    case PredicateOp::compare: break;
    }
    Word value = 0;
    switch (rule.field) {
    case PredicateField::controller_life: value = fields[life + who]; break;
    case PredicateField::opponent_life: value = fields[life + (1 - who)]; break;
    case PredicateField::turn: value = fields[turn]; break;
    case PredicateField::phase: value = fields[phase]; break;
    case PredicateField::controller_turn: value = fields[active] == who; break;
    case PredicateField::opponent_lost_life: value = fields[history_life_lost + 1-who] != 0; break;
    case PredicateField::controller_attacked: value = fields[history_attack_groups + who] != 0; break;
    case PredicateField::creature_died: value = fields[history_creatures_died] != 0; break;
    case PredicateField::controller_life_changed: value = fields[history_life_lost + who] || fields[history_life_gained + who]; break;
    case PredicateField::controller_cast_spell: value = fields[history_spells_cast + who] != 0; break;
    case PredicateField::controller_life_gained_amount: value = fields[history_life_gained + who]; break;
    case PredicateField::controller_life_lost_amount: value = fields[history_life_lost + who]; break;
    case PredicateField::opponent_life_gained_amount: value = fields[history_life_gained + 1-who]; break;
    case PredicateField::opponent_life_lost_amount: value = fields[history_life_lost + 1-who]; break;
    case PredicateField::target_life:
        if (!player_target(target)) return false;
        value = fields[life + target-first_player_target];
        break;
    case PredicateField::source_counters: case PredicateField::source_attacking:
        if (!valid_card(source) || !in_zone(source,Zone::battlefield)) return false;
        value = rule.field==PredicateField::source_counters ? fields[layout.counters+source] : has_bit(layout.attackers,source);
        break;
    case PredicateField::scalar_result:
        if (!frame || rule.result_slot<0 || rule.result_slot>=static_cast<Word>(frame->size())) return false;
        value=(*frame)[rule.result_slot];break;
    case PredicateField::card_count: value = count_query(rule.count, who, source); break;
    case PredicateField::card_power_sum: value = count_query(rule.count, who, source, true); break;
    case PredicateField::target_power:
    case PredicateField::target_toughness:
        if (!valid_card(target) || !in_zone(target, Zone::battlefield) || !is_creature(target)) return false;
        value = rule.field == PredicateField::target_power ? power(target) : toughness(target);
        break;
    case PredicateField::target_damage: case PredicateField::target_counters:
    case PredicateField::target_controller: case PredicateField::target_tapped:
        if (!valid_card(target) || !in_zone(target, Zone::battlefield)) return false;
        if (rule.field == PredicateField::target_damage) value = fields[layout.damage + target];
        else if (rule.field == PredicateField::target_counters) value = fields[layout.counters + target];
        else if (rule.field == PredicateField::target_controller) value = controller_of(target);
        else value = has_bit(layout.tapped, target);
        break;
    }
    switch (rule.comparison) {
    case Comparison::equal: return value == rule.value;
    case Comparison::at_least: return value >= rule.value;
    case Comparison::at_most: return value <= rule.value;
    }
    return false;
}

bool PriorityPosition::mode_conditions(const Definition& def, Word choice, Word who) const noexcept {
    if (def.modes.empty()) return true;
    bool valid = true;
    def.for_each_selected_mode(choice, [&](const SpellMode& mode, int) { valid = valid && predicate(mode.condition, who); });
    return valid;
}

PriorityPosition::Word PriorityPosition::free_spell_binding_slots() const noexcept {
    Word free = cards_capacity;
    for (Word i = 0; i < fields[stack_size]; ++i) {
        if (stack_kind(fields[layout.stack + i]) != StackKind::spell) continue;
        free -= std::max(0, definition(stack_card(i)).spell_binding_count(fields[layout.stack_sources + i]) - 2);
    }
    return free;
}

/*!
 * @brief Check that enough legal targets and stack binding slots exist for the selected modes.
 *
 * Checks the extra binding capacity and whether the selected modes have legal
 * targets. For a variable target count, counts eligible distinct slots.
 */
bool PriorityPosition::available_spell_bindings(const Definition& def, Word choice, Word who, Word source) const noexcept {
    const auto required = std::max(0, def.spell_binding_count(choice) - 2);
    bool available = !def.discard_cost && required <= free_spell_binding_slots();
    if (def.has_target_range()) {
        Word count = 0;
        for_each_target(def.target, who, [&](Word target) { count += target != source; });
        return available && count >= def.spell_binding_count(choice);
    }
    def.for_each_selected_mode(choice, [&](const SpellMode& mode, int) {
        if (!available || mode.targets.first.type == Target::none) return;
        available = false;
        for_each_target(mode.targets.first, who, [&](Word target) { available |= target != source; });
    });
    return available;
}

/*!
 * @brief Check whether a target can extend the current spell draft in canonical order.
 */
bool PriorityPosition::legal_spell_binding(Word card, Word target) const noexcept {
    if (target == card) return false;
    const auto& def = definition(card);
    if (!def.has_target_range()) return true;
    const auto slot = fields[draft_count];
    if (slot && target <= event_subject(fields[layout.draft_bindings + slot - 1])) return false;
    const auto remaining = def.spell_binding_count(fields[draft_mode]) - slot - 1;
    if (!remaining) return true;
    Word later = 0;
    for_each_target(def.target, fields[priority], [&](Word candidate) { later += candidate > target && candidate != card; });
    return later >= remaining;
}

/*!
 * @brief Extend the target draft and complete the cast when all required bindings are present.
 *
 * Records the chosen target and its revision. Either opens the next binding decision
 * or hands a complete set of targets to casting.
 */
void PriorityPosition::bind_spell_target(Word target) {
    const auto card = fields[draft_spell] - 1;
    const auto choice = fields[draft_mode];
    const auto slot = fields[draft_count];
    const auto draft_bindings = layout.draft_bindings;
    write(draft_bindings + slot, pack_event(target, valid_card(target) ? fields[layout.revisions + target] : 0));
    const Word count = slot + 1;
    if (count != definition(card).spell_binding_count(choice)) {
        write(draft_count, count);
        return;
    }
    const PriorityAction action{code(ActionKind::cast), card, event_subject(fields[draft_bindings]), choice,
                                count > 1 ? event_subject(fields[draft_bindings + 1]) : no_target};
    std::array<Word, spell_binding_capacity - 2> extra;
    const auto extras = std::max<Word>(0, count - 2);
    if (extras) std::copy_n(fields.begin() + draft_bindings + 2, extras, extra.begin());
    for (Word i = 0; i < count; ++i) write(draft_bindings + i, 0);
    write(draft_spell, 0);
    write(draft_mode, 0);
    write(draft_count, 0);
    write(decision, code(Decision::priority));
    finish_cast(action, std::span(extra).first(extras));
}

/*!
 * @brief Pay the selected cost and commit the completed spell with its recorded target bindings.
 */
void PriorityPosition::finish_cast(PriorityAction action, std::span<const Word> extra) {
    const Word actor = fields[priority];
    const auto& def = definition(action.card);
    pay_selected_cost(actor, spell_cost(actor, def, action.ability), payment_life(def.payments, action.ability));
    if (def.discard_cost) move_card(action.cost_card, Zone::hand, Zone::graveyard);
    move_card(action.card, cast_origin(action.card, def), Zone::stack);
    push_stack(action.card, action.target, StackKind::spell, no_target, action.ability, no_target, 0, action.second_target);
    const auto base = layout.bindings(fields[stack_size] - 1);
    for (std::size_t i = 0; i < extra.size(); ++i) write(base + i, extra[i]);
    if (has_target_observers) {
        Masks seen{};
        auto publish = [&](Word target) {
            if (!valid_card(target) || (seen[block(target)] & bit(target))) return;
            seen[block(target)] |= bit(target);
            capture_targeted(target, actor);
        };
        publish(action.target);
        publish(action.second_target);
        for (Word packed : extra) publish(event_subject(packed));
    }
    Word occurrence=0;
    if (tracks_turn_history) occurrence = add_history(history_spells_cast + actor, 1);
    if (has_spell_cast_observers) capture_object_event(action.card, actor, Event::spell_cast, spell_cast_sources, occurrence);
    if ((has_cast_triggers || layout.keyword_trigger_storage) && def.effect != Effect::creature) {
        if (has_cast_triggers) capture_player_event(actor, Event::noncreature_cast, cast_sources);
        capture_keyword_triggers(actor, Event::noncreature_cast);
    }
    if (fields[pending_size]) {
        write(cast_resume_player, actor + 1);
        finish_resolution();
        return;
    }
    if (fields[life + actor] <= 0) finish_resolution();
    else write(passes, 0);
}

/*!
 * @brief Recheck target legality at resolution and execute commands for the selected modes.
 */
void PriorityPosition::resolve_modes(const Definition& def, Word choice, Word card, Word who,
                                     Word first, Word second, bool first_valid, bool second_valid,
                                     std::span<const Word> extra) {
    const auto specs = def.spell_targets(choice);
    std::array<bool, spell_binding_capacity> valid;
    valid[0] = first_valid;
    valid[1] = second_valid;
    const bool has_target = specs.first.type != Target::none || specs.second.type != Target::none;
    bool any_valid = (first_valid && specs.first.type != Target::none) || (second_valid && specs.second.type != Target::none);
    for (std::size_t i = 0; i < extra.size(); ++i) {
        const auto target = event_subject(extra[i]);
        valid[i + 2] = valid_target(def.spell_binding(choice, static_cast<Word>(i + 2)), target, who)
            && (!valid_card(target) || fields[layout.revisions + target] == event_revision(extra[i]));
        any_valid |= valid[i + 2];
    }
    if (has_target && !any_valid) return;
    def.for_each_selected_mode(choice, [&](const SpellMode& mode, int binding) {
        const bool targeted = mode.targets.first.type != Target::none;
        if (targeted && !valid[binding]) return;
        if (mode.targets.second.type != Target::none && !second_valid) return;
        const Word target = !targeted ? no_target : binding == 0 ? first : binding == 1 ? second
            : event_subject(extra[binding - 2]);
        for (const auto& command : mode.commands) {
            resolve_spell_command(card, command.use_second_target ? second : target, command, who, second);
        }
    });
}

/*!
 * @brief Dispatch one spell instruction using its resolved target bindings.
 */
void PriorityPosition::resolve_spell_command(Word source, Word target, Command command, Word who, Word second_target, ScalarFrame* frame, Word paid_x) {
    if (frame && command.result_slot>=0 && command.result_slot<static_cast<Word>(frame->size()))
        (*frame)[command.result_slot]=0;
    if (command.condition && !predicate(command.condition, who, target, source, frame)) return;
    if (!evaluate_scalars(command,who,source,target,frame,paid_x)) return;
    switch (command.op) {
    case Op::semantic_program:
        if (!command.semantic) throw std::logic_error("Missing semantic program");
        resolve_semantic_program(*command.semantic, who, source,
                                 valid_card(source) ? fields[layout.revisions + source] : -1, target,0,0,0,{},no_target,0,second_target);
        break;
    case Op::gain_life:
    case Op::draw:
    case Op::mill:
    case Op::lose_life:
    case Op::both_lose_life:
        {
            const Word result=resolve_player_command(command, target, who);
            if (frame && command.result_slot>=0 && command.result_slot<static_cast<Word>(frame->size())) (*frame)[command.result_slot]=result;
        }
        break;
    case Op::damage: {
        const Word source_keywords = keywords(source);
        if (command.player != PlayerSelector::automatic) {
            resolve_player_command(command, target, who, source, source_keywords);
            break;
        }
        if (player_target(target)) {
            const auto recipient = target - first_player_target;
            const auto amount = replace_player_damage(source, recipient, command.amount, who);
            change_life(recipient, -amount);
            if (amount > 0 && (source_keywords & lifelink)) gain_life(who, amount);
        } else {
            if (!in_zone(target, Zone::battlefield) || !is_creature(target)) break;
            const auto amount = creature_damage_amount(source, target, command.amount, who);
            if (amount > 0) {
                const bool lethal = apply_creature_damage(target, amount, source_keywords & deathtouch);
                if (source_keywords & lifelink) gain_life(who, amount);
                if (lethal) one_creature_dies(target, true, source_keywords & deathtouch);
            }
        }
        break;
    }
    case Op::destroy: destroy_creature(target); break;
    case Op::destroy_permanent:
        if (is_creature(target)) destroy_creature(target);
        else if (!(keywords(target) & indestructible)) {
            move_card(target, Zone::battlefield, Zone::graveyard);
        }
        break;
    case Op::shuffle_library: shuffle_library(who); break;
    case Op::move_target: move_card(target, zone_of(target), command.destination); break;
    case Op::change_control: change_control(target, who); break;
    case Op::modify_target: modify_creature(target, command); break;
    case Op::apply_layers: apply_layers(target, command, who); break;
    case Op::fight_between_targets: fight_creatures(target, second_target); break;
    case Op::creature_deals_damage: {
        const Word amount = creature_damage_amount(target, second_target, std::max(0, power(target)) * std::max(1,command.amount), controller_of(target));
        if (!amount) break;
        const auto abilities = keywords(target);
        if (abilities & lifelink) gain_life(controller_of(target), amount);
        mark_damage(second_target, amount, abilities & deathtouch);
        break;
    }
    case Op::tap: if (in_zone(target, Zone::battlefield)) tap_permanent(target); break;
    case Op::untap: if (in_zone(target, Zone::battlefield)) clear_bit(layout.tapped,target); break;
    case Op::plus_counter_target:
        if (valid_card(target) && in_zone(target, Zone::battlefield) && is_creature(target))
            add_plus_counters(target,command.amount);
        break;
    case Op::counter_and_untap:
        add_plus_counters(target,command.amount);
        clear_bit(layout.tapped, target);
        break;
    case Op::destroy_group:
    case Op::damage_group:
    case Op::modify_group:
    case Op::tap_group:
    case Op::untap_group:
    case Op::counter_group:
        resolve_creature_group(source, target, command, who);
        break;
    case Op::create_tokens:
        create_tokens(who, command, command.amount);
        break;
    case Op::create_tokens_from_graveyard_count:
    case Op::modify_target_by_graveyard_count: {
        const auto kind = definition_id(source);
        Word count = 0;
        for (int b = 0; b < layout.blocks; ++b) {
            for (Mask ids = mask(layout.zone(Zone::graveyard) + b) & owners[who][b]; ids; ids &= ids - 1) {
                count += definition_id(b * block_bits + std::countr_zero(ids)) == kind;
            }
        }
        if (command.op == Op::create_tokens_from_graveyard_count) create_tokens(who, command, command.amount + count);
        else modify_creature(target, command, count + 1);
        break;
    }
    default: break;
    }
}

/*!
 * @brief Put a pending trigger onto the stack with its captured source data.
 */
void PriorityPosition::place_trigger(Word index) {
    const auto row = pending_trigger(index);
    const auto spec = trigger_rule(row.card, row.ability, row.source_facts.kind).target;
    bool has_option = spec.type == Target::none;
    if (!has_option) for_each_target(spec, trigger_controller(row), [&](Word) { has_option = true; }, live_target_source(row.card,row.source_revision));
    if (has_option) {
        push_stack(row.card, no_target, StackKind::triggered, row.source_revision,
                   row.ability, row.event_subject, row.event_revision, no_target, trigger_controller(row), row.source_facts);
    }
    const Word last = fields[pending_size] - 1;
    for (Word i = index; i < last; ++i) {
        write(layout.pending + i, fields[layout.pending + i + 1]);
        write(layout.pending_revisions + i, fields[layout.pending_revisions + i + 1]);
        write(layout.pending_events + i, fields[layout.pending_events + i + 1]);
        if (layout.stores_trigger_facts()) write_trigger_facts(layout.pending_facts, i, read_trigger_facts(layout.pending_facts, i + 1));
    }
    write(layout.pending + last, 0);
    write(layout.pending_revisions + last, 0);
    write(layout.pending_events + last, 0);
    if (layout.stores_trigger_facts()) write_trigger_facts(layout.pending_facts, last, {});
    write(pending_size, last);
}

bool PriorityPosition::open_trigger_target(Word who) {
    if (!has_targeted_triggers) return false;
    for (Word i = 0; i < fields[stack_size]; ++i) {
        const Word packed = fields[layout.stack + i];
        if (stack_kind(packed) != StackKind::triggered || unpack_target(packed) != no_target) continue;
        const Word source = stack_card(i);
        if (trigger_rule(source, stack_ability(packed), stack_source_kind(i)).target.type == Target::none
                || stack_controller(packed) != who) continue;
        write(decision, code(Decision::trigger_target));
        write(decision_card, i + 1);
        write(trigger_player, who);
        return true;
    }
    return false;
}

void PriorityPosition::apply_trigger_target(Word target) {
    const Word index = fields[decision_card] - 1;
    const auto slot = layout.stack + index;
    const Word packed = fields[slot];
    write(slot, (packed & ~((target_mask << slot_bits) | slot_mask)) | pack(stack_card(index), target == no_target ? skipped_trigger_target : target));
    write(layout.stack_revisions + index, valid_card(target) ? fields[layout.revisions + target] : 0);
    if (target != no_target) capture_targeted(target, fields[trigger_player], true);
    write(decision_card, 0);
    finish_resolution();
}

/*!
 * @brief Settle state-based actions and handle pending triggers before reopening priority.
 */
void PriorityPosition::finish_resolution(bool opens_on_loss) {
    settle_continuous();
    const Word lethal = (fields[life] <= 0 ? 1 : 0) | (fields[life + 1] <= 0 ? 2 : 0) | fields[failed_draw_players];
    if (lethal) {
        if (opens_on_loss) open_priority();
        for (Word i = 0; i < fields[pending_size]; ++i) {
            write(layout.pending + i, 0);
            write(layout.pending_revisions + i, 0);
            write(layout.pending_events + i, 0);
            if (layout.stores_trigger_facts()) write_trigger_facts(layout.pending_facts, i, {});
        }
        write(pending_size, 0);
        write(cast_resume_player, 0);
        write(failed_draw_players, 0);
        lose(lethal);
        return;
    }
    // Active player puts their triggers on the stack first. Newly captured
    // target events wait until the entire preceding APNAP batch is admitted.
    do {
    for (Word offset = 0; offset < 2 && (fields[pending_size] || has_targeted_triggers); ++offset) {
        const Word who = fields[active] ^ offset;
        Word found = no_target;
        for (Word i = 0; i < fields[pending_size]; ++i) {
            const auto row = pending_trigger(i);
            if (row.deferred || trigger_controller(row) != who) continue;
            if (found != no_target) {
                write(decision, code(Decision::trigger_order));
                write(trigger_player, who);
                return;
            }
            found = i;
        }
        if (found != no_target) place_trigger(found);
        if (open_trigger_target(who)) return;
    }
    for (Word i = 0; i < fields[pending_size]; ++i) {
        assert(pending_trigger(i).deferred);
        write(layout.pending + i, fields[layout.pending + i] & ~pending_deferred_bit);
    }
    } while (fields[pending_size]);
    write(decision, code(Decision::priority));
    write(trigger_player, 0);
    if (fields[cast_resume_player]) {
        write(priority, fields[cast_resume_player] - 1);
        write(cast_resume_player, 0);
        write(passes, 0);
    } else {
        open_priority();
    }
}

/*!
 * @brief Remove the top stack row and resolve it using captured source facts and current target legality.
 *
 * Revalidates spell or ability targets after the priority window, then executes the
 * applicable program. A program that needs a player choice can suspend resolution.
 */
void PriorityPosition::resolve_top() {
    const Word index = fields[stack_size] - 1;
    const Word packed = fields[layout.stack + index];
    const Word card = stack_card(index);
    const Word packed_target = unpack_target(packed);
    const Word target = packed_target == skipped_trigger_target ? no_target : packed_target;
    const Word revision = fields[layout.stack_revisions + index];
    const auto kind = stack_kind(packed);
    const Word who = stack_controller(packed);
    const Word event = kind == StackKind::triggered ? fields[layout.stack_events + index] : 0;
    const Word source_revision = kind == StackKind::spell ? 0 : fields[layout.stack_sources + index];
    const Word second = layout.stores_second_targets() ? fields[layout.stack_second + index] : 0;
    const Word second_target = event_subject(second);
    const Word payment = kind == StackKind::spell && layout.stores_sources() ? fields[layout.stack_sources + index] : 0;
    const Word ability_payment = kind == StackKind::activated && layout.stores_activation_payments()
        ? fields[layout.stack_payments + index] : 0;
    const auto facts = kind != StackKind::spell && layout.stores_trigger_facts()
        ? read_trigger_facts(layout.stack_facts, index) : TriggerFacts{};
    std::array<Word, spell_binding_capacity - 2> extra;
    const auto extra_count = layout.extra_bindings && kind == StackKind::spell
        ? std::max(0, definition(card).spell_binding_count(payment) - 2) : 0;
    if (extra_count) std::copy_n(fields.begin() + layout.bindings(index), extra_count, extra.begin());
    remove_stack(index);
    if (kind == StackKind::triggered) {
        const Word ability_index = stack_ability(packed);
        if (ability_index == delayed_batch_ability) {
            resolve_delayed_batch(event_subject(event));
            return;
        }
        const auto& ability = trigger_rule(card, ability_index, facts.kind);
        if (granted_ability(ability_index) && (!in_zone(card, Zone::battlefield)
                || fields[layout.revisions + card] != source_revision)) return;
        const Word live_source = in_zone(card, Zone::battlefield) && fields[layout.revisions + card] == source_revision ? card : no_target;
        if (!trigger_condition(who, ability, live_source) || !valid_target(ability.target, target, who, live_target_source(card,source_revision))
                || (valid_card(target) && fields[layout.revisions + target] != revision)) return;
        const auto* counter_choice = ability.counter_choice();
        if (counter_choice) {
            ScalarFrame frame{};
            // Prefix executes exactly once, before the branch is chosen.
            if (&ability.command != counter_choice)
                resolve_command(card, source_revision, sourced_command(card, source_revision, ability.command, facts),
                                no_target, 0, who, facts, &frame);
            for (const auto& command : ability.continuation) {
                if (&command == counter_choice) break;
                resolve_command(card, source_revision, sourced_command(card, source_revision, command, facts),
                                no_target, 0, who, facts, &frame);
            }
            if (!in_zone(card, Zone::battlefield) || fields[layout.revisions + card] != source_revision) {
                create_tokens(who, {.op=Op::create_tokens, .amount=1, .token=counter_choice->token}, 1);
                return;
            }
        }
        if (ability.optional || counter_choice) {
            assert(ability.binding == EventBinding::none);
            write(decision, code(Decision::optional_effect));
            write(resolving_card, card + 1);
            write(resolving_controller_override, controller_override(packed));
            write(program_counter, ability_index + 1);
            write(resolving_source_revision, source_revision);
            write(resolving_target, target + 1);
            write(resolving_target_revision, revision);
            if (facts.kind) write_trigger_facts(resolving_facts, 0, facts);
            return;
        }
        if (ability.command.semantic && ability.continuation.empty()) {
            const Word definition=facts.kind ? facts.kind : physical_definition_id(card);
            resolve_semantic_program(*ability.command.semantic,who,card,source_revision,target,
                                     definition,static_cast<Word>(SemanticRole::trigger),ability_index,facts,event_subject(event),event_revision(event));
            return;
        }
        if (ability.target.type != Target::none) {
            resolve_targeted_trigger(card, source_revision, target, ability, who, facts, event_subject(event), event_revision(event));
            return;
        }
        ScalarFrame frame{};
        resolve_command(card, source_revision, sourced_command(card, source_revision, ability.command, facts),
                        event_subject(event), event_revision(event), who, facts, &frame);
        for (const auto& command : ability.continuation) {
            resolve_command(card, source_revision, sourced_command(card, source_revision, command, facts),
                            event_subject(event), event_revision(event), who, facts, &frame);
        }
        remember_suspended_definition(facts);
        return;
    }
    if (kind == StackKind::activated) {
        const auto& origin = facts.kind ? cards::definition(facts.kind) : cards::definition(physical_definition_id(card));
        const auto& ability = origin.activations[stack_ability(packed)];
        if (valid_target(ability.target, target, who, live_target_source(card,source_revision))
                && (!valid_card(target) || fields[layout.revisions + target] == revision)) {
            const auto command = payment_command(ability.command, ability.payments, ability_payment, ability.add_x_to_command);
            if (command.semantic && ability.continuation.empty()) {
                resolve_semantic_program(*command.semantic,who,card,source_revision,target,
                    facts.kind ? facts.kind : physical_definition_id(card),
                    static_cast<Word>(SemanticRole::activation),stack_ability(packed),facts,no_target,0,no_target,ability_payment);
                return;
            }
            ScalarFrame frame{};
            auto step = [&](Command instruction) {
                if (ability.target.optional && target == no_target && !instruction.independent_of_target(ability.target.type)) return;
                if (ability.target.type == Target::none)
                    resolve_command(card, source_revision, instruction, no_target, 0, who, facts, &frame);
                else {
                    // Independent controller effects survive loss of a binding;
                    // a later targeted instruction must not affect a new object
                    // occupying the same physical slot.
                    const bool departed = valid_card(target) && fields[layout.revisions + target] != revision;
                    const bool player_effect = instruction.op == Op::draw || instruction.op == Op::gain_life
                        || instruction.op == Op::mill || instruction.op == Op::lose_life || instruction.op == Op::both_lose_life;
                    const bool independent = (player_effect && instruction.player != PlayerSelector::bound_player)
                        || instruction.op == Op::create_tokens || instruction.op == Op::store_scalar;
                    if (instruction.op == Op::semantic_program && instruction.semantic && !departed) {
                        resolve_semantic_program(*instruction.semantic, who, card, source_revision, target, 0, 0, 0, facts);
                        return;
                    }
                    if (!departed || (independent && !instruction.condition))
                        resolve_spell_command(card, departed ? no_target : target, instruction, who, no_target, &frame);
                }
            };
            step(command);
            for (const auto& instruction : ability.continuation) step(instruction);
        }
        remember_suspended_definition(facts);
        return;
    }
    const auto& def = definition(card);
    Zone destination = Zone::graveyard;
    Word attachment = no_target;
    const auto targets = def.spell_targets(payment);
    const bool first_valid = valid_target(targets.first, target, who)
        && (!valid_card(target) || fields[layout.revisions + target] == revision);
    const bool second_valid = valid_target(targets.second, second_target, who)
        && (!valid_card(second_target) || fields[layout.revisions + second_target] == event_revision(second));
    if (def.effect==Effect::command && def.immediate.semantic) {
        const auto* program=semantic_spec(definition_id(card),static_cast<Word>(SemanticRole::spell),0);
        if (program!=def.immediate.semantic) throw std::logic_error("R1 spell wrapper mismatch");
        if (def.has_target_range()) {
            std::array<Word,spell_binding_capacity> legal;
            std::size_t size=0;
            const auto count=def.spell_binding_count(payment);
            if (count>0 && first_valid) legal[size++]=pack_event(target,revision);
            if (count>1 && second_valid) legal[size++]=second;
            for (Word i=0;i<extra_count;++i) {
                const auto candidate=event_subject(extra[i]);
                if (valid_target(def.target,candidate,who) && fields[layout.revisions+candidate]==event_revision(extra[i]))
                    legal[size++]=extra[i];
            }
            // Zero chosen targets is legal for an up-to-N spell. All chosen
            // targets being invalid is different: that spell does not resolve.
            if (!count || size) resolve_semantic_program(*program,who,card,fields[layout.revisions+card],no_target,
                definition_id(card),static_cast<Word>(SemanticRole::spell),0,{},no_target,0,no_target,payment,std::span(legal).first(size));
        } else if (def.second_target.type!=Target::none ? ((first_valid && target!=no_target)||(second_valid && second_target!=no_target)) : first_valid) {
            resolve_semantic_program(*program,who,card,fields[layout.revisions+card],first_valid?target:no_target,
                definition_id(card),static_cast<Word>(SemanticRole::spell),0,{},no_target,0,second_valid?second_target:no_target,payment);
            if (fields[semantic_frame]) return;
        }
        move_card(card,Zone::stack,Zone::graveyard);
        return;
    }
    if (def.effect == Effect::modal) {
        resolve_modes(def, payment, card, who, target, second_target, first_valid, second_valid,
                      std::span(extra).first(extra_count));
    } else if (def.has_target_range()) {
        const auto command = def.paid_command(payment);
        const auto count = def.spell_binding_count(payment);
        if (count > 0 && first_valid) resolve_spell_command(card, target, command, who);
        if (count > 1 && second_valid) resolve_spell_command(card, second_target, command, who);
        for (Word i = 0; i < extra_count; ++i) {
            const auto candidate = event_subject(extra[i]);
            if (valid_target(def.target, candidate, who)
                    && (!valid_card(candidate) || fields[layout.revisions + candidate] == event_revision(extra[i]))) {
                resolve_spell_command(card, candidate, command, who);
            }
        }
    } else if (def.second_target.type!=Target::none && def.effect==Effect::program) {
        if ((first_valid && target!=no_target)||(second_valid && second_target!=no_target)) {
            auto live=[&](Word slot,Word rev,bool legal) {
                return legal && valid_card(slot) && in_zone(slot,Zone::battlefield)
                    && fields[layout.revisions+slot]==rev;
            };
            for (const auto& instruction : def.spell_commands) {
                const bool left=live(target,revision,first_valid);
                const bool right=live(second_target,event_revision(second),second_valid);
                if (instruction.op==Op::creature_deals_damage || instruction.op==Op::fight_between_targets) {
                    if (left && right) resolve_spell_command(card,target,instruction,who,second_target,nullptr,cards::payment_x(payment));
                } else if (instruction.use_second_target ? right : left) {
                    resolve_spell_command(card,instruction.use_second_target ? second_target : target,instruction,who,second_target,nullptr,cards::payment_x(payment));
                }
            }
        }
    } else if (first_valid && second_valid) {
        switch (def.effect) {
        case Effect::command:
            if ((!def.target.optional || target != no_target || def.immediate.independent_of_target(def.target.type))
                    && (def.second_target.type==Target::none || second_target!=no_target))
                resolve_spell_command(card, target, def.paid_command(payment), who, second_target,nullptr,cards::payment_x(payment));
            break;
        case Effect::modal: break;
        case Effect::counter:
            counter_spell(target);
            break;
        case Effect::aura:
            attachment = target;
            [[fallthrough]];
        case Effect::creature:
        case Effect::permanent:
            destination = Zone::battlefield;
            break;
        case Effect::program:
            run_spell_program(card, 0, target,cards::payment_x(payment));
            return;
        case Effect::none: break;
        }
    }
    move_card(card, Zone::stack, destination, {}, attachment);
}

void PriorityPosition::record_draw(Word who) {
    if (!tracks_turn_history) return;
    const Word now = add_history(history_cards_drawn + who, 1);
    if (!has_draw_observers) return;
    for (int b=0;b<layout.blocks;++b) {
        Mask sources=draw_observers[b] & mask(layout.zone(Zone::battlefield)+b);
        for (;sources;sources&=sources-1)
            capture_triggers(b*block_bits+std::countr_zero(sources),Event::card_drawn,no_target,0,now,0,who);
    }
}

void PriorityPosition::draw_cards(Word who, Word count, Word* drawn) {
    for (Word n = 0; n < count; ++n) {
        if (!draw_with_replacements(who,0,drawn)) {
            write(failed_draw_players, fields[failed_draw_players] | (1 << who));
            return;
        }
    }
}

/*!
 * @brief Continue the spell program at the given instruction, suspending if a native choice is needed.
 *
 * Runs commands starting at the supplied index. A choice can save a continuation
 * index so later commands execute when that choice has been resolved.
 */
void PriorityPosition::run_spell_program(Word card, Word next, Word target, Word paid_x) {
    const auto& commands = definition(card).spell_commands;
    const Word who = owner_of(card);
    ScalarFrame frame{};
    for (Word i = next; i < static_cast<Word>(commands.size()); ++i) {
        const auto command = commands[i];
        if (definition(card).target.optional && target == no_target && !command.independent_of_target(definition(card).target.type)) continue;
        if (command.op == Op::search_library) {
            begin_library_search(card, i + 1, who, *command.search);
            return;
        } else if (command.op == Op::scry || command.op == Op::surveil) {
            if (predicate(command.condition, who, target) && begin_scry(card, i + 1, command.amount, who, target, command.op == Op::surveil)) return;
        } else if (command.op == Op::force_discard || command.op == Op::discard_cards) {
            const Word discarder = command.op == Op::discard_cards && command.player == PlayerSelector::controller ? who : 1 - who;
            if (predicate(command.condition, who, target)
                    && begin_move_choice(card, first_player_target + discarder, command.amount, i + 1, who)) return;
        } else {
            resolve_spell_command(card, target, command, who, no_target, &frame,paid_x);
        }
    }
    move_card(card, Zone::stack, Zone::graveyard);
    write(decision, code(Decision::priority));
    write(resolving_card, 0);
    write(resolving_controller_override, 0);
    write(program_counter, 0);
    write(resolving_target, 0);
}

bool PriorityPosition::begin_move_choice(Word source, Word target, Word amount, Word next, Word controller) {
    const Word who = target - first_player_target;
    Word count = 0;
    for (int b = 0; b < layout.blocks && count < amount; ++b) count += std::popcount(move_choices(who, !next, b));
    if (!count) return false;
    write(decision, code(Decision::choose_move));
    write(resolving_card, source + 1);
    write(resolving_controller_override, source >= layout.roster ? controller + 1 : controller_code(owner_of(source), controller));
    write(program_counter, next);
    write(resolving_target, target + 1);
    write(decision_remaining, std::min(count, amount));
    return true;
}

/*!
 * @brief Open a private choice over the current library prefix.
 */
bool PriorityPosition::begin_scry(Word source, Word next, Word amount, Word controller, Word target, bool surveil) {
    assert(amount > 0 && amount <= max_scry_cards);
    Word count = 0;
    for (Word card = fields[library_top + controller]; card != no_target && count < amount;
         card = fields[layout.library_next + card] - 1) ++count;
    if (!count) return false;
    write(decision, code(surveil ? Decision::surveil : Decision::scry));
    write(resolving_card, source + 1);
    write(resolving_controller_override, source >= layout.roster ? controller + 1 : controller_code(owner_of(source), controller));
    write(program_counter, next);
    write(resolving_target, target + 1);
    write(decision_remaining, count);
    return true;
}

void PriorityPosition::begin_library_search(Word source, Word pc, Word controller, const LibrarySearch& query) {
    write(decision, code(Decision::library_search));
    write(resolving_card, source + 1);
    write(resolving_controller_override, controller_code(owner_of(source), controller));
    write(program_counter, pc);
    write(resolving_target, 0);
    write(decision_remaining, query.maximum);
}
void PriorityPosition::apply_library_search(PriorityAction action) {
    const auto& query = *current_library_search();
    const Word who = actor(), source = fields[resolving_card] - 1, pc = fields[program_counter];
    if (action.kind == code(ActionKind::search_select)) {
        set_bit(layout.discarded, action.card);
        write(decision_remaining, fields[decision_remaining] - 1);
        if (fields[decision_remaining]) return;
    }
    std::array<ZoneMove, 8> moves{};
    std::size_t size = 0;
    std::array<ZoneMove, 8> remaining_moves{};
    std::size_t remaining_size = 0;
    std::array<Word, 8> remainder{};
    Word remainder_count = 0, keep_top = no_target;
    if (query.look_count) {
        Word card = fields[library_top + who];
        for (Word i = 0; i < query.look_count && card != no_target; ++i) {
            const bool chosen = has_bit(layout.discarded, card);
            const auto destination = chosen ? query.destination : query.remaining_destination;
            if (chosen) clear_bit(layout.discarded, card);
            if (destination != Zone::library) {
                if (chosen) moves[size++] = {card, Zone::library, destination, {.tapped = query.tapped}};
                else remaining_moves[remaining_size++] = {card, Zone::library, destination, {}};
            } else if (chosen) keep_top = card;
            else remainder[remainder_count++] = card;
            card = fields[layout.library_next + card] - 1;
        }
    } else {
        for (Word card = 0; card < layout.roster; ++card) {
            if (!has_bit(layout.discarded, card)) continue;
            moves[size++] = {card, Zone::library, query.destination, {.tapped = query.tapped}};
            clear_bit(layout.discarded, card);
        }
    }
    write(decision_remaining, 0);
    if (action.kind != code(ActionKind::search_decline)) {
        apply_zone_batch(std::span(moves).first(size));
        if (keep_top != no_target && fields[library_top + who] != keep_top) {
            Word previous = fields[library_top + who];
            while (fields[layout.library_next + previous] != keep_top + 1)
                previous = fields[layout.library_next + previous] - 1;
            const Word next = fields[layout.library_next + keep_top];
            write(layout.library_next + previous, next);
            if (!next) write(layout.library_tail + who, previous + 1);
            write(layout.library_next + keep_top, fields[library_top + who] + 1);
            write(library_top + who, keep_top);
        }
        apply_zone_batch(std::span(remaining_moves).first(remaining_size));
        if (!query.look_count) shuffle_library(who);
        else if (query.remaining_bottom_random) {
            // Shuffle only the inspected, unselected objects, not the untouched tail.
            // Replacements can change selected moves; unlink by object, not by top count.
            auto cursor = mask(random_cursor);
            for (Word i = remainder_count - 1; i > 0; --i)
                std::swap(remainder[i], remainder[bounded_random(mask(random_seed), cursor, i + 1)]);
            write(random_cursor, std::bit_cast<Word>(cursor));
            for (Word i = 0; i < remainder_count; ++i) {
                const Word card = remainder[i];
                if (!in_zone(card, Zone::library)) continue;
                const Word tail = fields[layout.library_tail + who] - 1;
                if (card == tail) continue;
                const Word next = fields[layout.library_next + card] - 1;
                Word previous = no_target;
                for (Word slot = fields[library_top + who]; slot != card; slot = fields[layout.library_next + slot] - 1)
                    previous = slot;
                if (previous == no_target) write(library_top + who, next);
                else write(layout.library_next + previous, next + 1);
                write(layout.library_next + tail, card + 1);
                write(layout.library_next + card, 0);
                write(layout.library_tail + who, card + 1);
            }
        }
    }
    // The chosen card is still an explicit result of this search, not a
    // fresh query for an arbitrary land. Entry replacements may redirect it.
    if (query.post_untap_minimum_lands && action.kind!=code(ActionKind::search_decline) && size==1
            && in_zone(moves[0].card,Zone::battlefield)
            && count_query({.zone=Zone::battlefield,.relation=Relation::own,.types=event_land},who,source)
                >=query.post_untap_minimum_lands)
        clear_bit(layout.tapped,moves[0].card);
    if (fields[semantic_frame]) {
        resume_semantic_program();
    } else if (pc > 0) {
        run_spell_program(source, pc, no_target);
    } else {
        write(decision, code(Decision::priority));
        write(resolving_card, 0);
        write(resolving_controller_override, 0);
        write(program_counter, 0);
        if (fields[resolving_facts]) write_trigger_facts(resolving_facts, 0, {});
    }
    if (fields[decision] == code(Decision::priority)) finish_resolution();
}

void PriorityPosition::apply_scry(PriorityAction action) {
    if (action.kind == code(ActionKind::scry_bottom)) move_top_to_bottom(actor());
    if (action.kind == code(ActionKind::surveil_graveyard)) move_library_top(actor(),Zone::graveyard,true);
    if (action.kind == code(ActionKind::scry_order) || action.kind == code(ActionKind::surveil_order))
        reorder_library_prefix(actor(), fields[decision_remaining], action.target, action.kind == code(ActionKind::surveil_order));
    write(decision_remaining, 0);
    if (fields[semantic_frame]) {
        resume_semantic_program();
    } else if (fields[program_counter]) {
        run_spell_program(fields[resolving_card] - 1, fields[program_counter], fields[resolving_target] - 1);
    } else {
        write(decision, code(Decision::priority));
        write(resolving_card, 0);
        write(resolving_controller_override, 0);
        if (fields[resolving_facts]) write_trigger_facts(resolving_facts, 0, {});
    }
    if (fields[decision] == code(Decision::priority)) finish_resolution();
}

void PriorityPosition::apply_optional_effect(PriorityAction action) {
    if (fields[semantic_frame]) {
        auto frame=semantic_state();
        const auto* program=semantic_spec(frame.definition,frame.role,frame.ability);
        if (!program || frame.pc<1 || static_cast<std::size_t>(frame.pc)>=program->code.size())
            throw std::logic_error("R1 invalid binary continuation");
        const auto i=program->code[frame.pc-1];
        if (i.op!=cards::r1::Opcode::choice || i.a!=static_cast<int>(cards::r1::Choice::binary)
                || i.b<0 || i.b>=semantic_local_capacity)
            throw std::logic_error("R1 invalid binary choice");
        frame.locals[i.b]=action.kind==code(ActionKind::accept_effect);
        write_semantic(frame);
        resume_semantic_program();
        if (fields[decision]==code(Decision::priority)) finish_resolution();
        return;
    }
    const Word source = fields[resolving_card] - 1;
    const Word who = resolving_controller();
    const auto facts = read_trigger_facts(resolving_facts);
    const auto& ability = trigger_rule(source, fields[program_counter] - 1, facts.kind);
    const Word revision = fields[resolving_source_revision];
    const Word target = fields[resolving_target] - 1;
    const Word target_revision = fields[resolving_target_revision];
    if (facts.kind) write_trigger_facts(resolving_facts, 0, {});
    write(decision, code(Decision::priority));
    write(resolving_card, 0);
    write(resolving_controller_override, 0);
    write(program_counter, 0);
    write(resolving_source_revision, 0);
    write(resolving_target, 0);
    write(resolving_target_revision, 0);
    if (const auto* branch = ability.counter_choice()) {
        if (action.kind == code(ActionKind::accept_effect)
                && in_zone(source, Zone::battlefield) && fields[layout.revisions + source] == revision)
            add_plus_counters(source, branch->amount);
        else create_tokens(who, {.op=Op::create_tokens, .amount=1, .token=branch->token}, 1);
    } else if (action.kind == code(ActionKind::accept_effect)) {
        if (ability.target.type != Target::none) {
            if (valid_target(ability.target, target, who, live_target_source(source,revision))
                    && (!valid_card(target) || fields[layout.revisions + target] == target_revision)) {
                resolve_targeted_trigger(source, revision, target, ability, who, facts);
            }
        } else {
            ScalarFrame frame{};
            resolve_command(source, revision, sourced_command(source, revision, ability.command, facts), no_target, 0, who, facts, &frame);
            for (const auto& command : ability.continuation) {
                resolve_command(source, revision, sourced_command(source, revision, command, facts), no_target, 0, who, facts, &frame);
            }
        }
        remember_suspended_definition(facts);
    }
    if (fields[decision] == code(Decision::priority)) finish_resolution();
}

/*!
 * @brief Resolve a trigger command for its selected target, using the source incarnation when applicable.
 */
void PriorityPosition::resolve_targeted_trigger(Word source, Word revision, Word target, const Trigger& ability, Word who, TriggerFacts facts, Word subject, Word subject_revision) {
    if (ability.target.optional && target == no_target) {
        if (ability.command.semantic && ability.continuation.empty() && !ability.command.semantic->can_suspend) {
            resolve_semantic_program(*ability.command.semantic,who,source,revision,target,0,0,0,facts,subject,subject_revision);
            return;
        }
        auto apply=[&](const Command& command) {
            if (command.independent_of_target(ability.target.type)) {
                if (command.op == Op::damage && command.player != PlayerSelector::automatic)
                    resolve_command(source, revision, command, no_target, 0, who, facts);
                else resolve_spell_command(source, no_target, command, who);
            }
        };
        apply(ability.command);
        for (const auto& command : ability.continuation) apply(command);
        return;
    }
    switch (ability.command.op) {
    case Op::damage_by_land_count: {
        const auto recipient = target - first_player_target;
        change_life(recipient, -replace_player_damage(source, recipient, land_count(who, definition(source).color), who));
        break;
    }
    case Op::fight_target:
        if (in_zone(source, Zone::battlefield) && fields[layout.revisions+source]==revision)
            fight_creatures(source,target);
        break;
    default: {
        ScalarFrame frame{};
        const auto apply = [&](const Command& command) {
            if (command.op == Op::semantic_program && command.semantic)
                resolve_semantic_program(*command.semantic, who, source, revision, target, 0, 0, 0, facts, subject, subject_revision);
            else if (command.op == Op::damage && command.player != PlayerSelector::automatic)
                resolve_command(source, revision, command, target, 0, who, facts, &frame);
            else resolve_spell_command(source, target, command, who, no_target, &frame);
        };
        apply(ability.command);
        for (const auto& command : ability.continuation) apply(command);
        break;
    }
    }
}


void PriorityPosition::counter_spell(Word target) {
    if (!valid_card(target) || !in_zone(target,Zone::stack) || definition(target).uncounterable) return;
    const auto index=stack_index(target);
    if (index<0) return;
    remove_stack(index);
    move_card(target,Zone::stack,Zone::graveyard);
}

void PriorityPosition::fight_creatures(Word source, Word target) {
    if (!in_zone(source,Zone::battlefield) || !in_zone(target,Zone::battlefield)
            || !is_creature(source) || !is_creature(target)) return;
    if (source==target) {
        const auto k=keywords(source), who=controller_of(source);
        const auto amount=creature_damage_amount(source,source,2*std::max(0,power(source)),who);
        if (amount>0) {
            const bool lethal=apply_creature_damage(source,amount,k&deathtouch);
            if (k&lifelink) gain_life(who,amount);
            if (lethal) one_creature_dies(source,true,k&deathtouch);
        }
        return;
    }
    Word source_power = std::max(0, power(source));
    Word target_power = std::max(0, power(target));
    const DamageContext context{DamageOrigin::noncombat};
    if (fields[player_replacement_count] && has_shared_damage(context)) {
        DamageBatch batch(source, target);
        batch.add(controller_of(target), target, source_power);
        batch.add(controller_of(source), source, target_power);
        rewrite_damage_batch(batch, context);
        visit_damage_batch(batch, [&](const DamagePacket& packet) {
            if (layout.damage_sources) record_damage(packet.source, packet.target, packet.amount);
            if (packet.source == source) source_power = packet.amount;
            else target_power = packet.amount;
        });
    } else {
        source_power = creature_damage_amount(source, target, source_power, controller_of(source));
        target_power = creature_damage_amount(target, source, target_power, controller_of(target));
    }
    const Word source_keywords = keywords(source);
    const Word target_keywords = keywords(target);
    Masks victims{}, deathtouch_victims{};
    if (source_power > 0 && apply_creature_damage(target, source_power, source_keywords & deathtouch)) {
        victims[block(target)] |= bit(target);
        if (source_keywords & deathtouch) deathtouch_victims[block(target)] |= bit(target);
    }
    if (target_power > 0 && apply_creature_damage(source, target_power, target_keywords & deathtouch)) {
        victims[block(source)] |= bit(source);
        if (target_keywords & deathtouch) deathtouch_victims[block(source)] |= bit(source);
    }
    if (source_power > 0 && (source_keywords & lifelink)) gain_life(controller_of(source), source_power);
    if (target_power > 0 && (target_keywords & lifelink)) gain_life(controller_of(target), target_power);
    settle_lethal_moves(victims, deathtouch_victims);
}
