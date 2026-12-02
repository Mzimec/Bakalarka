/*!
 * @file modular_policy.cpp
 * @brief Implement the native modular agent's decision heuristics.
 *
 * Combines situation-specific heuristics for casting, combat and other native decisions.
 * Scores are expressed from the deciding player's perspective and compared over the current menu.
 */
#include "../engine/priority_state.hpp"

using namespace cards;
using namespace cards::detail;

namespace {
/*!
 * @brief Classify commands the policy usually wants to direct at the opponent.
 */
bool harmful(Command command) noexcept {
    switch (command.op) {
    case Op::damage: case Op::damage_group: case Op::damage_event_subject: case Op::damage_by_land_count:
    case Op::destroy: case Op::destroy_permanent: case Op::destroy_group:
    case Op::counter_and_untap: case Op::force_discard: case Op::force_sacrifice:
    case Op::fight_target: case Op::creature_deals_damage: case Op::change_control:
    case Op::modify_target_by_graveyard_count:
        return true;
    case Op::tap_group:
        return command.group.player == PlayerSelector::opponent || command.group.player == PlayerSelector::bound_player;
    case Op::move_target:
        return command.destination != Zone::battlefield;
    default:
        return false;
    }
}

bool harmful(Command first, std::span<const Command> rest) noexcept {
    return harmful(first) || std::any_of(rest.begin(), rest.end(), [](Command step) { return harmful(step); });
}

int cmc(const Definition& def) noexcept {
    int cost = def.generic_cost + def.colored_cost;
    for (const auto extra : def.extra_mana) cost += extra;
    return cost;
}
}

/*!
 * @brief Keep decision-local planning and attempted-action history for one agent.
 *
 * Uses the live decision to choose which family of heuristics ranks the legal menu.
 */
struct ModularPolicy {
    using Word = cards::detail::Word;
    struct Attempt {
        Word card;
        Word incarnation;
        Word ability;
        auto operator<=>(const Attempt&) const = default;
    };

    std::vector<Attempt> attempted;
    Word last_turn = -1;
    Word last_phase = -1;
    bool block_plan_ready = false;
    std::array<Word, cards_capacity> block_plan;

    /*!
     * @brief Score a legal target according to the effect and the target's value.
     */
    static double target_score(const PriorityPosition& p, Word target, Word who, TargetSpec spec, bool bad) noexcept {
        if (target == no_target) return 0;
        const bool creature = p.valid_card(target) && p.definition_id(target) && p.is_creature(target);
        const auto controller = player_target(target) ? target - first_player_target : p.controller_of(target);
        const bool hostile = spec.relation == Relation::opposing || (bad && spec.relation != Relation::own);
        const bool opposing = controller != who;
        const double threat = opposing && creature ? std::max(0, p.power(target)) + 0.5 * std::max(0, p.toughness(target)) : 0;
        return (opposing == hostile ? 20 : -60) + threat;
    }

    /*!
     * @brief Rank a priority action using the policy's card, cost and board heuristics.
     */
    static double priority_score(const PriorityPosition& p, PriorityAction action, Word who) noexcept {
        const auto kind = static_cast<ActionKind>(action.kind);
        if (kind == ActionKind::pass) return 0;
        if (kind == ActionKind::play_land) return 100;
        if (kind == ActionKind::target_trigger) {
            const Word stack = p.fields[decision_card] - 1;
            const auto index = stack_ability(p.fields[p.layout.stack + stack]);
            const auto& ability = p.trigger_rule(action.card, index, p.stack_source_kind(stack));
            return target_score(p, action.target, who, ability.target, harmful(ability.command, ability.continuation));
        }
        const auto& def = p.definition(action.card);
        if (kind == ActionKind::activate) {
            const auto& ability = def.activations[activation_index(action.ability)];
            return 5 + target_score(p, action.target, who, ability.target, harmful(ability.command));
        }
        if (kind == ActionKind::bind_spell_target) {
            const Word choice = p.fields[draft_mode];
            const Word slot = p.fields[draft_count];
            bool bad = false;
            if (!def.has_target_range()) {
                def.for_each_selected_mode(choice, [&](const SpellMode& mode, int binding) {
                    if (mode.targets.first.type != Target::none && binding == slot) bad = harmful({}, mode.commands);
                });
            }
            return target_score(p, action.target, who, def.spell_binding(choice, slot), bad);
        }

        // Match the modular evaluator's initial preference for creatures and
        // hostile targets, using the native command and target metadata.
        double score = 25;
        if (def.effect == Effect::creature) score += 10 + def.power + def.toughness;
        const bool restriction = def.effect == Effect::aura && def.aura.restrict_combat;
        if (restriction && def.triggers.empty() && def.continuous.empty()
                && p.attached_restricts(action.target, &AuraRule::restrict_combat)) return -1;

        if (def.has_target_range()) {
            const auto count = def.spell_binding_count(action.ability);
            Word own = 0;
            p.for_each_target(def.target, who, [&](Word target) { own += p.controller_of(target) == who; });
            const auto friendly = std::min(count, own);
            return score + friendly * 20 - (count - friendly) * 60;
        }
        bool bad = restriction || (def.effect == Effect::aura && def.aura.skip_untap) || def.effect == Effect::counter
            || harmful(def.paid_command(action.ability), def.spell_commands);
        if (def.effect == Effect::modal) {
            def.for_each_selected_mode(action.ability, [&](const SpellMode& mode, int) {
                bad |= harmful({}, mode.commands);
            });
        }
        const auto targets = def.spell_targets(action.ability);
        return score + target_score(p, action.target, who, targets.first, bad)
            + target_score(p, action.second_target, who, targets.second, bad);
    }

    /*!
     * @brief Estimate whether an attacker can profitably attack into the defending board.
     */
    static bool safe_attack(const PriorityPosition& p, Word attacker, Word opponent) noexcept {
        if (p.power(attacker) <= 0) return false;
        const auto attack = p.keywords(attacker);
        if (attack & unblockable) return true;
        for (int b = 0; b < p.layout.blocks; ++b) {
            auto cards = p.creatures_in_block(b) & p.controller_mask(opponent, b)
                & p.mask(p.layout.zone(Zone::battlefield) + b) & ~p.mask(p.layout.tapped + b);
            for (; cards; cards &= cards - 1) {
                const Word blocker = b * block_bits + std::countr_zero(cards);
                const auto defense = p.keywords(blocker);
                if (!(defense & cant_block) && (!(attack & flying) || (defense & (flying | reach)))
                        && !p.attached_restricts(blocker, &AuraRule::restrict_combat)
                        && p.power(blocker) >= p.toughness(attacker)) return false;
            }
        }
        return true;
    }

    static Word count_lands(const PriorityPosition& p, Word who) noexcept {
        Word lands = 0;
        for (int b = 0; b < p.layout.blocks; ++b) {
            const auto hand = p.mask(p.layout.zone(Zone::hand) + b) & p.owners[who][b];
            for (const auto& color : p.land_masks) lands += std::popcount(hand & color[b]);
        }
        return lands;
    }

    /*!
     * @brief Build and cache a block assignment using a bounded search over legal plans.
     */
    void plan_blocks(const PriorityPosition& p, Word who) {
        const Word current = p.fields[decision_card] - 1;
        std::vector<Word> attackers, blockers;
        for (Word a = p.next_in_mask(p.layout.attackers, no_target); a != no_target;
                a = p.next_in_mask(p.layout.attackers, a)) attackers.push_back(a);
        for (Word b = current; b != no_target; b = p.next_declaration_card(Decision::blockers, b)) {
            blockers.push_back(b);
        }

        std::array<Word, cards_capacity> assigned;
        assigned.fill(no_target);
        for (Word b = p.next_in_mask(p.layout.blockers, no_target); b != no_target;
                b = p.next_in_mask(p.layout.blockers, b)) assigned[b] = p.fields[p.layout.blocking + b] - 1;

        std::array<Word, cards_capacity> powers, toughnesses;
        std::array<bool, cards_capacity> mandatory, forced;
        const auto read_stats = [&](Word card) {
            powers[card] = p.power(card);
            toughnesses[card] = p.toughness(card);
        };
        for (const auto attacker : attackers) {
            read_stats(attacker);
            forced[attacker] = (p.keywords(attacker) & forced_block) != 0;
        }
        for (const auto blocker : blockers) {
            read_stats(blocker);
            mandatory[blocker] = p.must_block(blocker);
        }
        for (Word blocker = 0; blocker < p.layout.capacity; ++blocker) {
            if (assigned[blocker] != no_target) read_stats(blocker);
        }
        const auto can_block = [&](Word blocker, Word attacker) {
            return (!mandatory[blocker] || forced[attacker]) && p.can_block(blocker, attacker);
        };
        const auto score = [&] {
            std::array<Word, cards_capacity> group{};
            std::array<Word, cards_capacity> blocking_power{};
            Word damage = 0, value = 0;
            for (Word blocker = 0; blocker < p.layout.capacity; ++blocker) {
                const auto attacker = assigned[blocker];
                if (attacker == no_target) continue;
                ++group[attacker];
                blocking_power[attacker] += powers[blocker];
                if (powers[attacker] >= toughnesses[blocker]) value -= powers[blocker] + toughnesses[blocker];
            }
            for (const auto attacker : attackers) {
                if (!group[attacker]) damage += std::max(0, powers[attacker]);
                else if (blocking_power[attacker] >= toughnesses[attacker]) value += powers[attacker] + toughnesses[attacker];
            }
            return value - damage * (damage >= p.fields[life + who] ? 8 : 1);
        };

        // Seed the bounded enumeration with mandatory blocks and a greedy
        // proposal, as the Python policy does.
        for (const auto b : blockers) {
            if (!mandatory[b]) continue;
            const auto a = std::find_if(attackers.begin(), attackers.end(), [&](Word a) { return can_block(b, a); });
            if (a != attackers.end()) assigned[b] = *a;
        }
        auto by_power = attackers;
        std::stable_sort(by_power.begin(), by_power.end(), [&](Word a, Word b) { return powers[a] > powers[b]; });
        for (const auto a : by_power) {
            if (std::find(assigned.begin(), assigned.end(), a) != assigned.end()) continue;
            Word best = no_target;
            for (const auto b : blockers) {
                if (assigned[b] == no_target && can_block(b, a)
                        && (best == no_target || powers[b] > powers[best])) best = b;
            }
            if (best != no_target) assigned[best] = a;
        }
        block_plan = assigned;
        Word best_score = score();
        int remaining = 512;
        const auto visit = [&](auto&& recurse, std::size_t next) -> void {
            if (!remaining) return;
            if (next == blockers.size()) {
                --remaining;
                const auto value = score();
                if (value > best_score) {
                    best_score = value;
                    block_plan = assigned;
                }
                return;
            }
            const auto blocker = blockers[next];
            if (!mandatory[blocker]) {
                assigned[blocker] = no_target;
                recurse(recurse, next + 1);
            }
            for (const auto attacker : attackers) {
                if (!remaining) break;
                if (!can_block(blocker, attacker)) continue;
                assigned[blocker] = attacker;
                recurse(recurse, next + 1);
            }
        };
        visit(visit, 0);
        block_plan_ready = true;
    }

    /*!
     * @brief Choose a legal action for the current prompt and update policy memory.
     *
     * Ranks the current legal choices and returns the selected native action.
     */
    bool choose(const PriorityPosition& p, PriorityAction& output) {
        const auto who = p.actor();
        if (who == no_target) return false;
        if (last_turn != p.fields[turn] || last_phase != p.fields[phase]) {
            attempted.clear();
            block_plan_ready = false;
            last_turn = p.fields[turn];
            last_phase = p.fields[phase];
        }
        const auto request = p.current_decision();
        if (request == Decision::attackers) {
            const Word card = p.fields[decision_card] - 1;
            const bool attack = safe_attack(p, card, 1 - who);
            output = {code(attack ? ActionKind::attack : ActionKind::skip_combat_card), card,
                      attack ? first_player_target + 1 - who : no_target};
            return true;
        }
        if (request == Decision::blockers) {
            if (!block_plan_ready) plan_blocks(p, who);
            const Word current = p.fields[decision_card] - 1;
            const Word target = block_plan[current];
            output = {code(target == no_target ? ActionKind::skip_combat_card : ActionKind::block), current, target};
            return true;
        }
        const auto key = [&](PriorityAction action) -> Attempt {
            const bool cast = action.kind == code(ActionKind::cast);
            const auto& def = p.definition(action.card);
            const Word ability = cast ? -1 - (!def.mode_combinations.empty() ? cast_mode(action.ability) : 0)
                : activation_index(action.ability);
            return {action.card, action.card >= p.layout.roster ? p.fields[p.layout.revisions + action.card] : 0, ability};
        };
        const bool mulligan = request == Decision::mulligan && p.fields[mulligans + who] < 2
            && [&] { const auto lands = count_lands(p, who); return lands < 2 || lands > 5; }();
        bool found = false;
        double best = 0.0;
        int best_x = -1;
        p.enumerate_sampled_search([&](PriorityAction action) {
            const auto kind = static_cast<ActionKind>(action.kind);
            const bool ability = kind == ActionKind::cast || kind == ActionKind::activate;
            const int x = ability ? payment_x(kind == ActionKind::cast ? action.ability : activation_payment(action.ability)) : 0;
            if (ability && (x > 8 || std::find(attempted.begin(), attempted.end(), key(action)) != attempted.end())) return;
            double score = 0;
            if (kind == ActionKind::pass || kind == ActionKind::play_land || ability
                    || kind == ActionKind::target_trigger || kind == ActionKind::bind_spell_target) {
                score = priority_score(p, action, who);
            } else if (kind == ActionKind::discard || kind == ActionKind::put_on_bottom) {
                score = cmc(p.definition(action.card));
            } else if (kind == ActionKind::choose_starter) {
                score = action.target == first_player_target + who;
            } else if (kind == ActionKind::keep || kind == ActionKind::mulligan) {
                score = (kind == ActionKind::mulligan) == mulligan;
            }
            // Prefer a pass to an equally valued voluntary action. An ability's
            // X proposals are considered largest first, as in ParameterPolicy.
            if (!found || score > best || (score == best && (kind == ActionKind::pass
                    || (ability && action.card == output.card && action.kind == output.kind
                        && x > best_x && key(action) == key(output))))) {
                output = action;
                best = score;
                best_x = x;
                found = true;
            }
        });
        if (found && (output.kind == code(ActionKind::cast) || output.kind == code(ActionKind::activate))) {
            attempted.push_back(key(output));
        }
        return found;
    }
};

extern "C" {
ModularPolicy* cards_modular_create() noexcept {
    try { return new ModularPolicy; } catch (...) { return nullptr; }
}

void cards_modular_destroy(ModularPolicy* policy) noexcept { delete policy; }

/*!
 * @brief Chooses an action for the current position through the opaque policy handle.
 */
int cards_modular_choose(ModularPolicy* policy, const PriorityPosition* position, PriorityAction* output) noexcept {
    if (!policy || !position || !output || position->fields[closed]) return 0;
    try {
        return policy->choose(*position, *output) && position->legal(*output);
    } catch (...) {
        return 0;
    }
}
}
