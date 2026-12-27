/*!
 * @file mana.cpp
 * @brief Plan payment using the existing mana pool and eligible mana abilities.
 *
 * Plans a payment against the available pool and legal mana-producing permanents.
 * A payment plan can be tested for legality before the caller applies its resource changes.
 */
#include "engine/priority_state.hpp"

#include <numeric>
#include <set>
#include <utility>

using namespace cards;
using namespace cards::detail;

namespace {
using Pool = std::array<Word, color_count>;

/*!
 * @brief Represent the available color choices and yield of one source.
 *
 * Holds the output alternatives for a single permanent. The signature groups
 * sources that offer the same mana choices to the payment planner.
 */
struct Source {
    Word card;
    std::array<std::uint8_t, color_count> output{};
    Word choices = 0;
    Word maximum = 0;
    std::uint64_t signature = 0;
};

/*!
 * @brief Attempt to pay colored requirements followed by generic mana from a working pool.
 * The scratch pool may be modified even when the payment fails.
 */
bool consume_mana(Pool& pool, const ManaCost& cost) noexcept {
    for (int color = 0; color < color_count; ++color) {
        pool[color] -= cost.required(color);
        if (pool[color] < 0) return false;
    }
    Word generic = cost.generic;
    for (int color = 0; generic && color < color_count; ++color) {
        const auto spent = std::min(generic, pool[color]);
        pool[color] -= spent;
        generic -= spent;
    }
    return generic == 0;
}
}

bool PriorityPosition::search_payment_request(PriorityAction action, ManaCost& cost, Word& reserved) const noexcept {
    if (current_decision() != Decision::priority || fields[phase] == code(Phase::pregame)
            || !(fields[menu_flags] & MenuFlag::offer_mana) || has_replacements()) return false;
    reserved = no_target;
    if (action.kind == code(ActionKind::cast)) {
        cost = spell_cost(actor(), definition(action.card), cards::cast_payment(action.ability));
    } else if (action.kind == code(ActionKind::activate)) {
        const auto& ability = definition(action.card).activations[cards::activation_index(action.ability)];
        if (ability.mana) return false;
        reserved = ability.tap ? action.card : no_target;
        cost = cards::payment_cost(ability.cost, ability.payments, cards::activation_payment(action.ability));
    } else {
        return false;
    }
    return cost.generic || cost.colored || cost.multicolored();
}

/*!
 * @brief Generate bounded, executable payment alternatives for one cast or activation.
 *
 * The search walker ranks and prunes the resulting complete actions. A proposal
 * enters that menu only if its sources are legal in sequence and its pool alone
 * pays the cost. The ordinary payer stays responsible for cost settlement.
 */
std::vector<PriorityPosition::SearchManaPayment> PriorityPosition::search_mana_payments(
        PriorityAction action, std::uint32_t seed, bool score_sources) {
    constexpr std::size_t max_alternatives = 64;
    constexpr int visit_budget = 256;
    struct Option {
        PriorityAction action;
        Word color, amount;
    };
    struct PaymentSource {
        std::vector<Option> options;
        double penalty;
        bool interchangeable_land;
    };
    std::vector<SearchManaPayment> results;
    ManaCost cost{};
    Word reserved;
    if (!search_payment_request(action, cost, reserved)) return results;
    const Word who = actor();
    const auto get_pool = [&] {
        Pool pool{};
        for (int c = 0; c < color_count; ++c) pool[c] = fields[mana + 2 * c + who];
        return pool;
    };
    const auto starting_pool = get_pool();
    auto scratch_pool = starting_pool;
    if (consume_mana(scratch_pool, cost)) return results;

    // Keep source identity when attached or layered effects can name a slot.
    bool distinguish_land_outcomes = fields[layer_change_count] || fields[type_layer_count] || fields[dynamic_type_count]
        || std::any_of(fields.begin() + layout.attached, fields.begin() + layout.attached + fields[card_count],
                       [](Word host) { return host != 0; });
    const auto ordinary_land = [&](Word card) {
        const auto kind = static_cast<CardKind>(definition_id(card));
        const bool basic = kind == CardKind::plains || kind == CardKind::island || kind == CardKind::swamp
            || kind == CardKind::mountain || kind == CardKind::forest;
        return basic && !copied_kind(card) && controller_of(card) == owner_of(card)
            && !fields[layout.counters + card] && !fields[layout.temporary + card]
            && (!layout.untap_storage || !has_bit(layout.skip_untap, card)) && !mana_source_threatened(card);
    };
    const bool may_merge_lands = !distinguish_land_outcomes;
    std::vector<PaymentSource> sources;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask candidates = mana_creatures[b] & mask(layout.zone(Zone::battlefield) + b)
            & controller_mask(who, b) & ~mask(layout.tapped + b);
        for (int c = 0; c < color_count; ++c) candidates |= untapped_lands(who, c, b);
        for (; candidates; candidates &= candidates - 1) {
            const Word card = b * block_bits + std::countr_zero(candidates);
            if (card == reserved) continue;
            const auto& def = definition(card);
            const bool interchangeable = def.land() && may_merge_lands && ordinary_land(card);
            PaymentSource source{{}, score_sources && !def.land() ? permanent_value(card, true) : 0.0, interchangeable};
            if (def.intrinsic_land_mana()) {
                distinguish_land_outcomes |= !interchangeable;
                const PriorityAction tap{code(ActionKind::tap_mana), card, no_target};
                if (legal(tap)) source.options.push_back({tap, static_cast<Word>(def.color), 1});
            } else {
                for (Word i = 0; i < static_cast<Word>(def.activations.size()); ++i) {
                    const auto& ability = def.activations[i];
                    if (!ability.mana || !ability.tap || ability.cost.generic || ability.cost.colored
                            || ability.cost.multicolored() || !ability.payments.empty()
                            || ability.requires_sacrifice()) continue;
                    const PriorityAction use{code(ActionKind::activate), card, no_target, i};
                    if (legal(use)) {
                        source.options.push_back({use, static_cast<Word>(ability.mana.color), produced_mana(who, ability.mana)});
                    }
                }
            }
            if (!source.options.empty()) sources.push_back(std::move(source));
        }
    }
    if (sources.empty() || (sources.size() == 1 && sources[0].options.size() == 1)) return results;
    if (std::ranges::all_of(sources, [&](const auto& source) {
        return source.interchangeable_land && source.options.front().color == sources.front().options.front().color;
    })) return results;

    // Same floating mana, remaining lands by color, and tapped mana creatures
    // are treated as the same payment result in this bounded search menu.
    const auto signature = [&] {
        std::array<Word, 2 * color_count + block_count> outcome{};
        for (int c = 0; c < color_count; ++c) {
            outcome[c] = fields[mana + 2 * c + who];
            for (int b = 0; b < layout.blocks; ++b) outcome[color_count + c] += std::popcount(untapped_lands(who, c, b));
        }
        for (int b = 0; b < layout.blocks; ++b) {
            outcome[2 * color_count + b] = std::bit_cast<Word>(mana_creatures[b] & mask(layout.tapped + b));
        }
        return std::pair{outcome, distinguish_land_outcomes ? key : std::uint64_t{0}};
    };
    const auto mark = changes.size();
    const auto saved_key = key;
    pay_mana(who, cost, reserved);
    std::set seen{signature()};
    restore(mark, saved_key);
    std::set<std::vector<std::pair<Word, Word>>> tried;
    std::vector<PriorityAction> path;
    std::vector<std::size_t> order(sources.size());
    std::iota(order.begin(), order.end(), 0);
    if (score_sources) std::ranges::stable_sort(order, {}, [&](std::size_t ix) { return sources[ix].penalty; });

    const auto add = [&](double penalty) {
        std::vector<std::pair<Word, Word>> id;
        for (const auto& source : path) id.emplace_back(source.card, source.ability);
        std::ranges::sort(id);
        if (!tried.insert(std::move(id)).second) return;
        bool valid = true;
        for (const auto& source : path) {
            if (!legal(source)) {
                valid = false;
                break;
            }
            apply_legal(source);
        }
        auto pool = get_pool();
        if (valid && consume_mana(pool, cost) && legal(action)) {
            pay_mana(who, cost, reserved);
            if (seen.insert(signature()).second) results.push_back({path, -penalty});
        }
        restore(mark, saved_key);
    };

    std::uint32_t cursor = 0;
    // Search a preferred order and two seeded permutations so a long tail of
    // equivalent basic lands cannot consume all work ahead of other colors.
    for (int pass = 0; pass < 3 && results.size() < max_alternatives; ++pass) {
        if (pass || !score_sources) {
            for (std::size_t i = order.size(); i > 1; --i) {
                std::swap(order[i - 1], order[bounded_random(seed, cursor, static_cast<Word>(i))]);
            }
        }
        std::vector<Pool> available(order.size() + 1);
        for (std::size_t i = order.size(); i-- > 0;) {
            Pool output{};
            for (const auto& option : sources[order[i]].options) {
                output[option.color] = std::max(output[option.color], option.amount);
            }
            for (int c = 0; c < color_count; ++c) available[i][c] = available[i + 1][c] + output[c];
        }
        int remaining = visit_budget;
        const auto visit = [&](auto&& recurse, std::size_t start, Pool pool, double penalty) -> void {
            if (!remaining || results.size() == max_alternatives) return;
            --remaining;
            auto paid = pool;
            if (consume_mana(paid, cost)) {
                add(penalty);
                return;
            }
            if (path.size() == 24) return;
            auto total = pool;
            for (int c = 0; c < color_count; ++c) total[c] += available[start][c];
            if (!consume_mana(total, cost)) return;
            std::array<bool, color_count> used_lands{};
            for (std::size_t i = start; i < order.size() && remaining && results.size() < max_alternatives; ++i) {
                const auto& source = sources[order[i]];
                if (source.interchangeable_land && std::exchange(used_lands[source.options.front().color], true)) continue;
                for (const auto& option : source.options) {
                    if (pool[option.color] >= cost.required(option.color) + cost.generic
                            || pool[option.color] + option.amount > pool_limit) continue;
                    path.push_back(option.action);
                    pool[option.color] += option.amount;
                    recurse(recurse, i + 1, pool, penalty + source.penalty + 0.05);
                    pool[option.color] -= option.amount;
                    path.pop_back();
                }
            }
        };
        visit(visit, 0, starting_pool, 0.0);
        if (remaining) break; // An exhaustive traversal already found every result.
    }
    return results;
}

/*!
 * @brief Compute the output of a mana ability, including its conditional bonus.
 */
Word PriorityPosition::produced_mana(Word actor, ManaProduction production) const noexcept {
    return production.enhanced_amount && player_controls_power(actor, production.power_threshold)
        ? production.enhanced_amount : production.amount;
}

/*!
 * @brief Find a payment without mutating the position.
 * Try the pool first, then search eligible sources with increasing tap budgets.
 * @param reserved Source excluded from the plan, such as a card tapped for a separate cost.
 * @param result Payment sources and remaining pool when planning succeeds.
 */
bool PriorityPosition::plan_mana(Word actor, ManaCost cost, Word reserved, ManaPayment& result) const noexcept {
    Pool current;
    for (int color = 0; color < color_count; ++color) current[color] = fields[mana + 2 * color + actor];
    result.pool = current;
    if (consume_mana(result.pool, cost)) return true;

    std::array<Source, cards_capacity> sources;
    Word count = 0;
    bool has_creature_source = false;
    for (int b = 0; b < layout.blocks; ++b) {
        Mask available = mana_creatures[b] & mask(layout.zone(Zone::battlefield) + b)
            & controller_mask(actor, b) & ~mask(layout.tapped + b);
        for (int color = 0; color < color_count; ++color) available |= untapped_lands(actor, color, b);
        for (; available; available &= available - 1) {
            const Word card = b * block_bits + std::countr_zero(available);
            if (card == reserved || abilities_suppressed(card)) continue;
            const auto& def = definition(card);
            Source source{card};
            if (def.intrinsic_land_mana()) {
                source.output[static_cast<int>(def.color)] = 1;
            } else {
                if (!can_pay_tap_cost(card)) continue;
                for (const auto& ability : def.activations) {
                    if (!ability.mana || !ability.tap || ability.cost.generic || ability.cost.colored
                            || ability.cost.multicolored() || !ability.payments.empty()
                            || ability.requires_sacrifice() || !can_use_activation(card, actor, ability)) continue;
                    const auto color = static_cast<int>(ability.mana.color);
                    source.output[color] = static_cast<std::uint8_t>(produced_mana(actor, ability.mana));
                }
                has_creature_source = true;
            }
            for (int color = 0; color < color_count; ++color) {
                source.choices += source.output[color] != 0;
                source.maximum = std::max(source.maximum, static_cast<Word>(source.output[color]));
                source.signature |= static_cast<std::uint64_t>(source.output[color]) << (8 * color);
            }
            if (source.choices) sources[count++] = source;
        }
    }
    if (!has_creature_source) return false;  // Keep the direct basic-land payment path.

    // Try fixed-color sources first. For bundles, minimize the number of taps
    // by searching lower activation budgets before larger ones.
    std::sort(sources.begin(), sources.begin() + count, [](const Source& a, const Source& b) {
        if (a.choices != b.choices) return a.choices < b.choices;
        if (a.maximum != b.maximum) return a.maximum > b.maximum;
        return a.card < b.card;
    });
    // Precompute optimistic bounds for the unused sources to prune impossible branches.
    std::array<Pool, cards_capacity + 1> upper{};
    std::array<Word, cards_capacity + 1> total{}, largest{};
    for (Word i = count; i-- > 0;) {
        for (int color = 0; color < color_count; ++color) {
            upper[i][color] = upper[i + 1][color] + sources[i].output[color];
        }
        total[i] = total[i + 1] + sources[i].maximum;
        largest[i] = std::max(largest[i + 1], sources[i].maximum);
    }
    Word cost_size = cost.generic;
    for (int color = 0; color < color_count; ++color) cost_size += cost.required(color);
    const auto search = [&](auto&& self, Word first, Word budget, Word selected) noexcept -> bool {
        auto remaining_pool = current;
        if (consume_mana(remaining_pool, cost)) {
            result.size = selected;
            result.pool = remaining_pool;
            return true;
        }
        if (!budget || first == count) return false;
        Word existing = 0, colored_deficit = 0;
        for (int color = 0; color < color_count; ++color) {
            if (current[color] + upper[first][color] < cost.required(color)) return false;
            existing += current[color];
            colored_deficit += std::max(0, cost.required(color) - current[color]);
        }
        const auto lower = std::max(cost_size - existing, colored_deficit);
        if (std::min(total[first], budget * largest[first]) < lower) return false;

        // Explore one representative of each equivalent output at this search depth.
        std::array<std::uint64_t, cards_capacity> equivalent;
        Word distinct = 0;
        for (Word i = first; i < count; ++i) {
            const auto& source = sources[i];
            if (std::find(equivalent.begin(), equivalent.begin() + distinct, source.signature)
                    != equivalent.begin() + distinct) continue;
            equivalent[distinct++] = source.signature;
            for (int color = 0; color < color_count; ++color) {
                if (!source.output[color] || current[color] >= cost.required(color) + cost.generic) continue;
                current[color] += source.output[color];
                result.sources[selected] = source.card;
                result.colors[selected] = static_cast<std::uint8_t>(color);
                result.amounts[selected] = source.output[color];
                if (self(self, i + 1, budget - 1, selected + 1)) return true;
                current[color] -= source.output[color];
            }
        }
        return false;
    };
    for (Word budget = 1; budget <= std::min(cost_size, count); ++budget) {
        if (search(search, 0, budget, 0)) return true;
    }
    return false;
}
