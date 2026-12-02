/*!
 * @file mana.cpp
 * @brief Plan payment using the existing mana pool and eligible mana abilities.
 *
 * Plans a payment against the available pool and legal mana-producing permanents.
 * A payment plan can be tested for legality before the caller applies its resource changes.
 */
#include "engine/priority_state.hpp"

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
            if (def.land()) {
                source.output[static_cast<int>(def.color)] = 1;
            } else {
                if (!can_pay_tap_cost(card)) continue;
                for (const auto& ability : def.activations) {
                    if (!ability.mana) continue;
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
