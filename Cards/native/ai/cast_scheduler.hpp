#pragma once

#include "priority.hpp"

#include <optional>

namespace cards::detail {

/*!
 * @brief A seat's optional, single commitment to cast a permanent after combat.
 *
 * A commitment can replace another search only at an uncontested priority
 * decision. Combat choices and reactions still go through their normal chooser.
 */
class CastScheduler {
public:
    template<class Enumerate>
    std::optional<PriorityAction> reuse(const PositionImage& image, Enumerate enumerate) {
        if (!pending || image.decision != code(Decision::priority) || image.stack_size || image.pending_size
                || image.replacement.decision || image.turn != pending->turn || image.priority != pending->owner) return {};
        const bool at_destination = image.phase == code(Phase::postcombat_main);
        if (!at_destination && image.phase != code(Phase::precombat_main)) return {};
        bool offers_cast = false, offers_pass = false, competing = false;
        enumerate([&](PriorityAction action) {
            if (action == pending->action) offers_cast = true;
            else if (action == pass) offers_pass = true;
            // These raw UI actions are omitted by the sampled agent on an empty stack.
            else if (action.kind != code(ActionKind::tap_mana) && action.kind != code(ActionKind::concede)) competing = true;
        });
        if (at_destination && (!offers_cast || competing)) pending.reset();
        if (!offers_cast || !offers_pass || competing) return {};
        return at_destination ? pending->action : pass;
    }

    PriorityAction schedule(const PriorityPosition* position, const PositionImage& image,
                            const SearchKnowledge& knowledge, PriorityAction chosen) {
        if (image.phase != code(Phase::precombat_main) || image.active != image.priority
                || image.decision != code(Decision::priority) || image.stack_size || image.pending_size
                || image.replacement.decision || chosen.kind != code(ActionKind::cast)
                || chosen.card < 0 || chosen.card >= image.card_count) return chosen;
        const auto& source = image.cards[chosen.card];
        if (source.zone != code(Zone::hand) || source.owner != image.active) return chosen;
        if (pending) return pending->action == chosen ? pass : chosen;
        if (!cards_priority_can_defer_cast(position, &knowledge, chosen)) return chosen;
        pending = Commitment{chosen, source.revision, image.turn, image.active};
        return pass;
    }

    void observe(PriorityAction action, const PositionImage& before, const PositionImage& after) {
        if (!pending) return;
        auto& plan = *pending;
        // The timing probe compares declarations for both sides. A block alone
        // can keep the cast in reserve while the usual chooser handles responses.
        const bool combat_choice = action.kind == code(ActionKind::attack)
            || action.kind == code(ActionKind::skip_combat_card)
            || action.kind == code(ActionKind::block) || action.kind == code(ActionKind::assign_damage);
        plan.was_blocked |= action.kind == code(ActionKind::block);
        const bool ordinary_combat = before.phase >= code(Phase::declare_attackers) && before.phase <= code(Phase::combat_damage);
        const bool changed_life = before.life[0] != after.life[0] || before.life[1] != after.life[1];
        const bool changed_rules = after.stack_size || after.pending_size || after.replacement.decision
            || before.card_count != after.card_count || before.dynamic_type_count != after.dynamic_type_count
            || before.library_top[0] != after.library_top[0] || before.library_top[1] != after.library_top[1]
            || before.layer_change_count != after.layer_change_count
            || before.zone_replacement_count != after.zone_replacement_count
            || before.player_replacement_count != after.player_replacement_count
            || (changed_life && (!ordinary_combat || plan.was_blocked));
        const bool source_changed = plan.action.card >= after.card_count
            || after.cards[plan.action.card].zone != code(Zone::hand)
            || after.cards[plan.action.card].revision != plan.revision;
        if (after.closed || after.turn != plan.turn || after.active != plan.owner || after.phase > code(Phase::postcombat_main)
                || (action != pass && !combat_choice) || changed_rules || source_changed) {
            pending.reset();
            return;
        }
        // Check board changes once when damage is dealt, including a damage step
        // that ends in priority only after the last manual assignment.
        const bool damage_step = after.phase == code(Phase::first_combat_damage) || after.phase == code(Phase::combat_damage);
        if (plan.was_blocked && damage_step
                && (before.phase != after.phase || before.decision == code(Decision::combat_damage))
                && battlefield_changed(before, after)) {
            pending.reset();
        }
    }

    bool has_commitment() const noexcept { return pending.has_value(); }

private:
    template<class Enum>
    static constexpr int code(Enum value) { return static_cast<int>(value); }
    static constexpr PriorityAction pass{static_cast<int>(ActionKind::pass), no_target, no_target};

    static bool battlefield_changed(const PositionImage& before, const PositionImage& after) noexcept {
        for (int slot = 0; slot < before.card_count; ++slot) {
            const auto& old = before.cards[slot];
            const auto& current = after.cards[slot];
            if (old.zone != code(Zone::battlefield) && current.zone != code(Zone::battlefield)) continue;
            // Marked damage is expected. Losing a permanent, counters, control
            // or an attachment can make committing to this cast a poor choice.
            if (old.zone != current.zone || old.revision != current.revision || old.kind != current.kind
                    || old.copied_kind != current.copied_kind || old.plus_counters != current.plus_counters
                    || old.control_changed != current.control_changed || old.attached_to != current.attached_to) return true;
        }
        return false;
    }

    struct Commitment {
        PriorityAction action;
        int revision, turn, owner;
        bool was_blocked = false;
    };
    std::optional<Commitment> pending;
};

} // namespace cards::detail
