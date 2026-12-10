#pragma once

#include "../engine/priority_state.hpp"

namespace cards::detail {

// Scores public combat declarations for candidate admission. The rules engine
// still resolves the selected declaration and every simulated response.
class CombatOrdering {
    struct Creature {
        Word damage = 0, health = 0, keywords = 0;
        double value = 0;
    };
    struct BlockEstimate {
        Word prevented = 0;
        double loss = 0;

        double penalty() const noexcept { return prevented + loss; }
    };
    std::array<Creature, cards_capacity> creatures{};
    std::array<BlockEstimate, cards_capacity> defenses{};
    std::vector<Word> attackers;
    std::vector<PriorityAction> committed_blocks;
    Word defenders = 0, life = 0;
    bool attacking;

    double score_attack(std::span<const PriorityAction> moves) const noexcept;
    double score_block(std::span<const PriorityAction> moves) const noexcept;

public:
    explicit CombatOrdering(const PriorityPosition& world);
    double score(std::span<const PriorityAction> moves) const noexcept {
        return attacking ? score_attack(moves) : score_block(moves);
    }
};

} // namespace cards::detail
