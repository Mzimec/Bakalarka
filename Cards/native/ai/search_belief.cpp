/*!
 * @file search_belief.cpp
 * @brief Maintain known card locations and sample hidden slots for search.
 *
 * Builds candidate library and hand assignments from the search knowledge and root position.
 * Each sample gives the simulator a concrete hidden state while preserving known information.
 */
#include "../engine/priority_state.hpp"

using namespace cards::detail;

namespace {
/*!
 * @brief Hold the sampled card order used to rebuild a library.
 *
 * Tracks the sequence of slot IDs currently in one seat's library.
 */
struct LibraryOrder {
    std::array<Word, cards_capacity> slots;
    Word size = 0;
};

LibraryOrder library_order(const PositionImage& image, Word owner) noexcept {
    LibraryOrder result{};
    for (Word slot = image.library_top[owner]; slot != no_target; slot = image.cards[slot].next_in_library) {
        result.slots[result.size++] = slot;
    }
    return result;
}

bool in_hand(const PositionImage& image, Word slot) noexcept {
    return image.cards[slot].zone == code(Zone::hand);
}

bool still_in_library(const PositionImage& image, Word slot) noexcept {
    return image.cards[slot].zone == code(Zone::library);
}

/*!
 * @brief Resample one player's unknown hand and library slots subject to the observer's knowledge.
 *
 * Assigns candidate hidden cards to one seat while respecting the known hand and library portions.
 */
bool sample_player(PositionImage& image, Word owner, Word observer,
                   const SampledSearchConfig& config, std::uint32_t& cursor,
                   std::span<const Word> observed_draws) noexcept {
    const auto original = library_order(image, owner);
    Word top = 0, bottom = 0;
    if (owner == observer) {
        top = config.knowledge.library_top[owner];
        bottom = config.knowledge.library_bottom[owner];
        if (top < 0 || bottom < 0 || top > original.size || bottom > original.size - top) return false;
        if (!image.replacement.decision && (image.decision == code(Decision::scry) || image.decision == code(Decision::surveil))
                && owner == override_controller(image.cards[image.resolving_card-1].owner,image.resolving_controller_override)) {
            top = std::max(top, image.decision_remaining);
        }
        bottom = std::min(bottom, original.size - top);
    }

    // A searching player knows the available multiset and their draft, not the order.
    if (image.decision == code(Decision::library_search)
            && owner == override_controller(image.cards[image.resolving_card-1].owner, image.resolving_controller_override)) {
        if (owner == observer) {
            if (!observed_draws.empty()) return false;
            const auto* query = library_search_spec_for_image(image);
            if (!query) return false;
            top = std::max(top, std::min(original.size, static_cast<Word>(query->look_count)));
            bottom = std::min(bottom, original.size - top);
            auto shuffled = original;
            for (Word i = original.size - bottom - 1; i > top; --i)
                std::swap(shuffled.slots[i], shuffled.slots[top + bounded_random(config.seed, cursor, i - top + 1)]);
            for (Word i = 0; i < shuffled.size; ++i)
                image.cards[shuffled.slots[i]].next_in_library = i + 1 < shuffled.size ? shuffled.slots[i+1] : no_target;
            image.library_top[owner] = shuffled.size ? shuffled.slots[0] : no_target;
            return true;
        }
        // Never reconstruct another player's unobserved, partially selected query.
        for (Word i = 0; i < original.size; ++i)
            if (image.cards[original.slots[i]].discard_selected) return false;
    }
    std::array<bool, cards_capacity> known{};
    for (Word i = 0; i < top; ++i) known[original.slots[i]] = true;
    for (Word i = original.size - bottom; i < original.size; ++i) known[original.slots[i]] = true;
    const auto expose_hand = [&](Word slot) {
        if (slot >= 0 && slot < image.card_count && in_hand(image, slot)) known[slot] = true;
    };
    for (Word i = 0; i < image.stack_size; ++i) {
        const auto& item = image.stack[i];
        expose_hand(item.card);
        expose_hand(item.target);
        expose_hand(item.second_target - 1);
        expose_hand(item.event_subject);
    }
    for (Word i = 0; i < image.pending_size; ++i) {
        expose_hand(image.pending[i].card);
        expose_hand(image.pending[i].event_subject);
    }
    expose_hand(image.resolving_card - 1);
    expose_hand(image.resolving_target - 1);
    if (image.replacement.decision && image.replacement.origin == static_cast<Word>(ReplacementOrigin::action)) {
        const auto kind = static_cast<ActionKind>(image.replacement.action[0]);
        if (kind == ActionKind::cast || kind == ActionKind::activate) {
            expose_hand(image.replacement.action[1]);
            expose_hand(image.replacement.action[5]);
        }
    }
    std::array<Word, cards_capacity> slots{}, kinds{};
    Word size = 0, hand = 0;
    for (Word slot = 0; slot < image.card_count; ++slot) {
        const auto& row = image.cards[slot];
        if (row.owner != owner || known[slot]) continue;
        if (!still_in_library(image, slot)) {
            const bool public_hand = config.knowledge.public_hand[block(slot)] & bit(slot);
            if (owner == observer || public_hand || !in_hand(image, slot)) continue;
            ++hand;
        }
        slots[size] = slot;
        kinds[size++] = row.kind;
    }

    // Only the unseen multiset and the counts of unknown slots survive conditioning.
    std::sort(kinds.begin(), kinds.begin() + size);
    Word fixed = 0;
    if (observed_draws.size() > static_cast<std::size_t>(original.size)) return false;
    for (Word rank = 0; rank < static_cast<Word>(observed_draws.size()); ++rank) {
        const Word kind = observed_draws[rank];
        if (rank < top || rank >= original.size - bottom) {
            if (image.cards[original.slots[rank]].kind != kind) return false;
        } else {
            auto card = std::find(kinds.begin() + fixed, kinds.begin() + size, kind);
            if (card == kinds.begin() + size) return false;
            std::iter_swap(kinds.begin() + fixed++, card);
        }
    }
    for (Word i = size - 1; i > fixed; --i) {
        std::swap(kinds[i], kinds[fixed + bounded_random(config.seed, cursor, i - fixed + 1)]);
    }
    Word draft = 0;
    if (owner != observer && image.decision == code(Decision::bottom)) {
        const auto start = owner * image.opening_hand_size;
        while (draft < image.opening_hand_size && image.bottom_draft[start + draft]) ++draft;
        if (draft > hand) return false;
        for (Word i = 0; i < draft; ++i) image.bottom_draft[start + i] = slots[i] + 1;
    }
    for (Word i = 0; i < size; ++i) {
        auto& row = image.cards[slots[i]];
        row.kind = kinds[i];
        row.zone = code(i < hand ? Zone::hand : Zone::library);
        row.revision = i < hand ? 1 : 0;
        row.next_in_library = no_target;
    }

    Word next = bottom ? original.slots[original.size - bottom] : no_target;
    const auto prepend = [&](Word slot) {
        image.cards[slot].next_in_library = next;
        next = slot;
    };
    for (Word i = size; i > hand; --i) prepend(slots[i - 1]);
    for (Word i = top; i > 0; --i) prepend(original.slots[i - 1]);
    image.library_top[owner] = next;
    return true;
}
}

/*!
 * @brief Write a determinization into a detached position image.
 *
 * Samples both seats from a seed cursor supplied by the caller so repeated attempts use distinct draws.
 */
bool cards::detail::sample_hidden_cards(PositionImage& image, Word observer, const SampledSearchConfig& config,
                                       std::uint32_t& cursor, std::span<const Word> observed_draws) noexcept {
    if (!sample_player(image, observer, observer, config, cursor, observed_draws)
            || !sample_player(image, 1 - observer, observer, config, cursor, {})) return false;
    image.random_seed = std::bit_cast<Word>(static_cast<std::uint32_t>(random_word(config.seed, std::bit_cast<Word>(cursor++))));
    image.random_cursor = 0;
    return true;
}

/*!
 * @brief Update tracked known locations after a real action using the before and after images.
 *
 * Retains publicly revealed cards in hand and updates the known ends of each
 * player's library as cards move.
 */
void cards_priority_update_knowledge(SearchKnowledge* knowledge, const PositionImage* before,
                                     PriorityAction action, const PositionImage* after) noexcept {
    if (!knowledge || !before || !after) return;
    if (after->replacement.decision) return;
    if (before->replacement.decision && before->replacement.origin == static_cast<Word>(ReplacementOrigin::action)) {
        std::array<Word, 6> words;
        std::copy_n(before->replacement.action, words.size(), words.begin());
        action = std::bit_cast<PriorityAction>(words);
    }
    const auto* search = library_search_spec_for_image(*before);
    const bool completed_search = search && (action.kind == code(ActionKind::search_finish)
        || (action.kind == code(ActionKind::search_select) && before->decision_remaining == 1));
    for (Word slot = 0; slot < after->card_count; ++slot) {
        auto& public_hand = knowledge->public_hand[block(slot)];
        if (!in_hand(*after, slot)) {
            public_hand &= ~bit(slot);
        } else if (slot < before->card_count && (public_zone(static_cast<Zone>(before->cards[slot].zone))
                || (completed_search && search->reveal && before->cards[slot].zone == code(Zone::library)
                    && (before->cards[slot].discard_selected || (action.kind == code(ActionKind::search_select) && action.card == slot))))) {
            public_hand |= bit(slot);
        }
    }
    for (Word owner = 0; owner < 2; ++owner) {
        auto& top = knowledge->library_top[owner];
        auto& bottom = knowledge->library_bottom[owner];
        if (completed_search && owner == override_controller(before->cards[before->resolving_card-1].owner, before->resolving_controller_override)) {
            if (search->look_count && !search->remaining_bottom_random) {
                const auto original = library_order(*before, owner);
                const auto updated = library_order(*after, owner);
                const Word viewed = std::min(original.size, std::max(top, static_cast<Word>(search->look_count)));
                std::array<bool, cards_capacity> known_prefix{};
                for (Word i = 0; i < viewed; ++i) known_prefix[original.slots[i]] = true;
                top = 0;
                while (top < updated.size && known_prefix[updated.slots[top]]) ++top;
                Word retained_bottom = 0;
                for (Word i = original.size - 1, j = updated.size - 1;
                     i >= original.size - bottom && j >= top && i >= 0; --i) {
                    if (!still_in_library(*after, original.slots[i])) continue;
                    if (updated.slots[j] != original.slots[i]) break;
                    ++retained_bottom; --j;
                }
                bottom = retained_bottom;
            } else top = bottom = 0;
            continue;
        }
        if (before->mulligans[owner] != after->mulligans[owner]) {
            top = bottom = 0;
            continue;
        }
        const auto original = library_order(*before, owner);
        top = std::clamp(top, Word{0}, original.size);
        bottom = std::clamp(bottom, Word{0}, original.size - top);
        if ((before->decision == code(Decision::scry) || before->decision == code(Decision::surveil))
                && override_controller(before->cards[before->resolving_card - 1].owner,
                                       before->resolving_controller_override) == owner) {
            const Word viewed = before->decision_remaining;
            const bool surveil=before->decision==code(Decision::surveil);
            const Word kept = (action.kind == code(ActionKind::scry_order) || action.kind==code(ActionKind::surveil_order)) ? action.target % (viewed + 1)
                : static_cast<Word>(action.kind == code(ActionKind::scry_keep) || action.kind==code(ActionKind::surveil_keep));
            if (surveil) {
                // A zone replacement can retain or redirect a rejected card.
                // Compute actual surviving knowledge, not the intended count.
                const auto updated=library_order(*after,owner);
                std::array<bool,cards_capacity> known{};
                for (Word i=0;i<std::min(original.size,std::max(top,viewed));++i) known[original.slots[i]]=true;
                top=0;
                while (top<updated.size && known[updated.slots[top]]) ++top;
                Word retained=0;
                for (Word i=original.size-1,j=updated.size-1;i>=original.size-bottom && j>=top;--i) {
                    if (!still_in_library(*after,original.slots[i])) continue;
                    if (updated.slots[j]!=original.slots[i]) break;
                    ++retained; --j;
                }
                bottom=retained;
                continue;
            }
            top = std::max(0, top - viewed) + kept;
            bottom = std::min(bottom, original.size - viewed) + viewed - kept;
            // Scry can immediately resume a spell that draws from the rearranged deck.
            const auto updated = library_order(*after, owner);
            const Word removed = original.size - updated.size;
            top = std::max(0, top - removed);
            bottom = std::min(bottom, updated.size - top);
            continue;
        }
        // Only a surviving prefix is known. A new top from an unrelated move
        // must not inherit knowledge of whichever card it covers up.
        const Word previous_top = top;
        top = 0;
        Word next = after->library_top[owner];
        for (Word i = 0; i < previous_top; ++i) {
            const Word slot = original.slots[i];
            if (!still_in_library(*after, slot)) continue;
            if (next != slot) break;
            ++top;
            next = after->cards[slot].next_in_library;
        }
        for (Word i = original.size - bottom; i < original.size; ++i) {
            if (!still_in_library(*after, original.slots[i])) --bottom;
        }
        if (before->decision == code(Decision::bottom)) {
            for (Word slot = 0; slot < before->card_count; ++slot) {
                if (before->cards[slot].owner == owner && in_hand(*before, slot)
                        && still_in_library(*after, slot)) ++bottom;
            }
        }
    }
}
