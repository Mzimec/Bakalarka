/*!
 * @file setup.cpp
 * @brief Start games and run shuffles, mulligans and library choices.
 *
 * Initializes both seats from deck IDs and an explicit random seed. Opening draws,
 * mulligan rounds and cards put on the bottom use the same position as later turns.
 */
#include "../engine/priority_state.hpp"
#include "model/encoder.hpp"

#include <memory>

using namespace cards::detail;

/*!
 * @brief Draw a bounded random value using the supplied seed and cursor.
 *
 * Advances an explicit seed cursor, allowing the same sequence to be reproduced.
 */
Word cards::detail::bounded_random(std::uint32_t seed, std::uint32_t& cursor, Word bound) noexcept {
    const auto range = static_cast<std::uint32_t>(bound);
    const auto threshold = (std::uint32_t{0} - range) % range;
    // Rejection preserves uniform selection for ranges that do not divide 2^32.
    while (true) {
        const auto bits = static_cast<std::uint32_t>(random_word(seed, std::bit_cast<Word>(cursor++)));
        if (bits >= threshold) return static_cast<Word>(bits % range);
    }
}

namespace {
/*!
 * @brief Check deck recipes and setup options before creating a game.
 */
bool valid_config(const GameConfig& config) {
    if ((config.starting_player != no_target && !player(config.starting_player))
            || config.starting_life < 1 || config.starting_life > 1000000
            || config.minimum_deck_size < 1 || config.opening_hand_size < 0
            || config.opening_hand_size > config.minimum_deck_size || config.maximum_copies < 0
            || !valid_menu(config.menu_flags) || (config.copy_entries != 0 && config.copy_entries != 1)
            || (config.event_programs != 0 && config.event_programs != 1)
            || config.deck_size[0] < config.minimum_deck_size || config.deck_size[1] < config.minimum_deck_size
            || config.deck_size[0] > cards_capacity || config.deck_size[1] > cards_capacity - config.deck_size[0]) {
        return false;
    }
    Word first = 0;
    for (const Word size : config.deck_size) {
        std::array<Word, cards::catalog.size()> counts{};
        for (Word card = first; card < first + size; ++card) {
            const Word id = config.definitions[card];
            if (!cards::valid_definition(id) || cards::definition(id).token) return false;
            if (config.maximum_copies && !cards::definition(id).land() && ++counts[id - 1] > config.maximum_copies) {
                return false;
            }
        }
        first += size;
    }
    return true;
}
}

/*!
 * @brief Create a native position from a deck recipe and prepare the initial decisions.
 *
 * Allocates storage from both deck lists and starts opening-hand decisions.
 * The returned position is released through the native API.
 */
PriorityPosition* PriorityPosition::start_game(const GameConfig& config) {
    if (!valid_config(config)) return nullptr;
    PositionImage image{};
    image.life[0] = image.life[1] = config.starting_life;
    image.phase = code(Phase::pregame);
    image.skip_first_draw = 1;
    image.opening_hand_size = config.opening_hand_size;
    image.random_seed = std::bit_cast<Word>(config.seed);
    image.menu_flags = config.menu_flags;
    image.copy_entries = config.copy_entries;
    image.event_programs = config.event_programs;
    image.library_top[0] = image.library_top[1] = no_target;
    for (Word owner = 0; owner < 2; ++owner) {
        for (Word index = 0; index < config.deck_size[owner]; ++index) {
            const Word card = image.card_count++;
            image.cards[card] = {config.definitions[card], owner, code(Zone::library), 0, 0, 0,
                                 no_target, image.library_top[owner], 0, 0, 0, 0, 0};
            image.library_top[owner] = card;
        }
    }
    auto position = std::make_unique<PriorityPosition>(image);
    position->deck_profiles = build_game_deck_profiles(config);
    if (config.starting_player == no_target) {
        position->write(decision, code(Decision::starter));
        position->write(setup_actor, position->next_random(2));
    } else {
        position->write(active, config.starting_player);
        position->start_opening_hands();
    }
    position->changes.clear();
    return position.release();
}

Word PriorityPosition::first_in_turn_order(Word players) const noexcept {
    assert(players);
    const Word first = fields[active];
    return (players & (1 << first)) ? first : 1 - first;
}

/*!
 * @brief Advance the position's random cursor through the undo journal.
 *
 * Stores the updated random cursor in the position so undo can reproduce
 * subsequent random choices.
 */
Word PriorityPosition::next_random(Word bound) {
    auto cursor = mask(random_cursor);
    const Word value = bounded_random(mask(random_seed), cursor, bound);
    write(random_cursor, std::bit_cast<Word>(cursor));
    return value;
}

/*!
 * @brief Shuffle the existing library slots and write their new links.
 */
void PriorityPosition::shuffle_library(Word actor) {
    std::array<Word, cards_capacity> order;
    Word count = 0;
    // Use physical IDs as the canonical input order, even after a redraw.
    for (int b = 0; b < layout.blocks; ++b) {
        for (Mask ids = mask(layout.zone(Zone::library) + b) & owners[actor][b]; ids; ids &= ids - 1) {
            order[count++] = b * block_bits + std::countr_zero(ids);
        }
    }
    auto cursor = mask(random_cursor);
    const auto seed = mask(random_seed);
    for (Word i = count - 1; i > 0; --i) {
        std::swap(order[i], order[bounded_random(seed, cursor, i + 1)]);
    }
    write(random_cursor, std::bit_cast<Word>(cursor));
    Word previous = no_target;
    for (Word i = 0; i < count; ++i) {
        const Word card = order[i];
        write(layout.library_next + card, previous + 1);
        previous = card;
    }
    write(library_top + actor, previous);
    write(layout.library_tail + actor, count ? order[0] + 1 : 0);
}

bool PriorityPosition::draw_top(Word actor) {
    return move_library_top(actor, Zone::hand, false);
}

/*!
 * @brief Move the first card from a library, optionally applying zone replacements.
 */
bool PriorityPosition::move_library_top(Word actor, Zone destination, bool replace_move) {
    const Word top = fields[library_top + actor];
    if (top == no_target) return false;
    move_card(top, Zone::library, destination, {}, no_target, replace_move);
    return true;
}

void PriorityPosition::move_top_to_bottom(Word actor) {
    const Word top = fields[library_top + actor];
    const Word next = fields[layout.library_next + top] - 1;
    if (next == no_target) return;
    const Word tail = fields[layout.library_tail + actor] - 1;
    write(library_top + actor, next);
    write(layout.library_next + tail, top + 1);
    write(layout.library_next + top, 0);
    write(layout.library_tail + actor, top + 1);
}

/*!
 * @brief Reorder the selected prefix during a scry choice.
 *
 * Applies a choice to a bounded segment of the library while retaining the other cards.
 */
void PriorityPosition::reorder_library_prefix(Word actor, Word count, Word choice, bool surveil) {
    std::array<Word, max_scry_cards> viewed{}, order{};
    Word remainder = fields[library_top + actor];
    for (Word index = 0; index < count; ++index) {
        viewed[index] = remainder;
        order[index] = index;
        remainder = fields[layout.library_next + remainder] - 1;
    }
    const Word top_count = choice % (count + 1);
    for (Word rank = choice / (count + 1); rank > 0; --rank) {
        std::next_permutation(order.begin(), order.begin() + count);
    }
    Word head = no_target, tail = no_target;
    const auto append = [&](Word card) {
        if (tail == no_target) head = card;
        else write(layout.library_next + tail, card + 1);
        tail = card;
    };
    for (Word index = 0; index < top_count; ++index) append(viewed[order[index]]);
    if (remainder != no_target) {
        append(remainder);
        tail = fields[layout.library_tail + actor] - 1;
    }
    for (Word index = top_count; index < count; ++index) append(viewed[order[index]]);
    write(layout.library_next + tail, 0);
    write(library_top + actor, head);
    write(layout.library_tail + actor, tail + 1);
    // The chosen rejected partition is now at the bottom, still in the
    // same library. Normal zone batch execution unlinks it, applies
    // replacements, and publishes simultaneous move events.
    if (surveil && top_count < count) {
        Masks rejected{};
        for (Word i=top_count;i<count;++i) {
            const Word card=viewed[order[i]];
            rejected[block(card)] |= bit(card);
        }
        move_batch(rejected,Zone::library,Zone::graveyard);
    }
}

void PriorityPosition::deal_opening_hand(Word actor) {
    shuffle_library(actor);
    for (Word index = 0; index < fields[opening_hand_size]; ++index) {
        const bool drawn = draw_top(actor);
        assert(drawn);
        static_cast<void>(drawn);
    }
}

void PriorityPosition::start_opening_hands() {
    open_priority();
    deal_opening_hand(fields[active]);
    deal_opening_hand(1 - fields[active]);
    start_mulligan_round(3);
}

/*!
 * @brief Open mulligan choices for the players still deciding.
 *
 * Sets up choices for the players still taking mulligans in the current round.
 */
void PriorityPosition::start_mulligan_round(Word players) {
    for (Word actor = 0; actor < 2; ++actor) {
        if (fields[mulligans + actor] >= fields[opening_hand_size]) players &= ~(1 << actor);
    }
    write(setup_redraw, 0);
    write(setup_pending, players);
    if (players) {
        write(decision, code(Decision::mulligan));
        write(setup_actor, first_in_turn_order(players));
        return;
    }
    write(setup_actor, 0);
    write(turn, 1);
    write(phase, code(Phase::upkeep));
    write(decision, code(Decision::priority));
    open_priority();
}

/*!
 * @brief Redraw the hands for players who chose to mulligan.
 */
void PriorityPosition::redraw_hands() {
    const Word players = fields[setup_redraw];
    if (!players) {
        start_mulligan_round(0);
        return;
    }
    for (Word offset = 0; offset < 2; ++offset) {
        const Word actor = fields[active] ^ offset;
        if (!(players & (1 << actor))) continue;
        for (int b = 0; b < layout.blocks; ++b) {
            for (Mask hand = mask(layout.zone(Zone::hand) + b) & owners[actor][b]; hand; hand &= hand - 1) {
                const Word card = b * block_bits + std::countr_zero(hand);
                if (fields[library_top + actor] == no_target) write(layout.library_tail + actor, card + 1);
                write(layout.library_next + card, fields[library_top + actor] + 1);
                write(library_top + actor, card);
                write_zone_move(card, Zone::hand, Zone::library);
            }
        }
        deal_opening_hand(actor);
        write(mulligans + actor, fields[mulligans + actor] + 1);
    }
    write(setup_pending, players);
    write(decision, code(Decision::bottom));
    start_bottom_choice();
}

void PriorityPosition::start_bottom_choice() {
    const Word actor = first_in_turn_order(fields[setup_pending]);
    write(setup_actor, actor);
    write(decision_remaining, fields[mulligans + actor]);
}

bool PriorityPosition::drafted_bottom(Word actor, Word card) const noexcept {
    const auto start = layout.bottom + actor * fields[opening_hand_size];
    const auto count = fields[mulligans + actor] - fields[decision_remaining];
    for (Word i = 0; i < count; ++i) {
        if (fields[start + i] == card + 1) return true;
    }
    return false;
}

/*!
 * @brief Apply the collected London mulligan bottom choices and start regular play.
 *
 * Appends each player's selections to their library, preserving the chosen
 * order, then advances the mulligan procedure.
 */
void PriorityPosition::commit_bottom_choices() {
    const Word players = fields[setup_redraw];
    for (Word offset = 0; offset < 2; ++offset) {
        const Word actor = fields[active] ^ offset;
        if (!(players & (1 << actor))) continue;
        Word tail = fields[layout.library_tail + actor] - 1;
        const auto start = layout.bottom + actor * fields[opening_hand_size];
        for (Word index = 0; index < fields[mulligans + actor]; ++index) {
            const Word card = fields[start + index] - 1;
            if (tail == no_target) write(library_top + actor, card);
            else write(layout.library_next + tail, card + 1);
            tail = card;
            write(start + index, 0);
            write_zone_move(card, Zone::hand, Zone::library);
        }
        write(layout.library_tail + actor, tail + 1);
    }
    start_mulligan_round(players);
}

/*!
 * @brief Check a mulligan or bottom choice against the current setup stage.
 */
bool PriorityPosition::legal_setup(PriorityAction action) const noexcept {
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::starter) {
        return action.kind == code(ActionKind::choose_starter) && action.card == 0 && player_target(action.target);
    }
    if (type == Decision::mulligan) {
        return (action.kind == code(ActionKind::keep) || action.kind == code(ActionKind::mulligan))
            && action.card == 0 && action.target == no_target;
    }
    const Word actor = fields[setup_actor];
    return action.kind == code(ActionKind::put_on_bottom) && action.target == no_target
        && valid_card(action.card) && (owners[actor][block(action.card)] & bit(action.card))
        && in_zone(action.card, Zone::hand) && !drafted_bottom(actor, action.card);
}

/*!
 * @brief Apply a setup choice and advance when the current round is complete.
 */
void PriorityPosition::apply_setup(PriorityAction action) {
    const Word actor = fields[setup_actor];
    const Word pending = fields[setup_pending] & ~(1 << actor);
    const auto type = static_cast<Decision>(fields[decision]);
    if (type == Decision::starter) {
        write(active, action.target - first_player_target);
        start_opening_hands();
        return;
    }
    if (type == Decision::mulligan) {
        if (action.kind == code(ActionKind::mulligan)) write(setup_redraw, fields[setup_redraw] | (1 << actor));
        write(setup_pending, pending);
        if (pending) write(setup_actor, first_in_turn_order(pending));
        else redraw_hands();
        return;
    }
    const Word remaining = fields[decision_remaining];
    const auto slot = layout.bottom + actor * fields[opening_hand_size] + fields[mulligans + actor] - remaining;
    write(slot, action.card + 1);
    write(decision_remaining, remaining - 1);
    if (remaining > 1) return;
    write(setup_pending, pending);
    if (pending) start_bottom_choice();
    else commit_bottom_choices();
}
