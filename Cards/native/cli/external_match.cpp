/*!
 * @file external_match.cpp
 * @brief Translate native decisions into a versioned protocol for local agents.
 */
#include "console.hpp"

#include <array>
#include <charconv>
#include <iostream>
#include <sstream>
#include <string>

namespace cards::cli {
namespace {
void write_json_string(std::ostream& out, std::string_view value) {
    constexpr std::string_view hex = "0123456789abcdef";
    out << '"';
    for (const unsigned char ch : value) {
        if (ch == '"' || ch == '\\') out << '\\' << static_cast<char>(ch);
        else if (ch == '\n') out << "\\n";
        else if (ch < 32) out << "\\u00" << hex[ch >> 4] << hex[ch & 15];
        else out << static_cast<char>(ch);
    }
    out << '"';
}

// Native slots follow deck-list order. Only request-local visible references go over the wire.
std::string visible_references(std::string_view text, std::span<const int> references) {
    std::string result;
    for (std::size_t offset = 0; offset < text.size();) {
        int slot = 0;
        const char* start = text.data() + offset;
        const char* end = text.data() + text.size();
        if (*start != '#') {
            result += *start;
            ++offset;
            continue;
        }
        const auto parsed = std::from_chars(start + 1, end, slot);
        if (parsed.ec != std::errc{}) {
            result += *start;
            ++offset;
            continue;
        }
        if (slot >= 0 && static_cast<std::size_t>(slot) < references.size() && references[slot]) {
            result += '#' + std::to_string(references[slot]);
        } else {
            result += "(hidden)";
        }
        offset = static_cast<std::size_t>(parsed.ptr - text.data());
    }
    return result;
}

int choose(void* context, const PriorityPosition* position, const PositionImage* image,
           const SearchKnowledge* knowledge, int actor, const PriorityAction* menu, std::size_t count) {
    auto& request = *static_cast<std::size_t*>(context);
    std::ostringstream board;
    const ConsoleView view(board, position, *image, actor, {menu, count});
    view.status();
    view.public_zones(Zone::graveyard);
    view.public_zones(Zone::exile);

    PositionImage action_image = *image;
    std::array<int, cards_capacity> references{};
    int next_reference = 1;
    for (int slot = 0; slot < image->card_count; ++slot) {
        const auto& card = image->cards[slot];
        const bool revealed = card.zone == static_cast<int>(Zone::hand) && card.owner != actor
            && (knowledge->public_hand[slot / 32] & (std::uint32_t{1} << (slot % 32)));
        if (revealed) {
            board << "Opponent's revealed hand card: ";
            write_target(board, *image, slot);
            board << '\n';
        }
        if (view.visible(slot) || revealed) references[slot] = next_reference++;
        else action_image.cards[slot].kind = action_image.cards[slot].copied_kind = 0;
    }

    std::cout << "{\"type\":\"decision\",\"version\":1,\"id\":" << request++
              << ",\"actor\":" << actor << ",\"turn\":" << image->turn << ",\"phase\":" << image->phase
              << ",\"view\":";
    write_json_string(std::cout, visible_references(board.str(), references));
    std::cout << ",\"actions\":[";
    for (std::size_t i = 0; i < count; ++i) {
        if (i) std::cout << ',';
        std::ostringstream label;
        const auto action = menu[i];
        const auto kind = static_cast<ActionKind>(action.kind);
        if ((kind == ActionKind::cast || kind == ActionKind::activate) && !references[action.card]) {
            label << (kind == ActionKind::cast ? "Cast" : "Activate") << " (hidden source)";
        } else {
            write_action(label, action_image, action);
        }
        std::cout << "{\"kind\":" << action.kind << ",\"label\":";
        write_json_string(std::cout, visible_references(label.str(), references));
        std::cout << '}';
    }
    std::cout << "]}\n" << std::flush;
    std::string line;
    if (!std::getline(std::cin, line)) return -1;
    int choice = -1;
    const auto end = line.data() + line.size();
    const auto parsed = std::from_chars(line.data(), end, choice);
    return parsed.ec == std::errc{} && parsed.ptr == end ? choice : -1;
}
}

int external_match(GameConfig game, MatchAgent agent, int seat, int max_turns, int max_decisions) {
    // This is the benchmark menu used by simulated games, without interactive concessions or manual land taps.
    game.menu_flags &= MenuFlag::open_decklists;
    std::array agents{agent, agent};
    std::size_t requests = 0;
    NativeMatchReport report{};
    if (!cards_play_external_match(&game, agents.data(), max_turns, max_decisions, &report, seat, choose, &requests)) {
        std::cerr << "Invalid external match configuration.\n";
        return 2;
    }
    std::cout << "{\"type\":\"result\",\"version\":1,\"status\":" << static_cast<int>(report.status)
              << ",\"turn\":" << report.turn << ",\"lost_players\":" << report.lost_players
              << ",\"decisions\":[" << report.decisions[0] << ',' << report.decisions[1]
              << "],\"native_searches\":" << report.searches[1 - seat] << ",\"requests\":" << requests << "}\n";
    return report.status >= MatchStatus::aborted ? 1 : 0;
}
}
