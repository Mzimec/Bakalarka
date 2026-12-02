/*!
 * @file deck_list.cpp
 * @brief Resolve text deck entries to native catalogue IDs.
 *
 * Resolves card names against the native catalog and expands counts into the card IDs
 * expected by game setup. Input errors identify the source line so deck lists can be corrected.
 */
#include "deck_list.hpp"

#include "../rules/card_rules.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <string>

/*!
 * @brief Parse and validate the deck before writing its catalogue IDs into the game config.
 * Invalid entries report the source path and line.
 *
 * Parses repeat counts and optional print identifiers, resolves catalog names and
 * writes the expanded roster after validating the deck.
 */
void cards::load_deck(const std::filesystem::path& path, GameConfig& game, int player) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open deck " + path.string());

    // Read the card name separately from an optional set code and collector number.
    static const std::regex row(R"(^([1-9][0-9]*)\s+(.+?)(?:\s+\([A-Za-z0-9]+\)\s+[A-Za-z0-9]+)?$)");
    std::array<int, catalog.size()> counts{};
    std::array<int, catalog.size()> order{};
    std::size_t distinct = 0;
    int size = 0;
    int line_number = 0;
    const int offset = player == 0 ? 0 : game.deck_size[0];
    const auto reject = [&](const std::string& detail) {
        throw std::runtime_error(path.string() + ":" + std::to_string(line_number) + ": " + detail);
    };
    for (std::string line; std::getline(input, line);) {
        if (++line_number == 1 && line.starts_with("\xef\xbb\xbf")) line.erase(0, 3);
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos) continue;
        line = line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
        if (line.front() == '#' || line == "Deck") continue;
        std::smatch match;
        if (!std::regex_match(line, match, row)) reject("Expected a main-deck entry such as '4 Shock'.");

        const auto name = match[2].str();
        const auto definition = std::find(names.begin(), names.end(), name);
        if (definition == names.end()) reject("Card is missing from the native catalogue: " + name);
        const auto index = static_cast<int>(definition - names.begin());
        if (catalog[index].token) reject("A token cannot be included in a deck: " + name);
        const auto number = match[1].str();
        int count = 0;
        const auto [end, error] = std::from_chars(number.data(), number.data() + number.size(), count);
        if (error != std::errc{} || end != number.data() + number.size() || count > cards_capacity - offset - size) {
            reject("The two decks exceed the native card capacity.");
        }
        if (!counts[index]) order[distinct++] = index;
        counts[index] += count;
        size += count;
    }
    if (!input.eof()) reject("Failed while reading the deck.");
    game.deck_size[player] = size;
    int slot = offset;
    for (std::size_t i = 0; i < distinct; ++i) {
        const int index = order[i];
        for (int j = 0; j < counts[index]; ++j) game.definitions[slot++] = index + 1;
    }
}
