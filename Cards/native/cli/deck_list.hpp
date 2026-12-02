/*!
 * @file deck_list.hpp
 * @brief Declare the deck-file reader used by the native executable.
 *
 * Defines the deck specification accepted at the console boundary. Each entry resolves
 * to a catalog ID before game setup receives the expanded deck.
 */
#pragma once

#include "../api/priority.hpp"

#include <filesystem>

namespace cards {
// Read one counted deck and append its definition IDs after earlier players.
/*!
 * @brief Load a main deck into the selected player's slice of the game config.
 * @param path Deck file with quantity and card name on each entry.
 * @param game Game configuration receiving catalogue IDs.
 * @param player Seat index. Load seat zero before seat one because the slices are contiguous.
 *
 * Resolve the entries in the file and populate the chosen seat in the game configuration.
 */
void load_deck(const std::filesystem::path& path, GameConfig& game, int player);
}
