/*!
 * @file console.hpp
 * @brief Command input and visible presentation for the human seat of the native executable.
 * A console session selects actions supplied by the rules and keeps its preferences across decisions.
 */
#pragma once

#include "../api/priority.hpp"

#include <iosfwd>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace cards::cli {

/*! @brief Render a native action as a confirmation or public opponent announcement. */
void write_action(std::ostream& out, const PositionImage& image, PriorityAction action);
bool private_choice(PriorityAction choice) noexcept;

std::string_view card_name(const PositionImage& image, int slot) noexcept;
void write_target(std::ostream& out, const PositionImage& image, int target);
void write_ability(std::ostream& out, const PositionImage& image, PriorityAction action);
void write_mode(std::ostream& out, const PositionImage& image, PriorityAction action);
void write_payment(std::ostream& out, const PositionImage& image, PriorityAction action);
std::vector<int> scry_cards(const PositionImage& image, int viewer);

/*! @brief Run a native match with visible decision requests and menu indices over standard I/O. */
int external_match(GameConfig game, MatchAgent agent, int seat, int max_turns, int max_decisions);

/*! @brief Render a position from one seat, with private scry cards sourced from its active prompt. */
class ConsoleView {
public:
    ConsoleView(std::ostream& out, const PriorityPosition* position, const PositionImage& image,
                int viewer, std::span<const PriorityAction> actions);

    bool visible(int slot) const noexcept;
    void status() const;
    void hand() const;
    void stack() const;
    void combat() const;
    void public_zones(Zone zone) const;
    void inspect(int slot) const;
    void looked_at() const;

private:
    void permanent(int slot) const;
    void zone(std::string_view label, Zone zone, int who) const;

    std::ostream& out_;
    const PriorityPosition* position_;
    const PositionImage& image_;
    int viewer_;
    std::span<const PriorityAction> actions_;
    std::vector<int> scry_;
};

/*! @brief Read commands and build a legal action without mutating the live position. */
class Console {
public:
    Console(std::istream& in, std::ostream& out, bool autopass = true);

    /*! @brief Return forced choices and passes for quiet priority windows. */
    std::optional<PriorityAction> automatic_choice(
        const PositionImage& image, std::span<const PriorityAction> actions) const;

    /*! @brief Build a confirmed action sequence, or return false on quit or end of input. */
    bool choose(const PriorityPosition* position, const PositionImage& image, int viewer,
                std::span<const PriorityAction> actions, std::vector<PriorityAction>& plan);

private:
    std::istream& in_;
    std::ostream& out_;
    bool autopass_;
};

}

