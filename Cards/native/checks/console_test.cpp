/*!
 * @file console_test.cpp
 * @brief Exercise human command input, visibility and automatic priority with scripted input.
 */
#include "../cli/console.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (condition) return;
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
}

constexpr PriorityAction action(ActionKind type, int slot = no_target, int target = no_target, int key = 0) {
    return {static_cast<int>(type), slot, target, key};
}

PositionImage test_image() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.main_phase = 1;
    image.card_count = 4;
    image.cards[0] = {static_cast<int>(CardKind::mountain), 0, static_cast<int>(Zone::battlefield), 0, 1, 0, no_target, no_target};
    image.cards[1] = {static_cast<int>(CardKind::shock), 0, static_cast<int>(Zone::hand), 0, 1, 0, no_target, no_target};
    image.cards[2] = {static_cast<int>(CardKind::counterspell), 1, static_cast<int>(Zone::hand), 0, 1, 0, no_target, no_target};
    image.cards[3] = {static_cast<int>(CardKind::serra_angel), 0, static_cast<int>(Zone::battlefield), 0, 1, 0, no_target, no_target};
    image.cards[3].plus_counters = 1;
    return image;
}

void quiet_windows() {
    auto image = test_image();
    std::istringstream input;
    std::ostringstream output;
    cards::cli::Console console(input, output);
    const auto pass = action(ActionKind::pass);
    const std::array quiet{pass, action(ActionKind::concede), action(ActionKind::tap_mana, 0)};
    require(console.automatic_choice(image, quiet) == pass, "quiet window was not passed");
    image.stack_size = 1;
    require(!console.automatic_choice(image, quiet), "discarded access to mana while the stack was pending");
    require(console.automatic_choice(image, std::span(quiet).first(2)) == pass, "no-reaction stack window interrupted play");
    image.stack_size = 0;
    const std::array cast{pass, action(ActionKind::cast, 1, first_player_target + 1)};
    require(!console.automatic_choice(image, cast), "skipped an available spell");
    image.decision = static_cast<int>(Decision::attackers);
    const std::array declaration{action(ActionKind::attack, 3, first_player_target + 1), action(ActionKind::skip_combat_card, 3)};
    require(!console.automatic_choice(image, declaration), "skipped a combat choice");
    require(console.automatic_choice(image, std::span(declaration).first(1)) == declaration.front(),
            "a forced choice should proceed");
}

void build_and_inspect() {
    auto image = test_image();
    const auto opponent = action(ActionKind::cast, 1, first_player_target + 1);
    const auto self = action(ActionKind::cast, 1, first_player_target);
    const std::array choices{action(ActionKind::pass), opponent, self};
    const std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> position(cards_priority_create(&image), cards_priority_destroy);
    require(static_cast<bool>(position), "inspect fixture rejected");
    const auto key = cards_priority_hash(position.get());
    std::istringstream input("inspect #2\ninspect \"Serra Angel\"\nplay #1 opponent\ncancel\n"
                             "play \"Shock\" opponent\nback\nself\nconfirm\nautopass off\npass\n");
    std::ostringstream output;
    cards::cli::Console console(input, output);
    std::vector<PriorityAction> plan;
    const bool chosen = console.choose(position.get(), image, 0, choices, plan);
    if (!chosen || plan != std::vector{self}) std::cerr << output.str();
    require(chosen && plan == std::vector{self}, "builder failed to revise and confirm its target");
    const auto log = output.str();
    require(log.find("Counterspell") == std::string::npos, "inspection exposed the opponent's hand");
    require(log.find("5/5") != std::string::npos, "battlefield display did not read evaluated stats");
    require(log.find("Unknown or ambiguous visible card") != std::string::npos, "hidden inspection was not rejected");
    require(cards_priority_hash(position.get()) == key, "builder mutated the game during input");
    require(console.choose(position.get(), image, 0, choices, plan) && plan.front() == choices.front(),
            "pass command failed after changing autopass");
    require(!console.automatic_choice(image, std::span(choices).first(1)), "autopass off was ignored");
}

void draft_targets() {
    auto image = test_image();
    image.cards[1].kind = cards_definition_id("Fourfold Signal", 15);
    require(image.cards[1].kind > 0, "missing draft test card");
    const std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> position(cards_priority_create(&image), cards_priority_destroy);
    require(static_cast<bool>(position), "draft fixture rejected");
    cards_priority_image(position.get(), &image);
    std::vector<PriorityAction> actions(cards_priority_actions(position.get(), nullptr, 0));
    require(cards_priority_actions(position.get(), actions.data(), actions.size()) == actions.size(), "incomplete menu");
    const auto key = cards_priority_hash(position.get());
    std::istringstream input("play #1\n#3\ncancel\nplay #1\n#3\nopponent\nback\nself\nopponent\n#3\nconfirm\n");
    std::ostringstream output;
    cards::cli::Console console(input, output);
    std::vector<PriorityAction> plan;
    const bool chosen = console.choose(position.get(), image, 0, actions, plan);
    if (!chosen) std::cerr << output.str();
    require(chosen, "compound cast was not selected");
    require(plan.size() == 5 && plan[1].target == 3 && plan[2].target == first_player_target
            && plan[3].target == first_player_target + 1 && plan[4].target == 3, "compound bindings were not restored or ordered");
    require(cards_priority_hash(position.get()) == key, "draft preview wrote into the original position");
    for (const auto step : plan) require(cards_priority_apply(position.get(), step), "confirmed draft action was rejected");
    cards_priority_image(position.get(), &image);
    require(image.stack_size == 1 && image.cards[0].tapped, "compound cast did not finish and pay");
    const cards::cli::ConsoleView view(output, position.get(), image, 0, {});
    view.stack();
    require(output.str().find("Stack (top first)\n  #1 Fourfold Signal -> #3 Serra Angel -> player 1") != std::string::npos,
            "stack did not show the spell and its encoded targets");
}

void scry_order() {
    auto image = test_image();
    image.decision = static_cast<int>(Decision::scry);
    image.decision_remaining = 2;
    image.library_top[0] = 3;
    image.cards[3].zone = image.cards[0].zone = static_cast<int>(Zone::library);
    image.cards[3].next_in_library = 0;
    const auto wanted = action(ActionKind::scry_order, 3, 4);
    const std::array choices{action(ActionKind::scry_order, 3, 0), wanted};
    std::istringstream input("scry top #2 bottom #3\nscry top #0 bottom #3\nconfirm\n");
    std::ostringstream output;
    cards::cli::Console console(input, output);
    std::vector<PriorityAction> plan;
    require(console.choose(nullptr, image, 0, choices, plan) && plan == std::vector{wanted}, "scry order was encoded incorrectly");
    require(output.str().find("Counterspell") == std::string::npos, "scry revealed an unrelated private card");
}

void combat_declaration() {
    auto image = test_image();
    image.phase = static_cast<int>(Phase::declare_attackers);
    image.main_phase = 0;
    image.turn = 2;
    image.passes = 3;
    image.decision = static_cast<int>(Decision::attackers);
    image.decision_card = 1;
    image.cards[0].kind = image.cards[2].kind = static_cast<int>(CardKind::serra_angel);
    image.cards[2].zone = static_cast<int>(Zone::battlefield);
    const std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)> position(cards_priority_create(&image), cards_priority_destroy);
    require(static_cast<bool>(position), "combat fixture rejected");
    const auto key = cards_priority_hash(position.get());
    std::istringstream input("attack #0 #0\nattack #0\ncancel\nattack all\nconfirm\nblock #2:#3\nconfirm\n");
    std::ostringstream output;
    cards::cli::Console console(input, output);
    std::vector<PriorityAction> plan;
    std::vector<PriorityAction> actions;
    const auto menu = [&] {
        cards_priority_image(position.get(), &image);
        actions.resize(cards_priority_actions(position.get(), nullptr, 0));
        require(cards_priority_actions(position.get(), actions.data(), actions.size()) == actions.size(), "incomplete combat menu");
    };
    menu();
    const bool chosen = console.choose(position.get(), image, 0, actions, plan);
    if (!chosen) std::cerr << output.str();
    require(chosen && plan == std::vector{action(ActionKind::attack, 0, first_player_target + 1),
                                      action(ActionKind::attack, 3, first_player_target + 1)},
            "whole attacker declaration was rejected");
    require(cards_priority_hash(position.get()) == key, "combat preview mutated the original position");
    for (const auto step : plan) require(cards_priority_apply(position.get(), step), "attacker choice rejected");
    for (int i = 0; i < 2; ++i) require(cards_priority_apply(position.get(), action(ActionKind::pass)), "combat pass rejected");
    menu();
    require(console.choose(position.get(), image, 1, actions, plan) && plan == std::vector{action(ActionKind::block, 2, 3)},
            "block pairing was not applied to the intended attacker");
}
}

int main() {
    quiet_windows();
    build_and_inspect();
    draft_targets();
    scry_order();
    combat_declaration();
}

