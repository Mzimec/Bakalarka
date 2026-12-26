// Synthetic authored C02 fixture. Compiled only in an isolated staged build.
#include "priority.hpp"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

namespace {
void require(bool ok, const char* message) {
    if (!ok) {
        std::cerr << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}
using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
constexpr PriorityAction pass{static_cast<int>(ActionKind::pass), no_target, no_target};

int id(std::string_view name) {
    const auto value = cards_definition_id(name.data(), name.size());
    require(value > 0, "missing staged definition");
    return value;
}
PositionImage base() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.main_phase = 1;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.library_top[0] = image.library_top[1] = no_target;
    return image;
}
PositionImage view(PriorityPosition* position) {
    PositionImage image{};
    cards_priority_image(position, &image);
    return image;
}
void apply(PriorityPosition* position, PriorityAction action) {
    require(cards_priority_apply(position, action), "probe action rejected");
    require(cards_priority_hash(position) == cards_priority_recompute_hash(position),
            "probe incremental hash mismatch");
}
void resolve(PriorityPosition* position) {
    apply(position, pass);
    apply(position, pass);
}
void creature() {
    auto root = base();
    root.card_count = 1;
    root.cards[0] = {id("Catalog Probe Creature"), 0, static_cast<int>(Zone::hand),
                    0, 1, 0, no_target, no_target};
    root.mana[static_cast<int>(Color::green)][0] = 8;
    Position position(cards_priority_create(&root), &cards_priority_destroy);
    require(static_cast<bool>(position), "creature probe root rejected");
    const auto hash = cards_priority_hash(position.get());
    apply(position.get(), {static_cast<int>(ActionKind::cast), 0, no_target});
    resolve(position.get());
    require(view(position.get()).cards[0].zone == static_cast<int>(Zone::battlefield),
            "creature failed to enter");
    require(view(position.get()).stack_size == 1, "entry trigger not stacked");
    resolve(position.get());
    require(view(position.get()).life[0] == 22, "entry trigger life gain incorrect");
    TriggerFacts facts{};
    require(cards_priority_permanent_facts(position.get(), 0, &facts)
            && facts.power == 3 && facts.toughness == 6, "printed stats incorrect");
    apply(position.get(), {static_cast<int>(ActionKind::activate), 0, no_target});
    resolve(position.get());
    require(cards_priority_permanent_facts(position.get(), 0, &facts)
            && facts.power == 4 && facts.toughness == 8, "activation stats incorrect");
    require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash,
            "creature probe undo mismatch");
}
void program() {
    auto root = base();
    root.card_count = 2;
    root.cards[0] = {id("Catalog Probe Program"), 0, static_cast<int>(Zone::hand),
                    0, 1, 0, no_target, no_target};
    root.cards[1] = {id("Catalog Probe Creature"), 0, static_cast<int>(Zone::library),
                    0, 1, 0, no_target, no_target};
    root.library_top[0] = 1;
    root.mana[static_cast<int>(Color::white)][0] = 3;
    root.mana[static_cast<int>(Color::blue)][0] = 1;
    Position position(cards_priority_create(&root), &cards_priority_destroy);
    require(static_cast<bool>(position), "program probe root rejected");
    const auto hash = cards_priority_hash(position.get());
    apply(position.get(), {static_cast<int>(ActionKind::cast), 0, no_target});
    resolve(position.get());
    const auto after = view(position.get());
    require(after.life[0] == 23 && after.cards[1].zone == static_cast<int>(Zone::hand)
            && after.cards[0].zone == static_cast<int>(Zone::graveyard),
            "multi-operation program incorrect");
    require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash,
            "program probe undo mismatch");
}
}

int main() {
    creature();
    program();
    std::cout << "synthetic catalog runtime probe passed\n";
}
