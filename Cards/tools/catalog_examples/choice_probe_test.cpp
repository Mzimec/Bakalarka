// Synthetic variable-cost and modal behavior test; no production definitions.
#include "priority.hpp"
#include "../rules/card_rules.hpp"
#include "../model/encoder.hpp"
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string_view>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(EXIT_FAILURE); }
}
using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
constexpr PriorityAction pass{static_cast<int>(ActionKind::pass), no_target, no_target};

int id(std::string_view name) {
    int value = cards_definition_id(name.data(), name.size());
    require(value > 0, "missing probe definition");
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
    require(cards_priority_hash(position) == cards_priority_recompute_hash(position), "hash mismatch");
}
void neural_rejected(const PooledModel* model, PriorityPosition* position, PriorityAction action) {
    double logit = 0., value = 0.;
    require(cards_native_predict(model, position, nullptr, &pass, 1, &logit, &value),
            "semantic model could not encode the same position with a pass action");
    require(!cards_native_predict(model, position, nullptr, &action, 1, &logit, &value),
            "dynamic action unexpectedly encoded; update catalog readiness policy");
}
void variable(const PooledModel* model) {
    auto root = base();
    root.card_count = 1;
    root.cards[0] = {id("Catalog Variable Probe"), 0, static_cast<int>(Zone::hand),
                    0, 1, 0, no_target, no_target};
    root.mana[static_cast<int>(Color::red)][0] = 4;
    Position position(cards_priority_create(&root), &cards_priority_destroy);
    require(static_cast<bool>(position), "variable probe root rejected");
    auto hash = cards_priority_hash(position.get());
    const PriorityAction cast{static_cast<int>(ActionKind::cast), 0, first_player_target + 1,
                              cards::payment_key(0, 3)};
    neural_rejected(model, position.get(), cast);
    apply(position.get(), cast);
    require(view(position.get()).mana[static_cast<int>(Color::red)][0] == 0, "variable payment incorrect");
    apply(position.get(), pass);
    apply(position.get(), pass);
    require(view(position.get()).life[1] == 15, "variable damage incorrect");
    require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash,
            "variable probe undo mismatch");
}
void modal(const PooledModel* model) {
    auto root = base();
    root.card_count = 2;
    root.cards[0] = {id("Catalog Modal Probe"), 0, static_cast<int>(Zone::hand),
                    0, 1, 0, no_target, no_target};
    root.cards[1] = {id("Catalog Variable Probe"), 0, static_cast<int>(Zone::library),
                    0, 1, 0, no_target, no_target};
    root.library_top[0] = 1;
    root.mana[static_cast<int>(Color::white)][0] = 3;
    for (int mode = 1; mode <= 2; ++mode) {
        Position position(cards_priority_create(&root), &cards_priority_destroy);
        require(static_cast<bool>(position), "modal probe root rejected");
        const auto hash = cards_priority_hash(position.get());
        const PriorityAction cast{static_cast<int>(ActionKind::cast), 0, no_target, cards::cast_key(mode, 0)};
        neural_rejected(model, position.get(), cast);
        apply(position.get(), cast);
        apply(position.get(), pass);
        apply(position.get(), pass);
        const auto after = view(position.get());
        require(after.life[0] == (mode == 1 ? 20 : 24), "modal life gain incorrect");
        require(after.cards[1].zone == static_cast<int>(mode == 1 ? Zone::hand : Zone::library),
                "modal draw incorrect");
        require(after.cards[0].zone == static_cast<int>(Zone::graveyard), "modal spell not resolved");
        require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash,
                "modal probe undo mismatch");
    }
}
}
int main(int argc, char** argv) {
    require(argc == 2, "expected zero-weight semantic model path");
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(
        cards_pooled_model_load(argv[1]), &cards_pooled_model_destroy);
    require(static_cast<bool>(model) && cards_native_model_schema(model.get()) == 5,
            "semantic probe model failed to load");
    variable(model.get());
    modal(model.get());
    std::cout << "choice rules passed; neural rejection confirmed\n";
}
