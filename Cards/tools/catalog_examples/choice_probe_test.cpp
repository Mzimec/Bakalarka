// Synthetic variable-cost and modal behavior test; no production definitions.
#include "priority.hpp"
#include "../rules/card_rules.hpp"
#include "../model/encoder.hpp"
#include "policy_value.hpp"
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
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
struct Features {
    std::vector<std::int64_t> bundles;
    std::vector<double> x;
    std::int64_t stack_bundle = -1;
    double stack_x = -1.;
};
void collect(void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
    auto& out = *static_cast<Features*>(context);
    const auto& actions = batch->actions;
    require(actions.count && actions.bundle && actions.values, "missing dense action buffer");
    out.bundles.assign(actions.bundle, actions.bundle + actions.count);
    out.x.assign(actions.count, 0.);
    const auto& args = batch->arguments;
    require(!args.count || (args.values && args.owner && args.width > 10),
            "missing dense argument buffer");
    for (std::size_t i = 0; i < args.count; ++i) {
        require(args.owner[i] >= 0 && static_cast<std::size_t>(args.owner[i]) < actions.count,
                "invalid argument owner");
        const auto* row = args.values + i * args.width;
        if (row[2] > 0.) out.x[args.owner[i]] = std::max(out.x[args.owner[i]], row[10]);
    }
    const auto& relations = batch->relations;
    const auto& entities = batch->entities;
    require(!relations.count || (relations.values && relations.source && relations.target && relations.width > 7),
            "missing dense relation buffer");
    require(!entities.count || (entities.values && entities.bundle && entities.width > 16),
            "missing dense entity buffer");
    for (std::size_t i = 0; i < relations.count; ++i) {
        const auto* row = relations.values + i * relations.width;
        if (row[cards::detail::stack_source_column] <= 0. || row[6] <= 0. || row[7] <= 0.
                || relations.source[i] < 0 || relations.target[i] < 0) continue;
        require(static_cast<std::size_t>(relations.source[i]) < entities.count
                && static_cast<std::size_t>(relations.target[i]) < entities.count,
                "invalid stack relation endpoint");
        out.stack_bundle = entities.bundle[relations.source[i]];
        out.stack_x = entities.values[relations.target[i] * entities.width + 16];
    }
}
Features features(const PooledModel* model, PriorityPosition* position,
                  const PriorityAction* actions, std::size_t count) {
    std::cerr << "visit features: " << count << " actions" << std::endl;
    Features result;
    require(cards_visit_entity_features(model, position, nullptr, actions, count, collect, &result),
            "entity feature visitor rejected choice menu");
    std::cerr << "visit features passed" << std::endl;
    return result;
}
void neural_menu(const PooledModel* model, PriorityPosition* position) {
    std::cerr << "enumerate legal menu" << std::endl;
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    require(!menu.empty() && cards_priority_actions(position, menu.data(), menu.size()) == menu.size(),
            "cannot enumerate legal menu");
    std::vector<double> logits(menu.size());
    double value = 0.;
    std::cerr << "predict menu: " << menu.size() << " actions" << std::endl;
    require(cards_native_predict(model, position, nullptr, menu.data(), menu.size(), logits.data(), &value),
            "entity model rejected full legal choice menu");
    require(std::isfinite(value), "nonfinite choice value");
    for (double logit : logits) require(std::isfinite(logit), "nonfinite choice logit");
    std::cerr << "predict menu passed" << std::endl;
}
void neural_variable(const PooledModel* model, PriorityPosition* position) {
    const std::array<PriorityAction, 3> choices{
        PriorityAction{static_cast<int>(ActionKind::cast), 0, first_player_target + 1, cards::payment_key(0, 0)},
        PriorityAction{static_cast<int>(ActionKind::cast), 0, first_player_target + 1, cards::payment_key(0, 1)},
        PriorityAction{static_cast<int>(ActionKind::cast), 0, first_player_target + 1, cards::payment_key(0, 3)}
    };
    neural_menu(model, position);
    const auto f = features(model, position, choices.data(), choices.size());
    require(f.bundles[0] != 0 && f.bundles[0] == f.bundles[1] && f.bundles[1] == f.bundles[2],
            "variable actions need shared program semantics");
    for (int i = 0; i < 3; ++i) {
        const int x = cards::payment_x(choices[i].ability);
        require(std::abs(f.x[i] - std::log1p(x)) < 1e-10, "X parameter feature mismatch");
    }
}
std::array<std::int64_t, 2> neural_modal(const PooledModel* model, PriorityPosition* position) {
    const std::array<PriorityAction, 2> choices{
        PriorityAction{static_cast<int>(ActionKind::cast), 0, no_target, cards::cast_key(1, 0)},
        PriorityAction{static_cast<int>(ActionKind::cast), 0, no_target, cards::cast_key(2, 0)}
    };
    neural_menu(model, position);
    const auto f = features(model, position, choices.data(), choices.size());
    require(f.bundles[0] > 0 && f.bundles[1] > 0 && f.bundles[0] != f.bundles[1],
            "distinct modal programs collapsed to the same semantic bundle");
    return {f.bundles[0], f.bundles[1]};
}
void variable(const PooledModel* model, bool entity_choices) {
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
    if (entity_choices) neural_variable(model, position.get());
    else neural_rejected(model, position.get(), cast);
    apply(position.get(), cast);
    if (entity_choices) {
        neural_menu(model, position.get());
        const auto stack = features(model, position.get(), &pass, 1);
        require(stack.stack_bundle > 0 && std::abs(stack.stack_x - std::log1p(3)) < 1e-10,
                "variable stack feature mismatch");
    }
    require(view(position.get()).mana[static_cast<int>(Color::red)][0] == 0, "variable payment incorrect");
    apply(position.get(), pass);
    apply(position.get(), pass);
    require(view(position.get()).life[1] == 15, "variable damage incorrect");
    require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash,
            "variable probe undo mismatch");
}
void modal(const PooledModel* model, bool entity_choices) {
    auto root = base();
    root.card_count = 2;
    root.cards[0] = {id("Catalog Modal Probe"), 0, static_cast<int>(Zone::hand),
                    0, 1, 0, no_target, no_target};
    root.cards[1] = {id("Catalog Variable Probe"), 0, static_cast<int>(Zone::library),
                    0, 1, 0, no_target, no_target};
    root.library_top[0] = 1;
    root.mana[static_cast<int>(Color::white)][0] = 3;
    std::array<std::int64_t, 2> stack_bundles{};
    for (int mode = 1; mode <= 2; ++mode) {
        Position position(cards_priority_create(&root), &cards_priority_destroy);
        require(static_cast<bool>(position), "modal probe root rejected");
        const auto hash = cards_priority_hash(position.get());
        const PriorityAction cast{static_cast<int>(ActionKind::cast), 0, no_target, cards::cast_key(mode, 0)};
        if (entity_choices) neural_modal(model, position.get());
        else neural_rejected(model, position.get(), cast);
        apply(position.get(), cast);
        if (entity_choices) {
            neural_menu(model, position.get());
            stack_bundles[mode - 1] = features(model, position.get(), &pass, 1).stack_bundle;
        }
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
    if (entity_choices) require(stack_bundles[0] > 0 && stack_bundles[1] > 0
            && stack_bundles[0] != stack_bundles[1], "modal stack semantic bundles collapsed");
}
}
int main(int argc, char** argv) {
    require(argc == 2 || argc == 3, "expected zero-weight semantic model path and optional entity flag");
    const bool entity_choices = argc == 3 && std::string_view(argv[2]) == "entity";
    require(argc == 2 || entity_choices, "unknown test mode");
    std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(
        cards_pooled_model_load(argv[1]), &cards_pooled_model_destroy);
    require(static_cast<bool>(model) && cards_native_model_schema(model.get()) == 5,
            "semantic probe model failed to load");
    std::cerr << "variable fixture" << std::endl;
    variable(model.get(), entity_choices);
    std::cerr << "modal fixture" << std::endl;
    modal(model.get(), entity_choices);
    std::cout << (entity_choices ? "choice rules, full legal menus, X and modal stack features passed\n"
                                 : "choice rules passed; neural rejection confirmed\n");
}
