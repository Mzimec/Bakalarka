// Verify semantic inference through actual legal menus above the one-hot identity width.
#include "priority.hpp"
#include "../model/encoder.hpp"
#include "../rules/card_rules.hpp"
#include "policy_value.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { std::cerr << message << '\n'; std::exit(EXIT_FAILURE); }
}
using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;
using Model = std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)>;

constexpr PriorityAction pass{static_cast<int>(ActionKind::pass), no_target, no_target};
void visit(void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
    auto& count = *static_cast<std::size_t*>(context);
    require(batch && batch->entities.count && batch->bundles, "empty semantic batch");
    for (const auto* rows : {&batch->entities, &batch->actions, &batch->arguments, &batch->relations}) {
        if (!rows->bundle) continue;
        for (std::size_t i = 0; i < rows->count; ++i) {
            require(rows->bundle[i] >= -1 && (rows->bundle[i] < 0 ||
                    static_cast<std::size_t>(rows->bundle[i]) < batch->bundles), "semantic bundle out of range");
        }
    }
    count = batch->entities.count;
}
std::vector<PriorityAction> predict(const PooledModel* model, PriorityPosition* position) {
    std::vector<PriorityAction> menu(cards_priority_actions(position, nullptr, 0));
    require(!menu.empty() && cards_priority_actions(position, menu.data(), menu.size()) == menu.size(),
            "cannot enumerate high-ID legal menu");
    std::vector<double> logits(menu.size()), repeated(menu.size());
    double value = 0., value2 = 0.;
    std::size_t visible = 0;
    require(cards_visit_entity_features(model, position, nullptr, menu.data(), menu.size(), visit, &visible)
            && visible, "cannot visit high-ID entity features");
    require(cards_native_predict(model, position, nullptr, menu.data(), menu.size(), logits.data(), &value),
            "semantic model rejected high-ID legal menu");
    require(cards_native_predict(model, position, nullptr, menu.data(), menu.size(), repeated.data(), &value2),
            "repeat high-ID inference failed");
    require(std::isfinite(value) && std::isfinite(value2) && std::abs(value-value2) < 1e-10,
            "nonfinite or nondeterministic value");
    for (std::size_t i = 0; i < logits.size(); ++i)
        require(std::isfinite(logits[i]) && std::isfinite(repeated[i]) &&
                std::abs(logits[i]-repeated[i]) < 1e-10, "nonfinite or nondeterministic logit");
    return menu;
}
void apply(PriorityPosition* position, PriorityAction action) {
    require(cards_priority_apply(position, action), "high-ID action rejected");
    require(cards_priority_hash(position) == cards_priority_recompute_hash(position), "hash mismatch");
}
}

int main(int argc, char** argv) {
    require(argc >= 6, "expected semantic model, identity model, semantic width and boundary IDs");
    const auto width = static_cast<std::size_t>(std::strtoul(argv[3], nullptr, 10));
    const auto count = cards_entity_identity_count();
    require(width > 1 && count == width + 1 && !cards_entity_identity_supported(),
            "not the first identity overflow boundary");
    Model model(cards_pooled_model_load(argv[1]), &cards_pooled_model_destroy);
    require(model && cards_native_model_schema(model.get()) == 5, "semantic model not supported");
    Model identity(cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
    require(!identity, "identity ablation must fail closed above its width");

    // One cast source per root avoids ambiguity between equivalent hand cards.
    // Verify the exact physical definition before any action or inference.
    for (int arg = 4; arg < argc; ++arg) {
        const auto definition = static_cast<int>(std::strtoul(argv[arg], nullptr, 10));
        require(definition > 0 && static_cast<std::size_t>(definition) <= count, "invalid boundary ID");
        std::cerr << "testing roster definition " << definition << std::endl;
        PositionImage root{};
        root.life[0] = root.life[1] = 20;
        root.main_phase = 1;
        root.phase = static_cast<int>(Phase::precombat_main);
        root.turn = 2;
        root.card_count = 2;
        root.library_top[0] = root.library_top[1] = no_target;
        root.cards[0] = {definition, 0, static_cast<int>(Zone::hand), 0, 1, 0, no_target, no_target};
        root.cards[1] = {definition, 1, static_cast<int>(Zone::battlefield), 0, 1, 0, no_target, no_target};
        root.mana[static_cast<int>(Color::green)][0] = 10;
        Position position(cards_priority_create(&root), &cards_priority_destroy);
        require(static_cast<bool>(position), "boundary root rejected");
        const auto hash = cards_priority_hash(position.get());
        const auto verify = [&](Zone zone) {
            PositionImage image{};
            cards_priority_image(position.get(), &image);
            if (image.cards[0].kind != definition || image.cards[1].kind != definition)
                std::cerr << "expected " << definition << ", exported "
                          << image.cards[0].kind << " and " << image.cards[1].kind << std::endl;
            require(image.cards[0].kind == definition && image.cards[1].kind == definition,
                    "definition ID truncated during image round trip");
            require(image.cards[0].zone == static_cast<int>(zone), "unexpected cast source zone");
            require(image.cards[1].zone == static_cast<int>(Zone::battlefield), "opponent witness moved");
            TriggerFacts facts{};
            require(cards_priority_permanent_facts(position.get(), 1, &facts)
                    && facts.kind == definition && facts.power == 2 && facts.toughness == 3,
                    "opponent witness definition or stats corrupted");
            if (zone == Zone::battlefield) {
                require(cards_priority_permanent_facts(position.get(), 0, &facts)
                        && facts.kind == definition && facts.power == 2 && facts.toughness == 3,
                        "resolved definition or stats corrupted");
            }
        };
        verify(Zone::hand);
        const auto menu = predict(model.get(), position.get());
        const auto it = std::find_if(menu.begin(), menu.end(), [](const PriorityAction& a) {
            return a.kind == static_cast<int>(ActionKind::cast) && a.card == 0;
        });
        if (it == menu.end()) {
            for (const auto& action : menu)
                std::cerr << "menu: " << action.kind << ' ' << action.card << ' '
                          << action.target << ' ' << action.ability << std::endl;
        }
        require(it != menu.end(), "missing boundary card cast");
        apply(position.get(), *it);
        verify(Zone::stack);
        predict(model.get(), position.get());
        apply(position.get(), pass);
        apply(position.get(), pass);
        verify(Zone::battlefield);
        predict(model.get(), position.get());
        require(cards_priority_undo(position.get(), 0) && cards_priority_hash(position.get()) == hash, "undo failed");
        verify(Zone::hand);
    }
    std::cout << "Semantic full-menu inference, exact roster IDs and undo passed; identity model rejected.\n";
}
