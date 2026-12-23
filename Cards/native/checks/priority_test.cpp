#include "../ai/frontier_cache_budget.hpp"
/*!
 * @file priority_test.cpp
 * @brief Exercise native game snapshots, undo, search and interactions between rules.
 *
 * Exercises packed actions, imported and native game positions, rule resolution and the native search APIs.
 * Small constructed positions isolate rule interactions and make the expected result reproducible.
 */
#include "priority.hpp"
#include "../model/encoder.hpp"

#include "neural_candidate_product_test.hpp"
#include "root_gumbel_test.hpp"
#include "completed_q_test.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#ifdef CARDS_P57_PROFILE
extern "C" CARDS_API bool cards_priority_verify_view_transition(
        const PriorityPosition*, PriorityAction) noexcept;
#endif

namespace {
constexpr PriorityAction pass{0, -1, -1};
constexpr PriorityAction shock{1, 1, first_player_target + 1};
constexpr PriorityAction counter{1, 4, 1};

void require(bool condition, const char* description) {
    if (condition) return;
    std::cerr << description << '\n';
    std::exit(EXIT_FAILURE);
}

PositionImage position_image(bool answered) {
    PositionImage image{};
    image.life[0] = 20;
    image.life[1] = 2;
    image.main_phase = 1;
    image.library_top[0] = image.library_top[1] = no_target;
    image.card_count = answered ? 5 : 2;
    image.cards[0] = {1, 0, 3, 0, 1, 0, no_target, no_target}; // Mountain
    image.cards[1] = {3, 0, 2, 0, 1, 0, no_target, no_target}; // Shock
    if (answered) {
        image.cards[2] = {2, 1, 3, 0, 1, 0, no_target, no_target}; // Island
        image.cards[3] = {2, 1, 3, 0, 1, 0, no_target, no_target}; // Island
        image.cards[4] = {4, 1, 2, 0, 1, 0, no_target, no_target}; // Counterspell
    }
    return image;
}

using Position = std::unique_ptr<PriorityPosition, decltype(&cards_priority_destroy)>;

PositionImage view(const PriorityPosition* position) {
    PositionImage image;
    cards_priority_image(position, &image);
    return image;
}

void apply(PriorityPosition* position, PriorityAction action) {
#ifdef CARDS_P57_PROFILE
    require(cards_priority_verify_view_transition(position, action),
            "incremental information view changed after applying and undoing a fixture action");
#endif
    require(cards_priority_apply(position, action), "expected a legal action");
    require(cards_priority_hash(position) == cards_priority_recompute_hash(position), "incremental hash mismatch");
}

void check_undo(PriorityPosition* position, std::size_t mark, const PositionImage& before, std::uint64_t hash) {
    require(cards_priority_undo(position, mark), "undo mark rejected");
    const auto after = view(position);
    require(std::memcmp(&before, &after, sizeof before) == 0, "undo changed position bytes");
    require(cards_priority_hash(position) == hash, "undo changed hash");
}

void test_cleanup_import() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.turn = 2;
    image.phase = static_cast<int>(Phase::end_step);
    image.card_count = 9;
    image.cards[0] = {static_cast<int>(CardKind::serra_angel), 0, static_cast<int>(Zone::battlefield),
                      0, 1, 4, no_target, no_target};
    image.cards[0].temporary_power = 2;
    image.cards[0].temporary_toughness = 2;
    for (int slot = 1; slot < image.card_count; ++slot) {
        image.cards[slot] = {static_cast<int>(CardKind::plains), 0, static_cast<int>(Zone::hand),
                             0, 1, 0, no_target, no_target};
    }
    image.cards[1].kind = static_cast<int>(CardKind::tactical_advantage);
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "end step position rejected");
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto before = view(position.get());
    require(before.decision == static_cast<int>(Decision::discard)
            && before.cards[0].temporary_power == 2 && before.cards[0].temporary_toughness == 2
            && before.cards[0].damage == 4, "cleanup must keep the bonus and damage through discard");
    const auto hash = cards_priority_hash(position.get());
    Position imported(cards_priority_create(&before), &cards_priority_destroy);
    require(imported && cards_priority_hash(imported.get()) == hash, "discard snapshot changed the active effects");
    const auto mark = cards_priority_mark(position.get());
    apply(position.get(), {static_cast<int>(ActionKind::discard), 1, no_target});
    const auto after = view(position.get());
    require(after.turn == 3 && after.cards[0].zone == static_cast<int>(Zone::battlefield) && after.cards[0].damage == 0
            && after.cards[0].temporary_toughness == 0, "cleanup failed to remove damage and the temporary bonus together");
    check_undo(position.get(), mark, before, hash);
}

void test_tactical_mana_in_search() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.turn = 5;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.main_phase = 1;
    image.menu_flags = MenuFlag::offer_mana;
    image.card_count = 6;
    image.cards[0] = {static_cast<int>(CardKind::woodland_mystic), 0, 3, 0, 1, 0, no_target, no_target};
    image.cards[1] = {static_cast<int>(CardKind::forest), 0, 3, 0, 1, 0, no_target, no_target};
    image.cards[2] = {static_cast<int>(CardKind::baloth_packhunter), 0, 3, 0, 1, 0, no_target, no_target};
    image.cards[3] = {static_cast<int>(CardKind::sengir_vampire), 1, 3, 0, 1, 0, no_target, no_target};
    image.cards[4] = {static_cast<int>(CardKind::rabid_bite), 0, 2, 0, 1, 0, no_target, no_target};
    image.cards[5] = {static_cast<int>(CardKind::shock), 1, 4, 0, 1, 0, no_target, no_target};
    image.stack_size = 1;
    image.stack[0] = {5, 0, 1, static_cast<int>(StackKind::spell)};

    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "mana response fixture rejected");
    const SampledSearchConfig config{31, 4, 128, 8, {}};
    SampledSearchResult result{};
    std::array<RootActionStatistics, 2> rows{};
    std::size_t count = 0;
    require(cards_priority_search_report(position.get(), &config, SearchBackend::ismcts,
                                        &result, rows.data(), rows.size(), &count) && count == 2,
            "IS-MCTS lost the threatened source or admitted the unthreatened forest");
    const PriorityAction float_mana{static_cast<int>(ActionKind::activate), 0, no_target};
    require(rows[0].action == float_mana || rows[1].action == float_mana, "mana response missing from root");
    check_undo(position.get(), 0, image, cards_priority_hash(position.get()));
    apply(position.get(), float_mana);
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto after = view(position.get());
    require(after.mana[static_cast<int>(Color::green)][0] == 1
            && after.cards[0].zone == static_cast<int>(Zone::graveyard), "mana was lost when Shock resolved");
    const auto size = cards_priority_actions(position.get(), nullptr, 0);
    std::vector<PriorityAction> legal(size);
    cards_priority_actions(position.get(), legal.data(), legal.size());
    const PriorityAction bite{static_cast<int>(ActionKind::cast), 4, 2, 0, 3};
    require(std::ranges::find(legal, bite) != legal.end(), "floating mana did not enable Rabid Bite");
}

void test_flat_and_widening_search() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.turn = 3;
    image.phase = static_cast<int>(Phase::declare_attackers);
    image.passes = 3;
    image.decision = static_cast<int>(Decision::attackers);
    image.decision_card = 1;
    image.card_count = 3;
    for (auto& row : std::span(image.cards).first(3)) {
        row = {static_cast<int>(CardKind::nest_robber), 0, 3, 0, 1, 0, no_target, no_target};
    }
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "flat combat fixture rejected");
    const auto hash = cards_priority_hash(position.get());
    const SampledSearchConfig config{31, 4, 8, 8, {}};
    SampledSearchResult result{};
    std::array<PriorityAction, spell_binding_capacity + 1> plan{};
    std::size_t count = 0;
    require(cards_priority_choose_plan(position.get(), &config, SearchBackend::ismcts_flat,
        &result, plan.data(), plan.size(), &count) && count == 3 && result.root_actions == 8,
        "three attackers must present eight full declarations");
    check_undo(position.get(), 0, image, hash);
    for (const auto action : std::span(plan).first(count)) apply(position.get(), action);
    require(view(position.get()).decision == static_cast<int>(Decision::priority), "flat plan did not finish declaration");
    check_undo(position.get(), 0, image, hash);
    require(cards_priority_choose_plan(position.get(), &config, SearchBackend::ismcts_flat_widening,
        &result, plan.data(), plan.size(), &count) && count == 3 && result.covered_actions <= 8,
        "widened search must return a complete legal declaration");
    check_undo(position.get(), 0, image, hash);
}

PositionImage wide_target_image() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.turn = 13;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.main_phase = 1;
    image.mana[static_cast<int>(Color::green)][0] = 2;
    image.card_count = 25;
    image.cards[0] = {static_cast<int>(CardKind::rabid_bite), 0, 2, 0, 1, 0, no_target, no_target};
    for (int i = 1; i <= 12; ++i) {
        image.cards[i] = {static_cast<int>(CardKind::baloth_packhunter), 0, 3, 0, 1, 0, no_target, no_target};
        image.cards[i + 12] = {static_cast<int>(CardKind::sengir_vampire), 1, 3, 0, 1, 0, no_target, no_target};
    }
    return image;
}

void test_widening_target_prefix() {
    const auto image = wide_target_image();
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "target prefix fixture rejected");
    const auto hash = cards_priority_hash(position.get());
    SampledSearchConfig settings{31, 4, 128, 8, {}};
    std::array<RootActionStatistics, 145> full{}, prefix{};
    SampledSearchResult result{};
    std::size_t count = 0;
    require(cards_priority_search_report(position.get(), &settings, SearchBackend::ismcts,
        &result, full.data(), full.size(), &count) && count == full.size(), "wrong exhaustive target menu");
    for (const auto backend : {SearchBackend::ismcts_widening, SearchBackend::ismcts_flat_widening}) {
        require(cards_priority_search_report(position.get(), &settings, backend,
            &result, prefix.data(), prefix.size(), &count) && count == full.size()
            && result.root_actions == 145 && result.covered_actions == 46, "wrong target prefix or legal count");
        int visits = 0;
        for (std::size_t i = 0; i < full.size(); ++i) {
            require(full[i].action == prefix[i].action, "a root report lost or reordered a legal target pair");
            visits += prefix[i].visits;
        }
        require(visits == settings.iterations, "wrong number of root visits");
        const auto expected = result.search.choice;
        std::array<PriorityAction, spell_binding_capacity + 1> plan{};
        require(cards_priority_choose_plan(position.get(), &settings, backend, &result, plan.data(),
            plan.size(), &count) && count == 1 && plan[0] == expected, "search without a report changed the choice");
        apply(position.get(), plan[0]);
        check_undo(position.get(), 0, image, hash);
    }
    settings.iterations = 16;
    constexpr auto ranked = SearchBackend::ismcts_uct_ranked_requests;
    require(cards_priority_search_report(position.get(), &settings, ranked, &result, prefix.data(), prefix.size(), &count)
            && count == 64 && result.covered_actions == 16, "wide targeting did not respect the menu or visit budget");
    std::array<bool, 13> sources{};
    for (const auto& row : std::span(prefix).first(count)) {
        if (row.visits && row.action.kind == static_cast<int>(ActionKind::cast)) sources[row.action.target] = true;
    }
    require(std::ranges::count(sources, true) >= 6, "early visits clustered around too few first targets");
    const auto collect = [&](int random, auto& rows) {
        require(cards_priority_ranked_search_report(position.get(), &settings, random, &result,
                                                    rows.data(), rows.size(), &count)
                && count == 64 && result.covered_actions == 16, "random quota changed the menu or visit budget");
        check_undo(position.get(), 0, image, hash);
    };
    std::array<RootActionStatistics, 64> defaults{}, scored{}, random{}, repeat{};
    collect(default_ranked_random_candidates, defaults);
    require(std::ranges::equal(defaults, std::span(prefix).first(defaults.size()), std::equal_to<>{},
                               &RootActionStatistics::action, &RootActionStatistics::action),
            "an explicit default quota changed the existing menu");
    collect(0, scored);
    collect(max_ranked_random_candidates, random);
    collect(max_ranked_random_candidates, repeat);
    require(std::ranges::equal(random, repeat, std::equal_to<>{}, &RootActionStatistics::action, &RootActionStatistics::action),
            "the random menu must be reproducible with the same seed");
    require(std::ranges::any_of(random, [&](const auto& row) {
        return std::ranges::find(scored, row.action, &RootActionStatistics::action) == scored.end();
    }), "the increased quota must admit different candidates");
    require(!cards_priority_ranked_search_report(position.get(), &settings, max_ranked_random_candidates + 1, &result,
                                                 repeat.data(), repeat.size(), &count), "accepted an excessive random quota");
}

void test_neural_action_chunk_reuse(const PooledModel* model) {
    const auto image = wide_target_image();
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "neural action chunk fixture rejected");
    const auto hash = cards_priority_hash(position.get());
    SampledSearchConfig settings{31, 4, 64, 8, {}};
    settings.selection = SearchSelection::neural_puct;
    settings.model = model;
    const CandidateSearchOptions options{};
    std::array<std::array<PriorityAction, cards_capacity>, 2> plans{};
    std::array<std::size_t, 2> lengths{};
    std::array<NeuralSearchWork, 2> work{};
    std::array<SampledSearchResult, 2> results{};
    for (int repeat = 0; repeat < 2; ++repeat) {
        require(cards_priority_neural_search_v2(position.get(), &settings, &options, repeat, &results[repeat],
                    plans[repeat].data(), plans[repeat].size(), &lengths[repeat], &work[repeat])
                && results[repeat].neural_priors > 0,
                "neural action chunk fixture must exercise the policy head");
        check_undo(position.get(), 0, image, hash);
    }
    require(work[0].forward.reused_state_batches > 0 && work[1].forward.reused_state_batches == 0
                && work[0].forward.batches == work[1].forward.batches
                && work[0].forward.state_batches + work[0].forward.reused_state_batches == work[1].forward.state_batches,
            "wide neural menus must reuse their board projection between action chunks");
    require(work[0].search.trajectory_fingerprint == work[1].search.trajectory_fingerprint
                && results[0].mean_value == results[1].mean_value
                && std::ranges::equal(std::span(plans[0]).first(lengths[0]), std::span(plans[1]).first(lengths[1])),
            "sharing the board projection must preserve the search trajectories and selected plan");

    const auto actor = cards_priority_actor(position.get());
    std::vector<PriorityAction> menu(cards_priority_actions(position.get(), nullptr, 0));
    require(menu.size() > 32 && cards_priority_actions(position.get(), menu.data(), menu.size()) == menu.size(),
            "projection fixture must span action chunks");
    const auto numerically_equal = [](double a, double b) {
        return std::abs(a - b) <= 1e-10 * std::max({1., std::abs(a), std::abs(b)});
    };
    std::vector<double> reference(menu.size()), projected(menu.size());
    double reference_value{}, projected_value{}, opponent_reference{}, opponent_projected{};
    const auto predict = [&](int flags, int viewer, std::span<const PriorityAction> moves, double* logits, double& value) {
        return cards_predict_neural_menu(model, position.get(), viewer, nullptr, nullptr, moves.data(),
                                         moves.size(), flags, logits, &value);
    };
    require(predict(0, actor, menu, reference.data(), reference_value)
                && predict(0, 1 - actor, {}, nullptr, opponent_reference), "baseline neural predictions failed");
    for (const int flags : {int(neural_relation_endpoints), neural_relation_endpoints | neural_argument_endpoints,
                            int(neural_default_forward), neural_default_forward | neural_repeat_board,
                            neural_default_forward | neural_cache_argument_subtrees}) {
        require(predict(flags, actor, menu, projected.data(), projected_value)
                    && predict(flags, 1 - actor, {}, nullptr, opponent_projected)
                    && numerically_equal(reference_value, projected_value)
                    && numerically_equal(opponent_reference, opponent_projected)
                    && std::ranges::equal(reference, projected, numerically_equal),
                "reusing endpoint projections changed the visible neural predictions");
    }
    check_undo(position.get(), 0, image, hash);
}

void test_target_symmetry() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.main_phase = 1;
    image.turn = 13;
    image.mana[static_cast<int>(Color::red)][0] = 2;
    image.card_count = 3;
    image.cards[0] = {static_cast<int>(CardKind::shock), 0, 2, 0, 1, 0, no_target, no_target};
    image.cards[1] = image.cards[2] = {static_cast<int>(CardKind::fencing_ace), 1, 3, 0, 1, 0, no_target, no_target};
    const SampledSearchConfig settings{31, 4, 16, 8, {}};
    const auto report_size = [&](PriorityPosition* position, SearchBackend backend) {
        SampledSearchResult result{};
        std::size_t count = 0;
        require(cards_priority_search_report(position, &settings, backend, &result, nullptr, 0, &count)
                && result.root_actions == static_cast<int>(count) && result.worlds == 4,
                "target symmetry failed to return a search report");
        return count;
    };
    const auto cast_at = [](int target) {
        return PriorityAction{static_cast<int>(ActionKind::cast), 0, target};
    };
    Position a(cards_priority_create(&image), &cards_priority_destroy);
    Position b(cards_priority_create(&image), &cards_priority_destroy);
    require(a && b, "target symmetry fixture rejected");
    const auto hash = cards_priority_hash(a.get());
    require(report_size(a.get(), SearchBackend::ismcts) == 5
            && report_size(a.get(), SearchBackend::ismcts_target_symmetry) == 4
            && report_size(a.get(), SearchBackend::ismcts_widening_target_symmetry) == 4,
            "identical creatures must share a Shock branch while both players remain targetable");
    check_undo(a.get(), 0, image, hash);
    apply(a.get(), cast_at(1));
    apply(b.get(), cast_at(2));
    for (auto* position : {a.get(), b.get()}) {
        apply(position, pass);
        apply(position, pass);
    }
    const auto actual = view(a.get());
    auto other = view(b.get());
    std::swap(other.cards[1], other.cards[2]);
    require(std::memcmp(&actual, &other, sizeof(actual)) == 0,
            "different members of the same target class must give permuted successors");

    image.cards[2].plus_counters = 1;
    a.reset(cards_priority_create(&image));
    require(a && report_size(a.get(), SearchBackend::ismcts_target_symmetry) == 5,
            "a counter must distinguish otherwise identical targets");
    image.cards[2].plus_counters = 0;
    image.card_count = 4;
    image.cards[3] = {static_cast<int>(CardKind::pacifism), 0, 3, 0, 1, 0, 2, no_target};
    a.reset(cards_priority_create(&image));
    require(a && report_size(a.get(), SearchBackend::ismcts_target_symmetry) == 5,
            "a linked aura must preserve concrete targets");

    image.cards[3] = image.cards[0];
    a.reset(cards_priority_create(&image));
    require(static_cast<bool>(a), "Shock response fixture rejected");
    apply(a.get(), cast_at(1));
    require(report_size(a.get(), SearchBackend::ismcts_target_symmetry) == 5,
            "a spell already on the stack must preserve concrete targets");

    image.card_count = 5;
    image.cards[0].kind = static_cast<int>(CardKind::rabid_bite);
    image.mana[static_cast<int>(Color::green)][0] = 2;
    image.cards[3] = image.cards[4] = image.cards[1];
    image.cards[3].owner = image.cards[4].owner = 0;
    a.reset(cards_priority_create(&image));
    require(a && report_size(a.get(), SearchBackend::ismcts_widening) == 5
            && report_size(a.get(), SearchBackend::ismcts_widening_target_symmetry) == 2,
            "independent target classes must reduce both dimensions of Rabid Bite");
}

void test_token_slots() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.phase = static_cast<int>(Phase::declare_attackers);
    image.turn = 2;
    image.priority = 1;
    image.had_attackers = 1;
    image.card_count = 4;
    image.cards[0] = {static_cast<int>(CardKind::serra_angel), 0, 3, 0, 1, 0, no_target, no_target, 0, CombatFlag::attacking};
    image.cards[1] = {static_cast<int>(CardKind::shock), 1, 4, 0, 1, 0, no_target, no_target};
    image.cards[2] = {static_cast<int>(CardKind::confront_the_assault), 1, 2, 0, 1, 0, no_target, no_target};
    image.cards[3].revision = 2;
    image.stack_size = 1;
    image.stack[0] = {1, 3, 1, 0}; // Targets the former token at revision 1.
    image.mana[static_cast<int>(Color::white)][1] = 5;
    constexpr PriorityAction create_spirits{static_cast<int>(ActionKind::cast), 2, no_target};

    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "an old target bound to an absent token failed to import");
    const auto hash = cards_priority_hash(position.get());
    apply(position.get(), create_spirits);
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto reused = view(position.get());
    require(reused.card_count == 6 && reused.cards[3].revision == 3
            && reused.cards[3].kind == static_cast<int>(CardKind::spirit_token), "first free slot was not reused");
    Position imported(cards_priority_create(&reused), &cards_priority_destroy);
    require(imported && cards_priority_hash(imported.get()) == cards_priority_hash(position.get()),
            "a reused token slot failed to round-trip");
    apply(position.get(), pass);
    apply(position.get(), pass);
    require(view(position.get()).cards[3].zone == static_cast<int>(Zone::battlefield),
            "a spell resolved against a different token incarnation");
    check_undo(position.get(), 0, image, hash);

    // Creating three tokens with one slot left must roll back the partial batch.
    image.card_count = cards_capacity;
    for (int card = 3; card < cards_capacity - 1; ++card) {
        image.cards[card] = {static_cast<int>(CardKind::plains), 0, 5, 0, 1, 0, no_target, no_target};
    }
    image.cards[cards_capacity - 1].revision = 2;
    image.stack[0].target = cards_capacity - 1;
    Position saturated(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(saturated), "saturated token test position failed to import");
    apply(saturated.get(), create_spirits);
    apply(saturated.get(), pass);
    const auto before = view(saturated.get());
    const auto before_mark = cards_priority_mark(saturated.get());
    const auto before_hash = cards_priority_hash(saturated.get());
    require(!cards_priority_apply(saturated.get(), pass), "token capacity overflow accepted");
    require(cards_priority_mark(saturated.get()) == before_mark, "failed token batch left undo rows");
    check_undo(saturated.get(), before_mark, before, before_hash);
}

void test_two_abilities_on_one_source() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.phase = static_cast<int>(Phase::declare_attackers);
    image.turn = 2;
    image.had_attackers = 1;
    image.passes = 3;
    image.decision = static_cast<int>(Decision::trigger_order);
    image.card_count = 3;
    image.cards[0] = {static_cast<int>(CardKind::siege_dragon), 0, 3, 1, 1, 0, no_target, no_target, 0, CombatFlag::attacking};
    image.cards[1] = {static_cast<int>(CardKind::wall_of_runes), 1, 3, 0, 1, 0, no_target, no_target};
    image.cards[2] = {static_cast<int>(CardKind::nest_robber), 1, 3, 0, 1, 0, no_target, no_target};
    image.pending_size = 2;
    image.pending[0] = {0, 0, no_target, 1, 0};
    image.pending[1] = {0, 1, first_player_target + 1, 1, 0};
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "valid position with two trigger identities rejected");
    const auto hash = cards_priority_hash(position.get());
    std::array<PriorityAction, 2> options;
    require(cards_priority_actions(position.get(), options.data(), options.size()) == 2
            && options[0] != options[1] && options[0].card == options[1].card, "ability order was collapsed to card identity");
    for (int order = 0; order < 2; ++order) {
        apply(position.get(), options[order]);
        const auto stacked = view(position.get());
        require(stacked.stack_size == 2 && stacked.stack[0].ability == order
                && stacked.stack[1].ability == 1 - order && stacked.pending_size == 0, "wrong abilities on stack");
        Position imported(cards_priority_create(&stacked), &cards_priority_destroy);
        require(imported && cards_priority_hash(imported.get()) == cards_priority_hash(position.get()),
                "stack ability identity failed to round-trip");
        for (int i = 0; i < 4; ++i) apply(position.get(), pass);
        const auto after = view(position.get());
        require(after.cards[1].zone == static_cast<int>(Zone::graveyard)
                && after.cards[2].zone == static_cast<int>(order ? Zone::graveyard : Zone::battlefield),
                "ability order did not affect the conditional damage");
        check_undo(position.get(), 0, image, hash);
    }
}
/*!
 * @brief Verify priority progression and reversible spell and ability execution.
 */
void test_priority() {
    const auto root = position_image(true);
    Position position(cards_priority_create(&root), &cards_priority_destroy);
    require(static_cast<bool>(position), "valid root rejected");
    const auto initial_hash = cards_priority_hash(position.get());
    std::array<PriorityAction, 3> options;
    options.fill(counter);
    require(cards_priority_actions(position.get(), options.data(), 2) == 3 && options[0] == counter,
            "short output buffer was written");
    require(cards_priority_actions(position.get(), options.data(), options.size()) == 3 &&
            options[0] == pass && options[2] == shock, "wrong root menu");
    require(!cards_priority_apply(position.get(), counter), "illegal action accepted");
    require(!cards_priority_undo(position.get(), 1), "future undo mark accepted");
    check_undo(position.get(), 0, root, initial_hash);

    apply(position.get(), shock);
    apply(position.get(), pass);
    const auto after_shock = view(position.get());
    const auto after_shock_hash = cards_priority_hash(position.get());
    const auto after_shock_mark = cards_priority_mark(position.get());
    require(after_shock.priority == 1 && after_shock.cards[0].tapped && after_shock.stack_size == 1,
            "casting or passing changed the wrong fields");
    PrioritySearchResult nested{};
    require(cards_priority_search(position.get(), 16, 8, &nested), "search from a non-root mark failed");
    require(cards_priority_mark(position.get()) == after_shock_mark, "search changed the existing undo history");
    check_undo(position.get(), after_shock_mark, after_shock, after_shock_hash);
    apply(position.get(), counter);
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto answered = view(position.get());
    require(answered.life[1] == 2 && answered.stack_size == 0 && answered.cards[2].tapped &&
            answered.cards[3].tapped && answered.cards[1].zone == 5 && answered.cards[4].zone == 5,
            "countered spell resolved or stayed on the stack");
    check_undo(position.get(), after_shock_mark, after_shock, after_shock_hash);
    apply(position.get(), pass);
    const auto lethal = view(position.get());
    require(lethal.closed && lethal.life[1] == 0, "unanswered lethal spell failed");
    check_undo(position.get(), 0, root, initial_hash);

    const auto lethal_root = position_image(false);
    Position lethal_position(cards_priority_create(&lethal_root), &cards_priority_destroy);
    require(static_cast<bool>(lethal_position), "valid lethal root rejected");
    const auto lethal_hash = cards_priority_hash(lethal_position.get());
    PrioritySearchResult result{};
    require(cards_priority_search(lethal_position.get(), 128, 8, &result) && result.choice == shock &&
            result.trajectories == 128 && result.nodes > 1 && result.advances >= 128 && result.max_undo > 0,
            "search missed lethal or reported invalid work");
    require(cards_priority_mark(lethal_position.get()) == 0, "search retained undo history");
    check_undo(lethal_position.get(), 0, lethal_root, lethal_hash);

    auto invalid = root;
    invalid.cards[0].owner = 2;
    require(cards_priority_create(&invalid) == nullptr, "invalid owner accepted");

    // Exercise the last card bit in a zone, a mana payment and a packed target.
    auto full = root;
    full.card_count = cards_capacity;
    for (int i = 5; i < cards_capacity; ++i) full.cards[i] = {2, 0, 1, 0, 1, 0, no_target, no_target};
    std::swap(full.cards[1], full.cards[cards_capacity - 1]); // Counterspell's target.
    std::swap(full.cards[cards_capacity - 2], full.cards[3]); // The second Island for the payment.
    Position full_position(cards_priority_create(&full), &cards_priority_destroy);
    require(static_cast<bool>(full_position), "full position rejected");
    const auto full_hash = cards_priority_hash(full_position.get());
    apply(full_position.get(), {1, cards_capacity - 1, first_player_target + 1});
    apply(full_position.get(), pass);
    apply(full_position.get(), {1, 4, cards_capacity - 1});
    require(view(full_position.get()).cards[cards_capacity - 2].tapped, "high-slot Island did not pay mana");
    apply(full_position.get(), pass);
    apply(full_position.get(), pass);
    require(view(full_position.get()).cards[cards_capacity - 1].zone == 5, "high-slot spell was not countered");
    check_undo(full_position.get(), 0, full, full_hash);
}

void test_library() {
    auto draw = position_image(false);
    draw.phase = static_cast<int>(Phase::upkeep);
    draw.turn = 2;
    draw.main_phase = 0;
    draw.card_count = 4;
    draw.cards[2] = {2, 0, 1, 0, 1, 0, no_target, no_target};
    draw.cards[3] = {5, 0, 1, 0, 1, 0, no_target, 2};
    draw.library_top[0] = 3;
    auto cycle = draw;
    cycle.cards[2].next_in_library = 3;
    require(cards_priority_create(&cycle) == nullptr, "cyclic library accepted");
    auto reordered = draw;
    reordered.library_top[0] = 2;
    reordered.cards[2].next_in_library = 3;
    reordered.cards[3].next_in_library = no_target;
    Position ordered(cards_priority_create(&draw), &cards_priority_destroy);
    Position reverse_order(cards_priority_create(&reordered), &cards_priority_destroy);
    require(ordered && reverse_order, "valid ordered library rejected");
    const auto draw_hash = cards_priority_hash(ordered.get());
    require(draw_hash != cards_priority_hash(reverse_order.get()), "library order missing from hash");
    apply(ordered.get(), pass);
    apply(ordered.get(), pass);
    const auto drawn = view(ordered.get());
    require(drawn.phase == static_cast<int>(Phase::draw) && drawn.cards[3].zone == 2 &&
            drawn.library_top[0] == 2 && drawn.cards[3].next_in_library == no_target,
            "draw did not consume the top card");
    check_undo(ordered.get(), 0, draw, draw_hash);
}

void test_removed_trigger_source() {
    PositionImage triggered{};
    triggered.life[0] = triggered.life[1] = 20;
    triggered.main_phase = 1;
    triggered.card_count = 4;
    triggered.library_top[0] = triggered.library_top[1] = no_target;
    triggered.mana[static_cast<int>(Color::white)][0] = 5;
    triggered.mana[static_cast<int>(Color::red)][1] = 2;
    triggered.mana[static_cast<int>(Color::blue)][1] = 2;
    triggered.cards[0] = {static_cast<int>(CardKind::spiritual_guardian), 0, 2, 0, 1, 0, no_target, no_target};
    triggered.cards[1] = {static_cast<int>(CardKind::shock), 1, 2, 0, 1, 0, no_target, no_target};
    triggered.cards[2] = triggered.cards[1];
    triggered.cards[3] = {static_cast<int>(CardKind::counterspell), 1, 2, 0, 1, 0, no_target, no_target};
    Position guardian(cards_priority_create(&triggered), &cards_priority_destroy);
    require(static_cast<bool>(guardian), "guardian root rejected");
    const auto guardian_hash = cards_priority_hash(guardian.get());
    apply(guardian.get(), {1, 0, no_target});
    apply(guardian.get(), pass);
    apply(guardian.get(), pass);
    require(view(guardian.get()).life[0] == 20 && view(guardian.get()).stack[0].kind == 1,
            "enter trigger should wait on stack");
    apply(guardian.get(), pass);
    require(!cards_priority_apply(guardian.get(), {1, 3, 0}), "Counterspell targeted a trigger");
    apply(guardian.get(), {1, 1, 0});
    apply(guardian.get(), {1, 2, 0});
    for (int i = 0; i < 4; ++i) apply(guardian.get(), pass);
    const auto pending = view(guardian.get());
    require(pending.cards[0].zone == static_cast<int>(Zone::graveyard) && pending.stack_size == 1 &&
            pending.stack[0].kind == 1 && pending.life[0] == 20, "trigger did not survive source removal");
    Position restored_trigger(cards_priority_create(&pending), &cards_priority_destroy);
    require(restored_trigger && cards_priority_hash(restored_trigger.get()) == cards_priority_hash(guardian.get()),
            "pending trigger failed to import");
    apply(guardian.get(), pass);
    apply(guardian.get(), pass);
    require(view(guardian.get()).life[0] == 24, "guardian trigger did not resolve");
    check_undo(guardian.get(), 0, triggered, guardian_hash);
}

void test_combat_transition_labels() {
    constexpr auto battlefield = static_cast<std::int32_t>(Zone::battlefield);
    constexpr auto library = static_cast<std::int32_t>(Zone::library);
    constexpr auto forest = static_cast<std::int32_t>(CardKind::forest);
    const SampledSearchConfig settings{19, 4, 16, 8, {}};
    for (const auto kind : {CardKind::serra_angel, CardKind::nest_robber}) {
        ProjectedDuel duel{};
        duel.life[0] = duel.life[1] = 20;
        duel.turn = 5;
        duel.phase = static_cast<std::int32_t>(Phase::declare_attackers);
        duel.decision = static_cast<std::int32_t>(Decision::attackers);
        const ProjectedDuelCard cards[]{
            {static_cast<std::int32_t>(kind), 0, battlefield, 0, 0, 0},
            {forest, 0, library, 0, 0, 0},
            {forest, 1, library, 0, 0, 0},
        };
        Position position(cards_project_duel(&duel, cards, std::size(cards)), &cards_priority_destroy);
        require(static_cast<bool>(position), "combat transition fixture rejected");
        const auto key = cards_priority_hash(position.get());
        const auto mark = cards_priority_mark(position.get());
        const auto skip = PriorityAction{static_cast<std::int32_t>(ActionKind::skip_combat_card), 0, no_target};
        const auto attack = PriorityAction{static_cast<std::int32_t>(ActionKind::attack), 0, first_player_target + 1};
        const PriorityAction actions[]{attack, skip};
        CombatTransitionResult result{};
        require(cards_priority_combat_transitions(position.get(), &settings, actions, &result)
                && result.matched_worlds == 4, "matched attack and skip labels missing");
        const bool vigilant = kind == CardKind::serra_angel;
        require(result.mean[0][1] == (vigilant ? -4 : -2) && result.mean[0][6] == (vigilant ? 0 : -1),
                "attacking must deal damage and preserve only a vigilant creature's readiness");
        require(std::ranges::all_of(result.mean[1], [](double delta) { return delta == 0; }),
                "skipping an empty combat must preserve the board");
        require(cards_priority_hash(position.get()) == key && cards_priority_mark(position.get()) == mark,
                "combat transition labels modified the live position");
        const PriorityAction duplicate[]{attack, attack};
        require(!cards_priority_combat_transitions(position.get(), &settings, duplicate, &result),
                "duplicate attacks cannot produce paired transition labels");
    }
}

void test_complete_combat_plans() {
    constexpr auto backend = SearchBackend::ismcts_terminal_uniform;
    constexpr auto battlefield = static_cast<std::int32_t>(Zone::battlefield);
    constexpr auto library = static_cast<std::int32_t>(Zone::library);
    const auto creature = static_cast<std::int32_t>(CardKind::nest_robber);
    const auto forest = static_cast<std::int32_t>(CardKind::forest);
    const SampledSearchConfig config{19, 2, 64, 4, {}, SearchSelection::uct};
    const MatchAgent agent{backend, SearchSelection::uct, 2, 64, 4, 8};
    for (const bool attack : {true, false}) {
        ProjectedDuel duel{};
        duel.life[0] = duel.life[1] = 20;
        duel.turn = 5;
        duel.active = attack ? 0 : 1;
        duel.phase = static_cast<std::int32_t>(attack ? Phase::declare_attackers : Phase::declare_blockers);
        duel.decision = static_cast<std::int32_t>(attack ? Decision::attackers : Decision::blockers);
        const std::size_t participants = attack ? 9 : 2;
        std::vector<ProjectedDuelCard> cards(participants, {creature, 0, battlefield, 0, 0, 0});
        if (!attack) cards.insert(cards.end(), 2, {creature, 1, battlefield, 1, 0, 1});
        cards.push_back({forest, 0, library, 0, 0, 0});
        cards.push_back({forest, 1, library, 0, 0, 0});
        Position position(cards_project_duel(&duel, cards.data(), cards.size()), &cards_priority_destroy);
        require(static_cast<bool>(position), "combat test projection rejected");

        const auto before = cards_priority_hash(position.get());
        const auto original = view(position.get());
        std::array<PriorityAction, cards_capacity> plan{};
        SampledSearchResult result{};
        std::size_t count = 0;
        require(cards_priority_choose_plan(position.get(), &config, backend, &result, plan.data(), plan.size(), &count)
                && count == participants && result.root_actions == (attack ? 64 : 9)
                && result.search.trajectories == 64,
                "UCT must search complete combat declarations with exhaustive or bounded candidates");
        check_undo(position.get(), 0, original, before);
        const auto uniform_plan = plan;
        const auto uniform_advances = result.search.advances;
        for (const auto& [ranked, width] : {std::pair{SearchBackend::ismcts_uct_ranked_combat, 64},
                                           std::pair{SearchBackend::ismcts_uct_ranked_combat_80, 80}}) {
            require(cards_priority_choose_plan(position.get(), &config, ranked,
                                               &result, plan.data(), plan.size(), &count)
                    && count == participants && result.root_actions == (attack ? width : 9)
                    && result.search.trajectories == 64,
                    "ranked combat must return a complete declaration at the configured width");
            check_undo(position.get(), 0, original, before);
            if (!attack) {
                require(plan == uniform_plan && result.search.advances == uniform_advances,
                        "ranked combat must preserve the exhaustive small menu");
            }
            for (const auto action : std::span(plan).first(count)) apply(position.get(), action);
            require(view(position.get()).decision != duel.decision, "ranked combat did not complete the declaration");
            check_undo(position.get(), 0, original, before);
        }
        constexpr auto bounded = SearchBackend::ismcts_final_neural_bounded;
        require(cards_priority_choose_plan(position.get(), &config, bounded,
                                           &result, plan.data(), plan.size(), &count)
                && count == participants && result.root_actions == (attack ? 64 : 9)
                && result.search.trajectories == 64,
                "bounded final-leaf search must use the ranked complete combat menu");
        for (const auto action : std::span(plan).first(count)) apply(position.get(), action);
        require(view(position.get()).decision != duel.decision, "bounded search did not complete the declaration");
        check_undo(position.get(), 0, original, before);
        for (const int width : {8, 16, 32, 64}) {
            CandidateSearchWork work{};
            const CandidateSearchOptions random{width, width, 0};
            require(cards_priority_candidate_search(position.get(), &config, &random, &result,
                        plan.data(), plan.size(), &count, &work)
                    && result.root_actions == (attack ? width : std::min(width, 9))
                    && work.scored_proposals == 0 && work.ranking.calls == 0 && work.combat_plans > 0,
                    "random-only search must honor its widths without ranking declarations");
            if (attack) require(work.proposals > 0 && work.random_attempts > 0,
                                "wide randomized combat must use the proposal sampler");
            for (const auto action : std::span(plan).first(count)) apply(position.get(), action);
            require(view(position.get()).decision != duel.decision, "random-only search did not complete the declaration");
            check_undo(position.get(), 0, original, before);
        }
        for (const auto staged : {SearchBackend::ismcts_uct_staged, SearchBackend::ismcts_uct_staged_amaf,
                                  SearchBackend::ismcts_uct_staged_amaf_legal}) {
            require(cards_priority_choose_plan(position.get(), &config, staged, &result, plan.data(), plan.size(), &count)
                    && count == participants && result.root_actions == (attack ? 2 : 3)
                    && result.search.trajectories == 64,
                    "staged UCT must expand atomic actions and return the full declaration within one budget");
            check_undo(position.get(), 0, original, before);
        }

        ProjectedSearchWork work{};
        require(!cards_choose_projected_duel_timed(position.get(), &agent, 19, plan.data(), participants - 1,
                                                   &count, 0, &work),
                "projected combat accepted an incomplete output buffer");
        check_undo(position.get(), 0, original, before);
        require(cards_choose_projected_duel_timed(position.get(), &agent, 19, plan.data(), plan.size(), &count, 0, &work)
                && count == participants && work.trajectories == 64 && view(position.get()).decision != duel.decision,
                "projected combat must spend one fixed budget and apply the complete declaration");
    }
}

void test_ranked_requests() {
    constexpr auto backend = SearchBackend::ismcts_uct_ranked_requests;
    constexpr int board = static_cast<int>(Zone::battlefield);
    const SampledSearchConfig settings{19, 2, 128, 12};
    std::array<PriorityAction, cards_capacity> plan{};
    std::size_t count = 0;
    SampledSearchResult result{};
    {
        PositionImage image{};
        image.life[0] = 20;
        image.life[1] = 100;
        image.library_top[0] = image.library_top[1] = no_target;
        image.phase = static_cast<int>(Phase::declare_blockers);
        image.turn = 5;
        image.had_attackers = 1;
        image.card_count = 3;
        image.cards[0] = {static_cast<int>(CardKind::wildwood_patrol), 0, board, 1, 1, 0,
            no_target, no_target, 0, CombatFlag::attacking | CombatFlag::blocked};
        image.cards[0].temporary_power = 102;
        for (auto& row : std::span(image.cards).subspan(1, 2)) {
            row = {static_cast<int>(CardKind::sworn_guardian), 1, board, 0, 1, 0, no_target, no_target};
            row.blocking_card = 1;
        }
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(static_cast<bool>(position), "ranked damage fixture rejected");
        apply(position.get(), pass);
        apply(position.get(), pass);
        const auto before = view(position.get());
        const auto key = cards_priority_hash(position.get());
        const auto mark = cards_priority_mark(position.get());
        require(before.decision == static_cast<int>(Decision::combat_damage), "damage assignment did not open");
        require(cards_priority_choose_plan(position.get(), &settings, backend, &result, plan.data(), plan.size(), &count)
                && result.root_actions == 64 && count == 2, "expected a bounded menu of complete damage plans");
        check_undo(position.get(), mark, before, key);
        for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
        require(view(position.get()).lost_players == 2, "damage plan missed lethal trample");
        check_undo(position.get(), mark, before, key);
    }
    {
        PositionImage image{};
        image.life[0] = image.life[1] = 20;
        image.library_top[0] = image.library_top[1] = no_target;
        image.turn = 5;
        image.phase = static_cast<int>(Phase::end_step);
        image.card_count = 9;
        for (int card = 0; card < 9; ++card) {
            image.cards[card] = {static_cast<int>(CardKind::plains), 0, static_cast<int>(Zone::hand),
                0, 1, 0, no_target, no_target};
        }
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(static_cast<bool>(position), "ranked discard fixture rejected");
        apply(position.get(), pass);
        apply(position.get(), pass);
        const auto before = view(position.get());
        const auto key = cards_priority_hash(position.get());
        const auto mark = cards_priority_mark(position.get());
        require(cards_priority_choose_plan(position.get(), &settings, backend, &result, plan.data(), plan.size(), &count)
                && result.root_actions == 36 && count == 2 && plan[0].card < plan[1].card,
                "discard menu must contain the 36 unordered pairs");
        check_undo(position.get(), mark, before, key);
        for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
        require(view(position.get()).decision != static_cast<int>(Decision::discard), "discard plan stopped early");

        check_undo(position.get(), mark, before, key);
    }
    {
        PositionImage image{};
        image.life[0] = image.life[1] = 20;
        image.library_top[0] = image.library_top[1] = no_target;
        image.phase = static_cast<int>(Phase::declare_attackers);
        image.turn = 5;
        image.had_attackers = 1;
        image.passes = 3;
        image.decision = static_cast<int>(Decision::trigger_order);
        image.card_count = 2;
        image.cards[0] = {static_cast<int>(CardKind::siege_dragon), 0, board, 1, 1, 0,
            no_target, no_target, 0, CombatFlag::attacking};
        image.cards[1] = {static_cast<int>(CardKind::wall_of_runes), 1, board, 0, 1, 0, no_target, no_target};
        image.pending_size = 3;
        image.pending[0] = image.pending[1] = {0, 0, no_target, 1, 0};
        image.pending[2] = {0, 1, first_player_target + 1, 1, 0};
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(static_cast<bool>(position), "ranked trigger order fixture rejected");
        const auto key = cards_priority_hash(position.get());
        require(cards_priority_choose_plan(position.get(), &settings, backend, &result, plan.data(), plan.size(), &count)
                && result.root_actions == 3 && count >= 1 && count <= 2,
                "three triggers with a duplicate should have three distinct orders");
        check_undo(position.get(), 0, image, key);
        for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
        const auto after = view(position.get());
        require(after.stack_size == 3 && after.pending_size == 0
                && after.decision == static_cast<int>(Decision::priority), "trigger plan crossed the stack priority boundary");
        check_undo(position.get(), 0, image, key);
    }
    {
        PositionImage image{};
        image.life[0] = image.life[1] = 20;
        image.library_top[0] = image.library_top[1] = no_target;
        image.phase = static_cast<int>(Phase::precombat_main);
        image.main_phase = 1;
        image.turn = 5;
        image.menu_flags = MenuFlag::offer_mana;
        image.card_count = 4;
        image.cards[0] = {static_cast<int>(CardKind::mountain), 0, board, 0, 1, 0, no_target, no_target};
        image.cards[1] = {static_cast<int>(CardKind::plains), 0, board, 0, 1, 0, no_target, no_target};
        image.cards[2] = {static_cast<int>(CardKind::forest), 0, board, 0, 1, 0, no_target, no_target};
        image.cards[3] = {static_cast<int>(CardKind::woodland_mystic), 0, static_cast<int>(Zone::hand),
            0, 1, 0, no_target, no_target};
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(static_cast<bool>(position), "ranked payment fixture rejected");
        const auto key = cards_priority_hash(position.get());
        require(cards_priority_choose_plan(position.get(), &settings, backend, &result, plan.data(), plan.size(), &count)
                && result.root_actions == 3, "the pass, default payment and red-saving payment should each be searchable");
        check_undo(position.get(), 0, image, key);
        const PriorityAction cast{static_cast<int>(ActionKind::cast), 3, no_target};
        apply(position.get(), cast);
        require(view(position.get()).cards[0].tapped, "the ordinary payment should spend the red source");
        check_undo(position.get(), 0, image, key);
        apply(position.get(), {static_cast<int>(ActionKind::tap_mana), 1, no_target});
        apply(position.get(), cast);
        const auto after = view(position.get());
        require(!after.cards[0].tapped && after.cards[1].tapped && after.cards[2].tapped,
                "the alternative payment should preserve the red source");
        check_undo(position.get(), 0, image, key);
    }
}

void test_complete_mana_requests() {
    auto image = position_image(true);
    image.life[0] = 2;
    image.life[1] = 20;
    image.priority = 1;
    image.active = 0;
    image.main_phase = 1;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 5;
    image.menu_flags = MenuFlag::offer_mana;
    image.card_count = 6;
    image.cards[1].zone = static_cast<int>(Zone::stack);
    image.stack_size = 1;
    image.stack[0] = {1, first_player_target + 1, 0, static_cast<int>(StackKind::spell)};
    image.cards[5] = {static_cast<int>(CardKind::ilysian_caryatid), 1, static_cast<int>(Zone::battlefield),
        0, 1, 0, no_target, no_target};
    image.life[1] = 2;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "complete mana fixture rejected");
    const auto original = view(position.get());
    const auto key = cards_priority_hash(position.get());
    const SampledSearchConfig settings{19, 2, 128, 12};
    SampledSearchResult old_result{}, result{};
    std::array<PriorityAction, cards_capacity> plan{};
    std::size_t count = 0;
    require(cards_priority_choose_plan(position.get(), &settings, SearchBackend::ismcts_uct_ranked_requests,
        &old_result, plan.data(), plan.size(), &count) && old_result.root_actions == 2,
        "ordinary ranked menu should offer only pass and automatic Counterspell payment");
    require(cards_priority_choose_mana_plan(position.get(), &settings, 32, &result, plan.data(), plan.size(), &count)
        && result.root_actions == 3 && result.search.trajectories == settings.iterations,
        "search should add the distinct two-source blue payment");
    check_undo(position.get(), 0, original, key);
    for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
    check_undo(position.get(), 0, original, key);

    constexpr auto bounded = SearchBackend::ismcts_final_neural_bounded;
    require(cards_priority_choose_plan(position.get(), &settings, bounded, &result, plan.data(), plan.size(), &count)
        && result.root_actions == 3 && result.search.trajectories == settings.iterations,
        "bounded final-leaf search must reuse the distinct complete mana plans");
    for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
    check_undo(position.get(), 0, original, key);

    constexpr auto teacher = SearchBackend::ismcts_uct_uniform_mana;
    require(cards_priority_choose_plan(position.get(), &settings, teacher, &result, plan.data(), plan.size(), &count)
        && result.root_actions == 3, "the uniform teacher did not search the alternative payment");
    const auto chosen_action = plan[count - 1];
    std::array<RootActionStatistics, 2> rows{};
    require(cards_priority_search_report(position.get(), &settings, teacher, &result, rows.data(), rows.size(), &count)
        && count == 2 && result.root_actions == 2 && result.search.choice == chosen_action
        && rows[0].visits + rows[1].visits == settings.iterations
        && std::ranges::count(rows, counter, &RootActionStatistics::action) == 1,
        "teacher statistics should merge payments into the action and preserve visits");
    RolloutStatistics plain{}, shortcut{};
    require(cards_priority_rollout_kernel(position.get(), SearchBackend::ismcts_terminal_uniform, 31, 16, &plain)
        && cards_priority_rollout_kernel(position.get(), teacher, 31, 16, &shortcut)
        && plain.steps == shortcut.steps && plain.runs == shortcut.runs && plain.terminal == shortcut.terminal
        && plain.capped == shortcut.capped && plain.deck_outs == shortcut.deck_outs,
        "the teacher rollout did not match the ordinary uniform kernel");
    check_undo(position.get(), 0, original, key);

    apply(position.get(), {static_cast<int>(ActionKind::tap_mana), 2, no_target});
    apply(position.get(), {static_cast<int>(ActionKind::activate), 5, no_target, static_cast<int>(Color::blue)});
    apply(position.get(), counter);
    const auto paid = view(position.get());
    require(paid.cards[2].tapped && !paid.cards[3].tapped && paid.cards[5].tapped
        && paid.mana[static_cast<int>(Color::blue)][1] == 0, "counter payment did not preserve the other Island");
    check_undo(position.get(), 0, original, key);
}

void test_uniform_mana_preserves_base_actions() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.main_phase = 1;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 6;
    image.menu_flags = MenuFlag::offer_mana;
    const auto battlefield = static_cast<int>(Zone::battlefield);
    const auto hand = static_cast<int>(Zone::hand);
    int slot = 0;
    for (const auto land : {CardKind::plains, CardKind::plains, CardKind::forest, CardKind::forest,
                            CardKind::island, CardKind::island, CardKind::mountain, CardKind::mountain,
                            CardKind::ilysian_caryatid, CardKind::ilysian_caryatid}) {
        image.cards[slot++] = {static_cast<int>(land), 0, battlefield, 0, 1, 0, no_target, no_target};
    }
    const int angel = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::serra_angel), 0, hand, 0, 1, 0, no_target, no_target};
    const int baloth = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::rumbling_baloth), 0, hand, 0, 1, 0, no_target, no_target};
    const int dragon = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::volcanic_dragon), 0, hand, 0, 1, 0, no_target, no_target};
    const int prophet = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::octoprophet), 0, hand, 0, 1, 0, no_target, no_target};
    const int shock_card = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::shock), 0, hand, 0, 1, 0, no_target, no_target};
    const int land_card = slot;
    image.cards[slot++] = {static_cast<int>(CardKind::mountain), 0, hand, 0, 1, 0, no_target, no_target};
    image.card_count = slot;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "wide uniform mana fixture rejected");
    const auto original = view(position.get());
    const auto key = cards_priority_hash(position.get());

    const SampledSearchConfig settings{23, 2, 128, 12};
    SampledSearchResult result{};
    std::array<PriorityAction, cards_capacity> plan{};
    std::size_t count = 0;
    require(cards_priority_choose_plan(position.get(), &settings, SearchBackend::ismcts_uct_uniform_mana,
        &result, plan.data(), plan.size(), &count)
        && result.root_actions == 64 && count >= 1 && result.search.trajectories == settings.iterations,
        "wide uniform mana menu should fill the 64-action cap");
    check_undo(position.get(), 0, original, key);
    for (const auto& action : std::span(plan).first(count)) apply(position.get(), action);
    check_undo(position.get(), 0, original, key);

    std::array<RootActionStatistics, 64> rows{};
    require(cards_priority_search_report(position.get(), &settings, SearchBackend::ismcts_uct_uniform_mana,
        &result, rows.data(), rows.size(), &count) && count <= rows.size(),
        "wide uniform mana search report failed");
    const auto present = [&](PriorityAction action) {
        return std::ranges::any_of(std::span(rows).first(count), [&](const auto& row) {
            return row.action == action && row.visits > 0;
        });
    };
    const auto cast_kind = static_cast<int>(ActionKind::cast);
    require(present(pass)
        && present({static_cast<int>(ActionKind::play_land), land_card, no_target})
        && present({cast_kind, angel, no_target})
        && present({cast_kind, baloth, no_target})
        && present({cast_kind, dragon, no_target})
        && present({cast_kind, prophet, no_target})
        && present({cast_kind, shock_card, first_player_target + 1}),
        "uniform mana trimming dropped a distinct base action");
    check_undo(position.get(), 0, original, key);
}

void test_mana_match_skips_forced_pass_searches() {
    GameConfig lands_only{41, 0, 20, 7, 60, 0, {}, {}, 0};
    lands_only.deck_size[0] = lands_only.deck_size[1] = 60;
    std::ranges::fill(lands_only.definitions, static_cast<int>(CardKind::mountain));

    const auto run_match = [&](const GameConfig& game, SearchBackend seat0, SearchBackend seat1,
                               int max_turns, int iterations) {
        std::array<MatchAgent, 2> agents{{
            {seat0, SearchSelection::uct, 2, iterations, 4, 4},
            {seat1, SearchSelection::uct, 2, iterations, 4, 4},
        }};
        NativeMatchReport report{};
        std::array<UctChoiceMatchWork, 2> work{};
        require(cards_play_uct_choice_match(&game, agents.data(), max_turns, 400, &report, nullptr, nullptr,
                                            500, work.data())
                && (report.status == MatchStatus::win || report.status == MatchStatus::turn_limit),
                "mana match failed");
        return report;
    };
    const auto plain = run_match(lands_only, SearchBackend::ismcts_terminal_uniform,
                                 SearchBackend::ismcts_terminal_uniform, 4, 16);
    const auto mana = run_match(lands_only, SearchBackend::ismcts_uct_uniform_mana,
                                SearchBackend::ismcts_uct_uniform_mana, 4, 16);
    require(mana.searches[0] == plain.searches[0] && mana.searches[1] == plain.searches[1],
            "offer_mana caused extra MCTS searches on forced-pass priority windows");

    GameConfig burn_match = lands_only;
    for (int seat = 0; seat < 2; ++seat) {
        for (int i = 0; i < 20; ++i) burn_match.definitions[seat * 60 + i] = static_cast<int>(CardKind::shock);
    }
    const auto duel = run_match(burn_match, SearchBackend::ismcts_uct_uniform_mana,
                                SearchBackend::ismcts_terminal_uniform, 12, 32);
    require(duel.searches[0] > 0 && duel.searches[1] > 0, "burn mana match did not execute searches");
}

void test_ranked_wide_blocks() {
    const auto battlefield = static_cast<int>(Zone::battlefield);
    ProjectedDuel duel{};
    duel.life[0] = 10;
    duel.life[1] = 20;
    duel.turn = 5;
    duel.active = 1;
    duel.phase = static_cast<int>(Phase::declare_blockers);
    duel.decision = static_cast<int>(Decision::blockers);
    std::vector<ProjectedDuelCard> cards(3, {static_cast<int>(CardKind::nest_robber), 0, battlefield, 0, 0, 0});
    cards.insert(cards.end(), 3, {static_cast<int>(CardKind::rumbling_baloth), 1, battlefield, 1, 0, 1});
    cards.insert(cards.end(), 9, {static_cast<int>(CardKind::sworn_guardian), 1, battlefield, 1, 0, 1});
    cards.push_back({static_cast<int>(CardKind::forest), 0, static_cast<int>(Zone::library), 0, 0, 0});
    Position position(cards_project_duel(&duel, cards.data(), cards.size()), &cards_priority_destroy);
    require(static_cast<bool>(position), "wide block position rejected");
    const auto original = view(position.get());
    const auto key = cards_priority_hash(position.get());
    const SampledSearchConfig config{19, 2, 128, 16};
    std::array<PriorityAction, 3> plan{};
    std::size_t count = 0;
    SampledSearchResult result{};
    for (const auto& [ranked, width] : {std::pair{SearchBackend::ismcts_uct_ranked_combat, 64},
                                       std::pair{SearchBackend::ismcts_uct_ranked_combat_80, 80}}) {
        require(cards_priority_choose_plan(position.get(), &config, ranked, &result, plan.data(), plan.size(), &count)
                && count == plan.size() && result.root_actions == width,
                "ranked combat must include legal responses in a wide blocking menu");
        std::array<bool, 3> covered{};
        for (const auto action : plan) {
            require(action.kind == static_cast<int>(ActionKind::block) && action.target >= 3 && action.target < 6,
                    "ranked combat missed the blocks needed to survive");
            covered[action.target - 3] = true;
            apply(position.get(), action);
        }
        require(std::ranges::all_of(covered, std::identity{}), "ranked combat blocked the same threat twice");
        check_undo(position.get(), 0, original, key);
    }
}

void test_projected_tree_update_work() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 5;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "tree work test position rejected");
    const auto key = cards_priority_hash(position.get());
    const auto before = view(position.get());
    constexpr MatchAgent agent{SearchBackend::ismcts_terminal_uniform, SearchSelection::uct, 2, 64, 4, 8};
    PriorityAction control{}, measured{};
    std::size_t count = 0;
    ProjectedSearchWork ordinary{};
    ProjectedTreeSearchWork work{};
    require(cards_choose_projected_duel_timed(position.get(), &agent, 19, &control, 1, &count, 0, &ordinary)
            && count == 1, "fixed search rejected the tree work test position");
    require(cards_choose_projected_duel_tree_work(position.get(), &agent, 19, &measured, 1, &count, 0, &work)
            && count == 1 && measured == control && work.search.trajectories == ordinary.trajectories
            && work.tree.tree_updates == 64 && work.tree.deadline_stops == 0
            && work.tree.rollout_calls > 0 && work.tree.rollout_calls <= work.search.trajectories,
            "fixed budget must score every tree update and preserve the chosen move");
    check_undo(position.get(), 0, before, key);
    require(cards_choose_projected_duel_tree_work(position.get(), &agent, 19, &measured, 1, &count, 1, &work)
            && count == 1 && work.search.trajectories == 1 && work.tree.tree_updates == 2
            && work.tree.deadline_stops == 1 && work.tree.rollout_calls <= 1,
            "late traversal must count as an update while keeping only the scored trajectory");
    check_undo(position.get(), 0, before, key);

    ProjectedChoiceSearchWork choices{};
    require(cards_choose_projected_duel_choice_work(position.get(), &agent, 19, &measured, 1, &count, 0, 0, &choices)
            && count == 1 && measured == control && choices.update.search.trajectories == 64
            && choices.choices.tree_choices > 0 && choices.choices.rollout_choices > 0,
            "choice telemetry must preserve the fixed iteration search");
    check_undo(position.get(), 0, before, key);
    require(cards_choose_projected_duel_choice_work(position.get(), &agent, 19, &measured, 1, &count, 0, 16, &choices)
            && count == 1 && choices.update.search.trajectories > 0 && choices.update.search.trajectories < 64
            && choices.update.tree.tree_updates == choices.update.search.trajectories
            && choices.update.tree.deadline_stops == 0
            && choices.choices.tree_choices + choices.choices.forced_tree_choices + choices.choices.rollout_choices >= 16,
            "the choice budget must stop uniform UCT after reaching the target without a deadline");
    check_undo(position.get(), 0, before, key);

    PriorityAction expanded{};
    ProjectedChoiceSearchWork frontier{};
    require(cards_choose_projected_duel_frontier_work(position.get(), &agent, 19, &expanded, 1, &count, 0, 16, 1, &frontier)
            && count == 1 && expanded == measured
            && frontier.update.search.trajectories == choices.update.search.trajectories
            && frontier.choices.tree_choices == choices.choices.tree_choices
            && frontier.choices.forced_tree_choices == choices.choices.forced_tree_choices
            && frontier.choices.rollout_choices == choices.choices.rollout_choices,
            "one frontier expansion must reproduce the existing work-limited search");
    require(cards_choose_projected_duel_frontier_work(position.get(), &agent, 19, &expanded, 1, &count, 0, 16, 3, &frontier)
            && count == 1 && frontier.update.search.trajectories > 0
            && frontier.update.tree.tree_updates == frontier.update.search.trajectories
            && frontier.update.tree.deadline_stops == 0
            && frontier.choices.tree_choices + frontier.choices.forced_tree_choices + frontier.choices.rollout_choices >= 16,
            "multiple frontier expansions must respect the same choice budget");
    check_undo(position.get(), 0, before, key);
    apply(position.get(), expanded);
    check_undo(position.get(), 0, before, key);
    require(!cards_choose_projected_duel_frontier_work(position.get(), &agent, 19, &expanded, 1, &count, 0, 16, 0, &frontier),
            "frontier expansion limit must be positive");
}

void test_exact_terminal_search() {
    constexpr auto terminal = SearchBackend::ismcts_uct_terminal;
    constexpr auto uniform = SearchBackend::ismcts_terminal_uniform;
    const SampledSearchConfig config{19, 2, 64, 4};
    for (bool hidden : {false, true}) {
        auto image = position_image(false);
        image.phase = static_cast<int>(Phase::precombat_main);
        image.turn = 5;
        image.life[0] = 2;
        if (hidden) {
            image.card_count = 3;
            image.cards[2] = {static_cast<int>(CardKind::mountain), 0, static_cast<int>(Zone::library),
                              0, 1, 0, no_target, no_target};
            image.library_top[0] = 2;
        }
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(static_cast<bool>(position), "terminal test position rejected");
        // The player receiving priority can let the opposing Shock on its own caster resolve.
        apply(position.get(), {static_cast<int>(ActionKind::cast), 1, first_player_target});
        apply(position.get(), pass);
        const auto before = view(position.get());
        const auto mark = cards_priority_mark(position.get());
        const auto key = cards_priority_hash(position.get());
        SampledSearchResult result{}, control{};
        require(cards_priority_choose_search(position.get(), &config, terminal, &result)
                && result.search.choice == pass && result.mean_value == 1.0,
                "terminal test must choose to resolve lethal Shock");
        if (hidden) {
            require(cards_priority_choose_search(position.get(), &config, uniform, &control)
                    && result.search.trajectories == config.iterations
                    && result.mean_value == control.mean_value && result.search.advances < control.search.advances,
                    "hidden-state terminal cache must keep the same budget and outcome");
        } else {
            require(result.search.trajectories == 0 && result.search.advances == 0,
                    "known terminal win must bypass sampling and trajectories");
        }
        check_undo(position.get(), mark, before, key);
    }
}

void test_bounded_public_solver() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 5;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "public solver position rejected");
    const auto key = cards_priority_hash(position.get());
    const auto before = view(position.get());
    SampledSearchConfig config{19, 2, 64, 5};
    config.knowledge.public_hand[0] = 1u << 1;
    constexpr auto solved = SearchBackend::ismcts_uct_solved;
    SampledSearchResult result{};
    require(cards_priority_choose_search(position.get(), &config, solved, &result)
            && result.search.trajectories == 0 && result.search.advances >= 3 && result.mean_value == 1.0,
            "public solver must prove lethal Shock across the stack and priority passes");
    check_undo(position.get(), 0, before, key);
    config.knowledge.public_hand[0] = 0;
    require(cards_priority_choose_search(position.get(), &config, solved, &result) && result.search.trajectories == 64,
            "a private card must keep multi-step proofs out of the public solver");
    check_undo(position.get(), 0, before, key);
}

void test_setup() {
    GameConfig decks{98, 0, 20, 7, 60, 4, {60, 60}, {}, 0};
    for (int i = 0; i < 120; ++i) {
        decks.definitions[i] = static_cast<int>(i < 60 ? CardKind::mountain : CardKind::island);
    }
    Position first_deal(cards_start_game(&decks), &cards_priority_destroy);
    Position same_deal(cards_start_game(&decks), &cards_priority_destroy);
    require(first_deal && same_deal, "valid decklists rejected");
    const auto first_opening = view(first_deal.get());
    const auto same_opening = view(same_deal.get());
    require(std::memcmp(&first_opening, &same_opening, sizeof first_opening) == 0
            && cards_priority_hash(first_deal.get()) == cards_priority_hash(same_deal.get()),
            "setup is not deterministic");
    const SampledSearchConfig uniform{19, 2, 8, 4, {}, SearchSelection::uct};
    constexpr auto backend = SearchBackend::ismcts_terminal_uniform;
    const auto opening_key = cards_priority_hash(first_deal.get());
    SampledSearchResult opening{}, reported{};
    RolloutStatistics rollouts{};
    std::size_t root_count = 0;
    require(cards_priority_rollout_report(first_deal.get(), &uniform, backend, &opening, &rollouts)
            && rollouts.runs == uniform.iterations && rollouts.terminal + rollouts.capped == rollouts.runs
            && cards_priority_search_report(first_deal.get(), &uniform, backend, &reported, nullptr, 0, &root_count)
            && root_count > 1 && opening.search.choice == reported.search.choice
            && opening.search.advances == reported.search.advances && opening.mean_value == reported.mean_value,
            "uniform UCT opening must use the same terminal rollouts as the rest of the game");
    check_undo(first_deal.get(), 0, first_opening, opening_key);
    for (const auto backend : {SearchBackend::ismcts_uct_c04, SearchBackend::ismcts_uct_robust,
                               SearchBackend::ismcts_uct_c04_robust, SearchBackend::ismcts_uct_fresh,
                               SearchBackend::ismcts_uct_tuned, SearchBackend::ismcts_uct_fpu,
                               SearchBackend::ismcts_uct_mast, SearchBackend::ismcts_uct_adaptive,
                               SearchBackend::ismcts_uct_paired}) {
        auto experiment = uniform;
        experiment.iterations = 128;
        SampledSearchResult result{};
        RolloutStatistics work{};
        require(cards_priority_rollout_report(first_deal.get(), &experiment, backend, &result, &work)
                && result.search.trajectories == experiment.iterations
                && work.runs <= experiment.iterations
                && work.runs == work.terminal + work.capped && work.runs > 0,
                "experimental UCT must use the uniform terminal rollout path");
        if (backend == SearchBackend::ismcts_uct_fresh) {
            require(result.worlds == result.search.trajectories && result.worlds > 64,
                    "fresh UCT must admit a new draw per trajectory without a 64-world ceiling");
        }
        check_undo(first_deal.get(), 0, first_opening, opening_key);
        experiment.selection = SearchSelection::heuristic_puct;
        require(!cards_priority_rollout_report(first_deal.get(), &experiment, backend, &result, &work),
                "experimental UCT must reject PUCT");
    }
    decks.deck_size[0] = 59;
    require(cards_start_game(&decks) == nullptr, "undersized deck accepted");
    decks.deck_size[0] = 60;
    decks.definitions[0] = 0;
    require(cards_start_game(&decks) == nullptr, "unknown definition accepted");
    decks.definitions[0] = static_cast<int>(CardKind::goblin_token);
    require(cards_start_game(&decks) == nullptr, "token accepted as a deck card");
    for (int i = 0; i < 5; ++i) decks.definitions[i] = static_cast<int>(CardKind::shock);
    require(cards_start_game(&decks) == nullptr, "fifth nonbasic copy accepted");
}

/*!
 * @brief Verify sampled search results and preservation of the live position.
 */
void test_sampled_search() {
    auto image = position_image(true);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.card_count = 8;
    image.cards[5] = {static_cast<int>(CardKind::mountain), 1, 1, 0, 0, 0, no_target, no_target};
    image.cards[6] = {static_cast<int>(CardKind::plains), 0, 1, 0, 0, 0, no_target, 7};
    image.cards[7] = {static_cast<int>(CardKind::serra_angel), 0, 1, 0, 0, 0, no_target, no_target};
    image.library_top[0] = 6;
    image.library_top[1] = 5;
    auto alternative = image;
    std::swap(alternative.cards[4].zone, alternative.cards[5].zone);
    std::swap(alternative.cards[4].revision, alternative.cards[5].revision);
    alternative.library_top[0] = 7;
    alternative.cards[7].next_in_library = 6;
    alternative.cards[6].next_in_library = no_target;
    alternative.library_top[1] = 4;
    alternative.random_seed = 2026;
    alternative.random_cursor = 9;
    Position first(cards_priority_create(&image), &cards_priority_destroy);
    Position second(cards_priority_create(&alternative), &cards_priority_destroy);
    require(first && second, "sampled roots rejected");
    const auto before = cards_priority_hash(first.get());
    const SampledSearchConfig config{103, 4, 128, 8, {}};
    SampledSearchResult a{}, b{};
    require(cards_priority_sampled_search(first.get(), &config, &a)
            && cards_priority_sampled_search(second.get(), &config, &b), "sampled search failed");
    require(a.worlds == 4 && a.search.trajectories == 128 && a.root_actions == 3 && a.covered_actions == 3,
            "sampled search work and root coverage");
    require(a.search.choice == b.search.choice && a.mean_value == b.mean_value
            && a.search.advances == b.search.advances && a.search.nodes == b.search.nodes,
            "search used unseen hand, library order or real random stream");
    require(cards_priority_hash(first.get()) == before && cards_priority_mark(first.get()) == 0,
            "sampled search modified the live position");
    check_undo(first.get(), 0, image, before);
    auto puct = config;
    puct.selection = SearchSelection::uniform_puct;
    require(cards_priority_sampled_search(first.get(), &puct, &a) && a.covered_actions == 3
            && a.search.trajectories == 128, "sampled PUCT failed");

    InformationSearchResult shared_a{}, shared_b{};
    require(cards_priority_information_search(first.get(), &config, &shared_a)
            && cards_priority_information_search(second.get(), &config, &shared_b),
            "information-set search failed");
    require(shared_a.summary.worlds == 4 && shared_a.summary.search.trajectories == 128
            && shared_a.summary.root_actions == 3 && shared_a.summary.covered_actions == 3
            && shared_a.shared_nodes > 0 && shared_a.shared_non_root_nodes > 0 && shared_a.opponent_nodes > 0,
            "shared information tree did not cover the root and opponent choices");
    require(shared_a.summary.search.choice == shared_b.summary.search.choice
            && shared_a.summary.mean_value == shared_b.summary.mean_value
            && shared_a.summary.search.advances == shared_b.summary.search.advances
            && shared_a.shared_nodes == shared_b.shared_nodes,
            "information tree used unseen cards or the real random stream");
    check_undo(first.get(), 0, image, before);

    require(cards_priority_information_search(first.get(), &puct, &shared_a)
            && shared_a.summary.covered_actions == 3 && shared_a.summary.search.trajectories == 128,
            "information-set PUCT failed");
    puct.selection = SearchSelection::heuristic_puct;
    require(cards_priority_sampled_search(first.get(), &puct, &a)
            && cards_priority_sampled_search(second.get(), &puct, &b)
            && a.search.choice == b.search.choice && a.covered_actions == 3
            && a.search.advances == b.search.advances && a.mean_value == b.mean_value,
            "heuristic PIMC used the real hidden hand or failed to cover the root");
    require(cards_priority_information_search(first.get(), &puct, &shared_a)
            && cards_priority_information_search(second.get(), &puct, &shared_b)
            && shared_a.summary.search.choice == shared_b.summary.search.choice
            && shared_a.summary.search.advances == shared_b.summary.search.advances
            && shared_a.summary.mean_value == shared_b.summary.mean_value
            && shared_a.summary.covered_actions == 3, "heuristic IS-MCTS used hidden assignments");
    for (const auto backend : {SearchBackend::ismcts, SearchBackend::pimc}) {
        std::array<RootActionStatistics, 3> rows{};
        std::size_t count = 0;
        require(cards_priority_search_report(first.get(), &puct, backend, &a, rows.data(), rows.size(), &count)
                && count == rows.size(), "root report rejected");
        int visits = 0;
        bool reported_choice = false;
        for (const auto& row : rows) {
            visits += row.visits;
            if (row.action == a.search.choice) reported_choice = row.visits > 0 && row.mean_value == a.mean_value;
        }
        require(visits == a.search.trajectories && reported_choice, "root report disagrees with search totals");
    }
    check_undo(first.get(), 0, image, before);
}

void test_sampled_scry() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.card_count = 4;
    image.cards[0].kind = static_cast<int>(CardKind::island);
    image.cards[1].kind = static_cast<int>(CardKind::opt);
    image.cards[2] = {static_cast<int>(CardKind::plains), 0, 1, 0, 0, 0, no_target, 3};
    image.cards[3] = {static_cast<int>(CardKind::serra_angel), 0, 1, 0, 0, 0, no_target, no_target};
    image.library_top[0] = 2;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "Opt root rejected");
    apply(position.get(), {static_cast<int>(ActionKind::cast), 1, no_target});
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto scry = view(position.get());
    require(scry.decision == static_cast<int>(Decision::scry), "Opt failed to reach scry");
    SampledSearchConfig config{19, 4, 32, 6, {}};
    SampledSearchResult result{};
    require(cards_priority_sampled_search(position.get(), &config, &result) && result.search.choice.card == 2,
            "sampling replaced a card visible during scry");
    InformationSearchResult shared{};
    require(cards_priority_information_search(position.get(), &config, &shared) && shared.summary.search.choice.card == 2
            && shared.summary.covered_actions == 2, "information tree lost the visible scry choices");
    const PriorityAction bottom{static_cast<int>(ActionKind::scry_bottom), 2, no_target};
    apply(position.get(), bottom);
    const auto after = view(position.get());
    cards_priority_update_knowledge(&config.knowledge, &scry, bottom, &after);
    require(after.library_top[0] == 2 && config.knowledge.library_top[0] == 0
            && config.knowledge.library_bottom[0] == 1, "scry knowledge after immediate draw");
}

/*!
 * @brief Test fixture for applying real moves and examining sampled replay.
 * Keeps the live position, its exported image, knowledge and history in sync.
 */
struct RecordedGame {
    Position position;
    PositionImage image;
    SearchKnowledge knowledge{};
    std::unique_ptr<SearchHistory, decltype(&cards_priority_history_destroy)> history{
        cards_priority_history_create(), &cards_priority_history_destroy};

    explicit RecordedGame(const PositionImage& origin)
        : position(cards_priority_create(&origin), &cards_priority_destroy), image(origin) {
        require(position && history, "history fixture rejected");
    }

    void play(PriorityAction action) {
        PositionImage after;
        require(cards_priority_apply_with_history(position.get(), action, history.get(), &knowledge, &image, &after),
                "recorded move failed");
        cards_priority_clear_undo(position.get());
        image = after;
    }

    SampledSearchResult search(bool use_history = true, std::uint32_t options = default_history_options,
                               SearchBackend backend = SearchBackend::ismcts) const {
        SampledSearchConfig config{19, 4, 32, 4, knowledge};
        if (use_history) config.history = history.get();
        config.history_options = options;
        SampledSearchResult result{};
        const auto key = cards_priority_hash(position.get());
        require(cards_priority_actor(position.get()) == 0, "fixture did not return priority to the observer");
        require(cards_priority_choose_search(position.get(), &config, backend, &result)
                && result.search.trajectories == 32, "search with recorded history failed");
        check_undo(position.get(), 0, image, key);
        return result;
    }
};

bool same_search(const SampledSearchResult& a, const SampledSearchResult& b) {
    return a.search.choice == b.search.choice && a.mean_value == b.mean_value
        && a.search.advances == b.search.advances && a.search.nodes == b.search.nodes;
}

void test_bounded_search_hides_opponent_assignment(const PooledModel* model = nullptr) {
    auto image = position_image(true);
    image.life[1] = 20;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 5;
    image.menu_flags = MenuFlag::offer_mana | MenuFlag::open_decklists;
    image.card_count = 11;
    image.cards[5] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::library),
                     0, 0, 0, no_target, no_target};
    image.cards[6] = {static_cast<int>(CardKind::mountain), 0, static_cast<int>(Zone::library),
                     0, 0, 0, no_target, no_target};
    image.cards[7] = {static_cast<int>(CardKind::forest), 0, static_cast<int>(Zone::hand),
                     0, 1, 0, no_target, no_target};
    image.cards[8] = {static_cast<int>(CardKind::forest), 0, static_cast<int>(Zone::battlefield),
                     0, 1, 0, no_target, no_target};
    image.cards[9] = {static_cast<int>(CardKind::plains), 0, static_cast<int>(Zone::battlefield),
                     0, 1, 0, no_target, no_target};
    image.cards[10] = {static_cast<int>(CardKind::woodland_mystic), 0, static_cast<int>(Zone::hand),
                      0, 1, 0, no_target, no_target};
    image.library_top[0] = 6;
    image.library_top[1] = 5;
    RecordedGame counterspell(image);
    std::swap(image.cards[4].kind, image.cards[5].kind);
    RecordedGame island(image);
    for (auto* game : {&counterspell, &island}) cards_priority_history_enable_features(game->history.get());

    constexpr int trajectories = 64;
    struct EncodedFeatures {
        std::vector<double> values;
        std::vector<std::int64_t> indices;
        bool operator==(const EncodedFeatures&) const = default;
    };
    for (const auto stage : {0, 1}) {
        std::array<SampledSearchResult, 2> results{};
        std::array<std::array<PriorityAction, cards_capacity>, 2> plans{};
        std::array<std::size_t, 2> counts{};
        std::array<std::vector<PriorityAction>, 2> menus;
        std::array<EncodedFeatures, 2> features;
        std::array<std::vector<double>, 2> logits;
        std::array<double, 2> values{}, leaf_values{};
        const std::array games{&counterspell, &island};
        for (std::size_t i = 0; i < games.size(); ++i) {
            auto& game = *games[i];
            if (stage == 1) game.play({static_cast<int>(ActionKind::play_land), 7, no_target});
            const auto key = cards_priority_hash(game.position.get());
            SampledSearchConfig config{19, 4, trajectories, 8, game.knowledge};
            config.history = game.history.get();
            config.selection = model ? SearchSelection::neural_puct : SearchSelection::heuristic_puct;
            config.model = model;
            SampledSearchResult atomic{};
            std::size_t atomic_actions = 0;
            require(cards_priority_search_report(game.position.get(), &config,
                        SearchBackend::ismcts_final_neural_value, &atomic, nullptr, 0, &atomic_actions),
                    "the ordinary neural backend must search the fixture");
            require(cards_priority_actor(game.position.get()) == 0
                    && cards_priority_choose_plan(game.position.get(), &config,
                        SearchBackend::ismcts_final_neural_bounded, &results[i],
                        plans[i].data(), plans[i].size(), &counts[i])
                    && results[i].search.trajectories == trajectories && results[i].worlds == 4
                    && results[i].root_actions > atomic_actions && results[i].search.nodes > 1,
                    "bounded search must visit multiple decisions and retain distinct payments");
            check_undo(game.position.get(), 0, game.image, key);
            const auto signature = [&](const SampledSearchResult& result) {
                return std::tuple{result.search.choice, result.search.trajectories, result.search.nodes,
                    result.search.advances, result.search.max_undo, result.worlds, result.root_actions,
                    result.covered_actions, result.mean_value, result.history_worlds};
            };
            const CandidateSearchOptions reuse{0, 0, 1};
            CandidateSearchWork cache_work{}, reference_work{};
            SampledSearchResult cached{}, reference{};
            std::array<PriorityAction, cards_capacity> cached_plan{};
            std::size_t cached_count = 0;
            const CandidateSearchOptions uncached{};
            require(cards_priority_candidate_search(game.position.get(), &config, &uncached, &reference,
                        cached_plan.data(), cached_plan.size(), &cached_count, &reference_work)
                    && signature(reference) == signature(results[i]),
                    "profiling must preserve the bounded search");
            require(cards_priority_candidate_search(game.position.get(), &config, &reuse, &cached,
                        cached_plan.data(), cached_plan.size(), &cached_count, &cache_work)
                    && signature(cached) == signature(results[i])
                    && std::ranges::equal(std::span(cached_plan).first(cached_count), std::span(plans[i]).first(counts[i]))
                    && cache_work.trajectory_fingerprint == reference_work.trajectory_fingerprint
                    && cache_work.cache_hits > 0 && cache_work.cache_entries > 0,
                    "exact-path caching must preserve plan and search statistics in every hidden-hand fixture");
            if (model) require(cache_work.cached_priors > 0 && cached.neural_priors < results[i].neural_priors
                                && cached.neural_values == results[i].neural_values,
                                "revisiting an exact decision path should skip policy inference");
            check_undo(game.position.get(), 0, game.image, key);
            if (!model) continue;
            require(results[i].neural_priors > 0 && results[i].neural_values > 0,
                    "the search must exercise the native policy and value heads");
            auto& menu = menus[i];
            menu.resize(cards_priority_actions(game.position.get(), nullptr, 0));
            require(cards_priority_actions(game.position.get(), menu.data(), menu.size()) == menu.size(),
                    "the visible menu changed during enumeration");
            const auto* public_history = cards_priority_public_history(game.history.get(), game.position.get());
            const auto record_features = [](void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
                auto& output = *static_cast<EncodedFeatures*>(context);
                for (const auto& rows : {batch->states, batch->entities, batch->relations,
                                         batch->actions, batch->arguments}) {
                    output.indices.push_back(static_cast<std::int64_t>(rows.count));
                    output.indices.push_back(static_cast<std::int64_t>(rows.width));
                    if (!rows.count) continue;
                    output.values.insert(output.values.end(), rows.values, rows.values + rows.count * rows.width);
                    for (const auto* column : {rows.owner, rows.source, rows.target, rows.bundle, rows.parent}) {
                        output.indices.push_back(column != nullptr);
                        if (column) output.indices.insert(output.indices.end(), column, column + rows.count);
                    }
                }
            };
            require(cards_visit_entity_features_with_history(model, game.position.get(), &game.knowledge,
                        public_history, menu.data(), menu.size(), record_features, &features[i]),
                    "the fixture's visible menu must encode");
            logits[i].resize(menu.size());
            require(cards_native_predict_with_history(model, game.position.get(), &game.knowledge, public_history,
                        menu.data(), menu.size(), logits[i].data(), &values[i])
                    && cards_native_predict_with_history(model, game.position.get(), &game.knowledge, public_history,
                        nullptr, 0, nullptr, &leaf_values[i]),
                    "the fixture's policy and value must be predictable");
        }
        require(same_search(results[0], results[1]) && results[0].root_actions == results[1].root_actions
                && results[0].covered_actions == results[1].covered_actions
                && std::ranges::equal(std::span(plans[0]).first(counts[0]), std::span(plans[1]).first(counts[1])),
                "changing only the hidden hand and library must not change the selected complete plan");
        const auto* first = cards_priority_public_history(counterspell.history.get(), counterspell.position.get());
        const auto* second = cards_priority_public_history(island.history.get(), island.position.get());
        require(stage == 0 ? !first && !second : first && second && std::memcmp(first, second, sizeof(*first)) == 0,
                "the public prefix must be identical across the hidden assignments");
        if (model) require(menus[0] == menus[1] && features[0] == features[1]
                && logits[0] == logits[1] && values[0] == values[1] && leaf_values[0] == leaf_values[1],
                "changing only the hidden hand and library must not change encoding, policy, or value");
    }

    // The hidden cards matter during execution despite being interchangeable at the observing root.
    for (auto* game : {&counterspell, &island}) {
        game->play(shock);
        game->play(pass);
    }
    require(cards_priority_actor(counterspell.position.get()) == 1
            && cards_priority_actor(island.position.get()) == 1
            && cards_priority_apply(counterspell.position.get(), counter)
            && !cards_priority_apply(island.position.get(), counter),
            "only the opponent holding Counterspell can respond with it");
}

void test_uct_reuse_statistics() {
    auto image = position_image(false);
    image.life[1] = 20;
    image.phase = static_cast<int>(Phase::precombat_main);
    image.priority = 1;
    image.turn = 5;
    constexpr auto reuse = SearchBackend::ismcts_uct_reuse_stats;
    constexpr int iterations = 128;
    const auto visits = [&](const RecordedGame& game, int worlds, std::uint32_t seed) {
        SampledSearchConfig config{seed, worlds, iterations, 12, game.knowledge};
        config.history = game.history.get();
        SampledSearchResult result{};
        std::array<RootActionStatistics, 8> rows{};
        std::size_t count = 0;
        const auto key = cards_priority_hash(game.position.get());
        require(cards_priority_search_report(game.position.get(), &config, reuse, &result, rows.data(), rows.size(), &count)
                && result.search.trajectories == iterations && count >= 2 && count <= rows.size(),
                "reuse fixture must evaluate the complete fresh budget and report all actions");
        check_undo(game.position.get(), 0, game.image, key);
        int total = 0;
        for (const auto& row : std::span{rows}.first(count)) total += row.visits;
        return total;
    };
    for (const int resumed_worlds : {2, 4}) {
        RecordedGame game(image);
        game.play(pass);
        require(visits(game, 4, 17) == iterations, "fresh history should begin with zero retained visits");
        game.play(pass);
        const auto total = visits(game, resumed_worlds, 18);
        if (resumed_worlds == 4) {
            require(total > iterations && total <= iterations + 16,
                    "the same sampled pool must import a bounded number of root visits");
        } else {
            require(total == iterations, "a different sample multiplicity must discard the previous root statistics");
        }
    }
    image.card_count = 3;
    image.cards[2] = {static_cast<int>(CardKind::mountain), 0, static_cast<int>(Zone::hand),
                      0, 1, 0, no_target, no_target};
    RecordedGame revealed(image);
    revealed.play(pass);
    require(visits(revealed, 4, 17) == iterations, "the disclosure fixture must start without retained visits");
    revealed.play({static_cast<int>(ActionKind::play_land), 2, no_target});
    require(visits(revealed, 4, 18) == iterations, "revealing a card from hand must clear the cached statistics");
}

void test_public_history_features() {
    auto image = position_image(true);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.active = image.priority = 1;
    RecordedGame counterspell(image);
    image.cards[4].kind = static_cast<int>(CardKind::island);
    RecordedGame island(image);
    const auto observe_pass = [](RecordedGame& game) {
        cards_priority_history_enable_features(game.history.get());
        game.play(pass);
        const auto* history = cards_priority_public_history(game.history.get(), game.position.get());
        require(history && history->player[1][6] == 1 && history->player[1][10] == 2
                && history->player[1][11 + static_cast<int>(Color::blue)] == 2,
                "public history did not record the main-phase pass and untapped lands");
        return *history;
    };
    const auto first = observe_pass(counterspell);
    const auto second = observe_pass(island);
    require(std::memcmp(&first, &second, sizeof(first)) == 0, "public features depend on a hidden hand card");
    counterspell.play(pass);
    const auto* continued = cards_priority_public_history(counterspell.history.get(), counterspell.position.get());
    require(continued && continued->player[1][6] == 1, "public history lost the previous player's evidence");
}

void test_belief_training_observation() {
    constexpr int deck_size = 8;
    constexpr int definitions = static_cast<int>(CardKind::count);
    struct Opening {
        std::vector<std::int32_t> visible;
        std::array<std::int32_t, definitions> hidden{};
        std::vector<BeliefHistoryEvent> events;
    };
    GameConfig game{1, 0, 20, 3, deck_size, 0, {deck_size, deck_size}, {}, 0};
    std::fill_n(game.definitions, deck_size, static_cast<int>(CardKind::mountain));
    std::fill_n(game.definitions + deck_size, deck_size / 2, static_cast<int>(CardKind::plains));
    std::fill_n(game.definitions + deck_size + deck_size / 2, deck_size / 2, static_cast<int>(CardKind::island));
    const MatchAgent modular{SearchBackend::modular, SearchSelection::uct, 1, 1, 1, 1};
    const std::array agents{modular, modular};
    const auto observe = [](void* context, const BeliefObservation* row, const std::int32_t* truth) {
        require(row->viewer == 0 && row->turn == 1 && row->summary && row->definitions == definitions,
                "the first belief observation must describe the starting player's priority");
        auto& opening = *static_cast<Opening*>(context);
        opening.visible = {row->viewer, row->turn, row->phase, row->active, row->stack_size};
        for (const auto& player : row->players) opening.visible.insert(opening.visible.end(), std::begin(player),
                                                                      std::end(player));
        for (const auto& player : row->summary->player) {
            opening.visible.insert(opening.visible.end(), std::begin(player), std::end(player));
        }
        int known = 0;
        int hidden = 0;
        for (int id = 0; id < definitions; ++id) {
            opening.visible.insert(opening.visible.end(), {row->own_hand[id], row->opponent_revealed[id],
                                                           row->opponent_unseen[id]});
            known += row->opponent_revealed[id];
            hidden += truth[id];
            require(truth[id] >= 0 && truth[id] <= row->opponent_unseen[id], "invalid hidden belief label");
        }
        require(!known && hidden == row->players[1][1] && hidden > 0, "opening hand was exposed or mislabeled");
        require(row->event_count > 0 && row->event_count <= belief_history_limit, "missing opening history");
        opening.events.assign(row->events, row->events + row->event_count);
        for (const auto& event : opening.events) {
            require(event.definition == 0 && event.target_definition == 0,
                    "pregame history exposed a private card");
        }
        std::copy_n(truth, definitions, opening.hidden.begin());
        return 0;
    };
    const auto opening = [&] {
        Opening captured{};
        NativeMatchReport report{};
        require(cards_play_belief_training_match(&game, agents.data(), 3, 100, &report, observe, &captured)
                && report.status == MatchStatus::aborted, "belief collector did not stop at the callback");
        return captured;
    };
    const auto first = opening();
    for (game.seed = 2; game.seed <= 32; ++game.seed) {
        const auto candidate = opening();
        if (candidate.hidden == first.hidden || candidate.visible != first.visible
                || candidate.events.size() != first.events.size()) continue;
        require(std::memcmp(candidate.events.data(), first.events.data(),
                           first.events.size() * sizeof(BeliefHistoryEvent)) == 0,
                "public history depends on an opponent's hidden hand");
        return;
    }
    require(false, "changing the opening hand changed the public belief observation");
}

/*!
 * @brief Check that sampled trajectories can reproduce public actions from real history.
 */
void test_history_replays_public_actions() {
    auto image = position_image(true);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.active = image.priority = 1;
    image.cards[4].kind = static_cast<int>(CardKind::mountain);
    image.library_top[1] = 5;
    const PriorityAction land{static_cast<int>(ActionKind::play_land), 4, no_target};
    const auto add_islands = [&](int count) {
        image.card_count = 5 + count;
        for (int i = 5; i < image.card_count; ++i) {
            image.cards[i] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::library),
                              0, 0, 0, no_target, i + 1 == image.card_count ? no_target : i + 1};
        }
    };
    add_islands(1);
    RecordedGame compatible(image);
    compatible.play(land);
    compatible.play(pass);
    const auto accepted = compatible.search();
    require(accepted.history_worlds == 4 && accepted.history_attempts > 4 && accepted.history_advances == 8,
            "worlds without the announced land were not rejected before replaying the public action");

    add_islands(5);
    RecordedGame partial(image);
    partial.play(land);
    partial.play(pass);
    const auto strict = partial.search(true, 0);
    const auto retained = partial.search(true, use_partial_history);
    require(strict.history_candidates > 0 && strict.history_candidates < 4
            && strict.history_worlds == 0 && strict.worlds == 4
            && retained.history_candidates == strict.history_candidates
            && retained.history_worlds == strict.history_candidates && retained.worlds == retained.history_worlds
            && retained.history_attempts == strict.history_attempts
            && retained.history_advances == strict.history_advances,
            "partial history should keep exactly its validated worlds with the same replay work");

    add_islands(59);
    RecordedGame rare(image);
    rare.play(land);
    rare.play(pass);
    const auto fallback = rare.search(true, 0);
    const auto current = rare.search(false);
    require(fallback.history_worlds == 0 && fallback.history_attempts == 16
            && current.history_attempts == 0 && same_search(fallback, current),
            "history exhaustion did not fall back to the current-position prior");
}

/*!
 * @brief Check that sampling respects the observer's recorded draw evidence.
 */
void test_history_conditions_own_draw() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::upkeep);
    image.main_phase = 0;
    image.turn = 2;
    image.card_count = 62;
    image.library_top[0] = 2;
    for (int i = 2; i < image.card_count; ++i) {
        image.cards[i] = {static_cast<int>(CardKind::island), 0, static_cast<int>(Zone::library),
                          0, 0, 0, no_target, i + 1 == image.card_count ? no_target : i + 1};
    }
    image.cards[2].kind = static_cast<int>(CardKind::serra_angel);
    image.cards[3].kind = static_cast<int>(CardKind::plains);
    RecordedGame first(image);
    std::swap(image.cards[3].kind, image.cards[12].kind);
    RecordedGame reordered(image);
    for (auto* game : {&first, &reordered}) {
        game->play(pass);
        game->play(pass);
        require(game->image.phase == static_cast<int>(Phase::draw)
                && game->image.cards[2].zone == static_cast<int>(Zone::hand), "fixture did not draw the observed card");
    }
    const auto strict = first.search(true, 0);
    const auto pinned = first.search(true, condition_history_draws);
    const auto alternative = reordered.search(true, condition_history_draws);
    require(strict.history_worlds == 0 && strict.history_attempts == 16 && strict.history_draws == 0
            && pinned.history_worlds == 4 && pinned.history_attempts == 4 && pinned.history_advances == 8
            && pinned.history_draws == 1 && first.knowledge.library_top[0] == 0,
            "draw evidence should condition the proposal without granting library knowledge");
    require(alternative.history_draws == pinned.history_draws
            && alternative.history_worlds == pinned.history_worlds && same_search(pinned, alternative),
            "draw conditioning used the unseen live library order");

    image.active = image.priority = 1;
    image.library_top[0] = no_target;
    image.library_top[1] = 2;
    for (int i = 2; i < image.card_count; ++i) image.cards[i].owner = 1;
    RecordedGame opponent_draw(image);
    std::swap(image.cards[2].kind, image.cards[12].kind);
    RecordedGame opponent_alternative(image);
    for (auto* game : {&opponent_draw, &opponent_alternative}) {
        game->play(pass);
        game->play(pass);
        game->play(pass);
    }
    const auto opponent_a = opponent_draw.search();
    const auto opponent_b = opponent_alternative.search();
    require(opponent_a.history_draws == 0 && opponent_b.history_draws == 0
            && opponent_a.history_worlds == 4 && opponent_b.history_worlds == 4 && same_search(opponent_a, opponent_b),
            "draw conditioning used an unseen opponent draw");
}

/*!
 * @brief Check that reconstruction does not expose the opponent's private scry choices.
 */
void test_history_hides_opponent_scry() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 2;
    image.active = image.priority = 1;
    image.card_count = 6;
    image.cards[2] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    image.cards[3] = {static_cast<int>(CardKind::opt), 1, static_cast<int>(Zone::hand),
                      0, 1, 0, no_target, no_target};
    image.cards[4] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::library),
                      0, 0, 0, no_target, 5};
    image.cards[5] = {static_cast<int>(CardKind::counterspell), 1, static_cast<int>(Zone::library),
                      0, 0, 0, no_target, no_target};
    image.library_top[1] = 4;
    RecordedGame keep(image);
    image.random_seed = 140;
    RecordedGame bottom(image);
    for (auto* game : {&keep, &bottom}) {
        game->play({static_cast<int>(ActionKind::cast), 3, no_target});
        game->play(pass);
        game->play(pass);
        require(game->image.decision == static_cast<int>(Decision::scry), "private history fixture did not reach scry");
        const auto choice = game == &keep ? ActionKind::scry_keep : ActionKind::scry_bottom;
        game->play({static_cast<int>(choice), 4, no_target});
        game->play(pass);
    }
    require(keep.image.library_top[1] != bottom.image.library_top[1], "private scry outcomes must differ");
    const auto a = keep.search();
    const auto b = bottom.search();
    require(a.history_worlds == 4 && a.history_draws == 0 && b.history_draws == 0 && a.history_attempts == b.history_attempts
            && a.history_advances == b.history_advances && a.history_worlds == b.history_worlds && same_search(a, b),
            "replay or search used the opponent's actual private scry and draw");
    constexpr auto uniform = SearchBackend::ismcts_terminal_uniform;
    const auto uniform_a = keep.search(true, default_history_options, uniform);
    const auto uniform_b = bottom.search(true, default_history_options, uniform);
    require(uniform_a.history_worlds == 4 && uniform_b.history_worlds == 4 && same_search(uniform_a, uniform_b),
            "uniform replay used the opponent's actual private scry decision");
}

void test_exile_knowledge() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 3;
    image.card_count = 4;
    image.cards[2] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::library),
                      0, 0, 0, no_target, no_target};
    image.cards[3] = {static_cast<int>(CardKind::counterspell), 1, static_cast<int>(Zone::exile),
                      0, 2, 0, no_target, no_target};
    image.library_top[1] = 2;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "exile root rejected");
    require(cards_priority_move_card(position.get(), 3, Zone::hand), "cannot move a revealed card from exile");
    const auto hand = view(position.get());
    SearchKnowledge knowledge{};
    knowledge.library_top[1] = 1;
    cards_priority_update_knowledge(&knowledge, &image, pass, &hand);
    require((knowledge.public_hand[0] & (1U << 3)) && knowledge.library_top[1] == 1,
            "exile-to-hand movement lost the public card or the existing library prefix");
    const SampledSearchConfig config{19, 4, 32, 3, knowledge};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 32, "native search rejected publicly known hand");
    require(cards_priority_move_card(position.get(), 3, Zone::library), "cannot move a hand card to the library");
    const auto library = view(position.get());
    cards_priority_update_knowledge(&knowledge, &hand, pass, &library);
    require(!(knowledge.public_hand[0] & (1U << 3)) && knowledge.library_top[1] == 0,
            "an inserted library card inherited the previous position's knowledge");
}

/*!
 * @brief Exercise replacement choices for simultaneous zone moves.
 */
void test_simultaneous_zone_replacements() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 3;
    image.life[1] = 20;
    image.card_count = 4;
    image.mana[static_cast<int>(Color::white)][0] = 3;
    image.mana[static_cast<int>(Color::blue)][0] = 1;
    image.cards[0] = {static_cast<int>(CardKind::hallowed_priest), 1, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    image.cards[1].kind = static_cast<int>(CardKind::supreme_verdict);
    image.cards[2] = {static_cast<int>(CardKind::hallowed_priest), 0, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    image.cards[3] = {static_cast<int>(CardKind::serra_angel), 1, static_cast<int>(Zone::exile),
                      0, 2, 0, no_target, no_target};
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "replacement test position rejected");
    const ZoneReplacement first{Zone::graveyard, Zone::exile, no_target, 1, 4};
    const ZoneReplacement second{Zone::exile, Zone::hand, 0, 1, 4};
    require(cards_priority_install_zone_replacement(position.get(), &first)
            && cards_priority_install_zone_replacement(position.get(), &second), "replacement install failed");
    auto saved = std::make_unique<PositionImage>();
    auto observed = std::make_unique<PositionImage>();
    cards_priority_image(position.get(), saved.get());
    const auto key = cards_priority_hash(position.get());
    const auto mark = cards_priority_mark(position.get());
    apply(position.get(), {static_cast<int>(ActionKind::cast), 1, no_target});
    apply(position.get(), pass);
    apply(position.get(), pass);
    cards_priority_image(position.get(), observed.get());
    const auto& resolved = *observed;
    require(resolved.cards[2].zone == static_cast<int>(Zone::hand)
            && resolved.cards[0].zone == static_cast<int>(Zone::graveyard),
            "simultaneous replacements failed to use active-player order and chain successive destinations");
    require(!resolved.zone_replacements[0].uses && !resolved.zone_replacements[1].uses,
            "replacement uses were not consumed");
    require(cards_priority_install_zone_replacement(position.get(), &first), "expired replacements could not be reclaimed");
    cards_priority_image(position.get(), observed.get());
    const auto& compacted = *observed;
    require(compacted.zone_replacement_count == 1 && compacted.zone_replacements[0] == first
            && compacted.zone_replacements[1] == ZoneReplacement{}, "expired replacement records were retained");
    check_undo(position.get(), mark, *saved, key);

    const ZoneReplacement alternative{Zone::graveyard, Zone::hand, no_target, 1, 4, 1};
    require(cards_priority_install_zone_replacement(position.get(), &alternative), "equal-priority rule install failed");
    apply(position.get(), {static_cast<int>(ActionKind::cast), 1, no_target});
    apply(position.get(), pass);
    apply(position.get(), pass);
    cards_priority_image(position.get(), saved.get());
    const auto pending_hash = cards_priority_hash(position.get());
    const auto pending_mark = cards_priority_mark(position.get());
    require(saved->replacement.decision == static_cast<int>(Decision::replacement), "no pending replacement choice");
    const SampledSearchConfig config{17, 4, 16, 3, {}};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16
            && result.summary.search.choice.kind == static_cast<int>(ActionKind::choose_replacement),
            "sampled IS-MCTS could not search a pending replacement decision");
    check_undo(position.get(), pending_mark, *saved, pending_hash);
    apply(position.get(), {static_cast<int>(ActionKind::choose_replacement), 2, 2});
    cards_priority_image(position.get(), saved.get());
    const auto acceptance_mark = cards_priority_mark(position.get());
    const auto acceptance_hash = cards_priority_hash(position.get());
    require(saved->replacement.decision == static_cast<int>(Decision::replacement_acceptance),
            "chosen optional replacement did not ask for consent");
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16 && result.summary.root_actions == 2,
            "sampled IS-MCTS could not search acceptance");
    check_undo(position.get(), acceptance_mark, *saved, acceptance_hash);
    apply(position.get(), {static_cast<int>(ActionKind::decline_replacement), 2, 2});
    cards_priority_image(position.get(), observed.get());
    const auto& second_offer = *observed;
    require(second_offer.replacement.decision == static_cast<int>(Decision::replacement_acceptance)
            && second_offer.replacement.card == 0 && second_offer.replacement.actor == 1,
            "decline did not preserve the optional rule for the second card");
    apply(position.get(), {static_cast<int>(ActionKind::accept_replacement), 0, 2});
    cards_priority_image(position.get(), observed.get());
    const auto& chosen = *observed;
    require(chosen.cards[2].zone == static_cast<int>(Zone::hand)
            && chosen.cards[0].zone == static_cast<int>(Zone::hand)
            && !chosen.zone_replacements[0].uses && !chosen.zone_replacements[1].uses
            && !chosen.zone_replacements[2].uses,
            "acceptance consumed the wrong zone replacement");
}

void test_combat_player_damage_replacement() {
    auto image = std::make_unique<PositionImage>();
    image->life[0] = image->life[1] = 20;
    image->library_top[0] = image->library_top[1] = no_target;
    image->phase = static_cast<int>(Phase::declare_blockers);
    image->turn = 2;
    image->had_attackers = 1;
    image->card_count = 2;
    image->cards[0] = {static_cast<int>(CardKind::charmed_stray), 0, static_cast<int>(Zone::battlefield),
                       1, 1, 0, no_target, no_target, 0, CombatFlag::attacking};
    image->cards[1] = {static_cast<int>(CardKind::serra_angel), 0, static_cast<int>(Zone::battlefield),
                       0, 1, 0, no_target, no_target, 0, CombatFlag::attacking};
    Position position(cards_priority_create(image.get()), &cards_priority_destroy);
    require(static_cast<bool>(position), "combat test position was rejected");
    const PlayerEventReplacement shield{PlayerEventTransform::prevent_damage, 1, 1, -1, 1};
    require(cards_priority_install_player_replacement(position.get(), &shield), "combat shield was rejected");
    apply(position.get(), pass);
    apply(position.get(), pass);
    cards_priority_image(position.get(), image.get());
    require(image->replacement.decision == static_cast<int>(Decision::damage_order) && image->replacement.actor == 1,
            "affected player was not asked which packet uses the shield");
    const auto hash = cards_priority_hash(position.get());
    const auto mark = cards_priority_mark(position.get());
    const SampledSearchConfig config{17, 4, 16, 4, {}};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16 && result.summary.root_actions == 2
            && result.summary.search.choice.kind == static_cast<int>(ActionKind::order_player_damage),
            "IS-MCTS could not search the combat replacement boundary");
    check_undo(position.get(), mark, *image, hash);
    for (int source = 0; source < 2; ++source) {
        apply(position.get(), {static_cast<int>(ActionKind::order_player_damage), source, first_player_target + 1});
        const auto settled = view(position.get());
        require(settled.life[1] == 16 && settled.life[0] == 20 + source
                && !settled.player_replacements[0].budget,
                "shared shield did not affect the selected damage and lifelink packet");
        check_undo(position.get(), mark, *image, hash);
    }
}

void test_draw_replacement_expires() {
    auto image = std::make_unique<PositionImage>();
    image->life[0] = image->life[1] = 20;
    image->library_top[0] = no_target;
    image->library_top[1] = 0;
    image->phase = static_cast<int>(Phase::end_step);
    image->turn = 2;
    image->card_count = 1;
    image->cards[0] = {static_cast<int>(CardKind::island), 1, static_cast<int>(Zone::library),
                       0, 1, 0, no_target, no_target};
    Position position(cards_priority_create(image.get()), &cards_priority_destroy);
    require(static_cast<bool>(position), "draw replacement test position was rejected");
    const PlayerEventReplacement expiring{PlayerEventTransform::exile_draw, 1, 0, -1, -1, 4, 0, 2};
    require(cards_priority_install_player_replacement(position.get(), &expiring), "expiring draw replacement was rejected");
    cards_priority_image(position.get(), image.get());
    const auto hash = cards_priority_hash(position.get());
    const auto mark = cards_priority_mark(position.get());
    for (int step = 0; step < 4; ++step) apply(position.get(), pass);
    const auto drawn = view(position.get());
    require(drawn.turn == 3 && drawn.phase == static_cast<int>(Phase::draw)
            && drawn.cards[0].zone == static_cast<int>(Zone::hand) && !drawn.player_replacements[0].uses,
            "expired draw replacement affected a later draw");
    check_undo(position.get(), mark, *image, hash);

    const PlayerEventReplacement skip{PlayerEventTransform::skip_draw, 1, 0, 1, -1, 4, 1};
    require(cards_priority_install_player_replacement(position.get(), &skip), "optional draw cancellation was rejected");
    for (int step = 0; step < 4; ++step) apply(position.get(), pass);
    cards_priority_image(position.get(), image.get());
    require(image->replacement.decision == static_cast<int>(Decision::replacement_acceptance)
            && image->replacement.player_event == PlayerEvent::draw && image->replacement.card == no_target,
            "draw choice exposed a library card");
    const auto pending = cards_priority_mark(position.get());
    const auto pending_hash = cards_priority_hash(position.get());
    const SampledSearchConfig config{17, 4, 16, 2, {}};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16 && result.summary.root_actions == 2,
            "IS-MCTS could not search the pending draw replacement");
    check_undo(position.get(), pending, *image, pending_hash);
    apply(position.get(), {static_cast<int>(ActionKind::accept_replacement), no_target, 1});
    const auto skipped = view(position.get());
    require(skipped.phase == static_cast<int>(Phase::draw) && skipped.library_top[1] == 0
            && skipped.cards[0].zone == static_cast<int>(Zone::library) && !skipped.player_replacements[1].uses,
            "skipped draw moved the library top or failed to consume its use");
}

/*!
 * @brief Check that information-set search respects shared replacement budgets.
 */
void test_shared_budget_in_information_search() {
    PositionImage image{};
    image.life[0] = image.life[1] = 20;
    image.library_top[0] = image.library_top[1] = no_target;
    image.phase = static_cast<int>(Phase::declare_blockers);
    image.turn = 3;
    image.had_attackers = 1;
    image.card_count = 2;
    image.cards[0] = {static_cast<int>(CardKind::rampaging_brontodon), 0, static_cast<int>(Zone::battlefield),
                      1, 1, 0, no_target, no_target, 0, CombatFlag::attacking | CombatFlag::blocked};
    image.cards[1] = {static_cast<int>(CardKind::sworn_guardian), 1, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    image.cards[1].blocking_card = 1;
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "shared combat position rejected");
    PlayerEventReplacement shield{PlayerEventTransform::prevent_damage, 1, 3, -1, 3, 4};
    shield.damage_targets = DamageTargets::players_and_creatures;
    require(cards_priority_install_player_replacement(position.get(), &shield), "shared shield rejected");
    apply(position.get(), pass);
    apply(position.get(), pass);
    apply(position.get(), {static_cast<int>(ActionKind::assign_damage), 1, 3});
    const auto before = view(position.get());
    const auto mark = cards_priority_mark(position.get());
    const auto key = cards_priority_hash(position.get());
    const SampledSearchConfig config{17, 4, 16, 3, {}};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16 && result.summary.root_actions == 2
            && result.summary.covered_actions == 2
            && result.summary.search.choice.kind == static_cast<int>(ActionKind::order_damage_packet),
            "shared shield branches failed in IS-MCTS");
    check_undo(position.get(), mark, before, key);
}

void test_creature_shield_follows_incarnation() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 3;
    image.card_count = 3;
    image.cards[2] = {static_cast<int>(CardKind::sworn_guardian), 1, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "creature shield fixture rejected");
    const PlayerEventReplacement shield{
        PlayerEventTransform::prevent_damage, no_target, 1, -1, 1, 4, 0, 0, 3, 1
    };
    require(cards_priority_install_player_replacement(position.get(), &shield), "creature shield rejected");
    require(cards_priority_move_card(position.get(), 2, Zone::library), "creature could not leave the battlefield");
    const SampledSearchConfig config{17, 4, 16, 3, {}};
    InformationSearchResult result{};
    require(cards_priority_information_search(position.get(), &config, &result)
            && result.summary.search.trajectories == 16, "expired shield kept a hidden card bound in search");
    require(cards_priority_move_card(position.get(), 2, Zone::battlefield), "creature could not return");
    require(!cards_priority_install_player_replacement(position.get(), &shield), "stale incarnation bound a new shield");
    apply(position.get(), {static_cast<int>(ActionKind::cast), 1, 2});
    apply(position.get(), pass);
    apply(position.get(), pass);
    const auto after = view(position.get());
    require(after.cards[2].damage == 2 && after.player_replacements[0].budget == 1
            && !after.player_replacements[0].uses,
            "the old shield prevented damage to a new incarnation");
}

void test_payment_choices_in_search() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 3;
    image.card_count = 3;
    image.cards[1].kind = static_cast<int>(CardKind::mutagenic_growth);
    image.cards[2] = {static_cast<int>(CardKind::forest), 0, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    // Mutagenic Growth needs a creature target.
    image.cards[0].kind = static_cast<int>(CardKind::sworn_guardian);
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "payment search fixture rejected");
    const SampledSearchConfig config{17, 4, 48, 2, {}, SearchSelection::heuristic_puct};
    for (const auto backend : {SearchBackend::ismcts, SearchBackend::pimc}) {
        SampledSearchResult result{};
        std::array<RootActionStatistics, 3> rows{};
        std::size_t count = 0;
        require(cards_priority_search_report(position.get(), &config, backend, &result, rows.data(), rows.size(), &count)
                && count == rows.size(), "search merged payment alternatives");
        for (const int payment : {0, 1}) {
            bool found = false;
            for (const auto& row : rows) {
                found |= row.action.kind == static_cast<int>(ActionKind::cast)
                    && row.action.ability == payment && row.visits > 0;
            }
            require(found, "search omitted a legal payment alternative");
        }
    }
    check_undo(position.get(), 0, image, cards_priority_recompute_hash(position.get()));
}

void test_bound_provider_in_information_search() {
    auto image = position_image(false);
    image.phase = static_cast<int>(Phase::precombat_main);
    image.turn = 3;
    image.card_count = 3;
    image.cards[2] = {static_cast<int>(CardKind::sworn_guardian), 1, static_cast<int>(Zone::battlefield),
                      0, 1, 0, no_target, no_target};
    Position position(cards_priority_create(&image), &cards_priority_destroy);
    require(static_cast<bool>(position), "replacement provider fixture rejected");
    const ReplacementSource provider{3, 1, 1U << static_cast<unsigned>(Zone::battlefield)};
    const PlayerEventReplacement shield{
        PlayerEventTransform::prevent_damage, replacement_provider_controller, 1, -1, -1, 4, 0, 0, 0, 0, provider
    };
    const ZoneReplacement exile{
        Zone::graveyard, Zone::exile, replacement_provider_controller, -1, 4, 0, provider
    };
    require(cards_priority_install_player_replacement(position.get(), &shield)
            && cards_priority_install_zone_replacement(position.get(), &exile), "could not install bound replacements");
    const SampledSearchConfig config{17, 4, 16, 3, {}};
    for (const bool leaving : {false, true}) {
        if (leaving) require(cards_priority_move_card(position.get(), 2, Zone::library), "provider could not leave");
        const auto before = view(position.get());
        const auto key = cards_priority_hash(position.get());
        const auto mark = cards_priority_mark(position.get());
        InformationSearchResult result{};
        require(cards_priority_information_search(position.get(), &config, &result)
                && result.summary.search.trajectories == 16, "provider binding prevented sampled search");
        check_undo(position.get(), mark, before, key);
    }
    const auto after = view(position.get());
    require(!after.player_replacements[0].uses && !after.zone_replacements[0].uses,
            "a bound replacement remained active after its provider left");
}
}

/*!
 * @brief Run the native assertions registered with CTest.
 *
 * Run the native checks and report the first failed invariant to the test runner.
 */
int main(int argc, char** argv) {
    {
        using namespace cards::detail;
        std::size_t budget = 0;
        require(frontier_menu_cache_budget(nullptr, budget) && budget == 8 * menu_cache_mib,
                "P59: default menu cache budget");
        require(frontier_menu_cache_budget("64", budget) && budget == 64 * menu_cache_mib,
                "P59: configurable menu cache budget");
        for (auto invalid : {"", "0", "257", "-1", "8junk", "99999999999"})
            require(!frontier_menu_cache_budget(invalid, budget), "P59: reject invalid budget");
        require(menu_cache_fits(10, 5, 15) && !menu_cache_fits(10, 6, 15)
                && !menu_cache_fits(16, 0, 15), "P59: bounded cache admission");
    }
    test_neural_candidate_product();
    test_root_gumbel();
    test_completed_q();
    if (argc == 4 && std::strcmp(argv[1], "--check-identity-model") == 0) {
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> local(
            cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> id(
            cards_pooled_model_load(argv[3]), &cards_pooled_model_destroy);
        require(local && id && cards_native_model_schema(local.get()) == 5 && cards_native_model_schema(id.get()) == 5
            && !local->identity_semantics && id->identity_semantics
            && !local->deck_features && !local->live_features && !id->deck_features && !id->live_features,
            "P36: expected local and identity models");
        const auto h = id->weights.hidden, base = local->semantic_embeddings.size() / h;
        const auto count = cards_entity_identity_count();
        require(local->weights.hidden == h && id->semantic_embeddings.size() == (base + count) * h,
            "P36: wrong identity catalog size");
        for (std::size_t k = 0; k < count; ++k)
            for (std::size_t j = 0; j < h; ++j)
                require(std::abs(id->semantic_embeddings[(base+k)*h+j] -
                    std::tanh(id->weights.semantic.weights[k*h+j]+id->weights.semantic.bias[j])) < 1e-12,
                    "P36: native one-hot projection differs from Python contract");
        struct Rows {
            std::vector<std::int64_t> entities, actions, arguments;
            std::vector<double> state, entity_rows, action_rows, relation_rows, argument_rows;
            std::size_t bundles = 0;
        };
        auto capture = [](void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
            auto& out = *static_cast<Rows*>(context);
            out.bundles = batch->bundles;
            auto read = [](const PolicyValueRows& rows, auto& values, auto* bundles) {
                if (!rows.count) return;
                values.assign(rows.values, rows.values+rows.count*rows.width);
                if (bundles) bundles->assign(rows.bundle, rows.bundle+rows.count);
            };
            read(batch->states,out.state,static_cast<std::vector<std::int64_t>*>(nullptr));
            read(batch->entities,out.entity_rows,&out.entities);
            read(batch->actions,out.action_rows,&out.actions);
            read(batch->relations,out.relation_rows,static_cast<std::vector<std::int64_t>*>(nullptr));
            read(batch->arguments,out.argument_rows,&out.arguments);
        };
        auto image=position_image(true);
        Position position(cards_priority_create(&image), &cards_priority_destroy);
        require(bool(position), "P36: bad fixture");
        auto menu = [&] {
            std::vector<PriorityAction> moves(cards_priority_actions(position.get(),nullptr,0));
            require(cards_priority_actions(position.get(),moves.data(),moves.size())==moves.size(), "P36: bad menu");
            return moves;
        };
        const auto check=[&] {
            auto moves=menu();
            Rows before,after;
            require(cards_visit_entity_features(local.get(),position.get(),nullptr,moves.data(),moves.size(),capture,&before)
                && cards_visit_entity_features(id.get(),position.get(),nullptr,moves.data(),moves.size(),capture,&after),
                "P36: export rejected");
            require(before.state==after.state && before.entity_rows==after.entity_rows
                && before.action_rows==after.action_rows && before.relation_rows==after.relation_rows
                && before.argument_rows==after.argument_rows, "P36: numeric shared features changed");
            require(before.bundles==base && after.bundles==base+count, "P36: wrong exposed bundle count");
            for (const auto& bundles : {after.entities, after.actions})
                for (auto k : bundles) require(k==0 || (k>=static_cast<std::int64_t>(base)
                    && k<static_cast<std::int64_t>(base+count)), "P36: semantic leakage into ID control");
            for (auto k:after.arguments) require(k==0,"P36: argument semantic leaked");
            std::vector<double> logits(moves.size());
            double v=0.;
            require(cards_native_predict(id.get(),position.get(),nullptr,moves.data(),moves.size(),logits.data(),&v)
                && std::isfinite(v) && std::ranges::all_of(logits,[](double x){return std::isfinite(x);}),
                "P36: native identity inference failed");
            return after;
        };
        const auto before=check();
        require(std::ranges::find(before.entities,static_cast<std::int64_t>(base))!=before.entities.end()
            && std::ranges::find(before.entities,static_cast<std::int64_t>(base+2))!=before.entities.end(),
            "P36: missing mountain or Shock one-hot");
        apply(position.get(),shock);
        check();
        GameConfig game{1234,0,20,7,60,0,{60,60},{},0};
        for (int i=0;i<60;++i) {
            game.definitions[i]=i<26?1:i<42?3:11;
            game.definitions[60+i]=i<26?2:i<42?4:10;
        }
        const CandidateSearchOptions options[2]{{0,0,1},{0,0,1}};
        struct Work { int priors[2]{}, values[2]{}, fallback=0; };
        const auto observer=[](void* context,const NativeDecisionEvent* event) {
            auto& w=*static_cast<Work*>(context);
            w.priors[event->actor]+=event->neural_priors;
            w.values[event->actor]+=event->neural_values;
            w.fallback+=event->heuristic_priors+event->heuristic_values;
            return 1;
        };
        for (auto backend : {SearchBackend::ismcts_bounded_value,SearchBackend::ismcts_final_neural_bounded}) {
            MatchAgent agents[2]{{backend,SearchSelection::neural_puct,2,16,6,4,id.get()},
                                 {backend,SearchSelection::neural_puct,2,16,6,4,local.get()}};
            NativeMatchReport report{};
            Work work{};
            require(cards_play_candidate_match(&game,agents,8,8000,&report,observer,&work,0,options)
                && static_cast<int>(report.status)<=3 && !work.fallback
                && work.values[0]>0 && work.values[1]>0, "P36: native ID arena fallback or failure");
            for (int seat:{0,1}) require(bool(work.priors[seat])==(backend==SearchBackend::ismcts_final_neural_bounded),
                "P36: incorrect policy usage");
        }
        std::cout << "P36 identity bundle, projection, shared numeric features, stack and match inference passed\n";
        return EXIT_SUCCESS;
    }
    if (argc == 4 && std::strcmp(argv[1], "--check-pregame-model") == 0) {
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> legacy(
            cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> opening(
            cards_pooled_model_load(argv[3]), &cards_pooled_model_destroy);
        require(legacy && opening && cards_native_model_schema(legacy.get()) == 5
                && cards_native_model_schema(opening.get()) == 5 && !legacy->pregame_features
                && opening->pregame_features, "expected compound and pregame models");
        const auto menu = [](const PriorityPosition* position) {
            std::vector<PriorityAction> moves(cards_priority_actions(position, nullptr, 0));
            require(!moves.empty() && cards_priority_actions(position, moves.data(), moves.size()) == moves.size(),
                    "expected legal opening menu");
            return moves;
        };
        const auto predict = [&](const PriorityPosition* position, Decision request) {
            const auto image = view(position);
            require(image.decision == static_cast<int>(request), "wrong opening request");
            const auto moves = menu(position);
            std::vector<double> logits(moves.size());
            double value = 0.;
            require(cards_predict_neural_menu(opening.get(), position, image.setup_actor, nullptr, nullptr,
                    moves.data(), moves.size(), neural_default_forward, logits.data(), &value)
                    && std::isfinite(value) && std::all_of(logits.begin(), logits.end(), [](double v) { return std::isfinite(v); }),
                    "opening policy inference rejected");
            for (int seat : {0, 1}) {
                require(cards_predict_neural_menu(opening.get(), position, seat, nullptr, nullptr, nullptr, 0,
                        neural_default_forward, nullptr, &value) && std::isfinite(value), "opening value inference rejected");
            }
            return moves;
        };
        GameConfig decks{98, no_target, 20, 7, 60, 4, {60, 60}, {}, 0};
        for (int i = 0; i < 120; ++i) {
            decks.definitions[i] = static_cast<int>(i % 2 ? CardKind::mountain : CardKind::island);
        }
        Position position(cards_start_game(&decks), &cards_priority_destroy);
        require(static_cast<bool>(position), "opening fixture rejected");
        predict(position.get(), Decision::starter);
        apply(position.get(), {static_cast<int>(ActionKind::choose_starter), 0, first_player_target});
        const auto first = predict(position.get(), Decision::mulligan);
        std::vector<double> logits(first.size());
        double value = 0.;
        require(!cards_native_predict(legacy.get(), position.get(), nullptr, first.data(), first.size(), logits.data(), &value),
                "legacy encoder unexpectedly accepts opening");
        const PriorityAction mulligan{static_cast<int>(ActionKind::mulligan), 0, no_target};
        const PriorityAction keep{static_cast<int>(ActionKind::keep), 0, no_target};
        apply(position.get(), mulligan);
        predict(position.get(), Decision::mulligan);
        apply(position.get(), mulligan);
        const auto bottom = predict(position.get(), Decision::bottom);
        require(bottom.size() == 7, "expected seven opening cards");
        const auto before = view(position.get());
        const auto mark = cards_priority_mark(position.get());
        const auto hash = cards_priority_hash(position.get());
        apply(position.get(), bottom.front());
        const auto after_a = predict(position.get(), Decision::bottom);
        double private_a = 0., private_b = 0.;
        require(cards_predict_neural_menu(opening.get(), position.get(), 1, nullptr, nullptr, nullptr, 0,
                neural_default_forward, nullptr, &private_a), "opponent value failed");
        check_undo(position.get(), mark, before, hash);
        apply(position.get(), bottom.back());
        const auto after_b = predict(position.get(), Decision::bottom);
        require(after_a == after_b && cards_predict_neural_menu(opening.get(), position.get(), 1, nullptr, nullptr, nullptr, 0,
                neural_default_forward, nullptr, &private_b) && private_a == private_b,
                "opponent-private bottom draft leaked");
        apply(position.get(), after_b.front());
        apply(position.get(), mulligan);
        apply(position.get(), mulligan);
        const auto second = predict(position.get(), Decision::bottom);
        apply(position.get(), second.front());
        require(predict(position.get(), Decision::bottom).size() == second.size() - 1,
                "partial bottom must exclude the drafted card");
        while (view(position.get()).decision == static_cast<int>(Decision::bottom)) {
            apply(position.get(), menu(position.get()).front());
        }
        apply(position.get(), keep);
        apply(position.get(), keep);
        require(view(position.get()).phase != static_cast<int>(Phase::pregame), "setup did not finish");
        const auto ordinary = menu(position.get());
        std::vector<double> old_scores(ordinary.size()), new_scores(ordinary.size());
        double old_value = 0., new_value = 0.;
        require(cards_native_predict(legacy.get(), position.get(), nullptr, ordinary.data(), ordinary.size(), old_scores.data(), &old_value)
                && cards_native_predict(opening.get(), position.get(), nullptr, ordinary.data(), ordinary.size(), new_scores.data(), &new_value)
                && old_scores == new_scores && old_value == new_value, "postgame inference changed");
        std::cout << "Pregame encoder, staged bottom privacy and ordinary parity passed\n";
        return EXIT_SUCCESS;
    }
    if (argc == 4 && std::strcmp(argv[1], "--check-compound-move-model") == 0) {
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> coverage(
            cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> compound(
            cards_pooled_model_load(argv[3]), &cards_pooled_model_destroy);
        require(coverage && compound && cards_native_model_schema(coverage.get()) == 5
                && cards_native_model_schema(compound.get()) == 5, "expected two Schema 5 models");
        require(coverage->skip_untap_features && compound->skip_untap_features
                && !coverage->compound_move_features && compound->compound_move_features,
                "expected the P1.1 and P1.2b feature flags");
        struct Features {
            std::vector<double> state, entities, actions, other;
            std::vector<std::int64_t> owners;
            std::size_t width = 0;
        };
        const auto collect = [](void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
            auto& out = *static_cast<Features*>(context);
            const auto append = [](auto& v, const PolicyValueRows& rows) {
                if (rows.count) v.insert(v.end(), rows.values, rows.values + rows.count * rows.width);
            };
            append(out.state, batch->states);
            append(out.entities, batch->entities);
            append(out.actions, batch->actions);
            for (const auto& rows : {batch->relations, batch->arguments}) append(out.other, rows);
            out.width = batch->entities.width;
            out.owners.assign(batch->entities.owner, batch->entities.owner + batch->entities.count);
        };
        const auto menu = [](const PriorityPosition* position) {
            std::vector<PriorityAction> moves(cards_priority_actions(position, nullptr, 0));
            require(!moves.empty() && cards_priority_actions(position, moves.data(), moves.size()) == moves.size(),
                    "expected a legal atomic menu");
            return moves;
        };
        const auto encode = [&](const PooledModel* model, const PriorityPosition* position,
                                const std::vector<PriorityAction>& moves, Features& features) {
            return cards_visit_entity_features(model, position, nullptr, moves.data(), moves.size(), collect, &features);
        };
        const auto predict = [&](const PooledModel* model, const PriorityPosition* position,
                                 const std::vector<PriorityAction>& moves) {
            std::vector<double> logits(moves.size());
            double value = 0.;
            require(cards_native_predict(model, position, nullptr, moves.data(), moves.size(), logits.data(), &value)
                    && std::isfinite(value) && std::ranges::all_of(logits, [](double x) { return std::isfinite(x); }),
                    "new request must support policy and value inference");
            return std::pair{logits, value};
        };
        const auto parity = [&](const PriorityPosition* position) {
            const auto moves = menu(position);
            Features before, after;
            require(encode(coverage.get(), position, moves, before) && encode(compound.get(), position, moves, after),
                    "ordinary request should encode with both models");
            require(before.state == after.state && before.entities == after.entities && before.actions == after.actions
                    && before.other == after.other && before.owners == after.owners && before.width == after.width
                    && predict(coverage.get(), position, moves) == predict(compound.get(), position, moves),
                    "unrelated features or predictions changed");
        };
        const auto check_context = [&](const PriorityPosition* position, int mode, int remaining,
                                       int selected, int sources, ActionKind kind) {
            const auto moves = menu(position);
            require(std::ranges::all_of(moves, [&](const auto& move) { return move.kind == static_cast<int>(kind); }),
                    "unexpected request menu");
            Features old, features;
            require(!encode(coverage.get(), position, moves, old) && encode(compound.get(), position, moves, features),
                    "old rejection/new encoding mismatch");
            require(features.width >= 122, "unexpected entity width");
            int selected_count = 0, offered_count = 0, source_count = 0, actor_rows = 0;
            constexpr auto one = 0.69314718055994530942;
            for (std::size_t i = 0; i < features.owners.size(); ++i) {
                const auto* row = features.entities.data() + i * features.width;
                if (row[0] != 0.) {
                    selected_count += row[54] == one;
                    offered_count += row[55] == one;
                    source_count += row[56] == one;
                    require(!(row[54] && row[55]), "selected card cannot also be offered");
                }
                if (row[1] != 0. && features.owners[i] == 10) {
                    ++actor_rows;
                    require(std::abs(row[2] - std::log1p(double(remaining))) < 1e-12 && row[mode] == one,
                            "incorrect relative actor or remaining selection count");
                    for (int j : {3, 4, 5}) if (j != mode) require(row[j] == 0., "ambiguous move operation");
                }
            }
            require(actor_rows == 1 && selected_count == selected && source_count == sources
                    && offered_count == static_cast<int>(moves.size()), "incorrect staged card context");
            predict(compound.get(), position, moves);
            double value = 0.;
            require(cards_native_predict(compound.get(), position, nullptr, nullptr, 0, nullptr, &value)
                    && std::isfinite(value), "empty-menu value prediction failed");
        };
        // A normal priority window and an ordinary one-card cleanup retain exact parity.
        auto ordinary = position_image(false);
        Position normal(cards_priority_create(&ordinary), &cards_priority_destroy);
        require(static_cast<bool>(normal), "ordinary position rejected");
        parity(normal.get());
        const auto cleanup = [](int hand_size) {
            PositionImage image{};
            image.life[0] = image.life[1] = 20;
            image.library_top[0] = image.library_top[1] = no_target;
            image.turn = 2;
            image.phase = static_cast<int>(Phase::end_step);
            image.card_count = hand_size;
            for (int slot = 0; slot < hand_size; ++slot) {
                image.cards[slot] = {static_cast<int>(CardKind::plains), 0, static_cast<int>(Zone::hand),
                                     0, 1, 0, no_target, no_target};
            }
            image.cards[1].kind = static_cast<int>(CardKind::tactical_advantage);
            Position position(cards_priority_create(&image), &cards_priority_destroy);
            require(static_cast<bool>(position), "cleanup fixture rejected");
            apply(position.get(), pass);
            apply(position.get(), pass);
            require(view(position.get()).decision == static_cast<int>(Decision::discard), "expected cleanup discard");
            return position;
        };
        auto single = cleanup(8);
        parity(single.get());
        auto multiple = cleanup(9);
        check_context(multiple.get(), 3, 2, 0, 0, ActionKind::discard);
        const auto initial = view(multiple.get());
        Position alternative(cards_priority_create(&initial), &cards_priority_destroy);
        require(static_cast<bool>(alternative), "alternative cleanup rejected");
        apply(multiple.get(), {static_cast<int>(ActionKind::discard), 0, no_target});
        apply(alternative.get(), {static_cast<int>(ActionKind::discard), 1, no_target});
        check_context(multiple.get(), 3, 1, 1, 0, ActionKind::discard);
        check_context(alternative.get(), 3, 1, 1, 0, ActionKind::discard);
        // Both worlds have the same opponent-visible facts, but different private choices.
        double hidden_a = 0., hidden_b = 0.;
        require(cards_predict_neural_menu(compound.get(), multiple.get(), 1, nullptr, nullptr, nullptr, 0,
                                          neural_default_forward, nullptr, &hidden_a)
                && cards_predict_neural_menu(compound.get(), alternative.get(), 1, nullptr, nullptr, nullptr, 0,
                                             neural_default_forward, nullptr, &hidden_b)
                && std::isfinite(hidden_a) && hidden_a == hidden_b,
                "private staged discard leaked into opponent value");
        // Suspended effects use exactly the snapshot fields that begin_move_choice writes.
        for (const bool sacrifice : {false, true}) {
            PositionImage image{};
            image.life[0] = image.life[1] = 20;
            image.library_top[0] = image.library_top[1] = no_target;
            image.turn = 3;
            image.phase = static_cast<int>(Phase::precombat_main);
            image.main_phase = 1;
            image.passes = 3;
            image.card_count = 4;
            image.decision = static_cast<int>(Decision::choose_move);
            image.resolving_card = 1;
            image.resolving_target = first_player_target + 2;
            image.program_counter = sacrifice ? 0 : 2; // Bad Deal: draw, discard, life loss.
            image.decision_remaining = sacrifice ? 1 : 2;
            image.cards[0] = {static_cast<int>(sacrifice ? CardKind::demon_of_loathing : CardKind::bad_deal),
                              0, static_cast<int>(sacrifice ? Zone::battlefield : Zone::stack),
                              0, 1, 0, no_target, no_target};
            for (int slot = 1; slot < image.card_count; ++slot) {
                image.cards[slot] = {static_cast<int>(CardKind::sworn_guardian), 1,
                                     static_cast<int>(sacrifice ? Zone::battlefield : Zone::hand),
                                     0, 1, 0, no_target, no_target};
            }
            Position position(cards_priority_create(&image), &cards_priority_destroy);
            require(static_cast<bool>(position), "suspended move fixture rejected");
            check_context(position.get(), sacrifice ? 5 : 4, image.decision_remaining, 0, 1,
                          sacrifice ? ActionKind::sacrifice : ActionKind::discard);
            if (!sacrifice) {
                apply(position.get(), {static_cast<int>(ActionKind::discard), 1, no_target});
                check_context(position.get(), 4, 1, 1, 1, ActionKind::discard);
            }
        }
        std::cout << "Compound move coverage, ordinary parity and hidden-choice checks passed\n";
        return EXIT_SUCCESS;
    }
    if (argc == 4 && std::strcmp(argv[1], "--check-coverage-model") == 0) {
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> legacy(
            cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> coverage(
            cards_pooled_model_load(argv[3]), &cards_pooled_model_destroy);
        require(legacy && coverage && cards_native_model_schema(legacy.get()) == 5
                && cards_native_model_schema(coverage.get()) == 5, "expected two Schema 5 models");
        // Sleep in the roster enables the engine's optional skip-untap storage.
        for (int actor : {0, 1}) {
            auto image = position_image(false);
            image.life[1] = 20;
            image.priority = actor;
            image.card_count = 3;
            image.cards[0].kind = static_cast<int>(CardKind::serra_angel);
            image.cards[0].tapped = 1;
            image.cards[2] = {static_cast<int>(CardKind::sleep), 1, static_cast<int>(Zone::hand),
                              0, 1, 0, no_target, no_target};
            Position normal(cards_priority_create(&image), &cards_priority_destroy);
            image.cards[0].skip_untap = 1;
            Position frozen(cards_priority_create(&image), &cards_priority_destroy);
            require(normal && frozen && view(frozen.get()).cards[0].skip_untap == 1,
                    "expected imported pending skipped untap");
            struct Features { std::vector<double> state, entities, other; std::vector<std::int64_t> owners;
                              std::size_t width = 0; };
            const auto collect = [](void* context, const PolicyValueBatch* batch, const double*, std::size_t) {
                auto& out = *static_cast<Features*>(context);
                const auto append = [](auto& v, const PolicyValueRows& rows) {
                    if (rows.count) v.insert(v.end(), rows.values, rows.values + rows.count * rows.width);
                };
                append(out.state, batch->states);
                append(out.entities, batch->entities);
                for (const auto& rows : {batch->actions, batch->relations, batch->arguments}) append(out.other, rows);
                out.width = batch->entities.width;
                out.owners.assign(batch->entities.owner, batch->entities.owner + batch->entities.count);
            };
            Features before, same, after;
            require(cards_visit_entity_features(legacy.get(), normal.get(), nullptr, &pass, 1, collect, &before)
                    && cards_visit_entity_features(coverage.get(), normal.get(), nullptr, &pass, 1, collect, &same)
                    && !cards_visit_entity_features(legacy.get(), frozen.get(), nullptr, nullptr, 0, collect, &after)
                    && cards_visit_entity_features(coverage.get(), frozen.get(), nullptr, &pass, 1, collect, &after),
                    "normal/skip-untap encoding compatibility failed");
            require(before.width == same.width && same.width == after.width && same.width > 0
                    && before.owners == same.owners && same.owners == after.owners
                    && before.state == same.state && same.state == after.state
                    && before.other == same.other && same.other == after.other
                    && before.entities == same.entities && same.entities.size() == after.entities.size(),
                    "unrelated features changed");
            std::size_t changed = 0;
            for (std::size_t i = 0; i < same.entities.size(); ++i) {
                if (same.entities[i] == after.entities[i]) continue;
                ++changed;
                require(same.entities[i] == 0. && std::abs(after.entities[i] - std::log(2.)) < 1e-12
                        && after.owners[i / after.width] == (actor == 0 ? 1 : 6),
                        "skip-untap flag must belong to the correct visible permanent");
            }
            require(changed == 1, "skip-untap must change exactly one physical-card feature");
            double v0 = 0., v1 = 0., v2 = 0., l0 = 0., l1 = 0., l2 = 0.;
            require(cards_native_predict(legacy.get(), normal.get(), nullptr, &pass, 1, &l0, &v0)
                    && cards_native_predict(coverage.get(), normal.get(), nullptr, &pass, 1, &l1, &v1)
                    && v0 == v1 && l0 == l1
                    && !cards_native_predict(legacy.get(), frozen.get(), nullptr, nullptr, 0, nullptr, &v2)
                    && cards_native_predict(coverage.get(), frozen.get(), nullptr, &pass, 1, &l2, &v2)
                    && std::isfinite(v2) && std::isfinite(l2)
                    && cards_native_predict(coverage.get(), frozen.get(), nullptr, nullptr, 0, nullptr, &v2)
                    && std::isfinite(v2), "normal prediction parity or new inference coverage failed");
        }
        std::cout << "Skip-untap coverage and legacy parity passed\n";
        return EXIT_SUCCESS;
    }
    if (argc != 1) {
        require(argc == 3 && std::strcmp(argv[1], "--check-hidden-model") == 0,
                "usage: cards_priority_test [--check-hidden-model MODEL]");
        std::unique_ptr<PooledModel, decltype(&cards_pooled_model_destroy)> model(
            cards_pooled_model_load(argv[2]), &cards_pooled_model_destroy);
        require(model && cards_native_model_schema(model.get()) == 4, "expected a schema-4 model file");
        test_bounded_search_hides_opponent_assignment(model.get());
        test_neural_action_chunk_reuse(model.get());
        return EXIT_SUCCESS;
    }
    test_priority();
    test_cleanup_import();
    test_tactical_mana_in_search();
    test_flat_and_widening_search();
    test_widening_target_prefix();
    test_target_symmetry();
    test_library();
    test_removed_trigger_source();
    test_token_slots();
    test_two_abilities_on_one_source();
    test_setup();
    test_combat_transition_labels();
    test_complete_combat_plans();
    test_ranked_wide_blocks();
    test_ranked_requests();
    test_complete_mana_requests();
    test_uniform_mana_preserves_base_actions();
    test_mana_match_skips_forced_pass_searches();
    test_exact_terminal_search();
    test_bounded_public_solver();
    test_projected_tree_update_work();
    test_sampled_search();
    test_bounded_search_hides_opponent_assignment();
    test_sampled_scry();
    test_history_replays_public_actions();
    test_uct_reuse_statistics();
    test_public_history_features();
    test_belief_training_observation();
    test_history_conditions_own_draw();
    test_history_hides_opponent_scry();
    test_exile_knowledge();
    test_simultaneous_zone_replacements();
    test_combat_player_damage_replacement();
    test_draw_replacement_expires();
    test_shared_budget_in_information_search();
    test_creature_shield_follows_incarnation();
    test_bound_provider_in_information_search();
    test_payment_choices_in_search();
}
