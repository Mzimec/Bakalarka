#pragma once
#include "../ai/root_gumbel.hpp"
#include <cstdlib>
#include <iostream>

inline void test_root_gumbel() {
    using cards::detail::RootGumbel;
    const auto check = [](bool ok) {
        if (!ok) { std::cerr << "root Gumbel invariant failed\n"; std::abort(); }
    };
    // Match presets must reproduce the fixed-position calibration settings.
    for (int mode = 5; mode <= 10; ++mode) {
        check(cards::detail::gumbel_base_mode(mode) == (mode % 2 ? 0 : 4));
        for (int worlds : {1, 4}) {
            const auto settings = cards::detail::match_gumbel_settings(mode, worlds);
            check(settings.top_k == (mode >= 9 ? 8u : 16u));
            check(settings.q_scale == (mode >= 9 ? 10.0 : mode >= 7 ? 20.0 : 2.0));
            check(settings.noise_scale == (mode >= 9 ? 0.0 : 1.0));
            check(settings.visit_offset == (mode >= 9 ? 50.0 : 0.0));
            check(settings.world_cycle == (mode >= 9 ? worlds : 1));
            const std::vector<double> p(16, 1.0 / 16);
            const cards::detail::RootGumbelSettings expected = mode >= 9
                ? cards::detail::RootGumbelSettings{8, 10., 0., 50., worlds}
                : mode >= 7 ? cards::detail::RootGumbelSettings{16, 20., 1., 0., 1}
                            : cards::detail::RootGumbelSettings{};
            for (int budget : {32, 128}) {
                RootGumbel a(p, budget, 123, settings), b(p, budget, 123, expected);
                while (!a.done()) {
                    check(a.next() == b.next() && a.next_world(worlds) == b.next_world(worlds));
                    const double reward = static_cast<double>(a.next()) / 16;
                    a.record(reward); b.record(reward);
                }
                check(a.winner() == b.winner() && a.used() == budget);
            }
        }
    }
    // 2,560 width/budget combinations, including tiny and non-power-of-two budgets.
    for (int width = 1; width <= 40; ++width) {
        for (int budget = 1; budget <= 64; ++budget) {
            std::vector<double> priors(width, 1.0 / width);
            RootGumbel a(priors, budget, 12345), b(priors, budget, 12345);
            std::vector<int> visits(width);
            for (int i = 0; i < budget; ++i) {
                check(!a.done() && !b.done());
                const auto arm = a.next();
                check(arm < priors.size() && arm == b.next());
                check(a.next_world(4) == visits[arm] % 4 && a.next_world(4) == b.next_world(4));
                ++visits[arm];
                const double reward = (static_cast<int>(arm % 7) - 3) / 3.0;
                a.record(reward); b.record(reward);
            }
            check(a.done() && b.done() && a.used() == budget && a.winner() == b.winner());
            check(visits[a.winner()] > 0);
            check(static_cast<std::size_t>(std::count_if(visits.begin(), visits.end(), [](int n) { return n > 0; })) == a.initial_width());
            check(a.initial_width() <= RootGumbel::max_candidates);
        }
    }
    // A very small prior cannot force an unvisited arm into the final choice.
    const std::vector<double> priors{1.0, 0.0, 0.0};
    RootGumbel one(priors, 1, 1);
    check(one.next() == 0);
    one.record(-1);
    check(one.winner() == 0);
    // Calibration: complete paired world cycles before elimination whenever
    // there is more than one eligible arm. Exact budgets, including odd widths.
    for (int worlds : {1, 2, 4, 8}) {
        for (int width = 1; width <= 40; ++width) {
            for (int budget = 1; budget <= 128; ++budget) {
                const std::vector<double> p(width, 1.0 / width);
                RootGumbel a(p, budget, 7, {16, 5.0, 0.5, 50.0, worlds});
                std::vector<int> visits(width);
                while (!a.done()) {
                    const auto arm = a.next();
                    check(a.next_world(worlds) == visits[arm] % worlds);
                    ++visits[arm];
                    a.record(static_cast<double>(arm) / width);
                }
                check(a.used() == budget && a.arm(a.winner()).visits > 0);
                for (int i = 0; i < width; ++i) {
                    const auto& arm = a.arm(i);
                    check(arm.visits == visits[i]);
                    if (!arm.visits) { check(!arm.decision_visits); continue; }
                    check(arm.decision_visits > 0 && arm.decision_visits <= arm.visits);
                    if (a.initial_width() > 1) check(arm.decision_visits % worlds == 0);
                    check(arm.decision_scale >= 5.0);
                    check(std::abs(arm.decision_score - (arm.log_prior + 0.5 * arm.noise
                        + arm.decision_scale * arm.decision_q)) < 1e-10);
                }
            }
        }
    }
    // P38 adaptive K is independent of the fixed 16-arm scheduler cap.
    for (int mode : {13,14,15,16,17}) {
        check(cards::detail::valid_root_mode(mode));
        check(cards::detail::gumbel_base_mode(mode) == 1);
        check(cards::detail::gumbel_root_mode(mode) == (mode != 15));
        check(cards::detail::capped_atomic_root(mode) == (mode >= 15));
    }
    check(!cards::detail::valid_root_mode(11) && !cards::detail::valid_root_mode(12));
    for (int width : {1,17,65,257,1024}) {
        for (int budget : {1,16,32,128,512,4096}) {
            for (int cycle : {1,4,64}) {
                const std::vector<double> p(width, 1.0 / width);
                RootGumbel a(p,budget,11,{0,20.,1.,0.,cycle});
                const auto cost = [](std::size_t n) {
                    int result=0;
                    while (n>1) { result+=static_cast<int>(n); n=(n+1)/2; }
                    return result;
                };
                auto expected=static_cast<std::size_t>(std::min(width,budget));
                while (cost(expected)*cycle>budget) --expected;
                check(a.initial_width()==expected);
                std::vector<int> visits(width);
                while (!a.done()) {
                    auto arm=a.next();
                    ++visits[arm];
                    a.record(static_cast<double>(arm%9)/9);
                }
                check(a.used()==budget && visits[a.winner()]>0);
                check(static_cast<std::size_t>(std::count_if(visits.begin(),visits.end(),
                    [](int v){return v>0;}))==expected);
            }
        }
    }
    // No noise, equal priors, deterministic superior Q wins.
    const std::vector<double> equal{0.25, 0.25, 0.25, 0.25};
    RootGumbel calibrated(equal, 32, 99, {4, 10.0, 0.0, 50.0, 4});
    while (!calibrated.done()) calibrated.record(calibrated.next() == 3 ? 1.0 : -1.0);
    check(calibrated.winner() == 3);
}
