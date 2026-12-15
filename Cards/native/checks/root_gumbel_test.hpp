#pragma once
#include "../ai/root_gumbel.hpp"
#include <cstdlib>
#include <iostream>

inline void test_root_gumbel() {
    using cards::detail::RootGumbel;
    const auto check = [](bool ok) {
        if (!ok) { std::cerr << "root Gumbel invariant failed\n"; std::abort(); }
    };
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
}
