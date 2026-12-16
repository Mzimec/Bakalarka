#pragma once
#include "../ai/completed_q.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>

inline void test_completed_q() {
    using cards::detail::CompletedQArm;
    using cards::detail::completed_q_policy;
    const auto check = [](bool ok) {
        if (!ok) { std::cerr << "completed-Q invariant failed\n"; std::abort(); }
    };
    const auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    const std::vector<CompletedQArm> arms{{.2, -.5, 1}, {.3, .5, 3}, {.5, 0., 0}};
    const auto p = completed_q_policy(arms, .2, 2.);
    const double mixed = (.2 + 4 * ((.2 * -.5 + .3 * .5) / .5)) / 5.;
    const double z = .2 * std::exp(-1.) + .3 * std::exp(1.) + .5 * std::exp(2 * mixed);
    check(near(p[0], .2 * std::exp(-1.) / z) && near(p[1], .3 * std::exp(1.) / z)
        && near(p[2], .5 * std::exp(2 * mixed) / z));
    check(near(p[0] + p[1] + p[2], 1.) && p[2] > 0.);
    const auto baseline = completed_q_policy(arms, .2, 0.);
    check(near(baseline[0], .2) && near(baseline[1], .3) && near(baseline[2], .5));
    const std::vector<CompletedQArm> no_visits{{2., 0., 0}, {3., 0., 0}};
    const auto initial = completed_q_policy(no_visits, -.8);
    check(near(initial[0], .4) && near(initial[1], .6));
    const std::vector<CompletedQArm> zero{{0., 1., 10}, {1., 0., 0}};
    const auto fallback = completed_q_policy(zero, 0.);
    check(fallback[0] == 0. && fallback[1] == 1.);
    // Splitting a policy action into equivalent payment plans preserves its mass.
    const std::vector<CompletedQArm> split{{.1, -.5, 1}, {.1, -.5, 1}, {.3, .5, 2}, {.5, 0., 0}};
    const auto split_p = completed_q_policy(split, .2, 2.);
    check(near(split_p[0] + split_p[1], p[0]) && near(split_p[2], p[1]) && near(split_p[3], p[2]));
    bool rejected = false;
    try { completed_q_policy(arms, std::numeric_limits<double>::quiet_NaN()); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected);
}
