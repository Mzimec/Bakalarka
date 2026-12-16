#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cards::detail {
struct CompletedQArm {
    double prior, q;
    int visits;
};
// Prior-weighted completion on the actual compound slate. This scale is a
// target parameter, not the scheduler's elimination scale.
inline constexpr double completed_q_target_scale = 10.0;
inline std::vector<double> completed_q_policy(std::span<const CompletedQArm> arms,
                                              double value, double scale = completed_q_target_scale) {
    if (arms.empty() || !std::isfinite(value) || std::abs(value) > 1.0
            || !std::isfinite(scale) || scale < 0 || scale > 100)
        throw std::invalid_argument("invalid completed-Q input");
    double mass = 0, visited_mass = 0, weighted_q = 0, visit_q = 0;
    std::int64_t visits = 0;
    for (const auto& a : arms) {
        if (!std::isfinite(a.prior) || a.prior < 0 || a.visits < 0
                || (a.visits && (!std::isfinite(a.q) || std::abs(a.q) > 1.0)))
            throw std::invalid_argument("invalid completed-Q arm");
        mass += a.prior;
        if (a.visits) {
            visited_mass += a.prior;
            weighted_q += a.prior * a.q;
            visit_q += a.visits * a.q;
            visits += a.visits;
        }
    }
    if (!(mass > 0) || !std::isfinite(mass)) throw std::invalid_argument("invalid prior mass");
    // If the visited subset has zero prior mass (e.g. float underflow), use
    // its visit-weighted mean rather than dividing by zero.
    const double mean = visited_mass > 0 ? weighted_q / visited_mass
        : visits ? visit_q / visits : value;
    const double mixed = (value + visits * mean) / (1.0 + visits);
    // Subtracting the maximum keeps exponentials stable; zero prior remains zero.
    std::vector<double> result(arms.size());
    double maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < arms.size(); ++i) {
        const auto& a = arms[i];
        result[i] = a.prior > 0 ? std::log(a.prior) + scale * (a.visits ? a.q : mixed) : -std::numeric_limits<double>::infinity();
        maximum = std::max(maximum, result[i]);
    }
    double total = 0;
    for (auto& p : result) { p = std::exp(p - maximum); total += p; }
    for (auto& p : result) p /= total;
    return result;
}
} // namespace cards::detail
