#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace cards::detail {

struct RootGumbelSettings {
    std::size_t top_k = 16; // Zero: all affordable arms, no fixed Top-K cap.
    double q_scale = 2.0, noise_scale = 1.0, visit_offset = 0.0;
    // One means the legacy scheduler; otherwise every elimination round uses
    // complete world cycles, shrinking the initial slate to fit the budget.
    int world_cycle = 1;
};

// Match-only modes: paired ranked/macro slates for each calibrated root preset.
// Keep IDs 5/6 identical to the original experiment. Training stays at 0..4.
// 11 and 12 remain reserved for Completed-Q collection, not match modes.
inline constexpr bool atomic_root_mode(int mode) noexcept { return mode >= 13 && mode <= 17; }
inline constexpr bool capped_atomic_root(int mode) noexcept { return mode >= 15 && mode <= 17; }
inline constexpr bool gumbel_root_mode(int mode) noexcept {
    return (mode >= 5 && mode <= 10) || mode == 13 || mode == 14 || mode == 16 || mode == 17;
}
inline constexpr bool valid_root_mode(int mode) noexcept {
    return (mode >= 0 && mode <= 10) || atomic_root_mode(mode);
}
inline constexpr int gumbel_base_mode(int mode) noexcept {
    if (atomic_root_mode(mode)) return 1;
    return mode == 5 || mode == 7 || mode == 9 ? 0 : 4;
}
inline constexpr RootGumbelSettings match_gumbel_settings(int mode, int admitted_worlds) noexcept {
    if (mode == 13 || mode == 16) return {16, 20.0, 1.0, 0.0, 1};
    if (mode == 14 || mode == 17) return {0, 20.0, 1.0, 0.0, 1};
    if (mode == 7 || mode == 8) return {16, 20.0, 1.0, 0.0, 1};
    if (mode == 9 || mode == 10) return {8, 10.0, 0.0, 50.0, admitted_worlds};
    return {};
}

// Root-only Gumbel Top-K + Sequential Halving. No completed-Q or policy-target
// transformation: compare only visited arms using their empirical root reward.
class RootGumbel {
public:
    static constexpr std::size_t max_candidates = 16;
    static constexpr double q_scale = 2.0;
    struct Arm {
        double base = 0, total = 0, log_prior = 0, noise = 0;
        int visits = 0, decision_visits = 0;
        double decision_q = 0, decision_score = 0, decision_scale = 0;
    };

    RootGumbel(std::span<const double> priors, int budget, std::uint32_t seed,
               RootGumbelSettings settings = {})
        : budget_(budget), settings_(settings), arms_(priors.size()) {
        if (priors.empty() || budget < 1 || settings.top_k > 64
                || settings.world_cycle < 1 || settings.world_cycle > 64
                || !std::isfinite(settings.q_scale) || settings.q_scale < 0
                || !std::isfinite(settings.noise_scale) || settings.noise_scale < 0
                || !std::isfinite(settings.visit_offset) || settings.visit_offset < 0)
            throw std::invalid_argument("invalid Gumbel search");
        std::mt19937 rng(seed ^ 0xb47c7391U);
        active_.resize(priors.size());
        std::iota(active_.begin(), active_.end(), std::size_t{0});
        for (std::size_t i = 0; i < priors.size(); ++i) {
            if (!std::isfinite(priors[i]) || priors[i] < 0)
                throw std::invalid_argument("invalid Gumbel prior");
            // Open interval (0, 1); fixed one draw per candidate, independent of world RNG.
            const double u = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
            auto& arm = arms_[i];
            arm.log_prior = std::log(std::max(priors[i], 1e-30));
            arm.noise = -std::log(-std::log(u));
            arm.base = arm.log_prior + settings.noise_scale * arm.noise;
        }
        const auto upper = std::min({settings.top_k ? settings.top_k : priors.size(),
            priors.size(), static_cast<std::size_t>(budget)});
        // Minimum number of evaluations needed for all elimination rounds.
        // Monotone even for odd widths; binary search avoids a linear descent
        // when the complete legal menu is very wide.
        std::size_t lo = 1, hi = upper;
        while (lo < hi) {
            const auto mid = lo + (hi - lo + 1) / 2;
            if (static_cast<std::int64_t>(minimum_cost(mid)) * settings_.world_cycle <= budget) lo = mid;
            else hi = mid - 1;
        }
        const auto k = lo;
        std::partial_sort(active_.begin(), active_.begin() + k, active_.end(),
            [&](auto a, auto b) { return better(a, b); });
        active_.resize(k);
        initial_width_ = k;
        begin_round();
    }

    std::size_t next() const { return active_[cursor_]; }
    int next_world(int worlds) const { return arms_[next()].visits % worlds; }
    std::size_t initial_width() const { return initial_width_; }
    int used() const { return used_; }
    bool done() const { return used_ == budget_; }
    const Arm& arm(std::size_t i) const { return arms_.at(i); }
    std::size_t winner() const {
        if (!done() || active_.size() != 1) throw std::logic_error("unfinished Gumbel search");
        return active_.front();
    }

    void record(double reward) {
        if (done() || !std::isfinite(reward)) throw std::logic_error("invalid Gumbel backup");
        auto& arm = arms_[next()];
        ++arm.visits;
        arm.total += reward;
        max_visits_ = std::max(max_visits_, arm.visits);
        ++used_;
        if (++cursor_ != active_.size()) return;
        cursor_ = 0;
        if (--sweeps_ != 0) return;
        if (active_.size() > 1) {
            std::sort(active_.begin(), active_.end(), [&](auto a, auto b) { return better(a, b); });
            const auto survivors = (active_.size() + 1) / 2;
            for (std::size_t i = survivors; i < active_.size(); ++i) snapshot(active_[i]);
            active_.resize(survivors);
            if (survivors == 1) snapshot(active_.front());
        }
        if (done() && !arms_[active_.front()].decision_visits) snapshot(active_.front());
        if (!done()) begin_round();
    }

private:
    int budget_, used_ = 0, sweeps_ = 0, max_visits_ = 0;
    RootGumbelSettings settings_;
    std::size_t cursor_ = 0, initial_width_ = 0;
    std::vector<Arm> arms_;
    std::vector<std::size_t> active_;

    static int minimum_cost(std::size_t n) {
        int result = 0;
        while (n > 1) { result += static_cast<int>(n); n = (n + 1) / 2; }
        return result;
    }
    static int rounds(std::size_t n) {
        int result = 0;
        while (n > 1) { ++result; n = (n + 1) / 2; }
        return result;
    }
    double scale() const {
        return settings_.q_scale * (settings_.visit_offset > 0
            ? 1.0 + max_visits_ / settings_.visit_offset : 1.0);
    }
    double score(std::size_t i) const {
        const auto& a = arms_[i];
        return a.base + (a.visits ? scale() * a.total / a.visits : 0.0);
    }
    void snapshot(std::size_t i) {
        auto& a = arms_[i];
        a.decision_visits = a.visits;
        a.decision_q = a.total / a.visits;
        a.decision_scale = scale();
        a.decision_score = score(i);
    }
    bool better(std::size_t a, std::size_t b) const {
        return score(a) != score(b) ? score(a) > score(b) : a < b;
    }
    void begin_round() {
        const int remaining = budget_ - used_;
        const int n = static_cast<int>(active_.size());
        if (n == 1) { sweeps_ = remaining; return; }
        const int cycle = settings_.world_cycle;
        const int reserve = minimum_cost((active_.size() + 1) / 2) * cycle;
        const int affordable = std::min(remaining / (n * rounds(active_.size())),
                                        (remaining - reserve) / n);
        sweeps_ = std::max(cycle, affordable / cycle * cycle);
    }
};

} // namespace cards::detail
