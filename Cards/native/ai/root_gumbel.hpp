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

// Root-only Gumbel Top-K + Sequential Halving. No completed-Q or policy-target
// transformation: compare only visited arms using their empirical root reward.
class RootGumbel {
public:
    static constexpr std::size_t max_candidates = 16;
    static constexpr double q_scale = 2.0; // rewards in [-1, 1]; fixed experiment parameter

    RootGumbel(std::span<const double> priors, int budget, std::uint32_t seed)
        : budget_(budget), arms_(priors.size()) {
        if (priors.empty() || budget < 1) throw std::invalid_argument("empty Gumbel search");
        std::mt19937 rng(seed ^ 0xb47c7391U);
        active_.resize(priors.size());
        std::iota(active_.begin(), active_.end(), std::size_t{0});
        for (std::size_t i = 0; i < priors.size(); ++i) {
            if (!std::isfinite(priors[i]) || priors[i] < 0)
                throw std::invalid_argument("invalid Gumbel prior");
            // Open interval (0, 1); fixed one draw per candidate, independent of world RNG.
            const double u = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
            arms_[i].base = std::log(std::max(priors[i], 1e-30)) - std::log(-std::log(u));
        }
        auto k = std::min({max_candidates, priors.size(), static_cast<std::size_t>(budget)});
        // Reserve at least one traversal per arm per elimination round.
        while (minimum_cost(k) > budget) --k;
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
    std::size_t winner() const {
        if (!done() || active_.size() != 1) throw std::logic_error("unfinished Gumbel search");
        return active_.front();
    }

    void record(double reward) {
        if (done() || !std::isfinite(reward)) throw std::logic_error("invalid Gumbel backup");
        auto& arm = arms_[next()];
        ++arm.visits;
        arm.total += reward;
        ++used_;
        if (++cursor_ != active_.size()) return;
        cursor_ = 0;
        if (--sweeps_ != 0) return;
        if (active_.size() > 1) {
            std::sort(active_.begin(), active_.end(), [&](auto a, auto b) { return better(a, b); });
            active_.resize((active_.size() + 1) / 2);
        }
        if (!done()) begin_round();
    }

private:
    struct Arm { double base = 0, total = 0; int visits = 0; };
    int budget_, used_ = 0, sweeps_ = 0;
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
    double score(std::size_t i) const {
        const auto& a = arms_[i];
        return a.base + (a.visits ? q_scale * a.total / a.visits : 0.0);
    }
    bool better(std::size_t a, std::size_t b) const {
        return score(a) != score(b) ? score(a) > score(b) : a < b;
    }
    void begin_round() {
        const int remaining = budget_ - used_;
        const int n = static_cast<int>(active_.size());
        if (n == 1) { sweeps_ = remaining; return; }
        const int reserve = minimum_cost((active_.size() + 1) / 2);
        sweeps_ = std::max(1, std::min(remaining / (n * rounds(active_.size())),
                                      (remaining - reserve) / n));
    }
};

} // namespace cards::detail
