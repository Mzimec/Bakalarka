#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cards::detail::neural_candidates {
struct ProductChoice {
    double score;
    std::vector<std::size_t> indices;
};

// Exact best K for independent additive factors. Keeping the best K prefixes
// is sufficient: every discarded prefix has K no-worse prefixes with the
// same possible suffixes. Canonical factor/option order breaks score ties.
// This is not a joint combat policy or Gumbel top-K; it is a bounded proposal
// step for the current factorized network. No material/combat heuristic.
inline std::vector<ProductChoice> top_product(const std::vector<std::vector<double>>& factors,
                                              std::size_t width) {
    if (!width || factors.empty()) return {};
    const auto better = [](const ProductChoice& a, const ProductChoice& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.indices < b.indices;
    };
    std::vector<ProductChoice> best{{0., {}}};
    for (const auto& factor : factors) {
        if (factor.empty()) return {};
        for (double score : factor) {
            if (!std::isfinite(score)) throw std::invalid_argument("Nonfinite proposal score");
        }
        std::vector<ProductChoice> next;
        for (const auto& prefix : best) {
            for (std::size_t option = 0; option < factor.size(); ++option) {
                auto row = prefix;
                row.score += factor[option];
                if (!std::isfinite(row.score)) throw std::overflow_error("Nonfinite product score");
                row.indices.push_back(option);
                next.push_back(std::move(row));
            }
        }
        const auto count = std::min(width, next.size());
        std::partial_sort(next.begin(), next.begin() + count, next.end(), better);
        next.resize(count);
        best.swap(next);
    }
    return best;
}
}
