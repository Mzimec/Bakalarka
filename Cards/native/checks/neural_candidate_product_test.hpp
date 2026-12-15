#pragma once
#include "../ai/neural_candidate_product.hpp"
#include <functional>
#include <random>
#include <stdexcept>

inline void test_neural_candidate_product() {
    using cards::detail::neural_candidates::ProductChoice;
    using cards::detail::neural_candidates::top_product;
    const auto require = [](bool ok) {
        if (!ok) throw std::runtime_error("Neural candidate product regression");
    };
    const auto better = [](const ProductChoice& a, const ProductChoice& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.indices < b.indices;
    };
    std::mt19937 rng(71);
    for (int trial = 0; trial < 120; ++trial) {
        std::vector<std::vector<double>> factors(1 + rng() % 6);
        for (auto& factor : factors) {
            factor.resize(1 + rng() % 4);
            for (auto& score : factor) score = static_cast<int>(rng() % 11) - 5;
        }
        std::vector<ProductChoice> exact;
        const auto enumerate = [&](auto&& self, ProductChoice prefix) -> void {
            const auto group = prefix.indices.size();
            if (group == factors.size()) { exact.push_back(std::move(prefix)); return; }
            for (std::size_t i = 0; i < factors[group].size(); ++i) {
                auto row = prefix;
                row.indices.push_back(i);
                row.score += factors[group][i];
                self(self, std::move(row));
            }
        };
        enumerate(enumerate, {0., {}});
        std::sort(exact.begin(), exact.end(), better);
        for (std::size_t width : {1u, 2u, 8u, 64u}) {
            const auto result = top_product(factors, width);
            require(result.size() == std::min(width, exact.size()));
            for (std::size_t i = 0; i < result.size(); ++i) {
                require(result[i].indices == exact[i].indices && result[i].score == exact[i].score);
            }
        }
    }
    // A huge Cartesian product must not be enumerated.
    const auto wide = top_product(std::vector<std::vector<double>>(80, {0., 1., 2.}), 64);
    require(wide.size() == 64 && wide.front().score == 160.);
    require(top_product({{1., 2.}}, 0).empty());
    require(top_product({{1.}, {}}, 8).empty());
}
