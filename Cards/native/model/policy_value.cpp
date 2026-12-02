/*!
 * @file policy_value.cpp
 * @brief Run the native pooled and entity policy-value forward passes.
 *
 * Applies neural layers and aggregates feature rows by batch or action owner. The
 * pooled representations feed a state-value head and a policy head for legal actions.
 */
#include "policy_value.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using ReadRow = std::span<const double>;
using WriteRow = std::span<double>;
using Rows = PolicyValueRows;
using Layer = PolicyValueLayer;

/*!
 * @brief Own a contiguous scratch matrix and expose its rows to the inference routines.
 *
 * Owns a contiguous row-major buffer and exposes spans for individual rows.
 */
struct Matrix {
    std::size_t width;
    std::vector<double> values;

    Matrix(std::size_t rows, std::size_t columns) : width(columns) {
        if (columns && rows > values.max_size() / columns) throw std::length_error("model matrix");
        values.resize(rows * columns);
    }

    WriteRow row(std::size_t index) {
        return std::span(values).subspan(index * width, width);
    }
};

ReadRow row(const Rows& rows, std::size_t index) {
    return {rows.values + index * rows.width, rows.width};
}

/*!
 * @brief Validate the shape and backing pointer of a borrowed feature matrix.
 */
bool valid_rows(const Rows& rows) {
    return !rows.count || (rows.width && rows.values && rows.count <= std::numeric_limits<std::size_t>::max() / rows.width);
}

std::size_t index(const std::int64_t* column, std::size_t item, std::size_t limit) {
    if (!column || column[item] < 0 || static_cast<std::uint64_t>(column[item]) >= limit) {
        throw std::out_of_range("model reference");
    }
    return static_cast<std::size_t>(column[item]);
}

ReadRow endpoint(Matrix& entities, const std::int64_t* column, std::size_t item, std::size_t count) {
    if (column && column[item] == -1) return entities.row(count);
    return entities.row(index(column, item, count));
}

void add(WriteRow target, ReadRow source) {
    for (std::size_t i = 0; i < target.size(); ++i) target[i] += source[i];
}

template<bool SkipZeros = false>
void multiply_add(WriteRow target, ReadRow input, const double* weights) {
    const auto width = target.size();
    for (double feature : input) {
        const double* row = weights;
        weights += width;
        if constexpr (SkipZeros) {
            if (feature == 0.) continue;
        }
        for (std::size_t i = 0; i < width; ++i) target[i] += feature * row[i];
    }
}

void activate(WriteRow values) {
    for (double& value : values) value = std::tanh(value);
}

template<bool SkipZeros = false>
void encode(WriteRow result, const Layer& layer, std::initializer_list<ReadRow> parts, bool tanh = true) {
    if (!layer.weights || !layer.bias) throw std::invalid_argument("model layer");
    std::copy_n(layer.bias, result.size(), result.begin());
    const auto* weights = layer.weights;
    for (auto part : parts) {
        multiply_add<SkipZeros>(result, part, weights);
        weights += part.size() * result.size();
    }
    if (tanh) activate(result);
}

double dot(ReadRow left, ReadRow right) {
    double result = 0.;
    for (std::size_t i = 0; i < left.size(); ++i) result += left[i] * right[i];
    return result;
}

/*!
 * @brief Aggregate entity, relation and argument embeddings into state and action rows.
 *
 * Pools embedded entities by state group and relations by state. It then encodes
 * each action using its argument pool and the shared entity embeddings.
 */
void encode_entities(const PolicyValueWeights& w, const PolicyValueBatch& b, Matrix& states, Matrix& actions,
                     std::span<const double> embedded = {}) {
    const auto hidden = w.hidden;
    const auto state_count = b.states.count;
    const auto entity_count = b.entities.count;
    if (state_count > std::numeric_limits<std::size_t>::max() / b.groups
        || entity_count == std::numeric_limits<std::size_t>::max()) throw std::length_error("model batch");
    Matrix semantic_pool(embedded.empty() ? b.bundles : 0, hidden);
    Matrix entities(entity_count + 1, hidden);
    Matrix groups(state_count * b.groups, hidden);
    Matrix relations(state_count, hidden);
    std::vector<double> group_counts(state_count * b.groups), relation_counts(state_count);
    std::vector<double> scratch(hidden);
    for (std::size_t i = 0; i < b.semantics.count; ++i) {
        if (!embedded.empty()) throw std::invalid_argument("precomputed semantic bundles");
        encode(scratch, w.semantic, {row(b.semantics, i)});
        add(semantic_pool.row(index(b.semantics.owner, i, b.bundles)), scratch);
    }
    const auto semantic = [&](const Rows& column, std::size_t i) -> ReadRow {
        const auto bundle = index(column.bundle, i, b.bundles);
        return embedded.empty() ? semantic_pool.row(bundle) : embedded.subspan(bundle * hidden, hidden);
    };
    for (std::size_t i = 0; i < entity_count; ++i) {
        auto encoded = entities.row(i);
        encode<true>(encoded, w.entity, {row(b.entities, i), semantic(b.entities, i)});
        const auto group = index(b.entities.owner, i, group_counts.size());
        add(groups.row(group), encoded);
        ++group_counts[group];
    }
    for (std::size_t i = 0; i < b.relations.count; ++i) {
        encode<true>(scratch, w.relation, {row(b.relations, i), endpoint(entities, b.relations.source, i, entity_count),
            endpoint(entities, b.relations.target, i, entity_count)});
        const auto owner = index(b.relations.owner, i, state_count);
        add(relations.row(owner), scratch);
        ++relation_counts[owner];
    }
    for (double& count : group_counts) count = std::log1p(count);
    for (std::size_t i = 0; i < state_count; ++i) {
        const double count = std::log1p(relation_counts[i]);
        encode(states.row(i), w.state, {row(b.states, i),
            std::span(groups.values).subspan(i * b.groups * hidden, b.groups * hidden),
            std::span(group_counts).subspan(i * b.groups, b.groups), relations.row(i), ReadRow(&count, 1)});
    }

    Matrix argument_pool(b.actions.count, hidden);
    const auto& arguments = b.arguments;
    auto encode_argument = [&](std::size_t item, WriteRow result, bool tanh) {
        encode<true>(result, w.argument, {row(arguments, item), endpoint(entities, arguments.source, item, entity_count),
            endpoint(entities, arguments.target, item, entity_count),
            semantic(arguments, item)}, tanh);
    };
    if (w.argument_tree) {
        Matrix children(arguments.count, hidden);
        std::vector<std::size_t> depths(arguments.count);
        std::vector<std::vector<std::size_t>> levels;
        for (std::size_t i = 0; i < arguments.count; ++i) {
            if (!arguments.parent) throw std::invalid_argument("argument forest");
            if (arguments.parent[i] != -1) {
                const auto parent = index(arguments.parent, i, i);
                if (arguments.owner[i] != arguments.owner[parent]) throw std::invalid_argument("argument owner");
                depths[i] = depths[parent] + 1;
            }
            if (depths[i] == levels.size()) levels.emplace_back();
            levels[depths[i]].push_back(i);
        }
        // Visit children before their parent so the parent combines completed child embeddings.
        for (auto level = levels.rbegin(); level != levels.rend(); ++level) {
            for (const auto i : *level) {
                encode_argument(i, scratch, false);
                multiply_add(scratch, children.row(i), w.argument_tree);
                activate(scratch);
                if (arguments.parent[i] == -1) {
                    add(argument_pool.row(index(arguments.owner, i, b.actions.count)), scratch);
                } else {
                    add(children.row(static_cast<std::size_t>(arguments.parent[i])), scratch);
                }
            }
        }
    } else {
        for (std::size_t i = 0; i < arguments.count; ++i) {
            encode_argument(i, scratch, true);
            add(argument_pool.row(index(arguments.owner, i, b.actions.count)), scratch);
        }
    }
    for (std::size_t i = 0; i < b.actions.count; ++i) {
        encode<true>(actions.row(i), w.action, {row(b.actions, i), endpoint(entities, b.actions.source, i, entity_count),
            semantic(b.actions, i), argument_pool.row(i)});
    }
}

}

/*!
 * @brief Encode a shared semantic bundle into its model embedding.
 */
void cards::detail::semantic_embedding(const PolicyValueWeights& weights, std::span<const double> features,
                                       std::span<double> hidden) {
    encode<true>(hidden, weights.semantic, {features});
}

/*!
 * @brief Evaluate an entity batch using precomputed semantic embeddings.
 *
 * Runs inference with optional precomputed semantic embeddings for the entity schema.
 */
bool cards::detail::predict_embedded(const PolicyValueWeights& w, const PolicyValueBatch& b,
                                     std::span<const double> semantics, double* logits, double* values) {
    Matrix states(b.states.count, w.hidden);
    Matrix actions(b.actions.count, w.hidden);
    encode_entities(w, b, states, actions, semantics);
    const auto scale = std::sqrt(static_cast<double>(w.hidden));
    const ReadRow value_head(w.value_head, w.hidden), policy_head(w.policy_head, w.hidden);
    for (std::size_t i = 0; i < b.states.count; ++i) {
        values[i] = std::tanh(dot(states.row(i), value_head) + w.value_bias);
    }
    for (std::size_t i = 0; i < b.actions.count; ++i) {
        const auto state = states.row(index(b.actions.owner, i, b.states.count));
        logits[i] = dot(actions.row(i), policy_head) + dot(actions.row(i), state) / scale;
    }
    return true;
}

double cards::detail::pooled_value(const PolicyValueWeights& weights, std::span<const double> features,
                                  std::span<double> hidden) {
    encode<true>(hidden, weights.state, {features});
    return std::tanh(dot(hidden, {weights.value_head, weights.hidden}) + weights.value_bias);
}

double cards::detail::pooled_logit(const PolicyValueWeights& weights, std::span<const double> features,
                                  std::span<const double> state_hidden, std::span<double> hidden, double scale) {
    encode<true>(hidden, weights.action, {features});
    return dot(hidden, {weights.policy_head, weights.hidden}) + dot(hidden, state_hidden) / scale;
}

/*!
 * @brief Validate and evaluate a caller-owned batch, computing semantic embeddings when needed.
 */
bool cards_policy_value_predict(const PolicyValueWeights* weights, const PolicyValueBatch* batch,
                                double* logits, double* values) {
    if (!weights || !batch || !weights->hidden || !weights->policy_head || !weights->value_head
        || !batch->states.count || !values || (batch->actions.count && !logits)) return false;
    const auto& w = *weights;
    const auto& b = *batch;
    if (!valid_rows(b.states) || !valid_rows(b.actions) || !valid_rows(b.semantics)
        || !valid_rows(b.entities) || !valid_rows(b.relations) || !valid_rows(b.arguments)
        || (b.arguments.count && !b.arguments.owner)) return false;
    try {
        if (b.groups) return cards::detail::predict_embedded(w, b, {}, logits, values);
        Matrix states(b.states.count, w.hidden);
        const auto scale = std::sqrt(static_cast<double>(w.hidden));
        std::vector<double> hidden(w.hidden);
        for (std::size_t i = 0; i < b.states.count; ++i) {
            values[i] = cards::detail::pooled_value(w, row(b.states, i), states.row(i));
        }
        for (std::size_t i = 0; i < b.actions.count; ++i) {
            const auto state = states.row(index(b.actions.owner, i, b.states.count));
            logits[i] = cards::detail::pooled_logit(w, row(b.actions, i), state, hidden, scale);
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
