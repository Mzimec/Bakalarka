/*!
 * @file policy_value.hpp
 * @brief Define the borrowed buffers used by native policy-value inference.
 */
#pragma once

#include "priority.hpp"
#include <span>

/*!
 * @brief Describe a row-major feature matrix and its reference columns.
 */
struct PolicyValueRows {
    std::size_t count;
    std::size_t width;
    const double* values;
    const std::int64_t* owner;
    const std::int64_t* source;
    const std::int64_t* target;
    const std::int64_t* bundle;
    const std::int64_t* parent;
};

/*!
 * @brief Point to the weights and biases of an inference layer.
 */
struct PolicyValueLayer {
    const double* weights;
    const double* bias;
};

/*!
 * @brief Group the layer views and output heads for one model.
 */
struct PolicyValueWeights {
    std::size_t hidden;
    PolicyValueLayer state, action, semantic, entity, relation, argument;
    const double* policy_head;
    const double* value_head;
    double value_bias;
    const double* argument_tree;
};

/*!
 * @brief Group the state, action and optional entity rows for one batch.
 */
struct PolicyValueBatch {
    PolicyValueRows states, actions, semantics, entities, relations, arguments;
    std::size_t groups;
    std::size_t bundles;
};

// Row-major inputs and weights. The caller owns all buffers for this call.
// groups==0 selects the pooled model. References use -1 for an absent entity or parent.
/*!
 * @brief Evaluate the batch and write policy logits and state values into caller-owned buffers.
 */
extern "C" CARDS_API bool cards_policy_value_predict(const PolicyValueWeights* weights,
    const PolicyValueBatch* batch, double* logits, double* values);

namespace cards::detail {
void semantic_embedding(const PolicyValueWeights& weights, std::span<const double> features, std::span<double> hidden);
bool predict_embedded(const PolicyValueWeights& weights, const PolicyValueBatch& batch,
                      std::span<const double> semantics, double* logits, double* values);
double pooled_value(const PolicyValueWeights& weights, std::span<const double> features, std::span<double> hidden);
double pooled_logit(const PolicyValueWeights& weights, std::span<const double> features,
                    std::span<const double> state_hidden, std::span<double> hidden, double scale);
}
