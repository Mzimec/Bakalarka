/*!
 * @file entity_encoder.hpp
 * @brief Declare schema-specific helpers for entity-based policy-value models.
 */
#pragma once

#include "encoder.hpp"

namespace cards::detail {
/*!
 * @brief Return the input widths expected by the layers of the given model schema.
 */
std::array<std::size_t, 6> model_layer_widths(int schema, std::size_t hidden);
/*!
 * @brief Prepare cached semantic embeddings for inference.
 */
void prepare_entity_model(PooledModel& model);
/*!
 * @brief Score an actor-visible position and action menu with an entity-based model.
 */
bool predict_entities(const PooledModel& model, const PriorityPosition& position, int viewer,
                      const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                      std::vector<double>& logits, double& value);
}
