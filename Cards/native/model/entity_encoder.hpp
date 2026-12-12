/*!
 * @file entity_encoder.hpp
 * @brief Declare schema-specific helpers for entity-based policy-value models.
 *
 * Declares the entry points for the entity schema. Each encoded batch is tied to a
 * viewer and a legal action list so model outputs can be matched to the originating decision.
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
 *
 * Precomputes the generated semantic bundles using the loaded weights.
 */
void prepare_entity_model(PooledModel& model);
/*!
 * @brief Score an actor-visible position and action menu with an entity-based model.
 *
 * Returns the viewer's state value and one logit for each action in the supplied order.
 */
bool predict_entities(const PooledModel& model, const PriorityPosition& position, int viewer,
                      const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                      std::vector<double>& logits, double& value, const PublicHistorySummary* history,
                      std::unique_ptr<EntityWorkspace>& workspace, CandidateSearchWork* search_work = nullptr,
                      NeuralForwardWork* forward_work = nullptr, int forward_options = neural_default_forward);
}
