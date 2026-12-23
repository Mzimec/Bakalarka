/*!
 * @file policy_value.hpp
 * @brief Define the borrowed buffers used by native policy-value inference.
 *
 * Callers supply the model weights, feature rows and result buffers. The kernel reads those
 * buffers for the duration of a call and batches state values and scores for legal actions.
 */
#pragma once

#include "priority.hpp"
#include <array>
#include <map>
#include <span>
#include <tuple>
#include <vector>

/*!
 * @brief Describe a row-major feature matrix and its reference columns.
 *
 * The optional columns identify the row's owner, related entities, semantic bundle
 * or parent argument as required by the schema.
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
 *
 * The schema determines which layer pointers and optional argument-tree weights are used.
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
 *
 * Entity models associate rows with a state group or action. The pooled schema
 * uses the state and action matrices directly.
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
 *
 * Writes one value per state row and one logit per action row.
 */
extern "C" CARDS_API bool cards_policy_value_predict(const PolicyValueWeights* weights,
    const PolicyValueBatch* batch, double* logits, double* values);

namespace cards::detail {
enum class RelationPooling : std::uint32_t { sum, mean, sqrt_count, log_mean };
enum class StackContext : std::uint32_t { none, arguments, entity_mean };

// Fixed columns in the dense public stack relation prefix.
inline constexpr std::size_t stack_source_column = 3, stack_target_column = 4;

struct DeckFeatureEmbeddings {
    std::array<double, 15> globals{};
    std::vector<double> entities, relations;
    std::size_t entity_count = 0, relation_count = 0;
};

struct SparseRelationFeature {
    std::uint16_t column;
    double value;
    auto key() const { return std::pair{column, value}; }
    bool operator<(const SparseRelationFeature& other) const { return key() < other.key(); }
};

struct SparseRelationRow {
    std::size_t offset;
    std::int32_t source, target;
    std::uint16_t count;
};

// Requirement relations follow the dense relations in a single position's graph.
struct SparseRelationView {
    std::span<const SparseRelationRow> rows;
    std::span<const SparseRelationFeature> features;
};

struct SparseArgumentView {
    std::span<const std::size_t> ends;
    std::span<const SparseRelationFeature> features;

    std::span<const SparseRelationFeature> row(std::size_t index) const {
        const auto start = index ? ends[index - 1] : 0;
        return features.subspan(start, ends[index] - start);
    }
};

struct EntityProjection {
    std::vector<double> rows;
    std::vector<unsigned char> ready;
};

// Local to one PooledInference/search. Never key by a physical card slot,
// world seed, turn, or pointer: identical encoded inputs alone permit reuse.
enum IncrementalCounter : std::size_t {
    inc_calls, inc_boards, inc_entity_queries, inc_entity_hits,
    inc_relation_queries, inc_relation_hits, inc_requirement_queries, inc_requirement_hits,
    inc_entity_cross, inc_relation_cross, inc_requirement_cross,
    inc_evictions, inc_verified_boards, inc_verified_chunks, inc_verify_failures,
    inc_state_ns, inc_action_ns, inc_forward_ns, inc_count
};
using IncrementalStats = std::array<std::uint64_t, inc_count>;

struct IncrementalEntry {
    std::uint64_t hash = 0, identity = 0, source = 0, target = 0, age = 0, created_board = 0;
    std::vector<SparseRelationFeature> key;
    std::vector<double> embedding;
};
struct IncrementalCache {
    std::uint64_t epoch = 0, next_identity = 1, age = 0, board = 0;
    int precision = 0, options = 0, mode = 0;
    std::size_t hidden = 0, entity_width = 0, relation_width = 0;
    std::vector<IncrementalEntry> entities, relations, requirements;
    std::vector<std::uint64_t> entity_ids;
    std::vector<SparseRelationFeature> key_scratch;
    IncrementalStats last{};
};

struct PredictionWorkspace {
    // Borrowed from the current encoder batch; never part of the public C ABI.
    std::span<const std::uint64_t> entity_masks{};
    const double* entity_mask_values = nullptr;
    std::span<const std::vector<SparseRelationFeature>> entity_sparse_rows{};
    std::span<const std::vector<SparseRelationFeature>> relation_sparse_rows{};
    const double* relation_sparse_values = nullptr;
    std::vector<double> states, actions, semantics, entities, groups, relations, arguments, children;
    std::vector<double> group_counts, relation_counts, row;
    std::vector<std::size_t> depths;
    std::vector<std::size_t> stack_sources, stack_context_counts;
    std::vector<double> stack_context;
    std::vector<std::vector<std::size_t>> levels;
    std::array<EntityProjection, 2> relation_endpoints, argument_endpoints;
    using SubtreeKey = std::tuple<std::int64_t, std::int64_t, std::int64_t,
                                  std::vector<SparseRelationFeature>, std::vector<std::size_t>>;
    struct SubtreeEntry {
        std::size_t identity;
        std::vector<double> embedding;
    };
    std::map<SubtreeKey, SubtreeEntry> argument_subtrees;
    IncrementalCache incremental;
};

// Local to one inference call/thread. FP64 pools and heads are retained.
struct MixedProjectionScope {
    MixedProjectionScope(const double* weights, const float* packed, int mode) noexcept;
    ~MixedProjectionScope();
    MixedProjectionScope(const MixedProjectionScope&) = delete;
    MixedProjectionScope& operator=(const MixedProjectionScope&) = delete;
private:
    const double* previous_weights;
    const float* previous_packed;
    int previous_mode;
};
bool mixed_projection_available() noexcept;

void semantic_embedding(const PolicyValueWeights& weights, std::span<const double> features, std::span<double> hidden);
void prepare_argument_semantics(const PolicyValueWeights& weights, std::size_t feature_width,
                                std::span<const double> semantics, std::vector<double>& projections);
void embed_deck_features(const PolicyValueWeights& weights, const PolicyValueRows& entities,
                         const PolicyValueRows& relations, std::span<const double> semantics, DeckFeatureEmbeddings& deck);
bool predict_embedded(const PolicyValueWeights& weights, const PolicyValueBatch& batch,
                      std::span<const double> semantics, double* logits, double* values,
                      PredictionWorkspace& workspace, std::array<const DeckFeatureEmbeddings*, 2> decks = {},
                      std::size_t deck_relation_offset = 0, SparseRelationView requirements = {},
                      bool reuse_state = false, NeuralForwardWork* work = nullptr, int forward_options = 0,
                      std::span<const double> argument_semantics = {}, SparseArgumentView sparse_arguments = {},
                      RelationPooling pooling = RelationPooling::sum, bool mean_entity_groups = false,
                      StackContext stack_context = StackContext::none,
                      std::uint64_t incremental_epoch = 0, int incremental_mode = 0);
bool predict_rows(const PolicyValueWeights* weights, const PolicyValueBatch* batch,
                  double* logits, double* values, RelationPooling pooling, bool mean_entity_groups = false,
                  StackContext stack_context = StackContext::none);
double pooled_value(const PolicyValueWeights& weights, std::span<const double> features, std::span<double> hidden);
double pooled_logit(const PolicyValueWeights& weights, std::span<const double> features,
                    std::span<const double> state_hidden, std::span<double> hidden, double scale);
}
