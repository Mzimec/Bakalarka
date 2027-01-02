/*!
 * @file encoder.hpp
 * @brief Expose the native search encoder and model inference interfaces.
 *
 * Declares the pooled feature schema, encoder and inference workspace. It also exposes
 * model and deck-profile records used by the search policy.
 */
#pragma once

#include "policy_value.hpp"

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

// Python evaluation/search_encoding.py and training/training_features.py, schema 1.
inline constexpr std::size_t pooled_state_width = 587, pooled_action_width = 3276;
inline constexpr std::size_t entity_group_count = 12;

/*!
 * @brief Store deck-conditioned card roles and links loaded with a model.
 *
 * Card entries describe roles in this deck. Links associate two definition IDs
 * with the mechanic and requirements that connect them.
 */
struct DeckModelProfile {
    struct Card {
        int kind, copies, unknowns, missing;
        std::array<int, 12> roles;
        std::vector<std::pair<int, int>> additions; // Printed ability index and role.
    };
    struct Link {
        int source, target, mechanic, requirements;
    };
    std::vector<Card> cards;
    std::vector<Link> links;
};

struct GameDeckProfiles {
    std::array<std::shared_ptr<const DeckModelProfile>, 2> decks;
    bool public_lists = false;
};

std::shared_ptr<const GameDeckProfiles> build_game_deck_profiles(const GameConfig& game);

/*!
 * @brief Own model weights, cached semantic embeddings and deck profiles.
 * The weights view points into storage owned by this model.
 *
 * The schema selects the feature layout and inference path. Entity schemas can reuse
 * semantic embeddings prepared when the weights are loaded.
 */
// Caller-owned synchronous inference hook. The callback may batch requests
// from multiple games, but must finish before the borrowed buffers are reused.
using ExternalForward = int (*)(void*, const PooledModel*, const PolicyValueWeights*,
    const PolicyValueBatch*, const double*, std::size_t, int, int, int,
    double*, double*, double*);

// Borrowed first-chunk replay sample; native sparse/deck representation is
// unchanged. The callback may copy the rows or stop the diagnostic search.
struct ForwardReplayDeck {
    const double* entities;
    const double* relations;
    std::size_t entity_count, relation_count;
};
struct ForwardReplaySample {
    const PolicyValueWeights* weights;
    const PolicyValueBatch* batch;
    const double* semantics;
    std::size_t semantic_count;
    int pooling, mean_groups, stack_context;
    ForwardReplayDeck decks[2];
    const cards::detail::SparseRelationRow* requirements;
    std::size_t requirement_count;
    const cards::detail::SparseRelationFeature* requirement_features;
    std::size_t requirement_feature_count;
    const std::size_t* argument_ends;
    std::size_t argument_end_count;
    const cards::detail::SparseRelationFeature* argument_features;
    std::size_t argument_feature_count;
    const double* logits;
    double value;
    const double* embedding;
    double elapsed_ns[3]; // Median (FP64 AVX2, mixed32, mixed32 + tanhf).
    double max_error[2][3]; // logit, value, embedding for each variant.
    int top1_equal[2];
    std::size_t repeats, sequence;
};
using ForwardReplayVisitor = int (*)(void*, const ForwardReplaySample*);
using SparseForwardVisitor = int (*)(void*, const ForwardReplaySample*, double*, double*, double*);
enum FeatureCacheCounter : std::size_t {
    feature_graph_queries, feature_graph_hits, feature_graph_evictions, feature_topology_hits,
    feature_requirements_reused, feature_links_reused,
    feature_node_queries, feature_node_hits,
    feature_verified_boards, feature_verified_chunks, feature_verified_topology, feature_verify_failures,
    feature_count
};
struct PooledModel {
    ExternalForward external_forward = nullptr;
    void* external_context = nullptr;
    std::vector<double> storage;
    std::vector<float> packed_weights;
    int mixed_projection = 0;
    int incremental_mode = 0;
    bool incremental_measure = false;
    std::uint64_t incremental_epoch = 0;
    mutable std::atomic<std::uint64_t> incremental_verify_remaining{0};
    mutable std::array<std::atomic<std::uint64_t>, cards::detail::inc_count> incremental_stats{};

    // P44: experimental search controls, default is unchanged full policy.
    int policy_depth = -1; // -1 unlimited, 0 root-only, positive inclusive transition index
    int internal_policy_width = 0;
    int value_memo_mode = 0; // 1 memoize values, 2 also admit joint policy/value outputs
    bool value_memo_verify = false;
    mutable std::array<std::atomic<std::uint64_t>, 7> value_memo_stats{};
    // P45: 0 settled frontier, 1 expansion leaf (actor view, signed to root),
    // 2 same expansion frontier but separate root-view value at opponent nodes.
    int expansion_leaf_mode = 0;
    mutable std::array<std::atomic<std::uint64_t>, 7> expansion_leaf_stats{};
    mutable std::array<std::atomic<std::uint64_t>, 8> information_expansion_stats{};
    // P50: zero keeps the legacy depth/settlement cutoff. Otherwise traverse
    // known information nodes until expansion/terminal, bounded by this cap.
    int information_frontier_steps = 0;
    // searches, trajectories, expansions, terminals, emergency cutoffs,
    // deadline cutoffs, other cutoffs, macro steps, node visits, maximum steps
    mutable std::array<std::atomic<std::uint64_t>, 10> information_frontier_stats{};
    // P49: exact, search-local actor-view policy/value reuse. Opt-in only.
    bool information_cache = false, information_cache_verify = false;
    // requests, hits, input mismatches, stores, capacity bypasses, verified, failures, stored bytes
    mutable std::array<std::atomic<std::uint64_t>, 8> information_cache_stats{};
    // First differing section: canonical actions, state, entities, relations,
    // immutable deck identity, sparse requirements, action features, layout.
    mutable std::array<std::atomic<std::uint64_t>, 8> information_cache_mismatches{};
    // P45a: search-level accounting includes roots skipped by training export.
    bool account_search_work = false;
    mutable std::array<std::atomic<std::uint64_t>, 6> search_work_totals{};
    int feature_cache_mode = 0;
    bool feature_cache_measure = false;
    bool board_reuse_measure = false;
    std::uint64_t feature_cache_epoch = 0;
    mutable std::atomic<std::uint64_t> feature_verify_remaining{0};
    mutable std::atomic<std::uint64_t> feature_verify_topology_remaining{0};
    mutable std::array<std::atomic<std::uint64_t>, feature_count> feature_cache_stats{};

    ForwardReplayVisitor replay_visitor = nullptr;
    void* replay_context = nullptr;
    std::size_t replay_repeats = 0, replay_stride = 1;
    mutable std::size_t replay_seen = 0;
    SparseForwardVisitor sparse_forward = nullptr;
    void* sparse_context = nullptr;
    std::size_t sparse_min_actions = 0, sparse_max_actions = 0;


    PolicyValueWeights weights{};
    int schema = 1;
    bool extended_entities = false, encode_history = false, dynamic_decks = false;
    bool deck_features = true, live_features = true, opponent_features = false;
    bool factorized_requirements = false;
    bool identity_semantics = false; // Schema 5 experiment: card ID instead of static semantic bundles.
    bool skip_untap_features = false; // Opt-in Schema 5 feature flag 16.
    bool compound_move_features = false; // Opt-in Schema 5 feature flag 32.
    bool pregame_features = false; // Opt-in Schema 5 feature flag 64.
    cards::detail::RelationPooling relation_pooling = cards::detail::RelationPooling::sum;
    bool mean_entity_groups = false;
    cards::detail::StackContext stack_context = cards::detail::StackContext::none;
    std::vector<double> semantic_embeddings, argument_semantic_projections;
    std::array<DeckModelProfile, 2> decks;
    mutable std::mutex deck_cache_mutex;
    mutable std::map<std::shared_ptr<const DeckModelProfile>, std::shared_ptr<const cards::detail::DeckFeatureEmbeddings>,
                     std::owner_less<>> deck_cache;
};

extern "C" {
// False for experimental linked or runtime-only catalogs.
CARDS_API int cards_catalog_legacy_projection_available() noexcept;
// Use -1 for known_locations to count the native actor's evidence.
/*!
 * @brief Write schema-1 state and action features into caller-owned buffers.
 */
CARDS_API int cards_encode_pooled_v1(const PriorityPosition* position, const SearchKnowledge* knowledge,
    int known_locations, const PriorityAction* actions, std::size_t count, double* state, double* action_rows) noexcept;
/*!
 * @brief Load a model from a UTF-8 path.
 * @return An owned model handle, or null if the file cannot be loaded.
 */
CARDS_API PooledModel* cards_pooled_model_load(const char* utf8_path) noexcept;
/*!
 * @brief Release the model returned by cards_pooled_model_load.
 */
CARDS_API void cards_pooled_model_destroy(PooledModel* model) noexcept;
CARDS_API int cards_pooled_predict_v1(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PriorityAction* actions, std::size_t count, double* logits, double* value) noexcept;
// Set/clear only while no thread is using this model. Null restores CPU.
CARDS_API int cards_native_model_set_external_forward(PooledModel*, ExternalForward, void*) noexcept;
// Diagnostic reference for borrowed dense features (including state embedding).
CARDS_API int cards_native_model_external_reference(const PooledModel*, const PolicyValueBatch*,
    double*, double*, double*) noexcept;
// Mode 0 = FP64, 1 = FP32 projections, 2 = FP32 projections + tanhf.
// Supported for H32 schema 5 in an AVX2 build. Set only while quiescent.
CARDS_API int cards_native_model_set_mixed_projection(PooledModel*, int mode) noexcept;
// 0 = off, 1 = entity cache, 2 = entity + relation + requirement, 3 = entity + requirement.
// Set while quiescent; resets counters and invalidates prior workspace caches.
CARDS_API int cards_native_model_set_incremental(PooledModel*, int mode, std::uint64_t verify_boards,
    int measure) noexcept;
CARDS_API int cards_native_model_incremental_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;

// P42: 0 off, 1 tactical graph, 2 graph + normalized node, 3 normalized node, 4 graph + topology reuse.
// Quiescent model only. Verification compares independent uncached feature rows.
CARDS_API int cards_native_model_set_feature_cache(PooledModel*, int mode, std::uint64_t verify_boards) noexcept;
// Change only feature reuse. Projection reuse keeps its current setting.
CARDS_API int cards_native_model_configure_board_reuse(PooledModel*, int mode, int measure,
    std::uint64_t verify_boards) noexcept;
CARDS_API int cards_native_model_feature_cache_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
// P43: atomic configuration on a quiescent schema-5 model: 0 off, 1 P41,
// 2 P41 + P42. Measurement is optional; verification requires measurement.
CARDS_API int cards_native_model_configure_reuse(PooledModel*, int level, int measure,
    std::uint64_t verify_boards) noexcept;
// Exactly five integers: mixed precision, projection cache, feature cache,
// projection measurement, feature measurement.
CARDS_API int cards_native_model_inference_config(const PooledModel*, int*, std::size_t count) noexcept;
// P44, quiescent schema-5 model. Width=0 keeps internal menus unrestricted;
// width 2..64 caps optional atomic actions before inference.
// Memo 0 off, 1 value-only, 2 also seed policy-derived values. Verify all hits.
CARDS_API int cards_native_model_set_search_scope(PooledModel*, int policy_depth, int internal_width,
    int memo, int verify) noexcept;
CARDS_API int cards_native_model_value_memo_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
// P45, opt-in on a quiescent strict schema-5 macro PUCT model with cached menus.
// Counters: trajectories, expansion stops, joint backups, opponent joint,
// opponent separate, non-expansion value leaves, terminal trajectories.
CARDS_API int cards_native_model_set_expansion_leaf(PooledModel*, int mode) noexcept;
CARDS_API int cards_native_model_expansion_leaf_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
CARDS_API int cards_native_model_information_expansion_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
CARDS_API int cards_native_model_set_information_frontier(PooledModel*, int max_steps) noexcept;
CARDS_API int cards_native_model_information_frontier_limit(const PooledModel*) noexcept;
CARDS_API int cards_native_model_information_frontier_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
CARDS_API int cards_native_model_set_information_cache(PooledModel*, int enabled, int verify) noexcept;
CARDS_API int cards_native_model_information_cache_stats(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
CARDS_API int cards_native_model_information_cache_mismatches(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;
// Quiescent schema-5 model. Reset and optionally enable aggregate strict
// mode-4 search accounting (also used by mode-11 collection).
// Layout: searches, trajectories, neural priors/values, heuristic priors/values.
CARDS_API int cards_native_model_set_search_accounting(PooledModel*, int enabled) noexcept;
CARDS_API int cards_native_model_search_work_totals(const PooledModel*, std::uint64_t*, std::size_t count) noexcept;



// Single-threaded diagnostic only. Replays matched optimized forward inputs.
CARDS_API int cards_native_model_set_forward_replay(PooledModel*, ForwardReplayVisitor,
    void*, std::size_t repeats, std::size_t stride) noexcept;
// Experimental hybrid: offload only an entire selected menu (no repeated board).
// Nonselected menus remain on the configured native CPU route.
CARDS_API int cards_native_model_set_sparse_forward(PooledModel*, SparseForwardVisitor,
    void*, std::size_t min_actions, std::size_t max_actions) noexcept;
CARDS_API int cards_native_model_schema(const PooledModel* model) noexcept;
// Evaluate packed training rows with the same weights and pooling as live inference.
CARDS_API bool cards_native_model_predict_features(const PooledModel* model, const PolicyValueBatch* batch,
                                                   double* logits, double* values) noexcept;
/*!
 * @brief Check model compatibility with the game's deck configuration.
 */
CARDS_API int cards_native_model_matches_game(const PooledModel* model, const GameConfig* config) noexcept;
/*!
 * @brief Write action logits and a position value using the model's schema.
 */
CARDS_API int cards_native_predict(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PriorityAction* actions, std::size_t count, double* logits, double* value) noexcept;
CARDS_API int cards_native_predict_with_history(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, double* logits, double* value) noexcept;
struct RequirementPredictionProfile {
    std::uint64_t feature_ns, forward_ns;
    std::uint64_t relation_allocations, relation_allocated_bytes;
    std::uint64_t requirement_rows, requirement_bytes;
};
// Diagnostic timing with a fresh workspace reused across predictions. Allocation counters cover
// growth of relation values and sparse feature and row buffers. Payload is for one prediction.
CARDS_API int cards_profile_requirement_relations(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, std::size_t repeats, int dense, RequirementPredictionProfile* profile) noexcept;
using EntityFeatureVisitor = void (*)(void*, const PolicyValueBatch*, const double*, std::size_t);
// Columns and the model's semantic embedding matrix are borrowed until the visitor returns.
/*!
 * @brief Expose encoded entity features to a synchronous visitor.
 */
CARDS_API int cards_visit_entity_features(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PriorityAction* actions, std::size_t count,
    EntityFeatureVisitor visit, void* context) noexcept;
CARDS_API int cards_visit_entity_features_with_history(const PooledModel* model, const PriorityPosition* position,
    const SearchKnowledge* knowledge, const PublicHistorySummary* history, const PriorityAction* actions,
    std::size_t count, EntityFeatureVisitor visit, void* context) noexcept;
/*! @brief Write the raw semantic rows of a generated bundle for training. Query count with a null buffer. */
CARDS_API int cards_entity_semantic_bundle(std::size_t bundle, double* output, std::size_t rows, std::size_t* count) noexcept;
/*! @brief Number of one-hot columns required by an identity-only model (1..count). */
CARDS_API std::size_t cards_entity_identity_count() noexcept;
/*! @brief Whether the current catalog fits the experimental identity-only feature width. */
CARDS_API int cards_entity_identity_supported() noexcept;
}

namespace cards::detail {

/*!
 * @brief Read an actor's visible position and encode state and action features.
 *
 * Keeps per-entity features for a single decision so multiple legal actions
 * can reuse them when encoding their own source and target context.
 */
struct PooledEncoder {
    using Node = std::array<int, 68>;
    PooledEncoder(const PriorityPosition& position, int viewer, const SearchKnowledge& knowledge,
                  int known_locations = -1, bool pool = true, bool allow_temporary = false,
                  bool allow_skip_untap = false);
    bool encode_action(PriorityAction action, std::span<double, pooled_action_width> output) const;

    std::array<double, pooled_state_width> state{};
    bool supported = true;
    LeafInferenceStatus failure = LeafInferenceStatus::ok;

private:
    friend struct EntityEncoder;
    const Node& node(int reference) const noexcept;
    bool payment(PriorityAction action, double* row, double* sources, int* source_indices = nullptr, int* source_abilities = nullptr) const;
    const PriorityPosition& position;
    int viewer;
    std::array<Node, cards_capacity + 2> nodes{};
};

/*!
 * @brief Reuse inference scratch buffers and dispatch to the model's feature schema.
 *
 * The output is one value for the viewer and logits in the order of the supplied menu.
 */
struct EntityWorkspace;
struct InformationInferenceCache {
    using Key = std::array<std::uint64_t, 2>;
    struct Entry {
        std::vector<std::uint8_t> input;
        std::vector<double> logits;
        double value = 0;
        // Immutable embeddings are pinned, not copied into every node's input.
        std::array<std::shared_ptr<const DeckFeatureEmbeddings>,2> decks;
    };
    std::map<Key, Entry> entries;
    // Only cold admissions use scratch; retained entries have exact-size copies.
    std::vector<std::uint8_t> scratch;
    std::size_t bytes = 0;
    bool saturated = false;
    static constexpr std::size_t byte_limit = 8u << 20;
};
struct PooledInference {
    PooledInference();
    ~PooledInference();
    bool predict(const PooledModel& model, const PriorityPosition& position, int viewer,
                 const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                 const PublicHistorySummary* history = nullptr, CandidateSearchWork* search_work = nullptr,
                 NeuralForwardWork* forward_work = nullptr, int forward_options = neural_default_forward);
    // Exact encoded-input comparison; no borrowed embedding is exposed on hits.
    bool predict_information(const PooledModel&, const PriorityPosition&, int viewer,
                 const SearchKnowledge&, std::span<const PriorityAction>, const PublicHistorySummary*,
                 InformationInferenceCache&, InformationInferenceCache::Key,
                 std::span<const std::int32_t> canonical_actions);
    std::vector<double> logits;
    double value = 0;
    // Borrowed state embedding from the most recent successful entity inference.
    std::span<const double> state_embedding() const noexcept;
    LeafInferenceStatus failure_stage() const noexcept;
    // Diagnostic only: the dense board export route used for archived rows.
    bool predict_export_board(const PooledModel& model, const PriorityPosition& position,
                              const SearchKnowledge& knowledge, const PublicHistorySummary* history);
    // Copy exact pre-state-layer input blocks from the successful forward.
    std::size_t copy_state_inputs(std::vector<double>& output) const;

private:
    std::array<double, pooled_action_width> action_row;
    std::vector<double> hidden;
    std::unique_ptr<EntityWorkspace> entity_workspace;
};

}
