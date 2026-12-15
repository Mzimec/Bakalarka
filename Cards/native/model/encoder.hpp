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
struct PooledModel {
    std::vector<double> storage;
    PolicyValueWeights weights{};
    int schema = 1;
    bool extended_entities = false, encode_history = false, dynamic_decks = false;
    bool deck_features = true, live_features = true, opponent_features = false;
    bool factorized_requirements = false;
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
    bool payment(PriorityAction action, double* row, double* sources, int* source_indices = nullptr) const;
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
struct PooledInference {
    PooledInference();
    ~PooledInference();
    bool predict(const PooledModel& model, const PriorityPosition& position, int viewer,
                 const SearchKnowledge& knowledge, std::span<const PriorityAction> menu,
                 const PublicHistorySummary* history = nullptr, CandidateSearchWork* search_work = nullptr,
                 NeuralForwardWork* forward_work = nullptr, int forward_options = neural_default_forward);
    std::vector<double> logits;
    double value = 0;
    // Borrowed state embedding from the most recent successful entity inference.
    std::span<const double> state_embedding() const noexcept;
    LeafInferenceStatus failure_stage() const noexcept;

private:
    std::array<double, pooled_action_width> action_row;
    std::vector<double> hidden;
    std::unique_ptr<EntityWorkspace> entity_workspace;
};

}
