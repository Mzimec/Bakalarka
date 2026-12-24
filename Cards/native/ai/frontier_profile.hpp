#pragma once
#include <chrono>
#include <cstdint>
namespace p57 {
enum Stage { sampling, image_copy, determinize, legal, key, lookup, selection, advance,
    policy, board, entity, relation, action, forward, expansion, backup, undo, cache_lookup, known_step, novel_step, forced_step, residual, observe_view, world_init,
    observe_layout, observe_layout_reused, observe_public, observe_private, observe_journal,
    nn_workspace, nn_semantic, nn_entity, nn_entity_pool, nn_relation, nn_requirement, nn_relation_pool,
    nn_global, nn_stack_context, nn_argument, nn_argument_tree, nn_action, nn_value, nn_policy, policy_inference, policy_workspace, policy_cache_lookup, policy_cache_input, policy_cache_action_input, policy_cache_hit, policy_cache_store, policy_chunk, policy_encoder_setup, policy_batch_view, policy_action_reset, policy_light_cache, policy_light_prefix, board_order, board_cards, board_players, board_links, board_stack, board_profiles, board_finalize, encoder_reset, encoder_indices, reset_entity_clear, reset_entity_flags, reset_relation_flags, reset_other, finalize_materialize, finalize_sparse_audit, finalize_mask_audit, forward_state_setup, forward_cache_setup, forward_board_other, forward_action_other, forward_tree_setup, forward_tree_other, forward_output_setup, forward_endpoint_setup, forward_context_scan, forward_context_config, forward_entity_config, forward_relation_config, profiles_decks, profiles_graph_lookup, profiles_topology, profiles_opportunities, profiles_writeback, stage_count };
struct Work { std::uint64_t ns[stage_count]{}, calls[stage_count]{}, loads[64]{}, tree_bytes{}, allocations[stage_count]{}, bytes[stage_count]{}, inclusive[stage_count]{};
    std::uint64_t menu_limit{}, menu_charge{}, menu_retained{}, menu_normal{}, menu_pass{}, menu_denied{}, menu_diagnostic_ns{};
};
inline thread_local Work* active{};
// Cache occupancy is collected even on uninstrumented throughput probes.
inline thread_local Work* cache_active{};
// Optional allocation attribution for a separate diagnostic pass.
enum BoardAllocation { ability_rows, deck_rows, live_topology, requirement_assessment,
    bound_requirements, board_allocation_count };
struct BoardAllocationWork {
    std::uint64_t calls[board_allocation_count]{}, bytes[board_allocation_count]{};
};
inline thread_local BoardAllocationWork* board_allocations{};
inline thread_local BoardAllocation allocation_site = board_allocation_count;
struct AllocationScope {
    BoardAllocation previous;
    explicit AllocationScope(BoardAllocation site) : previous(allocation_site) {
        if (board_allocations) allocation_site = site;
    }
    ~AllocationScope() { if (board_allocations) allocation_site = previous; }
};
using Clock = std::chrono::steady_clock;
struct Scope {
    inline static thread_local Scope* parent{};
    Scope* outer{};
    Clock::time_point start{};
    std::uint64_t children{};
    Stage stage;
    explicit Scope(Stage s):stage(s) { if (active) { outer=parent; parent=this; start=Clock::now(); } }
    ~Scope() { if (active) {
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        active->inclusive[stage]+=ns; active->ns[stage]+=ns-children; ++active->calls[stage];
        if (outer) outer->children+=ns;
        parent=outer;
    } }
};
}
#ifdef CARDS_P57_PROFILE
#define P57_SCOPE(name) p57::Scope p57_scope_##name(p57::name)
#else
#define P57_SCOPE(name) ((void)0)
#endif
#if defined(CARDS_P57_PROFILE) && defined(CARDS_P58B_ALLOCATION_DIAGNOSTICS)
#define P58B_ALLOC_SCOPE(name) p57::AllocationScope p58b_alloc_scope_##name(p57::name)
#else
#define P58B_ALLOC_SCOPE(name) ((void)0)
#endif
