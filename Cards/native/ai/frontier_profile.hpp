#pragma once
#include <chrono>
#include <cstdint>
namespace p57 {
enum Stage { sampling, image_copy, determinize, legal, key, lookup, selection, advance,
    policy, board, entity, relation, action, forward, expansion, backup, undo, cache_lookup, known_step, novel_step, forced_step, residual, observe_view, world_init,
    observe_layout, observe_layout_reused, observe_public, observe_private, observe_journal, stage_count };
struct Work { std::uint64_t ns[stage_count]{}, calls[stage_count]{}, loads[64]{}, tree_bytes{}, allocations[stage_count]{}, bytes[stage_count]{}, inclusive[stage_count]{}; };
inline thread_local Work* active{};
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
