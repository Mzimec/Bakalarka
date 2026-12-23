// Diagnostic DLL only. Count ordinary C++ allocation requests at the innermost
// active stage. Requested bytes exclude allocator metadata and aligned allocations.
#include "frontier_profile.hpp"
#include <cstdlib>
#include <new>
void* operator new(std::size_t n) {
    auto* p=std::malloc(n ? n : 1);
    if (!p) throw std::bad_alloc();
    if (p57::active) {
        auto stage=p57::Scope::parent ? p57::Scope::parent->stage : p57::residual;
        ++p57::active->allocations[stage];
        p57::active->bytes[stage]+=n;
    }
#ifdef CARDS_P58B_ALLOCATION_DIAGNOSTICS
    if (p57::board_allocations && p57::allocation_site != p57::board_allocation_count) {
        for (auto* scope = p57::Scope::parent; scope; scope = scope->outer) {
            if (scope->stage != p57::board) continue;
            ++p57::board_allocations->calls[p57::allocation_site];
            p57::board_allocations->bytes[p57::allocation_site] += n;
            break;
        }
    }
#endif
    return p;
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
