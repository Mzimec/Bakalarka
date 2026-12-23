#pragma once

#include <charconv>
#include <cstddef>
#include <cstring>

// The budget controls the original logical menu charge, not process RSS.
// Keep it separate from the information-set tree and inference caches.
namespace cards::detail {
constexpr std::size_t menu_cache_mib = 1024 * 1024;
constexpr std::size_t default_menu_cache_bytes = 8 * menu_cache_mib;

inline bool frontier_menu_cache_budget(const char* setting, std::size_t& bytes) noexcept {
    bytes = default_menu_cache_bytes;
    if (!setting) return true;
    unsigned mib = 0;
    const auto* end = setting + std::strlen(setting);
    const auto result = std::from_chars(setting, end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib < 1 || mib > 256)
        return false;
    bytes = mib * menu_cache_mib;
    return true;
}

constexpr bool menu_cache_fits(std::size_t used, std::size_t requested, std::size_t limit) noexcept {
    return used <= limit && requested <= limit - used;
}
}
